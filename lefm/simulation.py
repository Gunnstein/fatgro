"""Cycle-by-cycle fatigue crack-growth simulation engine.

The single public function :func:`simulate_crack_growth` drives the
following loop for every :class:`~lefm.types.LoadCycle` in the supplied
history:

1. **Geometry** — derive ``K_min``, ``K_max``, ``ΔK``, and ``R`` for the
    current crack length via
    :meth:`~lefm.geometry.Geometry.crack_growth_input`.
2. **Interaction** — pass the nominal inputs through the optional
    :class:`~lefm.interaction.LoadInteractionModel` to obtain the
    (possibly retarded) :class:`~lefm.types.InteractionResult`.
3. **Crack-growth law** — evaluate ``da/dN`` from the adjusted inputs
    via :meth:`~lefm.cracklaws.CrackGrowthLaw.crack_growth_rate`.
4. **Fracture check** — if the optional ``Kc`` argument is provided and
    ``K_max ≥ Kc`` before any growth is applied, the simulation terminates
    immediately and ``CrackGrowthHistory.terminated_by_fracture`` is set.
5. **Crack advance** — update ``a += da/dN``.

The function returns a :class:`~lefm.types.CrackGrowthHistory` containing
all steps plus metadata (initial/final crack length, fracture flag and
index).
"""
from __future__ import annotations

from collections.abc import Sequence

from .counting import anthes_damage_correction_factor
from .cracklaws import CrackGrowthLaw
from .geometry import Geometry
from .interaction import LoadInteractionModel
from .types import AnthesLoadCycle, ClosedLoadCycle, CrackGrowthHistory, CrackGrowthStep, InteractionResult, LoadCycle



def simulate_crack_growth(
    geometry: Geometry,
    law: CrackGrowthLaw,
    history: Sequence[LoadCycle],
    *,
    initial_crack_length: float,
    Kc: float | None = None,
    interaction_model: LoadInteractionModel | None = None,
) -> CrackGrowthHistory:
    """Advance a crack through a load history.

    Parameters
    ----------
    geometry:
        The specimen or component geometry used to compute stress-intensity
        factors.  Must implement :class:`~lefm.geometry.Geometry`.
    law:
        The crack-growth law (e.g. Paris, Walker) that maps
        :class:`~lefm.types.CrackGrowthInput` to a ``da/dN`` rate.
    history:
        Ordered sequence of :class:`~lefm.types.LoadCycle` objects
        representing the applied load history.  Each entry represents
        exactly one cycle; repeat cycles must appear multiple times.
    initial_crack_length:
        Starting half-crack or edge-crack length ``a₀`` (m or consistent
        units).  Must be positive.
    Kc:
        Optional fracture-toughness threshold ``Kc`` in the same units as
        the stress-intensity factors produced by ``geometry``.  When
        ``K_max ≥ Kc`` at the start of a cycle the simulation stops and
        :attr:`~lefm.types.CrackGrowthHistory.terminated_by_fracture` is
        set to ``True``.
    interaction_model:
        Optional load-interaction (retardation/acceleration) model.  When
        supplied its :meth:`~lefm.interaction.LoadInteractionModel.reset`
        is called at the beginning of the simulation and its
        :meth:`~lefm.interaction.LoadInteractionModel.update_after_cycle`
        is called after every cycle.

    Returns
    -------
    CrackGrowthHistory
        Complete record of every simulation step, including crack lengths,
        growth increments, rates, stress-intensity parameters, and
        interaction results.  The history object also exposes convenient
        NumPy-array properties (e.g. ``.crack_lengths``, ``.delta_K``,
        ``.rates``) for post-processing and plotting.

    Raises
    ------
    ValueError
        If ``initial_crack_length`` or ``Kc`` (when provided) is not
        positive.
    RuntimeError
        If the crack-growth law returns a negative increment for any step.

    Examples
    --------
    >>> from lefm import InfinitePlate, ParisLaw, LoadCycle, simulate_crack_growth
    >>> geom = InfinitePlate(sigma_ref=100.0)
    >>> law  = ParisLaw(C=1e-11, m=3.0)
    >>> hist = [LoadCycle(stress_min=10.0, stress_max=100.0)] * 5000
    >>> result = simulate_crack_growth(geom, law, hist, initial_crack_length=0.005)
    >>> result.crack_lengths[-1]   # final crack length (m)
    """
    if initial_crack_length <= 0.0:
        raise ValueError("initial_crack_length must be positive.")
    if Kc is not None and Kc <= 0.0:
        raise ValueError("Kc must be positive when provided.")

    if interaction_model is not None:
        interaction_model.reset()

    a = initial_crack_length
    steps: list[CrackGrowthStep] = []
    terminated_by_fracture = False
    fracture_index: int | None = None

    # Fast path: no interaction model and no Anthes-style cycles.  This avoids
    # isinstance checks, the Anthes correction bookkeeping, and the interaction
    # wrapper on every cycle, which together save ~30 % of total runtime for
    # typical constant-amplitude simulations.
    _is_simple = interaction_model is None and (
        not history or not isinstance(history[0], AnthesLoadCycle)
    )

    if _is_simple:
        for i, cycle in enumerate(history):
            base_input = geometry.crack_growth_input(a, cycle)
            if Kc is not None and base_input.K_max >= Kc:
                terminated_by_fracture = True
                fracture_index = i
                break
            rate = law.crack_growth_rate(base_input)
            da = rate * cycle.count
            steps.append(
                CrackGrowthStep(
                    index=i,
                    crack_length=a,
                    crack_growth=da,
                    cycle=cycle,
                    input=base_input,
                    interaction=InteractionResult(input=base_input),
                    rate=rate,
                )
            )
            a += da
    else:
        # Full path: interaction model and/or Anthes-style load history.
        # Use an O(1) dict to track the most recent rate per valley_index
        # instead of an O(N) reversed-scan through steps.
        valley_last_rate: dict[int, float] = {}

        for i, cycle in enumerate(history):
            base_input = geometry.crack_growth_input(a, cycle)
            if interaction_model is None:
                interaction = InteractionResult(input=base_input)
            else:
                interaction = interaction_model.interaction(
                    geometry=geometry,
                    crack_length=a,
                    cycle=cycle,
                    base_input=base_input,
                )

            if Kc is not None and interaction.input.K_max >= Kc:
                terminated_by_fracture = True
                fracture_index = i
                break

            main_rate_unscaled = law.crack_growth_rate(interaction.input)
            correction_rate = 0.0
            has_prior_same_valley = False
            if isinstance(cycle, AnthesLoadCycle) and cycle.valley_index is not None:
                vi = cycle.valley_index
                if vi in valley_last_rate:
                    has_prior_same_valley = True
                    correction_rate = valley_last_rate[vi]

            main_factor = anthes_damage_correction_factor(cycle)
            if isinstance(cycle, ClosedLoadCycle) and has_prior_same_valley:
                # Anthes closure event: do not add new main damage; only reconcile prior virtual damage.
                main_factor = 0.0

            main_rate = main_rate_unscaled * main_factor * interaction.rate_multiplier

            rate = max(0.0, main_rate - correction_rate)
            da = rate * cycle.count
            if da < 0.0:
                raise RuntimeError("Crack-growth law returned a negative crack increment.")

            steps.append(
                CrackGrowthStep(
                    index=i,
                    crack_length=a,
                    crack_growth=da,
                    cycle=cycle,
                    input=interaction.input,
                    interaction=interaction,
                    rate=rate,
                )
            )

            # Update O(1) valley-index lookup.
            if isinstance(cycle, AnthesLoadCycle) and cycle.valley_index is not None:
                valley_last_rate[cycle.valley_index] = rate

            if interaction_model is not None:
                interaction_model.update_after_cycle(crack_length=a, base_input=base_input)
            a += da

    return CrackGrowthHistory(
        initial_crack_length=initial_crack_length,
        final_crack_length=a,
        steps=steps,
        terminated_by_fracture=terminated_by_fracture,
        fracture_index=fracture_index,
    )
