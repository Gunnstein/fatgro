"""Cycle-by-cycle fatigue crack-growth simulation engine.

The single public function :func:`simulate_crack_growth` drives the
following loop for every :class:`~fatgro.types.LoadCycle` in the supplied
history:

1. **Geometry** — derive ``K_min``, ``K_max``, ``ΔK``, and ``R`` for the
    current crack length via
    :meth:`~fatgro.geometry.Geometry.crack_growth_input`.
2. **Interaction** — pass the nominal inputs through the optional
    :class:`~fatgro.interaction.LoadInteractionModel` to obtain an adjusted
    :class:`~fatgro.types.CrackGrowthInput`.
3. **Crack-growth law** — evaluate ``da/dN`` from the adjusted inputs
    via :meth:`~fatgro.cracklaws.CrackGrowthLaw.crack_growth_rate`.
4. **Fracture check** — if the optional ``K_c`` argument is provided (or
    if ``law.K_c`` is set) and the applied ``K_max ≥ K_c`` before any
    growth is applied, the simulation terminates
    immediately and ``CrackGrowthHistory.terminated_by_fracture`` is set.
    The applied (geometric) ``K_max`` is used, not the value adjusted by the
    interaction model, since retardation does not prevent fracture.  An
    infinite rate returned by the law is also treated as fracture.
    A cycle without stress range is only checked for fracture.  It does not
    grow the crack, and is not passed to the interaction model or the law.
5. **Crack advance** — update ``a += da/dN``.

The function returns a :class:`~fatgro.types.CrackGrowthHistory` containing
all steps plus metadata (initial/final crack length, fracture flag and
index).
"""
from __future__ import annotations

from collections.abc import Sequence
import math

from .cracklaws import CrackGrowthLaw
from .geometry import Geometry
from .interaction import LoadInteractionModel
from .types import CrackGrowthHistory, CrackGrowthStep, LoadCycle


def simulate_crack_growth(
    geometry: Geometry,
    law: CrackGrowthLaw,
    history: Sequence[LoadCycle],
    *,
    initial_crack_length: float,
    K_c: float | None = None,
    interaction_model: LoadInteractionModel | None = None,
) -> CrackGrowthHistory:
    """Advance a crack through a load history.

    Parameters
    ----------
    geometry:
        The specimen or component geometry used to compute stress-intensity
        factors.  Must implement :class:`~fatgro.geometry.Geometry`.
    law:
        The crack-growth law (e.g. Paris, Walker) that maps
        :class:`~fatgro.types.CrackGrowthInput` to a ``da/dN`` rate.
    history:
        Ordered sequence of :class:`~fatgro.types.LoadCycle` objects
        representing the applied load history.  Repeated cycles should
        appear multiple times.  The growth of an entry is multiplied by its
        ``count``, without updating the crack length in between.
    initial_crack_length:
        Starting half-crack or edge-crack length ``a₀`` (m or consistent
        units).  Must be positive.
    K_c:
        Optional fracture-toughness threshold ``K_c`` in the same units as
        the stress-intensity factors produced by ``geometry``.  When
        ``None``, the simulator falls back to ``law.K_c``.  If an effective
        threshold is defined and ``K_max ≥ K_c`` at the start of a cycle,
        the simulation stops and
        :attr:`~fatgro.types.CrackGrowthHistory.terminated_by_fracture` is
        set to ``True``.
    interaction_model:
        Optional load-interaction (retardation/acceleration) model. When
        supplied, its :meth:`~fatgro.interaction.LoadInteractionModel.reset`
        is called at the beginning of the simulation and its
        :meth:`~fatgro.interaction.LoadInteractionModel.update_after_cycle`
        is called after every cycle with a stress range.

    Returns
    -------
    CrackGrowthHistory
        Complete record of every simulation step, including crack lengths,
        growth increments, rates, stress-intensity parameters, and any
        interaction diagnostics embedded in the step inputs. The history
        object also exposes convenient NumPy-array properties (e.g.
        ``.crack_lengths``, ``.delta_K``, ``.rates``) for post-processing
        and plotting.

    Raises
    ------
    ValueError
        If ``initial_crack_length`` or ``K_c`` (when provided or inferred)
        is not positive.
    RuntimeError
        If the crack-growth law returns a negative increment for any step.

    Examples
    --------
    >>> from fatgro import InfinitePlateGeometry, ParisLaw, LoadCycle, simulate_crack_growth
    >>> geom = InfinitePlateGeometry(Y0=1.12)
    >>> law  = ParisLaw(C=1e-11, m=3.0)
    >>> hist = [LoadCycle(stress_min=10.0, stress_max=100.0)] * 5000
    >>> result = simulate_crack_growth(geom, law, hist, initial_crack_length=0.005)
    >>> round(result.final_crack_length, 6)  # (m)
    0.005102
    """
    if initial_crack_length <= 0.0:
        raise ValueError("initial_crack_length must be positive.")

    effective_K_c = K_c if K_c is not None else law.K_c
    if effective_K_c is not None and effective_K_c <= 0.0:
        raise ValueError("K_c must be positive when provided.")

    if interaction_model is not None:
        interaction_model.reset()

    a = initial_crack_length
    steps: list[CrackGrowthStep] = []
    terminated_by_fracture = False
    fracture_index: int | None = None

    for i, cycle in enumerate(history):
        inp = geometry.crack_growth_input(a, cycle)

        # K_max cannot be derived from delta_K and R when the range is zero.
        zero_range = inp.delta_K == 0.0
        K_max = geometry.stress_intensity(cycle.stress_max, a) if zero_range else inp.K_max
        active_model = None if zero_range else interaction_model

        effective_input = (
            inp
            if active_model is None
            else active_model.interaction(
                geometry=geometry,
                crack_length=a,
                cycle=cycle,
                inp=inp,
            )
        )

        if effective_K_c is not None and K_max >= effective_K_c:
            terminated_by_fracture = True
            fracture_index = i
            break

        rate = (
            0.0
            if zero_range
            else law.crack_growth_rate(effective_input) * effective_input.rate_multiplier
        )
        if math.isinf(rate):
            terminated_by_fracture = True
            fracture_index = i
            break

        da = rate * cycle.count
        if da < 0.0:
            raise RuntimeError("Crack-growth law returned a negative crack increment.")

        steps.append(
            CrackGrowthStep(
                index=i,
                crack_length=a,
                crack_growth=da,
                cycle=cycle,
                input_geometric=inp,
                input_effective=effective_input if active_model is not None else None,
                rate=rate,
            )
        )
        if active_model is not None:
            active_model.update_after_cycle(crack_length=a, inp=inp)
        a += da

    return CrackGrowthHistory(
        initial_crack_length=initial_crack_length,
        final_crack_length=a,
        steps=steps,
        terminated_by_fracture=terminated_by_fracture,
        fracture_index=fracture_index,
    )
