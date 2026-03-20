"""
lefm
====

Core linear-elastic fracture mechanics utilities for fatigue crack-growth,
load interaction, and simple overload-retardation studies.

The module provides:

- geometry classes for mode-I stress-intensity-factor evaluation,
- cycle and crack-growth input containers,
- baseline crack-growth laws such as Paris and a reduced NASGRO-style law,
- yield-zone-based overload interaction models including Wheeler and
  Willenborg-type formulations,
- a cycle-by-cycle crack-growth simulator.

Notes
-----
The implementation is intentionally lightweight and aimed at transparent,
inspectable engineering calculations. In particular, the
:class:`NasgroLaw` class is a reduced-form NASGRO-style law rather than a
parameter-identical reproduction of the full NASGRO code.

"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math

from .utils import find_roots


@dataclass(frozen=True)
class LoadCycle:
    """One fatigue cycle described by nominal minimum and maximum stress.

    Parameters
    ----------
    sigma_min : float
        Minimum nominal stress for the cycle.
    sigma_max : float
        Maximum nominal stress for the cycle.
    count : float, default=1.0
        Number of repeats represented by the cycle.
    label : str, default=""
        Optional text label, useful for tagging overload or block transitions.

    Notes
    -----
    The cycle is represented at the nominal-stress level. Stress-intensity
    quantities are obtained later by combining the cycle with a crack geometry
    and crack length.

    """

    sigma_min: float
    sigma_max: float
    count: float = 1.0
    label: str = ""

    @property
    def stress_range(self) -> float:
        """Stress range ``sigma_max - sigma_min``.

        Returns
        -------
        float
            Stress range for the cycle.

        """
        return self.sigma_max - self.sigma_min

    @property
    def R(self) -> float:
        """Stress ratio ``sigma_min / sigma_max``.

        Returns
        -------
        float
            Stress ratio. Returns ``nan`` if ``sigma_max`` is zero.

        """
        if self.sigma_max == 0.0:
            return float("nan")
        return self.sigma_min / self.sigma_max


@dataclass(frozen=True)
class CrackGrowthInput:
    """Fracture-mechanics inputs to a crack-growth law.

    Parameters
    ----------
    delta_k : float
        Nominal stress-intensity-factor range.
    k_min : float
        Minimum stress intensity in the cycle.
    k_max : float
        Maximum stress intensity in the cycle.
    R : float
        Stress ratio, typically ``k_min / k_max``.
    delta_k_eff : float | None, default=None
        Effective stress-intensity-factor range, when available.
    k_op : float | None, default=None
        Crack-opening stress intensity, when available.

    Notes
    -----
    This container is used to decouple geometry and interaction calculations
    from the crack-growth law itself.

    """

    delta_k: float
    k_min: float
    k_max: float
    R: float
    delta_k_eff: float | None = None
    k_op: float | None = None


class CrackGrowthLaw(ABC):
    """Abstract base class for fatigue crack-growth laws.

    Notes
    -----
    Concrete subclasses implement :meth:`crack_growth_rate` and return crack
    extension per cycle. The simulator treats the law as a stateless mapping
    from :class:`CrackGrowthInput` to ``da/dN``.

    """

    @abstractmethod
    def crack_growth_rate(self, inp: CrackGrowthInput) -> float:
        """Return crack extension per cycle in m/cycle.

        Parameters
        ----------
        inp : CrackGrowthInput
            Fracture-mechanics input for the cycle.

        Returns
        -------
        float
            Crack-growth rate ``da/dN``.
        """


@dataclass(frozen=True)
class Geometry(ABC):
    """Abstract base class for mode-I crack geometries.

    Notes
    -----
    A geometry supplies the geometry factor ``Y(a)`` used in the standard
    relation

    ``K = Y(a) * sigma * sqrt(pi * a)``.

    """

    @abstractmethod
    def Y(self, crack_length: float) -> float:
        """Return the geometry correction factor for ``crack_length``.

        Parameters
        ----------
        crack_length : float
            Crack length in metres.

        Returns
        -------
        float
            Dimensionless geometry factor.
        """

    def stress_intensity(self, sigma: float, crack_length: float) -> float:
        """Return ``K = Y(a) * sigma * sqrt(pi*a)`` in MPa*sqrt(m).

        Parameters
        ----------
        sigma : float
            Nominal stress.
        crack_length : float
            Crack length in metres.

        Returns
        -------
        float
            Mode-I stress-intensity factor.

        """
        if crack_length <= 0.0:
            raise ValueError("crack_length must be positive.")
        return self.Y(crack_length) * sigma * math.sqrt(math.pi * crack_length)

    def critical_crack_length(
        self,
        sigma_max: float,
        Kc: float,
        crack_length_min: float,
        crack_length_max: float,
        *,
        num_samples: int = 1000,
        tol: float = 1e-10,
        max_iter: int = 100,
    ) -> float | None:
        """Return the smallest crack length where ``K_max(a) = k_crit``.

        Parameters
        ----------
        sigma_max : float
            Maximum nominal stress used to evaluate ``K_max``.
        Kc : float
            Critical stress-intensity-factor target.
        crack_length_min : float
            Lower search bound for crack length in metres.
        crack_length_max : float
            Upper search bound for crack length in metres.
        num_samples : int, default=1000
            Number of interval samples used to identify root brackets.
        tol : float, default=1e-10
            Absolute tolerance for root refinement.
        max_iter : int, default=100
            Maximum bisection iterations per bracket.

        Returns
        -------
        float | None
            Smallest root in the search interval, or ``None`` if no root is
            found.
        """
        if sigma_max <= 0.0:
            raise ValueError("sigma_max must be positive.")
        if Kc <= 0.0:
            raise ValueError("k_crit must be positive.")

        roots = find_roots(
            lambda a: self.stress_intensity(sigma_max, a) - Kc,
            crack_length_min,
            crack_length_max,
            num_samples=num_samples,
            tol=tol,
            max_iter=max_iter,
        )
        if not roots:
            return None
        return roots[0]

    def crack_growth_input(
        self,
        crack_length: float,
        cycle: LoadCycle,
        *,
        delta_k_eff: float | None = None,
        k_op: float | None = None,
    ) -> CrackGrowthInput:
        """Build a :class:`CrackGrowthInput` from geometry and cycle data.

        Parameters
        ----------
        crack_length : float
            Crack length in metres.
        cycle : LoadCycle
            Nominal stress cycle.
        delta_k_eff : float | None, default=None
            Effective stress-intensity-factor range.
        k_op : float | None, default=None
            Crack-opening stress intensity.

        Returns
        -------
        CrackGrowthInput
            Input package suitable for a crack-growth law.

        """
        k_max = self.stress_intensity(cycle.sigma_max, crack_length)
        k_min = self.stress_intensity(cycle.sigma_min, crack_length)
        return CrackGrowthInput(
            delta_k=k_max - k_min,
            delta_k_eff=delta_k_eff,
            k_min=k_min,
            k_max=k_max,
            R=cycle.R,
            k_op=k_op,
        )


@dataclass(frozen=True)
class InfinitePlateGeometry(Geometry):
    """Constant-``Y`` geometry.

    Parameters
    ----------
    Y0 : float, default=1.12
        Constant geometry factor. A value near 1.12 is commonly used for a
        small edge crack in a large plate approximation.

    """

    Y0: float = 1.12

    def Y(self, crack_length: float) -> float:
        """Return the constant geometry factor.

        Parameters
        ----------
        crack_length : float
            Crack length in metres.

        Returns
        -------
        float
            Constant value ``Y0``.
        """
        if crack_length <= 0.0:
            raise ValueError("crack_length must be positive.")
        return self.Y0


@dataclass(frozen=True)
class CenterCrackFiniteWidthGeometry(Geometry):
    """Center crack in a finite-width plate under remote tension.

    The plate has a central crack with total width 2a, maximum length of crack
    is therefore W/2.

    Parameters
    ----------
    W : float
        Full plate width in metres.

    Raises
    ------ 
    ValueError
        If the crack width (2a) exceeds the width of the plate, W. 

    References
    ----------
    Tada, H., Paris, P.C., Irwin, G.R., 2000. The Stress Analysis of Cracks '
    Handbook, Third Edition. ASME Press. https://doi.org/10.1115/1.801535 
    
    """

    W: float

    def Y(self, crack_length: float) -> float:
        """Return the finite-width correction for a center crack."""
        x = 2 * crack_length / self.W
        return (1-.5*x+.326*x**2)/math.sqrt(1-x)


@dataclass(frozen=True)
class SingleEdgeCrackTensionGeometry(Geometry):
    """Single-edge crack in tension.

    Parameters
    ----------
    W : float
        Plate width in metres.

    References
    ----------
    Tada, H., Paris, P.C., Irwin, G.R., 2000. The Stress Analysis of Cracks '
    Handbook, Third Edition. ASME Press. https://doi.org/10.1115/1.801535 
    
    """

    W: float

    def Y(self, crack_length: float) -> float:
        """Return the single-edge-crack tension geometry factor."""
        if crack_length <= 0.0:
            raise ValueError("crack_length must be positive.")
        x = crack_length / self.W
        if not (0.0 < x < 1.0):
            raise ValueError("crack_length must satisfy 0 < a < W.")
        return 1.112 - 0.231 * x + 10.550 * x**2 - 21.710 * x**3 + 30.382 * x**4

@dataclass(frozen=True)
class ParisLaw(CrackGrowthLaw):
    """Paris-type crack-growth law driven by nominal or effective range.

    Parameters
    ----------
    C : float
        Paris coefficient.
    m : float
        Paris exponent.
    delta_k_threshold : float, default=0.0
        Range threshold below which growth is set to zero.
    k_max_fracture : float | None, default=None
        Optional maximum stress-intensity cap. If exceeded, a
        :class:`RuntimeError` is raised.
    use_effective : bool, default=True
        If ``True``, use ``delta_k_eff`` when it is available.

    """

    C: float
    m: float
    delta_k_threshold: float = 0.0
    k_max_fracture: float | None = None
    use_effective: bool = True

    def crack_growth_rate(self, inp: CrackGrowthInput) -> float:
        """Return the Paris crack-growth rate.

        Parameters
        ----------
        inp : CrackGrowthInput
            Crack-growth input for the cycle.

        Returns
        -------
        float
            Crack extension per cycle.

        """
        if self.k_max_fracture is not None and inp.k_max >= self.k_max_fracture:
            raise RuntimeError(
                f"K_max={inp.k_max:.6g} exceeds fracture cap {self.k_max_fracture:.6g}."
            )
        dk = inp.delta_k_eff if self.use_effective and inp.delta_k_eff is not None else inp.delta_k
        if dk <= self.delta_k_threshold:
            return 0.0
        return self.C * (dk - self.delta_k_threshold) ** self.m


@dataclass(frozen=True)
class WalkerLaw(CrackGrowthLaw):
    """Walker crack-growth law with stress-ratio correction.

    Parameters
    ----------
    C : float
        Walker coefficient.
    m : float
        Exponent on equivalent stress-intensity range.
    gamma : float
        Walker stress-ratio parameter. ``gamma=1`` reduces to Paris form.
    delta_k_threshold : float, default=0.0
        Threshold on the base range below which growth is set to zero.
    k_max_fracture : float | None, default=None
        Optional maximum stress-intensity cap. If exceeded, a
        :class:`RuntimeError` is raised.
    use_effective : bool, default=True
        If ``True``, use ``delta_k_eff`` when available.

    Notes
    -----
    The implementation uses

    ``da/dN = C * [DeltaK * (1 - R)^(gamma - 1)]^m``

    for ``R < 1``.
    """

    C: float
    m: float
    gamma: float
    delta_k_threshold: float = 0.0
    k_max_fracture: float | None = None
    use_effective: bool = True

    def crack_growth_rate(self, inp: CrackGrowthInput) -> float:
        """Return the Walker crack-growth rate for one cycle."""
        if self.k_max_fracture is not None and inp.k_max >= self.k_max_fracture:
            raise RuntimeError(
                f"K_max={inp.k_max:.6g} exceeds fracture cap {self.k_max_fracture:.6g}."
            )

        dk = inp.delta_k_eff if self.use_effective and inp.delta_k_eff is not None else inp.delta_k
        if dk <= self.delta_k_threshold:
            return 0.0

        
        if (1.0-inp.R)<= 0.0:
            raise RuntimeError("Walker law is undefined for R >= 1.")
        return self.C * (dk/(1-inp.R)**(1-self.gamma))**self.m

@dataclass(frozen=True)
class NasgroLaw(CrackGrowthLaw):
    """Reduced-form NASGRO-style crack-growth law.

    Parameters
    ----------
    C : float
        Leading coefficient.
    n : float
        Exponent on stress-intensity range.
    p : float, default=0.25
        Threshold correction exponent.
    q : float, default=1.0
        Fracture correction exponent.
    delta_k_th : float, default=0.0
        Threshold stress-intensity-factor range.
    K_crit : float, default=1.0e12
        Critical stress-intensity factor.
    use_effective : bool, default=True
        If ``True``, use ``delta_k_eff`` when supplied.

    Notes
    -----
    This is not a full parameter-identical NASGRO implementation. It retains
    the usual threshold and fracture-correction structure for lightweight
    engineering calculations.

    """

    C: float
    n: float
    p: float = 0.25
    q: float = 1.0
    delta_k_th: float = 0.0
    K_crit: float = 1.0e12
    use_effective: bool = True

    def crack_growth_rate(self, inp: CrackGrowthInput) -> float:
        """Return the reduced NASGRO-style crack-growth rate.

        Parameters
        ----------
        inp : CrackGrowthInput
            Crack-growth input for the cycle.

        Returns
        -------
        float
            Crack extension per cycle.
        """
        dk = inp.delta_k_eff if self.use_effective and inp.delta_k_eff is not None else inp.delta_k
        if dk <= self.delta_k_th:
            return 0.0
        if inp.k_max >= self.K_crit:
            raise RuntimeError(
                f"K_max={inp.k_max:.6g} exceeds fracture cap {self.K_crit:.6g}."
            )
        threshold_term = 1.0 - self.delta_k_th / dk
        fracture_term = 1.0 - inp.k_max / self.K_crit
        if threshold_term <= 0.0:
            return 0.0
        if fracture_term <= 0.0:
            raise RuntimeError("Fracture term became non-positive.")
        return self.C * (dk ** self.n) * (threshold_term ** self.p) / (fracture_term ** self.q)


@dataclass(frozen=True)
class YieldZoneModel:
    """Irwin-style monotonic plastic-zone estimate.

    Parameters
    ----------
    sigma_y : float
        Yield stress in MPa.
    constraint : {"plane_stress", "plane_strain"}, default="plane_stress"
        Constraint assumption used to scale the plastic-zone estimate.

    Notes
    -----
    The estimate is of the form

    ``r_y = alpha * (K_max / sigma_y)^2``

    where ``alpha = 1/(2*pi)`` for plane stress and ``1/(6*pi)`` for plane
    strain in this simplified Irwin-style treatment.

    """

    sigma_y: float
    constraint: str = "plane_stress"

    @property
    def factor(self) -> float:
        """Return the coefficient used in the plastic-zone estimate.

        Returns
        -------
        float
            ``1/(2*pi)`` for plane stress, ``1/(6*pi)`` for plane strain.
        """
        return 1.0 / (2.0 * math.pi) if self.constraint == "plane_stress" else 1.0 / (6.0 * math.pi)

    def plastic_zone_size(self, k_max: float) -> float:
        """Return monotonic plastic-zone radius in metres.

        Parameters
        ----------
        k_max : float
            Maximum stress intensity in MPa*sqrt(m).

        Returns
        -------
        float
            Estimated plastic-zone radius.

        """
        if k_max <= 0.0:
            return 0.0
        return self.factor * (k_max / self.sigma_y) ** 2


@dataclass(frozen=True)
class OverloadState:
    """Current governing overload memory for a retardation model.

    Parameters
    ----------
    crack_length : float
        Crack length at the overload event.
    k_max : float
        Maximum stress intensity during the overload event.
    plastic_zone_size : float
        Overload plastic-zone size.

    """

    crack_length: float
    k_max: float
    plastic_zone_size: float

    @property
    def zone_boundary(self) -> float:
        """Return ``crack_length + plastic_zone_size``.

        Returns
        -------
        float
            End of the overload-affected zone.
        """
        return self.crack_length + self.plastic_zone_size


@dataclass(frozen=True)
class InteractionResult:
    """Adjusted crack-growth input and retardation diagnostics.

    Parameters
    ----------
    input : CrackGrowthInput
        Adjusted crack-growth input used by the growth law.
    rate_multiplier : float, default=1.0
        Multiplicative factor applied to the growth rate.
    residual_k : float, default=0.0
        Residual stress-intensity shift applied by the interaction model.
    effective_R : float | None, default=None
        Effective stress ratio implied by the adjusted cycle.
    active : bool, default=False
        Whether the interaction model was active for the current cycle.

    """

    input: CrackGrowthInput
    rate_multiplier: float = 1.0
    residual_k: float = 0.0
    effective_R: float | None = None
    active: bool = False


class LoadInteractionModel(ABC):
    """Base class for cycle-by-cycle overload interaction models.

    Notes
    -----
    Implementations may modify the cycle passed to the crack-growth law,
    multiply the resulting rate, or both.

    """

    @abstractmethod
    def reset(self) -> None:
        """Reset the internal overload memory."""

    @abstractmethod
    def interaction(
        self,
        *,
        geometry: Geometry,
        crack_length: float,
        cycle: LoadCycle,
        base_input: CrackGrowthInput,
    ) -> InteractionResult:
        """Return the effective cycle for the current crack-growth step.

        Parameters
        ----------
        geometry : Geometry
            Crack geometry used in the analysis.
        crack_length : float
            Current crack length.
        cycle : LoadCycle
            Nominal load cycle.
        base_input : CrackGrowthInput
            Unmodified crack-growth input for the cycle.

        Returns
        -------
        InteractionResult
            Adjusted input and diagnostics.
        """

    @abstractmethod
    def update_after_cycle(
        self,
        *,
        crack_length: float,
        base_input: CrackGrowthInput,
    ) -> None:
        """Update overload memory after evaluating the current cycle.

        Parameters
        ----------
        crack_length : float
            Crack length at the start of the evaluated cycle.
        base_input : CrackGrowthInput
            Unmodified crack-growth input for the evaluated cycle.
        """


class YieldZoneRetardationModel(LoadInteractionModel):
    """Common state handling for Wheeler- and Willenborg-type models.

    Parameters
    ----------
    yield_zone : YieldZoneModel
        Model used to estimate overload plastic-zone extent.

    Notes
    -----
    This helper class stores a single governing overload state, updating it
    whenever a later cycle creates a larger overload-affected zone boundary.

    """

    def __init__(self, yield_zone: YieldZoneModel) -> None:
        self.yield_zone = yield_zone
        self._state: OverloadState | None = None

    @property
    def state(self) -> OverloadState | None:
        """Return the current governing overload state, if any.

        Returns
        -------
        OverloadState | None
            Stored overload memory.
        """
        return self._state

    def reset(self) -> None:
        """Reset the governing overload state."""
        self._state = None

    def plastic_zone_size(self, k_max: float) -> float:
        """Return the plastic-zone size associated with ``k_max``.

        Parameters
        ----------
        k_max : float
            Maximum stress intensity.

        Returns
        -------
        float
            Plastic-zone radius.
        """
        return self.yield_zone.plastic_zone_size(k_max)

    def current_overload_state(self, crack_length: float, k_max: float) -> OverloadState:
        """Build an overload state from the current crack length and ``K_max``.

        Parameters
        ----------
        crack_length : float
            Current crack length.
        k_max : float
            Current maximum stress intensity.

        Returns
        -------
        OverloadState
            Overload state constructed for the current cycle.
        """
        return OverloadState(
            crack_length=crack_length,
            k_max=k_max,
            plastic_zone_size=self.plastic_zone_size(k_max),
        )

    def _active_state(self, crack_length: float, current_zone: float) -> OverloadState | None:
        """Return the active overload state if retardation still applies."""
        state = self._state
        if state is None:
            return None
        if crack_length + current_zone >= state.zone_boundary:
            return None
        return state

    def update_after_cycle(
        self,
        *,
        crack_length: float,
        base_input: CrackGrowthInput,
    ) -> None:
        """Update the governing overload state after a cycle.

        Notes
        -----
        A new state replaces the existing one only if its overload zone extends
        farther ahead of the crack tip than the currently stored state.
        """
        candidate = self.current_overload_state(crack_length, base_input.k_max)
        if candidate.plastic_zone_size <= 0.0:
            return
        if self._state is None or candidate.zone_boundary > self._state.zone_boundary:
            self._state = candidate


class WheelerModel(YieldZoneRetardationModel):
    """Classical Wheeler retardation model.

    Parameters
    ----------
    yield_zone : YieldZoneModel
        Plastic-zone estimator used to define overload extent.
    m : float
        Wheeler retardation exponent.

    Notes
    -----
    The model applies a multiplicative retardation factor

    ``phi = (r_i / (a_ol + r_ol - a_i))**m``

    while the current crack tip and current plastic zone remain inside the
    governing overload zone. The factor is clipped to the interval ``[0, 1]``.

    """

    def __init__(self, yield_zone: YieldZoneModel, m: float) -> None:
        super().__init__(yield_zone=yield_zone)
        if m < 0.0:
            raise ValueError("m must be nonnegative.")
        self.m = m

    def interaction(
        self,
        *,
        geometry: Geometry,
        crack_length: float,
        cycle: LoadCycle,
        base_input: CrackGrowthInput,
    ) -> InteractionResult:
        """Return a rate multiplier based on the active overload zone.

        Parameters
        ----------
        geometry : Geometry
            Included for API consistency; not used directly by this model.
        crack_length : float
            Current crack length.
        cycle : LoadCycle
            Current cycle.
        base_input : CrackGrowthInput
            Baseline crack-growth input for the cycle.

        Returns
        -------
        InteractionResult
            Result with an unchanged input and a reduced rate multiplier when
            retardation is active.
        """
        current_zone = self.plastic_zone_size(base_input.k_max)
        state = self._active_state(crack_length, current_zone)
        if state is None:
            return InteractionResult(input=base_input)

        remaining = state.zone_boundary - crack_length
        if remaining <= 0.0 or current_zone <= 0.0:
            return InteractionResult(input=base_input)

        phi = min(1.0, max(0.0, (current_zone / remaining) ** self.m))
        return InteractionResult(input=base_input, rate_multiplier=phi, active=True)


class WillenborgModel(YieldZoneRetardationModel):
    """Original Willenborg model using a residual stress-intensity factor.

    Notes
    -----
    The current cycle is uniformly shifted by a residual term ``K_R`` so that

    ``K_max_eff = K_max - K_R``

    and

    ``K_min_eff = K_min - K_R``

    while the crack remains inside the governing overload plastic zone.

    """

    def _residual_k(self, state: OverloadState, crack_length: float, k_max: float) -> float:
        """Return the residual shielding term for the current cycle."""
        remaining = state.zone_boundary - crack_length
        if remaining <= 0.0 or state.plastic_zone_size <= 0.0:
            return 0.0
        shielding = state.k_max * (remaining / state.plastic_zone_size)
        return max(0.0, shielding - k_max)

    def interaction(
        self,
        *,
        geometry: Geometry,
        crack_length: float,
        cycle: LoadCycle,
        base_input: CrackGrowthInput,
    ) -> InteractionResult:
        """Return an effective cycle shifted by the Willenborg residual term.

        Parameters
        ----------
        geometry : Geometry
            Included for API consistency; not used directly by this model.
        crack_length : float
            Current crack length.
        cycle : LoadCycle
            Current load cycle.
        base_input : CrackGrowthInput
            Baseline crack-growth input.

        Returns
        -------
        InteractionResult
            Result containing the shifted effective cycle.
        """
        current_zone = self.plastic_zone_size(base_input.k_max)
        state = self._active_state(crack_length, current_zone)
        if state is None:
            return InteractionResult(input=base_input)

        k_r = self._residual_k(state, crack_length, base_input.k_max)
        k_max_eff = base_input.k_max - k_r
        k_min_eff = base_input.k_min - k_r
        r_eff = float("nan") if k_max_eff == 0.0 else k_min_eff / k_max_eff
        adjusted = CrackGrowthInput(
            delta_k=base_input.delta_k,
            delta_k_eff=base_input.delta_k_eff,
            k_min=k_min_eff,
            k_max=k_max_eff,
            R=r_eff,
            k_op=base_input.k_op,
        )
        return InteractionResult(
            input=adjusted,
            residual_k=k_r,
            effective_R=r_eff,
            active=True,
        )


class GeneralizedWillenborgModel(WillenborgModel):
    """Generalized Willenborg model with shut-off overload ratio (SOLR).

    Parameters
    ----------
    yield_zone : YieldZoneModel
        Plastic-zone estimator used to define overload extent.
    solr : float
        Shut-off overload ratio.
    k_max_threshold : float, default=0.0
        Threshold ``K_max`` associated with zero growth.

    Notes
    -----
    This implementation scales the original Willenborg residual term by a
    factor based on the shut-off overload ratio, providing a practical tuning
    parameter for overload severity.

    """

    def __init__(
        self,
        yield_zone: YieldZoneModel,
        solr: float,
        *,
        k_max_threshold: float = 0.0,
    ) -> None:
        super().__init__(yield_zone=yield_zone)
        if solr <= 1.0:
            raise ValueError("solr must be greater than 1.")
        if k_max_threshold < 0.0:
            raise ValueError("k_max_threshold must be nonnegative.")
        self.solr = solr
        self.k_max_threshold = k_max_threshold

    def _phi(self, k_max_current: float) -> float:
        """Return the generalized-Willenborg scaling factor.

        Parameters
        ----------
        k_max_current : float
            Current-cycle maximum stress intensity.

        Returns
        -------
        float
            Residual-term scaling factor.
        """
        numerator = self.solr * k_max_current - self.k_max_threshold
        denominator = k_max_current * (self.solr - 1.0)
        if denominator <= 0.0:
            return 1.0
        return max(0.0, numerator / denominator)

    def _residual_k(self, state: OverloadState, crack_length: float, k_max: float) -> float:
        """Return the scaled residual shielding term."""
        return self._phi(k_max) * super()._residual_k(state, crack_length, k_max)


@dataclass(frozen=True)
class CrackGrowthStep:
    """One evaluated crack-growth step.

    Parameters
    ----------
    index : int
        Cycle index in the history.
    crack_length : float
        Crack length at the start of the step.
    crack_growth : float
        Crack increment over the represented cycle count.
    cycle : LoadCycle
        Load cycle that produced the step.
    input : CrackGrowthInput
        Input passed to the crack-growth law.
    interaction : InteractionResult
        Interaction diagnostics for the step.
    rate : float
        Crack-growth rate used for the step, after interaction adjustment.

    """

    index: int
    crack_length: float
    crack_growth: float
    cycle: LoadCycle
    input: CrackGrowthInput
    interaction: InteractionResult
    rate: float


@dataclass(frozen=True)
class CrackGrowthHistory:
    """Cycle-by-cycle crack-growth simulation results.

    Parameters
    ----------
    initial_crack_length : float
        Starting crack length.
    final_crack_length : float
        Final crack length after all simulated cycles.
    steps : list[CrackGrowthStep]
        Detailed step history.

    """

    initial_crack_length: float
    final_crack_length: float
    steps: list[CrackGrowthStep]


def simulate_crack_growth(
    geometry: Geometry,
    law: CrackGrowthLaw,
    history: list[LoadCycle],
    *,
    initial_crack_length: float,
    interaction_model: LoadInteractionModel | None = None,
) -> CrackGrowthHistory:
    """Advance a crack through a load history.

    Parameters
    ----------
    geometry : Geometry
        Crack geometry used to compute stress intensities.
    law : CrackGrowthLaw
        Crack-growth law returning ``da/dN``.
    history : list[LoadCycle]
        Sequence of load cycles.
    initial_crack_length : float
        Starting crack length in metres.
    interaction_model : LoadInteractionModel | None, default=None
        Optional overload-retardation model.

    Returns
    -------
    CrackGrowthHistory
        Full cycle-by-cycle simulation history.

    Notes
    -----
    The interaction model is queried using the crack length at the start of
    each cycle. The current cycle may establish a new governing overload state
    for later cycles, but it is not retarded by itself.

    """
    if initial_crack_length <= 0.0:
        raise ValueError("initial_crack_length must be positive.")

    if interaction_model is not None:
        interaction_model.reset()

    a = initial_crack_length
    steps: list[CrackGrowthStep] = []

    for i, cycle in enumerate(history):
        base_input = geometry.crack_growth_input(a, cycle)
        if interaction_model is None:
            interaction = InteractionResult(input=base_input)
        else:
            interaction = (interaction_model.interaction(
                geometry=geometry,
                crack_length=a,
                cycle=cycle,
                base_input=base_input,))

        rate = law.crack_growth_rate(interaction.input) * interaction.rate_multiplier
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

        if interaction_model is not None:
            interaction_model.update_after_cycle(crack_length=a, base_input=base_input)
        a += da

    return CrackGrowthHistory(
        initial_crack_length=initial_crack_length,
        final_crack_length=a,
        steps=steps,
    )


def constant_amplitude_history(
    sigma_min: float,
    sigma_max: float,
    n_cycles: int,
    label: str = "baseline",
) -> list[LoadCycle]:
    """Return a constant-amplitude load history.

    Parameters
    ----------
    sigma_min : float
        Minimum nominal stress for each cycle.
    sigma_max : float
        Maximum nominal stress for each cycle.
    n_cycles : int
        Number of cycles to generate.
    label : str, default="baseline"
        Label assigned to each cycle.

    Returns
    -------
    list[LoadCycle]
        Generated load history.

    """
    if n_cycles < 0:
        raise ValueError("n_cycles must be nonnegative.")
    return [LoadCycle(sigma_min=sigma_min, sigma_max=sigma_max, label=label) for _ in range(n_cycles)]



def baseline_overload_history(
    sigma_min: float,
    sigma_max: float,
    n_pre: int,
    *,
    overload_sigma_min: float | None = None,
    overload_sigma_max: float,
    n_post: int = 0,
) -> list[LoadCycle]:
    """Return a baseline-plus-single-overload history.

    Parameters
    ----------
    sigma_min : float
        Baseline minimum stress.
    sigma_max : float
        Baseline maximum stress.
    n_pre : int
        Number of baseline cycles before the overload.
    overload_sigma_min : float | None, default=None
        Minimum stress for the overload cycle. If omitted, ``sigma_min`` is
        used.
    overload_sigma_max : float, default=0.0
        Maximum stress for the overload cycle.
    n_post : int, default=0
        Number of baseline cycles after the overload.

    Returns
    -------
    list[LoadCycle]
        History containing baseline, overload, and post-overload cycles.

    """
    if overload_sigma_min is None:
        overload_sigma_min = sigma_min
    history = constant_amplitude_history(sigma_min, sigma_max, n_pre, label="baseline")
    history.append(LoadCycle(sigma_min=overload_sigma_min, sigma_max=overload_sigma_max, label="overload"))
    history.extend(constant_amplitude_history(sigma_min, sigma_max, n_post, label="post-overload"))
    return history
