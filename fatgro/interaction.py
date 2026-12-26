"""Load-interaction modelling

Load interaction models account for load interaction effects on crack growth
 under variable amplitude loading. For example, a tensile overload creates a 
 compressive residual stress field ahead of the crack tip that slows subsequent 
 crack growth. 

This package provides modelling of load interactions through a 
LoadInteractionModel class which modifies the geometric CrackGrowthInput through
an ``interaction`` method. The interaction model can also maintain internal state
(LoadInteractionState) and update it after each cycle through the 
``update_after_cycle`` method.

In this implementation, any interaction model will either
adjust the crack growth rate of the crack growth law by a rate multiplier, 
such as Wheelers retardation model, or by providing an effective driving force,
i.e. an effective stress intensity and stress ratio such as the Willenborg 
retardation model.

That is, the interaction model alters the CrackGrowthInput.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, replace
import math

from .geometry import Geometry
from .types import CrackGrowthInput, LoadCycle


class LoadInteractionState:
    """Base class for retained load-interaction memory."""
    pass


@dataclass(frozen=True, slots=True)
class YieldZoneState(LoadInteractionState):
    """Memory for plastic yield zone retardation model."""

    crack_length: float
    plastic_zone_size: float
    inp : CrackGrowthInput

    @property
    def zone_boundary(self) -> float:
        """Return the boundary of the plastic zone."""
        return self.crack_length + self.plastic_zone_size


class LoadInteractionModel(ABC):
    """Base class for cycle-by-cycle load-interaction models."""

    state : LoadInteractionState

    def reset(self) -> None:
        """Reset the internal load-interaction memory."""
        self.state = None

    @abstractmethod
    def interaction(
        self,
        *,
        geometry: Geometry,
        crack_length: float,
        cycle: LoadCycle,
        inp: CrackGrowthInput,
    ) -> CrackGrowthInput:
        """Return the effective crack-growth input for the current step."""

    @abstractmethod
    def update_after_cycle(
        self,
        *,
        crack_length: float,
        inp: CrackGrowthInput,
    ) -> None:
        """Update load-interaction memory after evaluating the current cycle."""


class WheelerModel(LoadInteractionModel):
    """Classical Wheeler retardation model, introduces a rate multiplier.

    The Wheeler retardation model introduces a rate multiplier to account for
    retardation effects. The model is based on a plastic zone and the reduced
    crack growth in the plastic zone where compressive residual stress are
    present.

    Arguments
    ---------
    sigma_y : float
        Yield stress
    m : float
        Shaping parameter dependent on the spectrum and material.
    constraint : Optional[str]
        Can be either "plane_stress" or "plain_strain" and describes the state
        of constraint at the crack tip.

    References
    ----------
    Wheeler, O.E., 1972. Spectrum Loading and Crack Growth.
    J. Basic Eng 94, 181–186. https://doi.org/10.1115/1.3425362
    """

    def __init__(self, sigma_y: float, m: float, *, constraint: str = "plane_stress") -> None:
        self.sigma_y = sigma_y
        self.constraint = constraint
        self.state: YieldZoneState | None = None
        self.m = m

    def plastic_zone_size(self, inp: CrackGrowthInput) -> float:
        """Return the plastic-zone size for the supplied crack-growth state."""
        K_max = inp.K_max
        alpha = 1.0 / (2.0 * math.pi) if self.constraint == "plane_stress" else 1.0 / (6.0 * math.pi)
        if K_max <= 0.0:
            return 0.0
        return alpha * (K_max / self.sigma_y) ** 2

    def find_state(self, crack_length: float, inp: CrackGrowthInput) -> YieldZoneState:
        return YieldZoneState(
            crack_length=crack_length,
            plastic_zone_size=self.plastic_zone_size(inp),
            inp=inp,
        )

    def _active_state(self, crack_length: float, current_zone: float) -> YieldZoneState | None:
        state = self.state
        if state is None:
            return None
        if crack_length + current_zone >= state.zone_boundary:
            return None
        return state

    def interaction(
        self,
        *,
        geometry: Geometry,
        crack_length: float,
        cycle: LoadCycle,
        inp: CrackGrowthInput,
    ) -> CrackGrowthInput:
        current_zone = self.plastic_zone_size(inp)
        state = self._active_state(crack_length, current_zone)
        if state is None or current_zone <= 0.0:
            return inp

        remaining = state.zone_boundary - crack_length
        if remaining <= 0.0:
            return inp

        cp = min(1.0, (current_zone / remaining) ** self.m)
        return replace(
            inp,
            rate_multiplier=inp.rate_multiplier * cp,
        )

    def update_after_cycle(
        self,
        *,
        crack_length: float,
        inp: CrackGrowthInput,
    ) -> None:
        candidate = self.find_state(crack_length, inp)
        if candidate.plastic_zone_size <= 0.0:
            return None
        if self.state is None or candidate.zone_boundary > self.state.zone_boundary:
            self.state = candidate


class WillenborgModel(WheelerModel):
    """Original Willenborg model using a residual stress-intensity factor.
    
    The Willenborg retardation model introduces a residual stress
    intensity from the plastic zone which reduces the effective stress
    intensities,

        K_R = K_max_OL * sqrt(1 - (a - a_OL) / r_OL) - K_max
        K_max_eff = max(K_max - K_R, 0)
        K_min_eff = max(K_min - K_R, 0)

    ΔK and R are both calculated from the effective values. Hence only R is
    reduced while K_min > K_R, whereas ΔK is also reduced when K_min < K_R. The
    crack is arrested when K_max <= K_R.

    A law without stress ratio dependence, e.g. ParisLaw, only predicts
    retardation when ΔK is reduced.

    With ``R_cutoff`` the effective K_min may instead be negative, as described
    in the USAF Damage Tolerant Design Handbook, section 5.2.1. ΔK is then
    unchanged and retardation is only due to the reduced stress ratio,

        R_eff = max((K_min - K_R) / (K_max - K_R), R_cutoff)

    This requires a law with stress ratio dependence also for R < 0, e.g.
    WalkerLaw or NasgroLaw. ParisLaw and KlesnilLukasLaw predict no retardation,
    except for arrest when K_max <= K_R.

    Arguments
    ---------
    sigma_y : float
        Yield stress
    constraint : Optional[str]
        Can be either "plane_stress" or "plain_strain" and describes the state
        of constraint at the crack tip.
    R_cutoff : Optional[float]
        Lower limit (<= 0) of the effective stress ratio. The default, None,
        sets negative effective K_min to zero. A cycle with an applied stress
        ratio below the cutoff keeps its applied stress ratio.

    References
    ----------
    Willenborg, J., Engle, R.M., Wood, H.A., 1971. A Crack Growth Retardation 
    Model Using an Effective Stress Concept 
    (Technical Memorandum No. AFFDL-TM-71-1-FBR). 
    Air Force Flight Dynamics Laboratory, Wright Patterson Airforce Base Ohio.

    """

    def __init__(
        self,
        sigma_y: float,
        *,
        constraint: str = "plane_stress",
        R_cutoff: float | None = None,
    ) -> None:
        if R_cutoff is not None and not R_cutoff <= 0.0:
            raise ValueError("R_cutoff must be zero or negative when provided.")
        self.sigma_y = sigma_y
        self.constraint = constraint
        self.R_cutoff = R_cutoff
        self.state = None

    def KR(self, crack_length: float, inp: CrackGrowthInput) -> float:
        state = self.state
        if state is None or state.plastic_zone_size <= 0.0:
            return 0.0

        K_max_ol = state.inp.K_max
        a_ol = state.crack_length
        rp_ol = state.plastic_zone_size
        K_max_i = inp.K_max
        a_i = crack_length

        if (a_i - a_ol) >= rp_ol:
            return 0.0
        # K_max whose plastic zone just reaches the overload zone boundary; the
        # zone size scales with K**2, hence the square root.
        K_max_req = K_max_ol * math.sqrt(1 - (a_i - a_ol) / rp_ol)
        return max(0.0, K_max_req - K_max_i)

    def interaction(
        self,
        *,
        geometry: Geometry,
        crack_length: float,
        cycle: LoadCycle,
        inp: CrackGrowthInput,
    ) -> CrackGrowthInput:
        current_zone = self.plastic_zone_size(inp)
        state = self._active_state(crack_length, current_zone)
        if state is None:
            return inp

        KR = self.KR(crack_length, inp)
        K_max_eff = inp.K_max - KR
        if K_max_eff <= 0.0:
            return replace(inp, delta_K=0.0, R=0.0)
        if self.R_cutoff is not None:
            # The cutoff must not raise R above the applied stress ratio.
            R_min = min(self.R_cutoff, inp.R)
            return replace(inp, R=max((inp.K_min - KR) / K_max_eff, R_min))
        K_min_eff = max(0.0, inp.K_min - KR)
        return replace(
            inp,
            delta_K=K_max_eff - K_min_eff,
            R=K_min_eff / K_max_eff,
        )


class GeneralizedWillenborgModel(WillenborgModel):
    """Generalized Willenborg model with shut-off overload ratio (SOLR).
    
    The Generalized Willenborg retardation model introduces the overload shut-off
    ratio which enables crack arrest at high overload ratios. The residual
    stress intensity of the original model is scaled by

        phi = (1 - K_max_th / K_max) / (SOLR - 1)

    The effective values are otherwise calculated as in the original model,
    i.e. negative effective values are set to zero unless ``R_cutoff`` is given.
    The reference uses the plane stress zone, with SOLR=2.3 and
    K_max_th=6 ksi*sqrt(inch) for 4340 steel, and sets negative values to zero.
    SOLR should be calibrated with the same ``R_cutoff`` as it is used with.

    Arguments
    ---------
    sigma_y : float
        Yield stress
    SOLR : float
        Shut-off overload ratio, the overload ratio at which the model predicts crack arrest.
    K_max_th : float
        The maximum stress intensity at threshold with R=0, 
        i.e. K_max_th = delta_K_th (R=0)
    constraint : Optional[str]
        Can be either "plane_stress" or "plain_strain" and describes the state
        of constraint at the crack tip.
    R_cutoff : Optional[float]
        Lower limit of the effective stress ratio, see :class:`WillenborgModel`.

    
    References
    ----------
    Gallagher, J.P., Hughes, T.F., 1974. Influence of Yield Strength on 
    Overload Affected Fatigue Crack Growth Behavior in 4340 Steel: 
    (Technical Report No. AFFDL-TR-74-27). 
    Air Force Flight Dynamics Laboratory, Wright Patterson Airforce Base Ohio.

    """

    def __init__(
        self,
        sigma_y: float,
        SOLR: float,
        *,
        K_max_th: float = 0.0,
        constraint: str = "plane_stress",
        R_cutoff: float | None = None,
    ) -> None:
        super().__init__(sigma_y=sigma_y, constraint=constraint, R_cutoff=R_cutoff)
        self.SOLR = SOLR
        self.K_max_th = K_max_th

    def phi(self, inp: CrackGrowthInput) -> float:
        K_max = inp.K_max
        if K_max <= 0.0 or self.SOLR == 1.0:
            return 0.0
        return max(0.0, (1 - self.K_max_th / K_max) / (self.SOLR - 1.0))

    def KR(self, crack_length: float, inp: CrackGrowthInput) -> float:
        KRW = super().KR(crack_length, inp)
        return self.phi(inp) * KRW


class _NasgroZoneMixin:
    """Overload zone and activation of the Willenborg models in NASGRO 3.0."""

    _CONSTRAINT_FACTORS = {"plane_stress": 1.15, "plane_strain": 2.55}

    def _set_zone(self, constraint: str, thickness: float | None) -> None:
        if constraint not in self._CONSTRAINT_FACTORS:
            raise ValueError("constraint must be 'plane_stress' or 'plane_strain'.")
        if thickness is not None and not thickness > 0.0:
            raise ValueError("thickness must be positive when provided.")
        self.thickness = thickness

    def plastic_zone_size(self, inp: CrackGrowthInput) -> float:
        """Return pi/8 * (K_max / (alpha_g * sigma_y))**2."""
        K_max = inp.K_max
        if K_max <= 0.0:
            return 0.0
        if self.thickness is None:
            alpha_g = self._CONSTRAINT_FACTORS[self.constraint]
        else:
            x = K_max / (self.sigma_y * math.sqrt(self.thickness))
            alpha_g = 1.15 + 1.4 * math.exp(-0.95 * x**1.5)
        return math.pi / 8.0 * (K_max / (alpha_g * self.sigma_y)) ** 2


class NasgroWillenborgModel(_NasgroZoneMixin, WillenborgModel):
    """Generalized Willenborg model as formulated in NASGRO 3.0.

    The residual stress intensity of the original Willenborg model is scaled by

        phi = (1 - ΔK_th / ΔK) / (SOLR - 1)

    and only changes the stress ratio, while ΔK is unchanged,

        R_eff = (K_min - K_R) / (K_max - K_R)

    ΔK_th is evaluated at R_eff, which is therefore found by iteration. It
    differs from :class:`GeneralizedWillenborgModel` in the threshold used in
    phi, in that R_eff may be negative, and in the size of the overload zone,

        r = pi/8 * (K_max / (alpha_g * sigma_y))**2

    where alpha_g is 1.15 for plane stress and 2.55 for plane strain, or

        alpha_g = 1.15 + 1.4 * exp(-0.95 * (K_max / (sigma_y * sqrt(t)))**1.5)

    when the thickness t is given. The crack is arrested when the overload ratio
    reaches SOLR.

    The law must depend on stress ratio also for R < 0, normally it is the
    :class:`~fatgro.cracklaws.NasgroLaw` that the threshold is taken from.

    Arguments
    ---------
    sigma_y : float
        Yield stress
    SOLR : float
        Shut-off overload ratio, the overload ratio at which the model predicts
        crack arrest. Should be calibrated with this model.
    threshold : Callable[[float], float]
        Function returning ΔK_th for a stress ratio, e.g. ``law.threshold``.
    constraint : Optional[str]
        Either "plane_stress", for a crack tip at a free surface, or
        "plane_strain", for a buried crack tip. Not used if thickness is given.
    thickness : Optional[float]
        Plate thickness, used for through cracks. Units must be consistent with
        the stress intensity.

    Notes
    -----
    The overload ratio compared with SOLR is reduced as the crack grows into the
    overload zone, i.e. K_max_OL * sqrt(1 - (a - a_OL) / r_OL) / K_max. The
    reference gives K_max_OL / K_max, which would predict arrest up to the end
    of the zone.

    References
    ----------
    Forman, R.G., Shivakumar, V., Mettu, S.R., Newman, J.C., 2002. Fatigue Crack
    Growth Computer Program NASGRO Version 3.0, Reference Manual. JSC-22267B,
    NASA Johnson Space Center. Section 2.1.7.1.
    """

    def __init__(
        self,
        sigma_y: float,
        SOLR: float,
        threshold: Callable[[float], float],
        *,
        constraint: str = "plane_stress",
        thickness: float | None = None,
    ) -> None:
        if not SOLR > 1.0:
            raise ValueError("SOLR must be larger than 1.")
        super().__init__(sigma_y=sigma_y, constraint=constraint)
        self._set_zone(constraint, thickness)
        self.SOLR = SOLR
        self.threshold = threshold

    def interaction(
        self,
        *,
        geometry: Geometry,
        crack_length: float,
        cycle: LoadCycle,
        inp: CrackGrowthInput,
    ) -> CrackGrowthInput:
        K_max, K_min, delta_K = inp.K_max, inp.K_min, inp.delta_K
        if K_max <= 0.0 or delta_K <= 0.0:
            return inp
        KRW = self.KR(crack_length, inp)
        if KRW <= 0.0 or delta_K <= self.threshold(inp.R):
            return inp
        if KRW >= (self.SOLR - 1.0) * K_max:
            return replace(inp, delta_K=0.0, R=0.0)

        def R_eff(R: float) -> float:
            phi = max(0.0, 1.0 - self.threshold(R) / delta_K) / (self.SOLR - 1.0)
            return (K_min - phi * KRW) / (K_max - phi * KRW)

        # The threshold does not increase with R, hence R_eff(R) - R decreases
        # and has a single root between these limits.
        low, high = R_eff(inp.R), inp.R
        while high - low > 1e-9 * (1.0 + abs(low)):
            mid = 0.5 * (low + high)
            if R_eff(mid) > mid:
                low = mid
            else:
                high = mid
        return replace(inp, R=0.5 * (low + high))


class ModifiedWillenborgModel(_NasgroZoneMixin, WillenborgModel):
    """Modified Generalized Willenborg model, as formulated in NASGRO 3.0.

    Extends the generalized Willenborg model with the reduced retardation caused
    by underloads. The residual stress intensity of the original model is
    scaled by

        phi = 2.523 * phi_0 / (1 + 3.5 * (0.25 - R_U)**0.6)    R_U < 0.25
        phi = 1                                                R_U >= 0.25

    where R_U is the ratio of the lowest load since the overload, including the
    minimum of the overload cycle, to the overload. The effective values are

        K_max_eff = K_max - K_R
        K_min_eff = max(K_min - K_R, 0)    K_min > 0
        K_min_eff = K_min                  K_min <= 0

    The crack is arrested when K_max <= K_R.

    Arguments
    ---------
    sigma_y : float
        Yield stress
    phi_0 : float
        The value of phi for R_U = 0. Material parameter, typically 0.2 to 0.8.
    constraint, thickness
        Determines the size of the overload zone, see
        :class:`NasgroWillenborgModel`.

    Notes
    -----
    R_U is calculated from stress intensities rather than stresses. The
    difference is due to the crack growth between overload and underload, which
    is small within an overload zone.

    References
    ----------
    Forman, R.G., Shivakumar, V., Mettu, S.R., Newman, J.C., 2002. Fatigue Crack
    Growth Computer Program NASGRO Version 3.0, Reference Manual. JSC-22267B,
    NASA Johnson Space Center. Section 2.1.7.2.
    """

    def __init__(
        self,
        sigma_y: float,
        phi_0: float,
        *,
        constraint: str = "plane_stress",
        thickness: float | None = None,
    ) -> None:
        if not phi_0 >= 0.0:
            raise ValueError("phi_0 must not be negative.")
        super().__init__(sigma_y=sigma_y, constraint=constraint)
        self._set_zone(constraint, thickness)
        self.phi_0 = phi_0
        self._K_underload = math.inf

    def reset(self) -> None:
        super().reset()
        self._K_underload = math.inf

    def phi(self) -> float:
        """Return the scaling of the residual K for the retained load history."""
        if self.state is None:
            return 0.0
        R_U = self._K_underload / self.state.inp.K_max
        if R_U >= 0.25:
            return 1.0
        return 2.523 * self.phi_0 / (1.0 + 3.5 * (0.25 - R_U) ** 0.6)

    def interaction(
        self,
        *,
        geometry: Geometry,
        crack_length: float,
        cycle: LoadCycle,
        inp: CrackGrowthInput,
    ) -> CrackGrowthInput:
        K_max, K_min = inp.K_max, inp.K_min
        if K_max <= 0.0:
            return inp
        KR = self.phi() * self.KR(crack_length, inp)
        if KR <= 0.0:
            return inp
        K_max_eff = K_max - KR
        if K_max_eff <= 0.0:
            return replace(inp, delta_K=0.0, R=0.0)
        K_min_eff = max(K_min - KR, 0.0) if K_min > 0.0 else K_min
        return replace(inp, delta_K=K_max_eff - K_min_eff, R=K_min_eff / K_max_eff)

    def update_after_cycle(
        self,
        *,
        crack_length: float,
        inp: CrackGrowthInput,
    ) -> None:
        previous = self.state
        super().update_after_cycle(crack_length=crack_length, inp=inp)
        if self.state is not previous:
            self._K_underload = inp.K_min
        else:
            self._K_underload = min(self._K_underload, inp.K_min)


@dataclass(frozen=True, slots=True)
class OverloadUnderloadState(YieldZoneState):
    """Overload plastic zone, reduced by a subsequent underload."""

    underload_zone_size: float = 0.0

    @property
    def zone_boundary(self) -> float:
        """Return the overload zone boundary, a_OL + r_OL - r_delta."""
        return self.crack_length + self.plastic_zone_size - self.underload_zone_size


class HuangMoanModel(LoadInteractionModel):
    """Huang-Moan-Cui model for stress ratio, overload and underload effects.

    The stress intensity range is replaced by an equivalent range at R=0,

        ΔK_eq0 = M_R * M_P * ΔK

    where M_R corrects for the stress ratio

        M_R = (1 - R)**-beta1                      R < 0
        M_R = (1 - R)**-beta                       0 <= R < 0.5
        M_R = (1.05 - 1.4*R + 0.6*R**2)**-beta     0.5 <= R < 1

    and M_P is a modified Wheeler factor for the load sequence

        M_P = (r_y / (a_OL + r_OL - a - r_delta))**n   a + r_y < a_OL + r_OL - r_delta
        M_P = 1                                        otherwise

    Here r_y and r_OL are the current and overload plastic zone sizes, and
    r_delta is the reduction of the overload zone by a following underload.

    The model works with any crack growth law whose parameters are valid at
    R=0. The returned input has R=0, so parameters fitted at another stress
    ratio would count part of the stress ratio effect twice.

    The reference uses :class:`~fatgro.cracklaws.KlesnilLukasLaw`, which becomes
    :class:`~fatgro.cracklaws.ParisLaw` when delta_K_th=0. The factors scale ΔK
    and not the rate, hence the crack arrests when ΔK_eq0 falls below the
    threshold of the law. A law without threshold never predicts arrest, and
    underestimates the retardation when ΔK_eq0 approaches the threshold.

    Arguments
    ---------
    sigma_y : float
        Tensile yield stress.
    thickness : float
        Plate thickness, in the same length unit as the crack length.
    n : float
        Shaping exponent of the load sequence factor M_P.
    beta : float
        Shaping exponent of the stress ratio factor M_R for R >= 0.
    beta1 : float
        Shaping exponent of the stress ratio factor M_R for R < 0.
    sigma_y_compression : Optional[float]
        Compressive yield stress, defaults to ``sigma_y``.

    Notes
    -----
    Each load cycle is taken as a peak followed by its valley. An overload
    immediately followed by an underload is therefore a single cycle with high
    ``stress_max`` and low ``stress_min``, whereas for an underload followed by
    an overload the low ``stress_min`` belongs to the cycle before the overload.
    The order of the cycles matters, use ``preserve_order=True`` with
    :func:`~fatgro.counting.find_rainflow_loadcycles`. The valley of a rainflow cycle
    may still occur before its peak, i.e. an underload before an overload is
    treated as if it follows the overload. Use
    :func:`~fatgro.counting.find_peak_valley_loadcycles` if this is important.

    The paper leaves some choices open, which are here resolved as follows:

    - The plastic zone size factor in r_delta is evaluated at ΔK_u, i.e. with
      the same function as r_y and r_OL.
    - With several underloads after an overload the largest r_delta is used,
      they are not accumulated.
    - The paper gives M_R for R >= -5, the expression is extrapolated below.
    - Cycles with K_max <= 0 do not grow the crack, but may act as underloads.

    Parameters reported in the paper (stress in MPa, thickness and crack length
    in mm, C in mm/cycle; divide C by 1000 for m/cycle):

    ========  =======  =======  ==========  ====  ====  ====  =====
    Material  sigma_y  C        delta_K_th  m     n     beta  beta1
    ========  =======  =======  ==========  ====  ====  ====  =====
    7075-T6   520      6.85e-8  2.2         3.21  0.3   0.7   0.84
    2024-T3   315      3.0e-8   2.8         3.1*  0.32  0.7   0.84
    350WT     350      1.5e-8   10.0        2.8   0.5   0.3   0.5
    ========  =======  =======  ==========  ====  ====  ====  =====

    (*) The paper lists m as 3.1/3.2.

    References
    ----------
    Huang, X., Moan, T., Cui, W., 2008. An engineering model of fatigue
    crack growth under variable amplitude loading.
    International Journal of Fatigue 30, 2–10.
    https://doi.org/10.1016/j.ijfatigue.2007.03.004
    """

    def __init__(
        self,
        sigma_y: float,
        thickness: float,
        n: float,
        beta: float,
        beta1: float,
        *,
        sigma_y_compression: float | None = None,
    ) -> None:
        if sigma_y_compression is None:
            sigma_y_compression = sigma_y
        if min(sigma_y, thickness, sigma_y_compression) <= 0.0:
            raise ValueError("Yield stresses and thickness must be positive.")
        self.sigma_y = sigma_y
        self.thickness = thickness
        self.n = n
        self.beta = beta
        self.beta1 = beta1
        self.sigma_y_compression = sigma_y_compression
        self.reset()

    def reset(self) -> None:
        self.state: OverloadUnderloadState | None = None
        self._previous_K_min: float | None = None

    def _zone_size(self, K: float, sigma_y: float) -> float:
        """Return alpha * (K / sigma_y)**2 with alpha from Eq. (13)."""
        if K <= 0.0:
            return 0.0
        k2 = (K / sigma_y) ** 2
        alpha = 0.35 - 0.29 / (1.0 + (1.08 * k2 / self.thickness) ** 2.15)
        return alpha * k2

    def plastic_zone_size(self, inp: CrackGrowthInput) -> float:
        """Return the plastic zone size for the supplied crack-growth input."""
        return self._zone_size(inp.K_max, self.sigma_y)

    def stress_ratio_factor(self, R: float) -> float:
        """Return the stress ratio correction factor M_R, Eq. (3)."""
        if R < 0.0:
            return (1.0 - R) ** -self.beta1
        if R < 0.5:
            return (1.0 - R) ** -self.beta
        return (1.05 - 1.4 * R + 0.6 * R**2) ** -self.beta

    def load_sequence_factor(self, crack_length: float, inp: CrackGrowthInput) -> float:
        """Return the load sequence correction factor M_P, Eq. (8)."""
        if self.state is None:
            return 1.0
        current_zone = self.plastic_zone_size(inp)
        remaining = self.state.zone_boundary - crack_length
        if current_zone >= remaining:
            return 1.0
        return (current_zone / remaining) ** self.n

    def interaction(
        self,
        *,
        geometry: Geometry,
        crack_length: float,
        cycle: LoadCycle,
        inp: CrackGrowthInput,
    ) -> CrackGrowthInput:
        if inp.K_max <= 0.0:
            return replace(inp, delta_K=0.0, R=0.0)
        M_R = self.stress_ratio_factor(inp.R)
        M_P = self.load_sequence_factor(crack_length, inp)
        return replace(inp, delta_K=M_R * M_P * inp.delta_K, R=0.0)

    def update_after_cycle(
        self,
        *,
        crack_length: float,
        inp: CrackGrowthInput,
    ) -> None:
        K_min = inp.K_min
        previous = self._previous_K_min
        self._previous_K_min = K_min
        delta_K_u = 0.0 if previous is None else previous - K_min
        underload_zone = self._zone_size(delta_K_u, self.sigma_y_compression)

        zone = self.plastic_zone_size(inp)
        state = self.state
        if state is None or crack_length + zone >= state.zone_boundary:
            self.state = OverloadUnderloadState(
                crack_length=crack_length,
                plastic_zone_size=zone,
                inp=inp,
                underload_zone_size=underload_zone,
            )
        elif underload_zone > state.underload_zone_size:
            self.state = replace(state, underload_zone_size=underload_zone)
