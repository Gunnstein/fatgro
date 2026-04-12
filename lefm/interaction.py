"""Load-interaction modelling

Load interaction models account for the fact that crack growth is complicated
by load interaction effects under variable amplitude loading. For example, a 
tensile overload creates a compressive residual stress field ahead of the crack 
tip that slows subsequent crack growth. 

This package provides modelling of load interactions through a 
LoadInteractionModel class which modifies the geometric CrackGrowthInput through
an ``interaction`` method. The interaction model can also maintain internal state
and update it after each cycle through the ``update_after_cycle`` method.

In this implementation, it is assumed that any interaction model will either
adjust the crack growth rate of the crack growth law by a rate multiplier, 
such as Wheelers retardation model, or by providing an effective driving force 
an effective stress intensity and stress ratio such as the Willenborg 
retardation model.

That is, the interaction model alters the CrackGrowthInput.rate_multiplier
or CrackGrowthInput.delta_K, CrackGrowthInput.R, and related fields.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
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
    base_input : CrackGrowthInput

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
        base_input: CrackGrowthInput,
    ) -> CrackGrowthInput:
        """Return the effective crack-growth input for the current step."""

    @abstractmethod
    def update_after_cycle(
        self,
        *,
        crack_length: float,
        base_input: CrackGrowthInput,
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

    def plastic_zone_size(self, base_input: CrackGrowthInput) -> float:
        """Return the plastic-zone size for the supplied crack-growth state."""
        K_max = base_input.K_max
        alpha = 1.0 / (2.0 * math.pi) if self.constraint == "plane_stress" else 1.0 / (6.0 * math.pi)
        if K_max <= 0.0:
            return 0.0
        return alpha * (K_max / self.sigma_y) ** 2

    def find_state(self, crack_length: float, inp: CrackGrowthInput) -> YieldZoneState:
        return YieldZoneState(
            crack_length=crack_length,
            plastic_zone_size=self.plastic_zone_size(inp),
            base_input=inp,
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
        base_input: CrackGrowthInput,
    ) -> CrackGrowthInput:
        current_zone = self.plastic_zone_size(base_input)
        state = self._active_state(crack_length, current_zone)
        if state is None or current_zone <= 0.0:
            return base_input

        remaining = state.zone_boundary - crack_length
        if remaining <= 0.0:
            return base_input

        cp = min(1.0, max(0.0, (current_zone / remaining) ** self.m))
        return replace(
            base_input,
            rate_multiplier=base_input.rate_multiplier * cp,
            interaction_active=True,
        )

    def update_after_cycle(
        self,
        *,
        crack_length: float,
        base_input: CrackGrowthInput,
    ) -> None:
        candidate = self.find_state(crack_length, base_input)
        if candidate.plastic_zone_size <= 0.0:
            return None
        if self.state is None or candidate.zone_boundary > self.state.zone_boundary:
            self.state = candidate


class WillenborgModel(WheelerModel):
    """Original Willenborg model using a residual stress-intensity factor.
    
    The Willenborg retardation model introduces a residual stress stress
    intensity from the plastic zone which reduces the effective stress ratio. 

    Arguments
    ---------
    sigma_y : float
        Yield stress
    constraint : Optional[str]
        Can be either "plane_stress" or "plain_strain" and describes the state
        of constraint at the crack tip.

    
    References
    ----------
    Willenborg, J., Engle, R.M., Wood, H.A., 1971. A Crack Growth Retardation 
    Model Using an Effective Stress Concept 
    (Technical Memorandum No. AFFDL-TM-71-1-FBR). 
    Air Force Flight Dynamics Laboratory, Wright Patterson Airforce Base Ohio.

    """

    def __init__(self, sigma_y: float, *, constraint: str = "plane_stress") -> None:
        self.sigma_y = sigma_y
        self.constraint = constraint
        self.state = None

    def KR(self, crack_length: float, inp: CrackGrowthInput) -> float:
        state = self.state
        if state is None or state.plastic_zone_size <= 0.0:
            return 0.0

        K_max_ol = state.base_input.K_max
        a_ol = state.crack_length
        rp_ol = state.plastic_zone_size
        K_max_i = inp.K_max
        a_i = crack_length

        if (a_i - a_ol) >= rp_ol:
            return 0.0
        return max(0.0, K_max_ol * (1 - (a_i - a_ol) / rp_ol) - K_max_i)

    def interaction(
        self,
        *,
        geometry: Geometry,
        crack_length: float,
        cycle: LoadCycle,
        base_input: CrackGrowthInput,
    ) -> CrackGrowthInput:
        current_zone = self.plastic_zone_size(base_input)
        state = self._active_state(crack_length, current_zone)
        if state is None:
            return base_input

        KR = self.KR(crack_length, base_input)
        K_max_eff = base_input.K_max - KR
        K_min_eff = base_input.K_min - KR
        R_eff = float("nan") if K_max_eff == 0.0 else K_min_eff / K_max_eff
        return replace(
            base_input,
            R=R_eff,
            residual_K=KR,
            effective_R=R_eff,
            interaction_active=True,
        )


class GeneralizedWillenborgModel(WillenborgModel):
    """Generalized Willenborg model with shut-off overload ratio (SOLR).
    
    The Generalized Willenborg retardation model introduces the overload shut-off
    ratio which enables crack arrest at high overload ratios.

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
    ) -> None:
        super().__init__(sigma_y=sigma_y, constraint=constraint)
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