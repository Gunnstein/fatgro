"""Concrete overload-retardation models.

All models here subclass
:class:`~lefm.interaction.YieldZoneRetardationModel` and are therefore
based on the concept of a plastic zone created by the highest prior
overload.  Retardation is active while the crack tip remains inside that
plastic zone.

Available models
----------------
WheelerModel
    Scales the crack-growth rate by a retardation factor
    ``φ = (r_p_current / (a_ol + r_p_ol - a))^m`` where ``r_p_current``
    is the current-cycle plastic-zone size, ``r_p_ol`` and ``a_ol`` are
    the overload plastic-zone size and crack length, and ``m`` is an
    empirical exponent.  Rate is unaffected outside the overload zone.

WillenborgModel
    Computes a residual stress-intensity ``K_res`` that reduces the
    effective ``K_max`` and ``K_min`` (and therefore ``ΔK`` and ``R``)
    while the crack is inside the overload zone.  Growth stops when the
    reduced ``K_max`` falls to zero (full retardation).

GeneralizedWillenborgModel
    Extends :class:`WillenborgModel` by introducing a shut-off ratio
    ``K_so`` and a proportionality factor ``φ`` so that the degree of
    retardation can be calibrated to experimental data.
"""
from __future__ import annotations

from .interaction import YieldZoneModel, YieldZoneRetardationModel

from .geometry import Geometry
from .types import CrackGrowthInput, InteractionResult, LoadCycle, OverloadState


class WheelerModel(YieldZoneRetardationModel):
    """Classical Wheeler retardation model."""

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
        current_zone = self.plastic_zone_size(base_input.K_max)
        state = self._active_state(crack_length, current_zone)
        if state is None:
            return InteractionResult(input=base_input)

        remaining = state.zone_boundary - crack_length
        if remaining <= 0.0 or current_zone <= 0.0:
            return InteractionResult(input=base_input)

        phi = min(1.0, max(0.0, (current_zone / remaining) ** self.m))
        return InteractionResult(input=base_input, rate_multiplier=phi, active=True)


class WillenborgModel(YieldZoneRetardationModel):
    """Original Willenborg model using a residual stress-intensity factor."""

    def _residual_K(self, state: OverloadState, crack_length: float, K_max: float) -> float:
        remaining = state.zone_boundary - crack_length
        if remaining <= 0.0 or state.plastic_zone_size <= 0.0:
            return 0.0
        shielding = state.K_max * (remaining / state.plastic_zone_size)
        return max(0.0, shielding - K_max)

    def interaction(
        self,
        *,
        geometry: Geometry,
        crack_length: float,
        cycle: LoadCycle,
        base_input: CrackGrowthInput,
    ) -> InteractionResult:
        current_zone = self.plastic_zone_size(base_input.K_max)
        state = self._active_state(crack_length, current_zone)
        if state is None:
            return InteractionResult(input=base_input)

        K_r = self._residual_K(state, crack_length, base_input.K_max)
        K_max_eff = base_input.K_max - K_r
        K_min_eff = base_input.K_min - K_r
        r_eff = float("nan") if K_max_eff == 0.0 else K_min_eff / K_max_eff
        adjusted = CrackGrowthInput(
            delta_K=base_input.delta_K,
            delta_K_eff=base_input.delta_K_eff,
            K_min=K_min_eff,
            K_max=K_max_eff,
            R=r_eff,
            K_op=base_input.K_op,
        )
        return InteractionResult(
            input=adjusted,
            residual_K=K_r,
            effective_R=r_eff,
            active=True,
        )


class GeneralizedWillenborgModel(WillenborgModel):
    """Generalized Willenborg model with shut-off overload ratio (SOLR)."""

    def __init__(
        self,
        yield_zone: YieldZoneModel,
        solr: float,
        *,
        K_max_threshold: float = 0.0,
    ) -> None:
        super().__init__(yield_zone=yield_zone)
        if solr <= 1.0:
            raise ValueError("solr must be greater than 1.")
        if K_max_threshold < 0.0:
            raise ValueError("K_max_threshold must be nonnegative.")
        self.solr = solr
        self.K_max_threshold = K_max_threshold

    def _phi(self, K_max_current: float) -> float:
        numerator = self.solr * K_max_current - self.K_max_threshold
        denominator = K_max_current * (self.solr - 1.0)
        if denominator <= 0.0:
            return 1.0
        return max(0.0, numerator / denominator)

    def _residual_K(self, state: OverloadState, crack_length: float, K_max: float) -> float:
        return self._phi(K_max) * super()._residual_K(state, crack_length, K_max)
