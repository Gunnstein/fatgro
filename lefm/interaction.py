"""Load-interaction model infrastructure (base classes and yield-zone model).

Load interaction (retardation) models account for the fact that a tensile
overload creates a compressive residual stress field ahead of the crack tip
that slows subsequent crack growth.  This module provides the shared
foundation; concrete retardation models live in :mod:`lefm.retardation`.

Classes
-------
YieldZoneModel
    Estimates the monotonic plastic-zone size ahead of the crack tip as
    ``r_p = (1 / (β·π)) · (K_max / σ_y)²`` where ``β = 2`` (plane stress)
    or ``β = 6`` (plane strain, default).  The result is used by
    retardation models to track the overload plastic zone.

LoadInteractionModel
    Abstract base class for all interaction models.  Subclasses implement
    :meth:`~LoadInteractionModel.interact`, which maps a nominal
    :class:`~lefm.types.LoadCycle` and a baseline
    :class:`~lefm.types.CrackGrowthInput` to an
    :class:`~lefm.types.InteractionResult` containing the adjusted
    crack-growth driving force and optional retardation diagnostics.

YieldZoneRetardationModel
    Intermediate abstract base for yield-zone-based models (Wheeler,
    Willenborg).  Manages the :class:`~lefm.types.OverloadState` (the
    crack length, ``K_max``, and plastic-zone size at the governing
    overload event) and provides helpers for updating it.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math

from .geometry import Geometry
from .types import CrackGrowthInput, InteractionResult, LoadCycle, OverloadState


@dataclass(frozen=True)
class YieldZoneModel:
    """Irwin-style monotonic plastic-zone estimate.

    This helper converts the maximum mode-I stress-intensity factor of a cycle
    into an approximate monotonic crack-tip plastic-zone size,

    ``r_p = c * (K_max / sigma_y)^2``

    where the coefficient ``c`` depends on the assumed constraint state:

    - plane stress: ``c = 1 / (2*pi)``
    - plane strain: ``c = 1 / (6*pi)``

    The model is intentionally simple. It does not attempt to resolve cyclic
    plasticity, crack-closure development, or geometry-specific yielding. It
    provides a compact yield-zone measure that retardation models such as
    Wheeler and Willenborg can use to track overload memory.

    Parameters
    ----------
    sigma_y:
            Material yield stress in units consistent with ``K_max``. For example,
            if ``K_max`` is expressed in MPa*sqrt(m), ``sigma_y`` should be in MPa.
    constraint:
            Constraint assumption controlling the Irwin coefficient. Supported
            values are ``"plane_stress"`` and ``"plane_strain"``.

    Notes
    -----
    - ``plane_stress`` predicts a larger plastic zone than ``plane_strain``.
    - Negative or zero ``K_max`` produces a zero plastic-zone size because the
        model represents tensile crack-tip yielding only.
    - No validation is currently enforced on ``constraint``; any value other
        than ``"plane_stress"`` falls back to the plane-strain coefficient.
    """

    sigma_y: float
    constraint: str = "plane_stress"

    @property
    def factor(self) -> float:
        """Return the Irwin coefficient for the selected constraint state.

        Returns
        -------
        float
            ``1 / (2*pi)`` for ``plane_stress`` and ``1 / (6*pi)`` otherwise.
        """
        return 1.0 / (2.0 * math.pi) if self.constraint == "plane_stress" else 1.0 / (6.0 * math.pi)

    def plastic_zone_size(self, K_max: float) -> float:
        """Estimate the monotonic plastic-zone size for a cycle.

        Parameters
        ----------
        K_max:
            Maximum stress-intensity factor reached during the cycle.

        Returns
        -------
        float
            Estimated plastic-zone size ahead of the crack tip. Returns ``0.0``
            when ``K_max <= 0``.

        Notes
        -----
        This is the monotonic Irwin estimate used by the retardation models in
        this package. It is a state variable for overload memory, not a full
        elastic-plastic crack-tip analysis.
        """
        if K_max <= 0.0:
            return 0.0
        return self.factor * (K_max / self.sigma_y) ** 2


class LoadInteractionModel(ABC):
    """Base class for cycle-by-cycle overload interaction models."""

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
        """Return the effective cycle for the current crack-growth step."""

    @abstractmethod
    def update_after_cycle(
        self,
        *,
        crack_length: float,
        base_input: CrackGrowthInput,
    ) -> None:
        """Update overload memory after evaluating the current cycle."""


class YieldZoneRetardationModel(LoadInteractionModel):
    """Common state handling for Wheeler- and Willenborg-type models."""

    def __init__(self, yield_zone: YieldZoneModel) -> None:
        self.yield_zone = yield_zone
        self._state: OverloadState | None = None

    @property
    def state(self) -> OverloadState | None:
        return self._state

    def reset(self) -> None:
        self._state = None

    def plastic_zone_size(self, K_max: float) -> float:
        return self.yield_zone.plastic_zone_size(K_max)

    def current_overload_state(self, crack_length: float, K_max: float) -> OverloadState:
        return OverloadState(
            crack_length=crack_length,
            K_max=K_max,
            plastic_zone_size=self.plastic_zone_size(K_max),
        )

    def _active_state(self, crack_length: float, current_zone: float) -> OverloadState | None:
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
        candidate = self.current_overload_state(crack_length, base_input.K_max)
        if candidate.plastic_zone_size <= 0.0:
            return
        if self._state is None or candidate.zone_boundary > self._state.zone_boundary:
            self._state = candidate
