"""Core data containers for the fatgro package.

All types are frozen dataclasses — they are immutable value objects
intended to be created once and passed between the geometry, crack-growth
law, interaction model, and simulation layers without mutation.

Key classes
-----------
LoadCycle
    One fatigue cycle defined by its minimum and maximum nominal stress
    (``stress_min``, ``stress_max``).  Derived properties give the stress
    range, mean stress, amplitude, and stress ratio R.

LoadHistory
    List-like container of :class:`LoadCycle` values with convenience array
    accessors for stress minima/maxima, range, mean, amplitude, and R.

CrackGrowthInput
    Fracture-mechanics quantities derived from a geometry and a load cycle.
    The canonical inputs are ``delta_K`` and ``R``; ``K_min`` and ``K_max``
    are exposed as derived properties.  An optional ``rate_multiplier``
    scales the law result for Wheeler-type retardation models.

CrackGrowthStep
    A single evaluated simulation step: index, crack length after growth,
    incremental crack growth ``da``, the applied ``LoadCycle``, geometric
    and effective :class:`CrackGrowthInput` objects, and the growth rate.
    ``input_effective`` is ``None`` when no interaction model was active;
    the ``input`` property returns the effective input when present and the
    geometric input otherwise.  ``interaction_active`` reflects whether
    ``input_effective`` is set.

CrackGrowthHistory
    Full simulation output: the list of :class:`CrackGrowthStep` objects
    plus scalar metadata (initial/final crack length, fracture flag).
    Convenience NumPy-array properties (``.crack_lengths``,
    ``.crack_growths``, ``.rates``, ``.delta_K``, ``.R``,
    ``.rate_multipliers``, ``.interaction_active``) plus the cycle list
    (``.cycles``) allow direct plotting and vectorized post-processing.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable
import numpy as np


@dataclass(frozen=True)
class LoadCycle:
    """One fatigue cycle described by nominal minimum and maximum stress.

    The ``count`` attribute records the fractional number of cycles this entry
    represents.  The simulation multiplies ``da/dN`` by ``count`` to obtain the
    actual crack advance ``da`` for the step.  Use ``count=1.0`` for a full
    cycle (default) and ``count=0.5`` for a half-cycle, as produced by
    3-point rainflow counting algorithms.
    """

    stress_min: float
    stress_max: float
    label: str = ""
    count: float = 1.0

    @property
    def range(self) -> float:
        """Stress range Δσ = ``stress_max - stress_min``."""
        return self.stress_max - self.stress_min

    @property
    def mean(self) -> float:
        """Mean stress σ_mean = ``(stress_max + stress_min) / 2``."""
        return (self.stress_max + self.stress_min) / 2.0

    @property
    def amplitude(self) -> float:
        """Stress amplitude σ_a = ``(stress_max - stress_min) / 2``."""
        return (self.stress_max - self.stress_min) / 2.0

    @property
    def R(self) -> float:
        """Stress ratio ``stress_min / stress_max``."""
        if self.stress_max == 0.0:
            return float("nan")
        return self.stress_min / self.stress_max

class LoadHistory(list[LoadCycle]):
    """List-like load history with convenience NumPy-array accessors.

    This container behaves like a normal ``list[LoadCycle]`` and can be passed
    directly into :func:`fatgro.simulation.simulate_crack_growth`.
    """

    def __init__(self, cycles: Iterable[LoadCycle] = ()) -> None:
        super().__init__(cycles)

    @property
    def min_stresses(self) -> np.ndarray:
        """Minimum stress of each cycle as an array."""
        return np.asarray([cycle.stress_min for cycle in self], dtype=float)

    @property
    def max_stresses(self) -> np.ndarray:
        """Maximum stress of each cycle as an array."""
        return np.asarray([cycle.stress_max for cycle in self], dtype=float)

    @property
    def ranges(self) -> np.ndarray:
        """Stress range Δσ of each cycle as an array."""
        return np.asarray([cycle.range for cycle in self], dtype=float)

    @property
    def means(self) -> np.ndarray:
        """Mean stress of each cycle as an array."""
        return np.asarray([cycle.mean for cycle in self], dtype=float)

    @property
    def amplitudes(self) -> np.ndarray:
        """Stress amplitude of each cycle as an array."""
        return np.asarray([cycle.amplitude for cycle in self], dtype=float)

    @property
    def stress_ratios(self) -> np.ndarray:
        """Stress ratio R of each cycle as an array."""
        return np.asarray([cycle.R for cycle in self], dtype=float)

    @property
    def Rs(self) -> np.ndarray:
        """Alias for :attr:`stress_ratios`."""
        return self.stress_ratios

    @property
    def counts(self) -> np.ndarray:
        """Cycle count of each cycle as an array."""
        return np.asarray([cycle.count for cycle in self], dtype=float)


@dataclass(frozen=True, slots=True)
class CrackGrowthInput:
    """Fracture-mechanics inputs used by crack-growth laws.

    In normal usage this object is created by
    :meth:`fatgro.geometry.Geometry.crack_growth_input`, which derives the
    nominal quantities from the current crack length and load cycle.
    Interaction models produce a separate effective ``CrackGrowthInput``
    stored alongside the geometric one in :class:`CrackGrowthStep`.

    Parameters
    ----------
    delta_K
        Stress-intensity range, ``K_max - K_min``.
    R
        Stress ratio, typically ``K_min / K_max``; ``nan`` when ``K_max`` is 0.
        The corresponding ``K_min`` and ``K_max`` are derived properties.
    rate_multiplier
        Multiplicative factor applied to the crack-growth law result when
        converting ``da/dN`` into a crack increment for the current step.
        Wheeler-type interaction models set this below 1.0 to model
        retardation.
    """

    delta_K: float
    R: float
    rate_multiplier: float = 1.0

    @property
    def K_min(self) -> float:
        """Minimum stress-intensity factor for the cycle."""
        if math.isnan(self.R):  # R is undefined only when K_max == 0
            return -self.delta_K
        return self.R / (1 - self.R) * self.delta_K if self.R != 1.0 else float("inf")

    @property
    def K_max(self) -> float:
        """Maximum stress-intensity factor for the cycle."""
        if math.isnan(self.R):  # R is undefined only when K_max == 0
            return 0.0
        return self.delta_K / (1 - self.R) if self.R != 1.0 else float("inf")

    @classmethod
    def from_Kmax_and_R(cls, K_max: float, R: float, **kwargs) -> CrackGrowthInput:
        """Create a CrackGrowthInput from ``K_max`` and ``R``."""
        delta_K = (1 - R) * K_max
        return cls(delta_K=delta_K, R=R, **kwargs)

    @classmethod
    def from_Kmax_and_Kmin(cls, K_max: float, K_min: float, **kwargs) -> CrackGrowthInput:
        """Create a CrackGrowthInput from ``K_max`` and ``K_min``."""
        delta_K = K_max - K_min
        R = K_min / K_max if K_max != 0.0 else float("nan")
        return cls(delta_K=delta_K, R=R, **kwargs)


@dataclass(frozen=True, slots=True)
class CrackGrowthStep:
    """One evaluated crack-growth step.

    ``input_geometric`` always holds the nominal fracture-mechanics inputs
    produced by the geometry model.  ``input_effective`` holds the
    interaction-model-adjusted inputs, or ``None`` when no interaction model
    was used.  The ``input`` property resolves to ``input_effective`` when
    set and to ``input_geometric`` otherwise, which is what crack-growth
    laws and history accessors consume.
    """

    index: int
    crack_length: float
    crack_growth: float
    cycle: LoadCycle
    input_geometric: CrackGrowthInput
    input_effective: CrackGrowthInput | None
    rate: float

    @property
    def input(self) -> CrackGrowthInput:
        """Effective input if interaction was active, otherwise geometric."""
        return self.input_effective if self.input_effective is not None else self.input_geometric

    @property
    def interaction_active(self) -> bool:
        """True when an interaction model produced a separate effective input."""
        return self.input_effective is not None


@dataclass(frozen=True)
class CrackGrowthHistory:
    """Cycle-by-cycle crack-growth simulation results."""

    initial_crack_length: float
    final_crack_length: float
    steps: list[CrackGrowthStep]
    terminated_by_fracture: bool = False
    fracture_index: int | None = None

    @property
    def crack_lengths(self) -> np.ndarray:
        """Crack length at the end of each step as a NumPy array."""
        return np.asarray([s.crack_length for s in self.steps], dtype=float)

    @property
    def crack_growths(self) -> np.ndarray:
        """Incremental crack growth (da) for each step as a NumPy array."""
        return np.asarray([s.crack_growth for s in self.steps], dtype=float)

    @property
    def rates(self) -> np.ndarray:
        """Crack-growth rate (da/dN) for each step as a NumPy array."""
        return np.asarray([s.rate for s in self.steps], dtype=float)

    @property
    def rate_multipliers(self) -> np.ndarray:
        """Total per-step multiplier applied to the law rate."""
        return np.asarray([s.input.rate_multiplier for s in self.steps], dtype=float)

    @property
    def cycles(self) -> list[LoadCycle]:
        """Load cycle applied at each step."""
        return [s.cycle for s in self.steps]

    @property
    def delta_K(self) -> np.ndarray:
        """ΔK used at each step (after interaction adjustment) as an array."""
        return np.asarray([s.input.delta_K for s in self.steps], dtype=float)

    @property
    def R(self) -> np.ndarray:
        """Stress ratio R at each step (after interaction adjustment) as an array."""
        return np.asarray([s.input.R for s in self.steps], dtype=float)

    @property
    def interaction_active(self) -> np.ndarray:
        """Boolean array: True at steps where an interaction model was active."""
        return np.asarray([s.interaction_active for s in self.steps], dtype=bool)
