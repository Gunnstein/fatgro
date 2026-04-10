"""Core data containers for the lefm package.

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
    Fracture-mechanics quantities derived from a geometry and a load cycle:
    ``delta_K``, ``K_min``, ``K_max``, ``R``, and optional effective
    (closure-corrected) counterparts ``delta_K_eff`` and ``K_op``.

OverloadState
    Memory of the highest overload seen so far by a retardation model:
    the crack length and ``K_max`` at the overload event together with
    the resulting plastic-zone size.

InteractionResult
    Output of a :class:`~lefm.interaction.LoadInteractionModel`: the
    (possibly adjusted) ``CrackGrowthInput``, a ``rate_multiplier``
    (Wheeler-style), an optional ``residual_K`` (Willenborg-style), and
    an ``effective_R`` diagnostic.

CrackGrowthStep
    A single evaluated simulation step: index, crack length after growth,
    incremental crack growth ``da``, the applied ``LoadCycle``, the
    ``CrackGrowthInput`` and ``InteractionResult`` used, and the
    calculated growth rate.

CrackGrowthHistory
    Full simulation output: the list of :class:`CrackGrowthStep` objects
    plus scalar metadata (initial/final crack length, fracture flag).
    Convenience NumPy-array properties (``.crack_lengths``,
    ``.crack_growths``, ``.rates``, ``.delta_K``, ``.R``,
    ``.effective_R``, ``.residual_K``) plus the cycle list
    (``.cycles``) allow direct plotting and vectorized post-processing.
"""
from __future__ import annotations

from dataclasses import dataclass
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
    directly into :func:`lefm.simulation.simulate_crack_growth`.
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
    :meth:`lefm.geometry.Geometry.crack_growth_input`, which derives the
    nominal quantities from the current crack length and load cycle.
    Optional effective values such as ``delta_K_eff`` and ``K_op`` are
    typically added later by interaction or crack-closure models.

    Parameters
    ----------
    delta_K
        Stress-intensity range, ``K_max - K_min``.
    K_min
        Minimum stress-intensity factor for the cycle.
    K_max
        Maximum stress-intensity factor for the cycle.
    R
        Stress ratio, typically ``K_min / K_max``.
    delta_K_eff
        Optional effective stress-intensity range used by closure-aware
        growth laws. If ``None``, laws typically fall back to ``delta_K``.
    K_op
        Optional crack-opening stress-intensity factor used to derive
        effective loading metrics.
    """

    delta_K: float
    K_min: float
    K_max: float
    R: float
    delta_K_eff: float | None = None
    K_op: float | None = None


    @classmethod
    def from_deltaK_and_R(cls, delta_K: float, R: float) -> CrackGrowthInput:
        """Create a CrackGrowthInput from ΔK and R."""
        K_max = delta_K / (1.0 - R) if R != 1.0 else float("inf")
        K_min = R * K_max
        return cls(delta_K=delta_K, K_min=K_min, K_max=K_max, R=R)

    @classmethod
    def from_Kmax_and_R(cls, K_max: float, R: float) -> CrackGrowthInput:
        """Create a CrackGrowthInput from Kmax and R"""
        delta_K = (1-R)*K_max
        K_min = R * K_max
        return cls(delta_K=delta_K, K_min=K_min, K_max=K_max, R=R)


@dataclass(frozen=True, slots=True)
class OverloadState:
    """Current governing overload memory for a retardation model."""

    crack_length: float
    K_max: float
    plastic_zone_size: float

    @property
    def zone_boundary(self) -> float:
        """Return ``crack_length + plastic_zone_size``."""
        return self.crack_length + self.plastic_zone_size


@dataclass(frozen=True, slots=True)
class InteractionResult:
    """Adjusted crack-growth input and retardation diagnostics."""

    input: CrackGrowthInput
    rate_multiplier: float = 1.0
    residual_K: float = 0.0
    effective_R: float | None = None
    active: bool = False


@dataclass(frozen=True, slots=True)
class CrackGrowthStep:
    """One evaluated crack-growth step."""

    index: int
    crack_length: float
    crack_growth: float
    cycle: LoadCycle
    input: CrackGrowthInput
    interaction: InteractionResult
    rate: float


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
    def cycles(self) -> list[LoadCycle]:
        """Load cycle applied at each step."""
        return [s.cycle for s in self.steps]

    @property
    def delta_K(self) -> np.ndarray:
        """ΔK used at each step (after interaction adjustment) as an array."""
        return np.asarray([s.interaction.input.delta_K for s in self.steps], dtype=float)

    @property
    def R(self) -> np.ndarray:
        """Stress ratio R at each step (after interaction adjustment) as an array."""
        return np.asarray([s.interaction.input.R for s in self.steps], dtype=float)

    @property
    def effective_R(self) -> np.ndarray:
        """Effective stress ratio per step, with missing values set to NaN."""
        return np.asarray(
            [
                np.nan if s.interaction.effective_R is None else s.interaction.effective_R
                for s in self.steps
            ],
            dtype=float,
        )

    @property
    def residual_K(self) -> np.ndarray:
        """Residual stress-intensity contribution per step as an array."""
        return np.asarray([s.interaction.residual_K for s in self.steps], dtype=float)
