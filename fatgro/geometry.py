"""Geometry models for stress-intensity factor (K) calculation.

Each geometry subclass implements :meth:`Geometry.stress_intensity` which
maps a nominal stress σ and half crack length ``a`` to the corresponding
stress-intensity factor ``K = Y(a) · σ · √(πa)`` using the appropriate
geometry correction factor ``Y``.

Available geometries
--------------------
InfinitePlateGeometry
        Central through-crack in an infinite plate.  ``Y = Y0`` (constant);
        ``Y0 = 1.0`` gives the plain Irwin solution
        ``Y0 = 1.12`` is the common surface-crack approximation.

CenterCrackFiniteWidthGeometry
        Central through-crack in a finite-width plate of full width ``W``.
        Uses the Tada polynomial correction
        ``Y = (1 - 0.5x + 0.326x²) / √(1 - x)`` where ``x = 2a / W``.

SingleEdgeCrackTensionGeometry
        Single-edge notched specimen under remote tension (plate width ``W``).
        Uses a four-term polynomial correction in ``a / W``.

All geometries also expose:

* :meth:`~Geometry.crack_growth_input` — derives the nominal
    :class:`~fatgro.types.CrackGrowthInput` (``K_min``, ``K_max``, ``ΔK``,
    ``R``) from a :class:`~fatgro.types.LoadCycle` and crack length.
    Effective quantities such as ``ΔK_eff`` and ``K_op`` are added later
    by interaction or crack-closure models when needed.
* :meth:`~Geometry.critical_crack_length` — finds the crack length at
    which ``K_max`` first reaches ``K_c`` using :func:`~fatgro.utils.find_roots`.
"""
from __future__ import annotations

import math

from abc import ABC, abstractmethod
from dataclasses import dataclass

from .types import CrackGrowthInput, LoadCycle
from .utils import find_roots


@dataclass(frozen=True)
class Geometry(ABC):
    """Abstract base class for mode-I crack geometries.

    Subclasses implement :meth:`Y`. Override :meth:`stress_intensity` as well
    when K is not proportional to the stress, e.g. ``K = K_res + k * sigma`` with
    a residual stress. The stress ratio R is then ``K_min / K_max`` and differs
    from the nominal stress ratio of the load cycle.
    """

    @abstractmethod
    def Y(self, crack_length: float) -> float:
        """Return the geometry correction factor for ``crack_length``."""

    def stress_intensity(self, sigma: float, crack_length: float) -> float:
        """Return ``K = Y(a) * sigma * sqrt(pi*a)`` in MPa*sqrt(m)."""
        if crack_length <= 0.0:
            raise ValueError("crack_length must be positive.")
        return self.Y(crack_length) * sigma * math.sqrt(math.pi * crack_length)

    def critical_crack_length(
        self,
        sigma_max: float,
        K_c: float,
        crack_length_min: float,
        crack_length_max: float,
        *,
        num_samples: int = 1000,
        tol: float = 1e-10,
        max_iter: int = 100,
    ) -> float | None:
        """Return the smallest crack length where ``K_max(a) = K_c``."""
        if sigma_max <= 0.0:
            raise ValueError("sigma_max must be positive.")
        if K_c <= 0.0:
            raise ValueError("K_c must be positive.")

        roots = find_roots(
            lambda a: self.stress_intensity(sigma_max, a) - K_c,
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
    ) -> CrackGrowthInput:
        """Build the nominal :class:`CrackGrowthInput` from geometry and cycle data."""
        if crack_length <= 0.0:
            raise ValueError("crack_length must be positive.")
        # Fast path for the base K relation K = Y(a) * sigma * sqrt(pi*a).
        # If a subclass overrides stress_intensity (e.g. SENB formulations),
        # preserve that custom behavior by delegating to the override.
        if type(self).stress_intensity is Geometry.stress_intensity:
            k_factor = self.Y(crack_length) * math.sqrt(math.pi * crack_length)
            K_max = k_factor * cycle.stress_max
            K_min = k_factor * cycle.stress_min
            return CrackGrowthInput(
                delta_K=K_max - K_min,
                R=cycle.R,
            )
        # K may have an offset, e.g. from a residual stress, hence R must be
        # calculated from K and not from the nominal stresses.
        K_max = self.stress_intensity(cycle.stress_max, crack_length)
        K_min = self.stress_intensity(cycle.stress_min, crack_length)
        return CrackGrowthInput.from_Kmax_and_Kmin(K_max, K_min)


@dataclass(frozen=True)
class InfinitePlateGeometry(Geometry):
    """Constant-``Y`` geometry."""

    Y0: float = 1.12

    def Y(self, crack_length: float) -> float:
        if crack_length <= 0.0:
            raise ValueError("crack_length must be positive.")
        return self.Y0


@dataclass(frozen=True)
class CenterCrackFiniteWidthGeometry(Geometry):
    """Center crack in a finite-width plate under remote tension."""

    W: float

    def Y(self, crack_length: float) -> float:
        x = 2 * crack_length / self.W
        return (1 - 0.5 * x + 0.326 * x**2) / math.sqrt(1 - x)


@dataclass(frozen=True)
class SingleEdgeCrackTensionGeometry(Geometry):
    """Single-edge crack in tension."""

    W: float

    def Y(self, crack_length: float) -> float:
        if crack_length <= 0.0:
            raise ValueError("crack_length must be positive.")
        x = crack_length / self.W
        if not (0.0 < x < 1.0):
            raise ValueError("crack_length must satisfy 0 < a < W.")
        return 1.112 - 0.231 * x + 10.550 * x**2 - 21.710 * x**3 + 30.382 * x**4
