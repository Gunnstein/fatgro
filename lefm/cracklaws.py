"""Fatigue crack-growth rate laws (da/dN models).

Each law subclasses :class:`CrackGrowthLaw` and implements
:meth:`~CrackGrowthLaw.crack_growth_rate`, which accepts a
:class:`~lefm.types.CrackGrowthInput` and returns the incremental crack
growth per cycle ``da/dN`` in consistent units (typically m/cycle).

Base class
----------
CrackGrowthLaw
    Abstract base.  Provides :meth:`~CrackGrowthLaw._check_K_max_fracture`,
    which raises ``RuntimeError`` when ``K_max`` exceeds the optional
    fracture-toughness cap ``K_max_fracture``.  Subclasses should call
    this at the top of their ``crack_growth_rate`` implementation.
    The ``use_effective`` flag (default ``True``) switches between the
    nominal ``delta_K`` and the closure-corrected ``delta_K_eff`` when
    available.

Available laws
--------------
ParisLaw
    Classic Paris–Erdogan power law: ``da/dN = C · ΔK^m``.
    Below ``delta_K_threshold`` the rate is zero; above ``K_max_fracture``
    a ``RuntimeError`` is raised.

WalkerLaw
    Walker's R-ratio correction:
    ``da/dN = C · [ΔK · (1 - R)^(γ - 1)]^m``.
    Reduces exactly to Paris when ``γ = 1``.

NasgroLaw
    NASGRO / Forman-Mettu equation with threshold and fracture
    asymptotes: accounts for crack closure (``f`` factor), threshold
    ``delta_K_th``, and fracture toughness ``K_c``.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from .types import CrackGrowthInput


class CrackGrowthLaw(ABC):
    """Abstract base class for fatigue crack-growth laws."""

    # Subclasses that define a fracture cap should override this.
    K_max_fracture: float | None = None

    @abstractmethod
    def crack_growth_rate(self, inp: CrackGrowthInput) -> float:
        """Return crack extension per cycle in m/cycle."""

    def _check_K_max_fracture(self, inp: CrackGrowthInput) -> None:
        """Raise if the law defines a fracture cap and ``K_max`` exceeds it."""
        if self.K_max_fracture is not None and inp.K_max >= self.K_max_fracture:
            raise RuntimeError(
                f"K_max={inp.K_max:.6g} exceeds fracture cap {self.K_max_fracture:.6g}."
            )


@dataclass(frozen=True)
class ParisLaw(CrackGrowthLaw):
    """Paris-type crack-growth law driven by nominal or effective range."""

    C: float
    m: float
    delta_K_threshold: float = 0.0
    K_max_fracture: float | None = None
    use_effective: bool = True

    def crack_growth_rate(self, inp: CrackGrowthInput) -> float:
        self._check_K_max_fracture(inp)
        delta_K = inp.delta_K_eff if self.use_effective and inp.delta_K_eff is not None else inp.delta_K
        if delta_K <= self.delta_K_threshold:
            return 0.0
        return self.C * (delta_K - self.delta_K_threshold) ** self.m


@dataclass(frozen=True)
class WalkerLaw(CrackGrowthLaw):
    """Walker crack-growth law with stress-ratio correction."""

    C: float
    m: float
    gamma: float
    delta_K_threshold: float = 0.0
    K_max_fracture: float | None = None
    use_effective: bool = True

    def crack_growth_rate(self, inp: CrackGrowthInput) -> float:
        self._check_K_max_fracture(inp)
        delta_K = inp.delta_K_eff if self.use_effective and inp.delta_K_eff is not None else inp.delta_K
        if delta_K <= self.delta_K_threshold:
            return 0.0
        if (1.0 - inp.R) <= 0.0:
            raise RuntimeError("Walker law is undefined for R >= 1.")
        return self.C * (delta_K / (1 - inp.R) ** (1 - self.gamma)) ** self.m


@dataclass(frozen=True)
class NasgroLaw(CrackGrowthLaw):
    """Reduced-form NASGRO-style crack-growth law."""

    C: float
    n: float
    p: float = 0.25
    q: float = 1.0
    delta_K_th: float = 0.0
    K_crit: float = 1.0e12
    use_effective: bool = True

    def crack_growth_rate(self, inp: CrackGrowthInput) -> float:
        delta_K = inp.delta_K_eff if self.use_effective and inp.delta_K_eff is not None else inp.delta_K
        if delta_K <= self.delta_K_th:
            return 0.0
        if inp.K_max >= self.K_crit:
            raise RuntimeError(
                f"K_max={inp.K_max:.6g} exceeds fracture cap {self.K_crit:.6g}."
            )
        threshold_term = 1.0 - self.delta_K_th / delta_K
        fracture_term = 1.0 - inp.K_max / self.K_crit
        if threshold_term <= 0.0:
            return 0.0
        if fracture_term <= 0.0:
            raise RuntimeError("Fracture term became non-positive.")
        return self.C * (delta_K ** self.n) * (threshold_term ** self.p) / (fracture_term ** self.q)
