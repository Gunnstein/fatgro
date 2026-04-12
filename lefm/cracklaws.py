"""Fatigue crack-growth rate laws (da/dN models).

Each law subclasses :class:`CrackGrowthLaw` and implements
:meth:`~CrackGrowthLaw.crack_growth_rate`, which accepts a
:class:`~lefm.types.CrackGrowthInput` and returns the incremental crack
growth per cycle ``da/dN`` in consistent units (typically m/cycle).

Base class
----------
CrackGrowthLaw
    Abstract base for constitutive ``da/dN`` relations.  The optional
    fracture-toughness cap ``K_c`` is exposed for simulators to use as a
    termination criterion.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from .types import CrackGrowthInput


class CrackGrowthLaw(ABC):
    """Abstract base class for fatigue crack-growth laws."""

    # Subclasses that define a fracture cap should override this.
    K_c: float | None = None

    @abstractmethod
    def crack_growth_rate(self, inp: CrackGrowthInput) -> float:
        """Return crack extension per cycle in m/cycle."""


@dataclass(frozen=True)
class ParisLaw(CrackGrowthLaw):
    """Paris crack-growth law with optional threshold and fracture cap.

    The classical Paris law relates crack growth rate to the stress-intensity
    factor range:

        da/dN = C * ΔK**m

    Growth is suppressed when ΔK falls at or below the optional threshold
    ``delta_K_th``.

    Growth is infinite when K_max falls at or above optional fracture toughness
    ``K_c``.

    Arguments
    ---------
    C : float
        The intercept parameter governing growth in region II.
    m : float
        The slope parameter governing growth in region II.
    delta_K_th : Optional[float]
        The threshold for crack growth, cracks do not propagate
        below this stress intensity range.
    K_c : Optional[float]
        The fracture toughness of the material, the material fractures at and 
        above this stress intensity. 

    References
    ----------

    Paris, P., Erdogan, F., 1963. A Critical Analysis of Crack Propagation 
    Laws. J. Basic Eng 85, 528–533. 
    https://doi.org/10.1115/1.3656900

    """

    C: float
    m: float
    delta_K_th: float = 0.0
    K_c: float | None = None

    def crack_growth_rate(self, inp: CrackGrowthInput) -> float:
        delta_K = inp.delta_K
        if inp.delta_K <= self.delta_K_th:
            return 0.0
        if (self.K_c is not None) and (inp.K_max >= self.K_c):
            return float("inf")
        return self.C * delta_K ** self.m
    
    
@dataclass(frozen=True)
class KlesnilLukasLaw(CrackGrowthLaw):
    """Klesnil-Lukas crack growth law with threshold transition.

    The Klesnil-Lukas crack growth law as developed for symmetric loading to
    include stable crack growth (region II) and also the transition to crack 
    growth threshold (region I).

        da/dN = C * (ΔK**m - ΔK_th**m)

    Several authors have later used this model in asymmetric loading, e.g.
    Huang-Moan-Cui in their Overload-Underload interaction model.

    Growth is suppressed when ΔK falls at or below the threshold
    ``delta_K_th``. 

    Growth is infinite when K_max falls at or above fracture toughness
    ``K_c``.

    Arguments
    ---------
    C : float
        The intercept parameter governing growth in region II.
    m : float
        The slope parameter governing growth in region II.
    delta_K_th : float
        The threshold for crack growth, cracks do not propagate
        below this stress intensity range.
    K_c : Optional[float]
        The fracture toughness of the material, the material fractures at and 
        above this stress intensity.

    References
    ----------
    Klesnil, M., Lukáš, P., 1972. Influence of strength and stress history on 
    growth and stabilisation of fatigue cracks. 
    Engineering Fracture Mechanics 4, 77–92. 
    https://doi.org/10.1016/0013-7944(72)90078-1

    Huang, X., Moan, T., Cui, W., 2008. An engineering model of fatigue 
    crack growth under variable amplitude loading. 
    International Journal of Fatigue 30, 2–10. 
    https://doi.org/10.1016/j.ijfatigue.2007.03.004

    """

    C: float
    m: float
    delta_K_th: float
    K_c : float | None = None

    def crack_growth_rate(self, inp: CrackGrowthInput) -> float:
        if inp.delta_K <= self.delta_K_th:
            return 0.0
        if (self.K_c is not None) and (inp.K_max >= self.K_c):
            return float("inf")
        return self.C * (inp.delta_K**self.m - self.delta_K_th**self.m)
    

@dataclass(frozen=True)
class WalkerLaw(CrackGrowthLaw):
    """Walker crack-growth law with stress-ratio correction.

    The Walker model extends the Paris law by introducing an explicit
    stress-ratio dependence through exponent ``gamma``:

        da/dN = C * [ΔK / (1 - R)**(1 - gamma)]**m

    Growth is suppressed when ΔK falls at or below the optional threshold
    ``delta_K_th``.  This implementation assumes ``R < 1``, as required by
    the denominator term.

    Growth is infinite when K_max falls at or above fracture toughness
    ``K_c``.

    
    Arguments
    ---------
    C : float
        The intercept parameter governing growth in region II.
    m : float
        The slope parameter governing growth in region II.
    delta_K_th : Optional[float]
        The threshold for crack growth, cracks do not propagate
        below this stress intensity range.
    K_c : Optional[float]
        The fracture toughness of the material, the material fractures at and 
        above this stress intensity.
    """

    C: float
    m: float
    gamma: float
    delta_K_th: float = 0.0
    K_c: float | None = None

    def crack_growth_rate(self, inp: CrackGrowthInput) -> float:
        delta_K = inp.delta_K
        if delta_K <= self.delta_K_th:
            return 0.0
        if (self.K_c is not None) and (inp.K_max >= self.K_c):
            return float("inf")
        return self.C * (delta_K / (1 - inp.R) ** (1 - self.gamma)) ** self.m
