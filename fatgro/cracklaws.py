"""Fatigue crack-growth rate laws (da/dN models).

Each law subclasses :class:`CrackGrowthLaw` and implements
:meth:`~CrackGrowthLaw.crack_growth_rate`, which accepts a
:class:`~fatgro.types.CrackGrowthInput` and returns the incremental crack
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
from dataclasses import dataclass, field
import math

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
    ``K_c``. There is no growth when K_max <= 0.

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
        if inp.delta_K <= self.delta_K_th or inp.K_max <= 0.0:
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
    ``K_c``. There is no growth when K_max <= 0.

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
        if inp.delta_K <= self.delta_K_th or inp.K_max <= 0.0:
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
    ``K_c``. There is no growth when K_max <= 0.

    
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
        if delta_K <= self.delta_K_th or inp.K_max <= 0.0:
            return 0.0
        if (self.K_c is not None) and (inp.K_max >= self.K_c):
            return float("inf")
        return self.C * (delta_K / (1 - inp.R) ** (1 - self.gamma)) ** self.m


@dataclass(frozen=True)
class FormanLaw(CrackGrowthLaw):
    """Forman crack-growth law with stress-ratio and fracture-toughness effects.

    The Forman law extends the Paris law to include the effect of the stress
    ratio and the accelerating growth as K_max approaches the fracture
    toughness (region III):

        da/dN = C * ΔK**m / ((1 - R) * K_c - ΔK)

    The denominator equals (1 - R) * (K_c - K_max). Note that C therefore has
    other units, and another magnitude, than in the Paris law.

    Growth is suppressed when ΔK falls at or below the optional threshold
    ``delta_K_th``.

    Growth is infinite when K_max falls at or above fracture toughness
    ``K_c``. There is no growth when K_max <= 0.

    Arguments
    ---------
    C : float
        The intercept parameter governing growth.
    m : float
        The slope parameter governing growth.
    K_c : float
        The fracture toughness of the material, the material fractures at and
        above this stress intensity.
    delta_K_th : Optional[float]
        The threshold for crack growth, cracks do not propagate
        below this stress intensity range.

    References
    ----------
    Forman, R.G., Kearney, V.E., Engle, R.M., 1967. Numerical Analysis of
    Crack Propagation in Cyclic-Loaded Structures.
    J. Basic Eng 89, 459–463. https://doi.org/10.1115/1.3609637
    """

    C: float
    m: float
    K_c: float = field()  # required, overrides the default in the base class
    delta_K_th: float = 0.0

    def crack_growth_rate(self, inp: CrackGrowthInput) -> float:
        delta_K = inp.delta_K
        if delta_K <= self.delta_K_th or inp.K_max <= 0.0:
            return 0.0
        if inp.K_max >= self.K_c:
            return float("inf")
        return self.C * delta_K**self.m / ((1 - inp.R) * self.K_c - delta_K)


@dataclass(frozen=True)
class NasgroLaw(CrackGrowthLaw):
    """NASGRO (Forman-Newman-de Koning, Forman-Mettu) crack-growth law.

    The law covers all three regions of crack growth and accounts for the
    stress ratio through plasticity induced crack closure:

        da/dN = C * [(1 - f) / (1 - R) * ΔK]**n
                * (1 - ΔK_th / ΔK)**p / (1 - K_max / K_c)**q

    where f = K_op / K_max is Newman's crack opening function

        f = max(R, A0 + A1*R + A2*R**2 + A3*R**3)    R >= 0
        f = A0 + A1*R                                R < 0

        A0 = (0.825 - 0.34*alpha + 0.05*alpha**2)
             * cos(pi/2 * S_max/sigma_0)**(1/alpha)
        A1 = (0.415 - 0.071*alpha) * S_max/sigma_0
        A2 = 1 - A0 - A1 - A3
        A3 = 2*A0 + A1 - 1

    and the threshold depends on the stress ratio, as in NASGRO 3.0 when the
    coefficients C_th are given,

        ΔK_th = ΔK_0 / [(1 - f) / ((1 - A0) * (1 - R))]**(1 + C_th*R)

    and otherwise as in the earlier versions,

        ΔK_th = ΔK_0 * 4/pi * arctan(1 - R)

    The threshold is constant for R > ``R_cl``. The NASGRO 3.0 threshold is also
    constant below the negative R at which it reaches its maximum. Material
    parameters should be used with the threshold they were fitted with.

    Growth is suppressed when ΔK falls at or below ΔK_th, or K_max <= 0, and is
    infinite when K_max falls at or above fracture toughness ``K_c``.

    The Forman law (:class:`FormanLaw`) is not a special case, since its stress
    ratio dependence differs also for p=0 and q=1.

    Arguments
    ---------
    C : float
        The intercept parameter governing growth in region II.
    n : float
        The slope parameter governing growth in region II.
    p : float
        Shaping exponent of the threshold (region I).
    q : float
        Shaping exponent of the instability (region III).
    delta_K_0 : float
        The threshold stress intensity range at R=0.
    K_c : float
        The fracture toughness for the relevant thickness and crack type.
    alpha : float
        Constraint factor, from 1 for plane stress to 3 for plane strain. Crack
        closure is bypassed with alpha=5.845 and S_max_ratio=1, which gives f=R
        for R >= 0 and f=0 for R < 0.
    S_max_ratio : float
        Ratio S_max/sigma_0 of maximum applied stress to flow stress. It is
        treated as a constant fitted to the material, not updated with the load.
    C_th_plus, C_th_minus : Optional[float]
        Coefficient C_th of the NASGRO 3.0 threshold for R >= 0 and R < 0,
        respectively. Either both or none must be given.
    R_cl : Optional[float]
        Stress ratio above which the threshold is constant, typically 0.7.

    Notes
    -----
    The reference gives f for R >= -2, it is here taken as constant below.

    The effect of short cracks on the threshold in NASGRO, a factor
    sqrt(a / (a + 0.0381 mm)), is not included.

    For surface and corner cracks NASGRO multiplies K by the factor
    0.9 + 0.2*R**2 - 0.1*R**4 (0.9 for R <= 0) where the crack front meets a free
    surface. The factor is not included here, and must be applied to K.

    Parameters for Ti-6Al-4V from the reference (ksi, inch): C=0.242e-8,
    n=3.007, p=0.25, q=0.75, delta_K_0=3.5, alpha=2.0, S_max_ratio=0.3 and
    K_c=75 for part-through cracks. These apply to the arctan threshold.

    References
    ----------
    Forman, R.G., Shivakumar, V., Mettu, S.R., Newman, J.C., 2002. Fatigue Crack
    Growth Computer Program NASGRO Version 3.0, Reference Manual. JSC-22267B,
    NASA Johnson Space Center.

    Forman, R.G., Mettu, S.R., 1990. Behavior of Surface and Corner Cracks
    Subjected to Tensile and Bending Loads in Ti-6Al-4V Alloy.
    NASA Technical Memorandum 102165.

    Newman, J.C., 1984. A crack opening stress equation for fatigue crack
    growth. International Journal of Fracture 24, R131–R135.
    """

    C: float
    n: float
    p: float
    q: float
    delta_K_0: float
    K_c: float = field()  # required, overrides the default in the base class
    alpha: float
    S_max_ratio: float = 0.3
    C_th_plus: float | None = None
    C_th_minus: float | None = None
    R_cl: float | None = None

    def __post_init__(self) -> None:
        if not self._closure_bypassed:
            if not 1.0 <= self.alpha <= 3.0:
                raise ValueError("alpha must be between 1 and 3.")
            if not 0.0 <= self.S_max_ratio < 1.0:
                raise ValueError("S_max_ratio must satisfy 0 <= S_max_ratio < 1.")
        if (self.C_th_plus is None) != (self.C_th_minus is None):
            raise ValueError("Provide both C_th_plus and C_th_minus, or none of them.")
        if self.R_cl is not None and not 0.0 <= self.R_cl < 1.0:
            raise ValueError("R_cl must satisfy 0 <= R_cl < 1.")
        object.__setattr__(self, "_R_p", self._find_R_p())

    @property
    def _closure_bypassed(self) -> bool:
        return self.alpha == 5.845 and self.S_max_ratio == 1.0

    def _A0_A1(self) -> tuple[float, float]:
        if self._closure_bypassed:
            return 0.0, 0.0
        alpha, s = self.alpha, self.S_max_ratio
        A0 = (0.825 - 0.34 * alpha + 0.05 * alpha**2) * math.cos(
            0.5 * math.pi * s
        ) ** (1.0 / alpha)
        return A0, (0.415 - 0.071 * alpha) * s

    def _find_R_p(self) -> float:
        """Return the R in [-2, 0] where the NASGRO 3.0 threshold is largest."""
        if self.C_th_minus is None:
            return -math.inf
        A0, A1 = self._A0_A1()

        def slope(R: float) -> float:  # d(ln threshold)/dR
            ratio = (1.0 - A0) * (1.0 - R) / (1.0 - A0 - A1 * R)
            return self.C_th_minus * math.log(ratio) + (1.0 + self.C_th_minus * R) * (
                A1 / (1.0 - A0 - A1 * R) - 1.0 / (1.0 - R)
            )

        low, high = -2.0, 0.0
        if slope(low) <= 0.0:
            return low
        for _ in range(50):
            mid = 0.5 * (low + high)
            if slope(mid) > 0.0:
                low = mid
            else:
                high = mid
        return high

    def crack_opening_ratio(self, R: float) -> float:
        """Return the crack opening function f = K_op / K_max."""
        A0, A1 = self._A0_A1()
        if R < 0.0:
            return A0 + A1 * max(R, -2.0)
        A3 = 2.0 * A0 + A1 - 1.0
        A2 = 1.0 - A0 - A1 - A3
        return max(R, A0 + A1 * R + A2 * R**2 + A3 * R**3)

    def threshold(self, R: float) -> float:
        """Return the threshold stress intensity range at stress ratio R."""
        if self.R_cl is not None:
            R = min(R, self.R_cl)
        if self.C_th_plus is None:
            return self.delta_K_0 * 4.0 / math.pi * math.atan(1.0 - R)
        if R >= 1.0:
            raise ValueError("The threshold is undefined for R >= 1 without R_cl.")
        R = max(R, self._R_p)
        C_th = self.C_th_plus if R >= 0.0 else self.C_th_minus
        closure = (1.0 - self.crack_opening_ratio(R)) / (1.0 - R)
        return self.delta_K_0 * ((1.0 - self._A0_A1()[0]) / closure) ** (1.0 + C_th * R)

    def crack_growth_rate(self, inp: CrackGrowthInput) -> float:
        delta_K, K_max, R = inp.delta_K, inp.K_max, inp.R
        if delta_K <= 0.0 or K_max <= 0.0:
            return 0.0
        delta_K_th = self.threshold(R)
        if delta_K <= delta_K_th:
            return 0.0
        if K_max >= self.K_c:
            return float("inf")
        delta_K_eff = (1.0 - self.crack_opening_ratio(R)) / (1.0 - R) * delta_K
        return (
            self.C
            * delta_K_eff**self.n
            * (1.0 - delta_K_th / delta_K) ** self.p
            / (1.0 - K_max / self.K_c) ** self.q
        )
