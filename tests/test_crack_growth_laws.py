import math
import unittest

from lefm import ParisLaw, WalkerLaw
from lefm.types import CrackGrowthInput


class TestCrackGrowthLaws(unittest.TestCase):
    def test_walker_reduces_to_paris_when_gamma_is_one(self) -> None:
        inp = CrackGrowthInput(
            delta_K=12.0,
            K_min=2.0,
            K_max=14.0,
            R=2.0 / 14.0,
        )

        paris = ParisLaw(C=1e-10, m=3.0, use_effective=False)
        walker = WalkerLaw(C=1e-10, m=3.0, gamma=1.0, use_effective=False)

        da_paris = paris.crack_growth_rate(inp)
        da_walker = walker.crack_growth_rate(inp)

        self.assertTrue(math.isclose(da_walker, da_paris, rel_tol=1e-12, abs_tol=0.0))

    def test_fracture_cap_check_is_shared_by_base_class(self) -> None:
        inp = CrackGrowthInput(
            delta_K=12.0,
            K_min=2.0,
            K_max=14.0,
            R=2.0 / 14.0,
        )

        paris = ParisLaw(C=1e-10, m=3.0, K_max_fracture=13.0, use_effective=False)
        walker = WalkerLaw(
            C=1e-10,
            m=3.0,
            gamma=0.8,
            K_max_fracture=13.0,
            use_effective=False,
        )

        with self.assertRaises(RuntimeError):
            paris.crack_growth_rate(inp)

        with self.assertRaises(RuntimeError):
            walker.crack_growth_rate(inp)


if __name__ == "__main__":
    unittest.main()
