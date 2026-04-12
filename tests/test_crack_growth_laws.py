import math
import unittest

from lefm import ParisLaw, WalkerLaw
from lefm.types import CrackGrowthInput


class TestCrackGrowthLaws(unittest.TestCase):
    def test_walker_reduces_to_paris_when_gamma_is_one(self) -> None:
        inp = CrackGrowthInput(
            delta_K=12.0,
            R=2.0 / 14.0,
        )

        paris = ParisLaw(C=1e-10, m=3.0)
        walker = WalkerLaw(C=1e-10, m=3.0, gamma=1.0)

        da_paris = paris.crack_growth_rate(inp)
        da_walker = walker.crack_growth_rate(inp)

        self.assertTrue(math.isclose(da_walker, da_paris, rel_tol=1e-12, abs_tol=0.0))

    def test_law_level_K_c_does_not_raise(self) -> None:
        inp = CrackGrowthInput(
            delta_K=12.0,
            R=2.0 / 14.0,
        )

        paris = ParisLaw(C=1e-10, m=3.0, K_c=13.0)
        walker = WalkerLaw(
            C=1e-10,
            m=3.0,
            gamma=0.8,
            K_c=13.0,
        )

        self.assertGreater(paris.crack_growth_rate(inp), 0.0)
        self.assertGreater(walker.crack_growth_rate(inp), 0.0)

if __name__ == "__main__":
    unittest.main()
