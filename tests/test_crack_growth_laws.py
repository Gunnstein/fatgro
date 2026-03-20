import math
import unittest

from lefm import CrackGrowthInput, ParisLaw, WalkerLaw


class TestCrackGrowthLaws(unittest.TestCase):
    def test_walker_reduces_to_paris_when_gamma_is_one(self) -> None:
        inp = CrackGrowthInput(
            delta_k=12.0,
            k_min=2.0,
            k_max=14.0,
            R=2.0 / 14.0,
        )

        paris = ParisLaw(C=1e-10, m=3.0, use_effective=False)
        walker = WalkerLaw(C=1e-10, m=3.0, gamma=1.0, use_effective=False)

        da_paris = paris.crack_growth_rate(inp)
        da_walker = walker.crack_growth_rate(inp)

        self.assertTrue(math.isclose(da_walker, da_paris, rel_tol=1e-12, abs_tol=0.0))


if __name__ == "__main__":
    unittest.main()
