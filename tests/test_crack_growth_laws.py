import math
import unittest
from dataclasses import replace

from fatgro import FormanLaw, KlesnilLukasLaw, NasgroLaw, ParisLaw, WalkerLaw
from fatgro.types import CrackGrowthInput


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

    def test_no_growth_when_K_max_is_not_positive(self) -> None:
        nasgro = NasgroLaw(
            C=1e-10, n=3.0, p=0.5, q=0.5, delta_K_0=2.0, K_c=100.0, alpha=2.5
        )
        laws = (
            ParisLaw(C=1e-10, m=3.0),
            KlesnilLukasLaw(C=1e-10, m=3.0, delta_K_th=2.0),
            WalkerLaw(C=1e-10, m=3.0, gamma=0.0),
            WalkerLaw(C=1e-10, m=3.0, gamma=0.5),
            WalkerLaw(C=1e-10, m=3.0, gamma=1.0),
            FormanLaw(C=1e-8, m=3.0, K_c=100.0),
            nasgro,
            replace(nasgro, C_th_plus=1.5, C_th_minus=0.0),
        )
        for law in laws:
            for K_max in (-7.0, 0.0):
                inp = CrackGrowthInput.from_Kmax_and_Kmin(K_max, K_max - 14.0)
                with self.subTest(law=law, K_max=K_max):
                    rate = law.crack_growth_rate(inp)
                    self.assertIsInstance(rate, float)
                    self.assertEqual(rate, 0.0)

    def test_forman_requires_K_c(self) -> None:
        with self.assertRaises(TypeError):
            FormanLaw(C=1e-8, m=3.0)

    def test_forman_compressive_cycle(self) -> None:
        law = FormanLaw(C=1e-8, m=3.0, K_c=100.0)
        for R in (2.0, math.nan):  # K_max < 0 and K_max = 0
            self.assertEqual(law.crack_growth_rate(CrackGrowthInput(delta_K=10.0, R=R)), 0.0)

    def test_forman_rate(self) -> None:
        law = FormanLaw(C=1e-8, m=3.0, K_c=100.0)
        # (1 - 0.5) * 100 - 10 = 40
        rate = law.crack_growth_rate(CrackGrowthInput(delta_K=10.0, R=0.5))
        self.assertAlmostEqual(rate / (1e-8 * 1e3 / 40.0), 1.0)

    def test_forman_rate_increases_with_stress_ratio(self) -> None:
        law = FormanLaw(C=1e-8, m=3.0, K_c=100.0)
        rates = [
            law.crack_growth_rate(CrackGrowthInput(delta_K=10.0, R=R))
            for R in (-1.0, 0.0, 0.5, 0.8)
        ]
        self.assertEqual(rates, sorted(rates))

    def test_forman_threshold_and_fracture(self) -> None:
        law = FormanLaw(C=1e-8, m=3.0, K_c=100.0, delta_K_th=5.0)
        self.assertEqual(law.crack_growth_rate(CrackGrowthInput(delta_K=5.0, R=0.0)), 0.0)
        for delta_K in (100.0, 120.0):  # K_max at and above K_c
            rate = law.crack_growth_rate(CrackGrowthInput(delta_K=delta_K, R=0.0))
            self.assertEqual(rate, math.inf)


class TestNasgroLaw(unittest.TestCase):
    # Ti-6Al-4V, Table 10 in Forman and Mettu (1990), ksi and inch.
    law = NasgroLaw(
        C=0.242e-8, n=3.007, p=0.25, q=0.75, delta_K_0=3.5, K_c=75.0, alpha=2.0,
        S_max_ratio=0.3,
    )

    def test_crack_opening_ratio(self) -> None:
        # A0 = 0.345 * sqrt(cos(0.15 pi)), A1 = 0.0819
        A0 = 0.345 * math.sqrt(math.cos(0.15 * math.pi))
        self.assertAlmostEqual(self.law.crack_opening_ratio(0.0), A0)
        self.assertAlmostEqual(self.law.crack_opening_ratio(-1.0), A0 - 0.0819)
        self.assertAlmostEqual(self.law.crack_opening_ratio(0.9), 0.9, places=2)
        for R in (0.0, 0.3, 0.7, 0.99):
            self.assertGreaterEqual(self.law.crack_opening_ratio(R), R)
        self.assertEqual(
            self.law.crack_opening_ratio(-2.0), self.law.crack_opening_ratio(-10.0)
        )

    def test_threshold(self) -> None:
        self.assertAlmostEqual(self.law.threshold(0.0), 3.5)
        self.assertLess(self.law.threshold(0.5), 3.5)
        self.assertGreater(self.law.threshold(-1.0), 3.5)

    def test_rate(self) -> None:
        f = 0.345 * math.sqrt(math.cos(0.15 * math.pi))
        expected = (
            0.242e-8 * ((1 - f) * 20.0) ** 3.007
            * (1 - 3.5 / 20.0) ** 0.25 / (1 - 20.0 / 75.0) ** 0.75
        )
        rate = self.law.crack_growth_rate(CrackGrowthInput(delta_K=20.0, R=0.0))
        self.assertAlmostEqual(rate / expected, 1.0)

    def test_limits(self) -> None:
        def rate(delta_K, R):
            return self.law.crack_growth_rate(CrackGrowthInput(delta_K=delta_K, R=R))

        self.assertEqual(rate(3.4, 0.0), 0.0)
        self.assertEqual(rate(75.0, 0.0), math.inf)
        self.assertEqual(rate(50.0, 2.0), 0.0)  # fully compressive, K_max < 0
        self.assertEqual(rate(50.0, math.nan), 0.0)  # K_max = 0
        rates = [rate(10.0, R) for R in (-3.0, -1.0, 0.0, 0.3, 0.7)]
        self.assertEqual(rates, sorted(rates))

    def test_rejects_invalid_constraint_factor(self) -> None:
        with self.assertRaises(ValueError):
            NasgroLaw(C=1e-9, n=3.0, p=0.5, q=0.5, delta_K_0=3.0, K_c=50.0, alpha=0.5)

    def test_published_growth_curves(self) -> None:
        """Fig. 1a in the NASGRO 3.0 manual, BT14 titanium, ksi and inch.

        All parameters are given in the figure, except C_th_minus which has no
        effect here. The delta_K at each rate is read from the figure.
        """
        law = NasgroLaw(
            C=0.132e-8, n=2.95, p=0.5, q=0.5, delta_K_0=5.0, K_c=60.0, alpha=2.5,
            S_max_ratio=0.3, C_th_plus=1.506, C_th_minus=0.0, R_cl=0.7,
        )
        for R, log_rate, published in (
            (0.7, -8.8, 2.61), (0.1, -8.8, 4.56), (0.4, -8.3, 3.42),
            (0.7, -6.0, 8.92), (0.4, -6.0, 10.29), (0.1, -6.0, 12.41),
            (0.7, -5.0, 15.31), (0.4, -5.0, 19.91), (0.1, -3.0, 53.43),
        ):
            low, high = law.threshold(R), (1.0 - R) * law.K_c
            for _ in range(60):
                mid = 0.5 * (low + high)
                rate = law.crack_growth_rate(CrackGrowthInput(delta_K=mid, R=R))
                low, high = (mid, high) if rate < 10.0**log_rate else (low, mid)
            self.assertLess(abs(low / published - 1.0), 0.02)

    def test_published_threshold(self) -> None:
        """Fig. 4 in the NASGRO 3.0 manual, 2219-T6 aluminum, ksi and inch.

        The text gives alpha=2.0, but the plotted curve is that of alpha=1.5.
        """
        law = NasgroLaw(
            C=1e-9, n=3.0, p=0.5, q=0.5, delta_K_0=3.1, K_c=50.0, alpha=1.5,
            S_max_ratio=0.3, C_th_plus=2.8, C_th_minus=0.4, R_cl=0.62,
        )
        for R, published in (
            (-2.0, 4.32), (-1.0, 4.32), (-0.5, 4.04), (0.0, 3.1), (0.1, 2.78),
            (0.3, 2.07), (0.5, 1.45), (0.62, 1.12), (0.95, 1.12),
        ):
            self.assertLess(abs(law.threshold(R) / published - 1.0), 0.02)

    def test_arctan_threshold_with_cutoff(self) -> None:
        law = replace(self.law, R_cl=0.7)
        self.assertEqual(law.threshold(0.5), self.law.threshold(0.5))
        self.assertEqual(law.threshold(0.9), self.law.threshold(0.7))

    def test_closure_bypass(self) -> None:
        law = NasgroLaw(
            C=1e-9, n=3.0, p=0.0, q=0.0, delta_K_0=0.0, K_c=1e9, alpha=5.845,
            S_max_ratio=1.0,
        )
        for R, delta_K_eff in ((0.5, 10.0), (0.0, 10.0), (-1.0, 5.0)):
            rate = law.crack_growth_rate(CrackGrowthInput(delta_K=10.0, R=R))
            self.assertAlmostEqual(rate / (1e-9 * delta_K_eff**3), 1.0)

    def test_requires_both_threshold_coefficients(self) -> None:
        with self.assertRaises(ValueError):
            replace(self.law, C_th_plus=1.5)


if __name__ == "__main__":
    unittest.main()
