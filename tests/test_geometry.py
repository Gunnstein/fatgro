import inspect
import math
import unittest
from dataclasses import dataclass

from fatgro import (
    CenterCrackFiniteWidthGeometry,
    InfinitePlateGeometry,
    LoadCycle,
    ParisLaw,
    SingleEdgeCrackTensionGeometry,
    WalkerLaw,
    simulate_crack_growth,
)


@dataclass(frozen=True)
class ResidualStressGeometry(InfinitePlateGeometry):
    """Infinite plate with a uniform residual stress, i.e. K has an offset."""

    s_res: float = 0.0

    def stress_intensity(self, sigma: float, crack_length: float) -> float:
        return super().stress_intensity(sigma + self.s_res, crack_length)


class TestGeometry(unittest.TestCase):
    def test_infinite_plate_stress_intensity(self) -> None:
        geom = InfinitePlateGeometry(Y0=1.12)
        sigma = 100.0
        crack_length = 1.0e-3

        expected = 1.12 * sigma * math.sqrt(math.pi * crack_length)
        actual = geom.stress_intensity(sigma, crack_length)

        self.assertTrue(math.isclose(actual, expected, rel_tol=1e-12, abs_tol=0.0))

    def test_center_crack_finite_width_stress_intensity(self) -> None:
        geom = CenterCrackFiniteWidthGeometry(W=0.02)
        sigma = 120.0
        crack_length = 4.0e-3

        x = 2.0 * crack_length / geom.W
        expected_y = (1.0 - 0.5 * x + 0.326 * x**2) / math.sqrt(1.0 - x)
        expected = expected_y * sigma * math.sqrt(math.pi * crack_length)
        actual = geom.stress_intensity(sigma, crack_length)

        self.assertTrue(math.isclose(actual, expected, rel_tol=1e-12, abs_tol=0.0))

    def test_single_edge_crack_tension_stress_intensity(self) -> None:
        geom = SingleEdgeCrackTensionGeometry(W=0.02)
        sigma = 90.0
        crack_length = 3.0e-3
        x = crack_length / geom.W

        expected_y = (
            1.112
            - 0.231 * x
            + 10.550 * x**2
            - 21.710 * x**3
            + 30.382 * x**4
        )
        expected = expected_y * sigma * math.sqrt(math.pi * crack_length)
        actual = geom.stress_intensity(sigma, crack_length)

        self.assertTrue(math.isclose(actual, expected, rel_tol=1e-12, abs_tol=0.0))

    def test_crack_growth_input_is_geometry_and_cycle_only(self) -> None:
        geom = InfinitePlateGeometry(Y0=1.12)
        cycle_stress_min = 10.0
        cycle_stress_max = 100.0
        crack_length = 1.0e-3

        signature = inspect.signature(geom.crack_growth_input)
        self.assertEqual(list(signature.parameters), ["crack_length", "cycle"])

        from fatgro.types import LoadCycle

        cycle = LoadCycle(stress_min=cycle_stress_min, stress_max=cycle_stress_max)
        inp = geom.crack_growth_input(crack_length, cycle)

        scale = geom.Y0 * math.sqrt(math.pi * crack_length)
        expected_k_min = scale * cycle_stress_min
        expected_k_max = scale * cycle_stress_max

        self.assertTrue(math.isclose(inp.K_min, expected_k_min, rel_tol=1e-12, abs_tol=0.0))
        self.assertTrue(math.isclose(inp.K_max, expected_k_max, rel_tol=1e-12, abs_tol=0.0))
        self.assertTrue(math.isclose(inp.delta_K, expected_k_max - expected_k_min, rel_tol=1e-12, abs_tol=0.0))
        self.assertTrue(math.isclose(inp.R, cycle_stress_min / cycle_stress_max, rel_tol=1e-12, abs_tol=0.0))

    def test_critical_crack_length_infinite_plate(self) -> None:
        geom = InfinitePlateGeometry(Y0=1.12)
        sigma_max = 100.0
        K_c = 30.0

        expected = (K_c / (geom.Y0 * sigma_max)) ** 2 / math.pi
        actual = geom.critical_crack_length(
            sigma_max=sigma_max,
            K_c=K_c,
            crack_length_min=1e-6,
            crack_length_max=1.0,
            num_samples=2000,
            tol=1e-12,
            max_iter=200,
        )

        self.assertIsNotNone(actual)
        assert actual is not None
        self.assertTrue(math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-8))

    def test_crack_growth_input_with_residual_stress(self) -> None:
        # 1.12 * sqrt(pi * 0.005) = 0.1403712, times -50, 50 and 100 MPa.
        geom = ResidualStressGeometry(Y0=1.12, s_res=-100.0)
        inp = geom.crack_growth_input(0.005, LoadCycle(stress_min=50.0, stress_max=150.0))

        self.assertAlmostEqual(inp.R, -1.0, places=12)
        self.assertAlmostEqual(inp.K_min, -7.01856, places=5)
        self.assertAlmostEqual(inp.K_max, 7.01856, places=5)
        self.assertAlmostEqual(inp.delta_K, 14.03712, places=5)

        # 6.9e-12 * (14.03712 / sqrt(2))**3
        rate = WalkerLaw(C=6.9e-12, m=3.0, gamma=0.5).crack_growth_rate(inp)
        self.assertAlmostEqual(rate * 1e9, 6.7474, places=3)

    def test_overridden_stress_intensity_without_offset_equals_fast_path(self) -> None:
        for stress_min, stress_max in ((50.0, 150.0), (-60.0, 90.0), (-90.0, -30.0), (-50.0, 0.0)):
            cycle = LoadCycle(stress_min=stress_min, stress_max=stress_max)
            expected = InfinitePlateGeometry(Y0=1.12).crack_growth_input(0.005, cycle)
            actual = ResidualStressGeometry(Y0=1.12).crack_growth_input(0.005, cycle)

            with self.subTest(cycle=cycle):
                self.assertAlmostEqual(actual.delta_K, expected.delta_K, places=10)
                self.assertAlmostEqual(actual.K_min, expected.K_min, places=10)
                self.assertAlmostEqual(actual.K_max, expected.K_max, places=10)
                if stress_max == 0.0:
                    self.assertTrue(math.isnan(actual.R) and math.isnan(expected.R))
                else:
                    self.assertAlmostEqual(actual.R, expected.R, places=12)

    def test_fracture_uses_K_max_with_residual_stress(self) -> None:
        law = ParisLaw(C=1.0e-9, m=3.0)
        history = [LoadCycle(stress_min=50.0, stress_max=150.0)] * 1000

        # Tensile residual stress: K_max = 0.1403712 * 250 = 35.1 > K_c.
        result = simulate_crack_growth(
            ResidualStressGeometry(Y0=1.12, s_res=100.0),
            law,
            history,
            initial_crack_length=0.005,
            K_c=30.0,
        )
        self.assertEqual(result.fracture_index, 0)

        # Compressive residual stress: K_max = 7.02 < K_c, and the crack grows to
        # a_c = (7.5 / (1.12 * 50))**2 / pi = 5.71 mm before fracture.
        result = simulate_crack_growth(
            ResidualStressGeometry(Y0=1.12, s_res=-100.0),
            law,
            history,
            initial_crack_length=0.005,
            K_c=7.5,
        )
        self.assertTrue(result.terminated_by_fracture)
        self.assertGreater(len(result.steps), 0)
        a_c = (7.5 / (1.12 * 50.0)) ** 2 / math.pi
        self.assertLess(result.crack_lengths[-1], a_c)
        self.assertGreaterEqual(result.final_crack_length, a_c)


if __name__ == "__main__":
    unittest.main()
