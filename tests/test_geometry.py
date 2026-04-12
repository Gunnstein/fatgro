import inspect
import math
import unittest

from lefm import (
    CenterCrackFiniteWidthGeometry,
    InfinitePlateGeometry,
    SingleEdgeCrackTensionGeometry,
)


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

        from lefm.types import LoadCycle

        cycle = LoadCycle(stress_min=cycle_stress_min, stress_max=cycle_stress_max)
        inp = geom.crack_growth_input(crack_length, cycle)

        scale = geom.Y0 * math.sqrt(math.pi * crack_length)
        expected_k_min = scale * cycle_stress_min
        expected_k_max = scale * cycle_stress_max

        self.assertTrue(math.isclose(inp.K_min, expected_k_min, rel_tol=1e-12, abs_tol=0.0))
        self.assertTrue(math.isclose(inp.K_max, expected_k_max, rel_tol=1e-12, abs_tol=0.0))
        self.assertTrue(math.isclose(inp.delta_K, expected_k_max - expected_k_min, rel_tol=1e-12, abs_tol=0.0))
        self.assertTrue(math.isclose(inp.R, cycle_stress_min / cycle_stress_max, rel_tol=1e-12, abs_tol=0.0))
        self.assertIsNone(inp.delta_K_eff)
        self.assertIsNone(inp.K_op)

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


if __name__ == "__main__":
    unittest.main()
