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

    def test_critical_crack_length_infinite_plate(self) -> None:
        geom = InfinitePlateGeometry(Y0=1.12)
        sigma_max = 100.0
        Kc = 30.0

        expected = (Kc / (geom.Y0 * sigma_max)) ** 2 / math.pi
        actual = geom.critical_crack_length(
            sigma_max=sigma_max,
            Kc=Kc,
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
