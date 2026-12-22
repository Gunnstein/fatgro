import math
import unittest
import numpy as np

from fatgro import LoadHistory, baseline_overload_history, constant_amplitude_history, find_roots


class TestFindRoots(unittest.TestCase):
    def test_finds_expected_roots_for_quadratic(self) -> None:
        roots = find_roots(lambda x: x**2 - 1.0, -2.0, 2.0)

        self.assertEqual(len(roots), 2)
        self.assertTrue(math.isclose(roots[0], -1.0, rel_tol=0.0, abs_tol=1e-6))
        self.assertTrue(math.isclose(roots[1], 1.0, rel_tol=0.0, abs_tol=1e-6))


class TestLoadHistoryHelpers(unittest.TestCase):
    def test_constant_amplitude_returns_load_history(self) -> None:
        history = constant_amplitude_history(stress_min=10.0, stress_max=100.0, n_cycles=3)

        self.assertIsInstance(history, LoadHistory)
        self.assertEqual(len(history), 3)
        self.assertTrue(np.allclose(history.ranges, np.asarray([90.0, 90.0, 90.0])))

    def test_baseline_overload_returns_load_history(self) -> None:
        history = baseline_overload_history(
            stress_min=10.0,
            stress_max=100.0,
            n_pre=2,
            overload_stress_max=150.0,
            n_post=2,
        )

        self.assertIsInstance(history, LoadHistory)
        self.assertEqual(len(history), 5)
        self.assertEqual(float(history.max_stresses[2]), 150.0)


if __name__ == "__main__":
    unittest.main()
