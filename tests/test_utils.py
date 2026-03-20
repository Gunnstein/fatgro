import math
import unittest

from lefm import find_roots


class TestFindRoots(unittest.TestCase):
    def test_finds_expected_roots_for_quadratic(self) -> None:
        roots = find_roots(lambda x: x**2 - 1.0, -2.0, 2.0)

        self.assertEqual(len(roots), 2)
        self.assertTrue(math.isclose(roots[0], -1.0, rel_tol=0.0, abs_tol=1e-6))
        self.assertTrue(math.isclose(roots[1], 1.0, rel_tol=0.0, abs_tol=1e-6))


if __name__ == "__main__":
    unittest.main()
