import unittest

from lefm import LoadHistory, find_rainflow_loadcycles


class TestFatpackCounting(unittest.TestCase):
    def test_returns_load_history_container(self) -> None:
        cycles = find_rainflow_loadcycles([0.0, 4.0, 1.0, 5.0, 0.0])
        self.assertIsInstance(cycles, LoadHistory)

    def test_cycle_ranges_non_negative(self) -> None:
        cycles = find_rainflow_loadcycles([0.0, 4.0, 1.0, 5.0, 0.0])
        self.assertTrue(all(c.range >= 0.0 for c in cycles))

    def test_rejects_short_history(self) -> None:
        with self.assertRaises(ValueError):
            _ = find_rainflow_loadcycles([1.0])


if __name__ == "__main__":
    unittest.main()
