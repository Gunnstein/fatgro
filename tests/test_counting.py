import unittest
import numpy as np

from lefm import ClosedLoadCycle, LoadHistory, VirtualLoadCycle, anthes_modified_rainflow_count


class TestAnthesCounting(unittest.TestCase):
    def test_returns_load_history_container(self) -> None:
        cycles = anthes_modified_rainflow_count([0.0, 4.0, 1.0, 5.0, 0.0])

        self.assertIsInstance(cycles, LoadHistory)

    def test_returns_virtual_and_closed_cycles(self) -> None:
        cycles = anthes_modified_rainflow_count([0.0, 4.0, 1.0, 5.0, 0.0])

        self.assertTrue(any(isinstance(c, VirtualLoadCycle) for c in cycles))
        self.assertTrue(any(isinstance(c, ClosedLoadCycle) for c in cycles))

    def test_virtual_extension_has_correction_loop(self) -> None:
        cycles = anthes_modified_rainflow_count([0.0, 3.0, 1.0, 5.0])
        virtual_cycles = [c for c in cycles if isinstance(c, VirtualLoadCycle)]

        self.assertGreaterEqual(len(virtual_cycles), 2)
        first = virtual_cycles[0]
        extended = virtual_cycles[-1]
        # Both originate from the same valley reversal — shared valley_index
        # is what triggers the DD_new - DD_old correction in simulation.
        self.assertIsNotNone(extended.valley_index)
        self.assertEqual(extended.valley_index, first.valley_index)

    def test_valley_and_peak_indices_are_assigned(self) -> None:
        cycles = anthes_modified_rainflow_count([0.0, 4.0, 1.0, 5.0, 0.0])
        anthes_cycles = [c for c in cycles if isinstance(c, (VirtualLoadCycle, ClosedLoadCycle))]

        self.assertTrue(all(c.valley_index is not None for c in anthes_cycles))
        self.assertTrue(all(c.peak_index is not None for c in anthes_cycles))
        self.assertTrue(all(c.valley_index >= 0 for c in anthes_cycles))  # type: ignore[operator]

    def test_load_history_exposes_convenience_arrays(self) -> None:
        cycles = anthes_modified_rainflow_count([0.0, 4.0, 1.0, 5.0, 0.0])

        self.assertEqual(cycles.ranges.shape[0], len(cycles))
        self.assertEqual(cycles.means.shape[0], len(cycles))
        self.assertEqual(cycles.amplitudes.shape[0], len(cycles))
        self.assertEqual(cycles.min_stresses.shape[0], len(cycles))
        self.assertEqual(cycles.max_stresses.shape[0], len(cycles))
        self.assertEqual(cycles.Rs.shape[0], len(cycles))
        self.assertTrue(np.all(cycles.ranges >= 0.0))


if __name__ == "__main__":
    unittest.main()
