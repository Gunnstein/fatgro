import unittest

import numpy as np

from fatgro import (
    CenterCrackFiniteWidthGeometry,
    HuangMoanModel,
    KlesnilLukasLaw,
    LoadCycle,
    LoadHistory,
    find_peak_valley_loadcycles,
    find_rainflow_loadcycles,
    simulate_crack_growth,
)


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

    def test_preserve_order_returns_same_cycles(self) -> None:
        rng = np.random.default_rng(1)
        for _ in range(20):
            signal = rng.normal(size=500) * 100.0
            closing = find_rainflow_loadcycles(signal)
            ordered = find_rainflow_loadcycles(signal, preserve_order=True)
            self.assertEqual(len(closing), len(ordered))
            key = lambda c: (c.stress_max, c.stress_min)
            np.testing.assert_allclose(
                sorted(map(key, closing)), sorted(map(key, ordered)), atol=1e-9
            )

    def test_preserve_order_sorts_by_peak(self) -> None:
        peaks = [50.0, 100.0, 80.0, 60.0, 90.0, 70.0]
        valleys = [10.0, 30.0, 5.0, 20.0, 15.0, 0.0]
        signal = [0.0] + [v for pair in zip(peaks, valleys) for v in pair]
        cycles = find_rainflow_loadcycles(signal, preserve_order=True)
        np.testing.assert_allclose([c.stress_max for c in cycles], peaks, atol=0.01)

    def test_preserve_order_places_shared_end_peak_last(self) -> None:
        signal = [100.0, 0.0, 60.0, 30.0, 100.0]
        cycles = find_rainflow_loadcycles(signal, preserve_order=True)
        np.testing.assert_allclose([c.stress_max for c in cycles], [60.0, 100.0], atol=0.01)

    def test_rejects_history_without_cycles(self) -> None:
        for preserve_order in (False, True):
            with self.assertRaises(ValueError):
                _ = find_rainflow_loadcycles([1.0, 1.0, 1.0], preserve_order=preserve_order)

    def test_min_range(self) -> None:
        signal = [0.0, 100.0, 60.0, 70.0, 0.0, 100.0, 0.0]
        for preserve_order in (False, True):
            cycles = find_rainflow_loadcycles(
                signal, preserve_order=preserve_order, min_range=20.0
            )
            np.testing.assert_allclose([c.range for c in cycles], [100.0, 100.0], atol=0.01)
        with self.assertRaises(ValueError):
            _ = find_rainflow_loadcycles(signal, min_range=-1.0)

    def test_overload_retardation_requires_order(self) -> None:
        base, count, position = [114.0, 11.4], 20_000, 2_000
        peaks_valleys = base * count
        peaks_valleys[2 * position] = 190.95
        signal = [11.4] + peaks_valleys

        def growth(cycles: list[LoadCycle]) -> float:
            return simulate_crack_growth(
                CenterCrackFiniteWidthGeometry(W=0.1),
                KlesnilLukasLaw(C=1.5e-11, m=2.8, delta_K_th=10.0),
                cycles,
                initial_crack_length=0.015,
                interaction_model=HuangMoanModel(350.0, 5e-3, 0.5, 0.3, 0.5),
            ).final_crack_length - 0.015

        sequential = [
            LoadCycle(signal[i + 1], signal[i]) for i in range(1, len(signal), 2)
        ]
        ordered = growth(find_rainflow_loadcycles(signal, preserve_order=True))
        self.assertAlmostEqual(ordered / growth(sequential), 1.0, places=2)
        self.assertGreater(growth(find_rainflow_loadcycles(signal)), 2.0 * ordered)


class TestPeakValley(unittest.TestCase):
    def check(self, cycles: LoadHistory, expected: list[tuple[float, float]]) -> None:
        self.assertIsInstance(cycles, LoadHistory)
        found = [(c.stress_max, c.stress_min) for c in cycles]
        np.testing.assert_allclose(found, expected, atol=0.01)

    def test_pairs_peak_with_following_valley(self) -> None:
        signal = [10.0, 100.0, -50.0, 200.0, 10.0, 100.0, 10.0]
        self.check(
            find_peak_valley_loadcycles(signal),
            [(100.0, -50.0), (200.0, 10.0), (100.0, 10.0)],
        )

    def test_min_range_restores_large_ranges(self) -> None:
        signal = [0.0, 100.0, 60.0, 70.0, 0.0, 100.0, 0.0]
        self.check(
            find_peak_valley_loadcycles(signal),
            [(100.0, 60.0), (70.0, 0.0), (100.0, 0.0)],
        )
        self.check(
            find_peak_valley_loadcycles(signal, min_range=20.0),
            [(100.0, 0.0), (100.0, 0.0)],
        )

    def test_rejects_invalid_input(self) -> None:
        for signal in ([1.0], [[1.0, 2.0], [2.0, 1.0]], [1.0, 1.0, 1.0]):
            with self.assertRaises(ValueError):
                _ = find_peak_valley_loadcycles(signal)
        with self.assertRaises(ValueError):
            _ = find_peak_valley_loadcycles([0.0, 1.0, 0.0], min_range=-1.0)

    def test_huang_moan_separates_overload_and_underload_order(self) -> None:
        def growth(find, middle: list[float]) -> float:
            signal = [10.0] + [100.0, 10.0] * 500 + middle + [100.0, 10.0] * 5_000
            return simulate_crack_growth(
                CenterCrackFiniteWidthGeometry(W=0.1),
                KlesnilLukasLaw(C=1.5e-11, m=2.8, delta_K_th=5.0),
                find(signal),
                initial_crack_length=0.015,
                interaction_model=HuangMoanModel(350.0, 5e-3, 0.5, 0.3, 0.5),
            ).final_crack_length - 0.015

        def rainflow(signal: list[float]) -> LoadHistory:
            return find_rainflow_loadcycles(signal, preserve_order=True)

        under_over = [100.0, -100.0, 190.0, 10.0]
        over_under = [190.0, -100.0, 100.0, 10.0]
        self.assertGreater(
            growth(find_peak_valley_loadcycles, over_under),
            1.1 * growth(find_peak_valley_loadcycles, under_over),
        )
        self.assertAlmostEqual(
            growth(rainflow, over_under) / growth(rainflow, under_over), 1.0, places=2
        )


if __name__ == "__main__":
    unittest.main()
