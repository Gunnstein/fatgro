import unittest

from lefm import (
    InfinitePlateGeometry,
    LoadCycle,
    ParisLaw,
    VirtualLoadCycle,
    ClosedLoadCycle,
    simulate_crack_growth,
)


class TestSimulation(unittest.TestCase):
    def test_simulation_stops_when_Kc_is_reached(self) -> None:
        geometry = InfinitePlateGeometry(Y0=1.12)
        law = ParisLaw(C=1e-10, m=3.0, use_effective=False)
        history = [LoadCycle(stress_min=0.0, stress_max=100.0)]

        result = simulate_crack_growth(
            geometry=geometry,
            law=law,
            history=history,
            initial_crack_length=1.0e-3,
            Kc=5.0,
        )

        self.assertTrue(result.terminated_by_fracture)
        self.assertEqual(result.fracture_index, 0)
        self.assertEqual(len(result.steps), 0)
        self.assertEqual(result.final_crack_length, result.initial_crack_length)

    def test_anthes_virtual_extension_uses_damage_difference(self) -> None:
        geometry = InfinitePlateGeometry(Y0=1.12)
        law = ParisLaw(C=1e-10, m=3.0, use_effective=False)

        result = simulate_crack_growth(
            geometry=geometry,
            law=law,
            history=[
                VirtualLoadCycle(stress_min=0.0, stress_max=5.0, valley_index=0),
                VirtualLoadCycle(
                    stress_min=0.0,
                    stress_max=7.0,
                    valley_index=0,
                ),
            ],
            initial_crack_length=1.0e-3,
        )

        self.assertEqual(len(result.steps), 2)
        self.assertGreater(result.steps[0].rate, 0.0)
        self.assertGreater(result.steps[1].rate, 0.0)
        self.assertLess(result.steps[1].rate, result.steps[0].rate * 2.0)

    def test_anthes_correction_uses_previous_step_rate(self) -> None:
        geometry = InfinitePlateGeometry(Y0=1.12)
        law = ParisLaw(C=1e-10, m=3.0, use_effective=False)

        result = simulate_crack_growth(
            geometry=geometry,
            law=law,
            history=[
                VirtualLoadCycle(stress_min=0.0, stress_max=5.0, valley_index=0),
                LoadCycle(stress_min=0.0, stress_max=100.0),
                VirtualLoadCycle(
                    stress_min=0.0,
                    stress_max=7.0,
                    valley_index=0,
                ),
            ],
            initial_crack_length=1.0e-3,
        )

        self.assertEqual(len(result.steps), 3)
        a_for_third_step = result.steps[2].crack_length
        third_main_input = geometry.crack_growth_input(
            a_for_third_step,
            LoadCycle(stress_min=0.0, stress_max=7.0),
        )
        third_main_rate = law.crack_growth_rate(third_main_input)
        expected_third_rate = max(0.0, third_main_rate - result.steps[0].rate)

        self.assertAlmostEqual(result.steps[2].rate, expected_third_rate)

    def test_anthes_correction_uses_valley_index_not_stress_range(self) -> None:
        """Correction targets the step sharing valley_index, ignoring stress range.

        Two cycles have the same stress range [0, 5] but different valley indices.
        The extended cycle (valley_index=10) should correct against step 0
        (valley_index=10), not step 2 (valley_index=11) despite identical range.
        """
        geometry = InfinitePlateGeometry(Y0=1.12)
        law = ParisLaw(C=1e-10, m=3.0, use_effective=False)

        result = simulate_crack_growth(
            geometry=geometry,
            law=law,
            history=[
                VirtualLoadCycle(stress_min=0.0, stress_max=5.0, valley_index=10),
                LoadCycle(stress_min=0.0, stress_max=100.0),
                VirtualLoadCycle(stress_min=0.0, stress_max=5.0, valley_index=11),
                VirtualLoadCycle(
                    stress_min=0.0,
                    stress_max=7.0,
                    valley_index=10,
                ),
            ],
            initial_crack_length=1.0e-3,
        )

        self.assertEqual(len(result.steps), 4)
        a_for_fourth_step = result.steps[3].crack_length
        fourth_main_input = geometry.crack_growth_input(
            a_for_fourth_step,
            LoadCycle(stress_min=0.0, stress_max=7.0),
        )
        fourth_main_rate = law.crack_growth_rate(fourth_main_input)
        expected_fourth_rate = max(0.0, fourth_main_rate - result.steps[0].rate)

        self.assertAlmostEqual(result.steps[3].rate, expected_fourth_rate)

    def test_isolated_anthes_closing_cycle_contributes_damage(self) -> None:
        geometry = InfinitePlateGeometry(Y0=1.12)
        law = ParisLaw(C=1e-10, m=3.0, use_effective=False)

        result = simulate_crack_growth(
            geometry=geometry,
            law=law,
            history=[
                ClosedLoadCycle(
                    stress_min=0.0,
                    stress_max=5.0,
                )
            ],
            initial_crack_length=1.0e-3,
        )

        self.assertEqual(len(result.steps), 1)
        self.assertGreater(result.steps[0].rate, 0.0)

    def test_anthes_closing_cycle_with_prior_valley_is_correction_only(self) -> None:
        geometry = InfinitePlateGeometry(Y0=1.12)
        law = ParisLaw(C=1e-10, m=3.0, use_effective=False)

        result = simulate_crack_growth(
            geometry=geometry,
            law=law,
            history=[
                VirtualLoadCycle(stress_min=0.0, stress_max=5.0, valley_index=0),
                ClosedLoadCycle(stress_min=0.0, stress_max=5.0, valley_index=0, closing_index=2),
            ],
            initial_crack_length=1.0e-3,
        )

        self.assertEqual(len(result.steps), 2)
        self.assertGreater(result.steps[0].rate, 0.0)
        self.assertEqual(result.steps[1].rate, 0.0)


if __name__ == "__main__":
    unittest.main()
