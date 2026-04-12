import unittest

from lefm.interaction import WheelerModel
from lefm.types import CrackGrowthInput, LoadCycle


class TestInteractionModels(unittest.TestCase):
    def test_crack_growth_input_has_default_rate_multiplier(self) -> None:
        base_input = CrackGrowthInput.from_deltaK_and_R(12.0, 0.1)

        self.assertEqual(base_input.rate_multiplier, 1.0)
        self.assertFalse(base_input.interaction_active)

    def test_wheeler_model_returns_base_input_without_saved_state(self) -> None:
        model = WheelerModel(sigma_y=300.0, m=1.5)
        cycle = LoadCycle(stress_min=0.0, stress_max=100.0)
        base_input = CrackGrowthInput.from_Kmax_and_R(10.0, 0.0)

        adjusted = model.interaction(
            geometry=None,
            crack_length=1.0,
            cycle=cycle,
            base_input=base_input,
        )

        self.assertEqual(adjusted, base_input)

    def test_wheeler_model_uses_builtin_irwin_estimate(self) -> None:
        model = WheelerModel(sigma_y=300.0, m=1.5)
        base_input = CrackGrowthInput.from_Kmax_and_R(10.0, 0.0)

        zone = model.plastic_zone_size(base_input)
        model.update_after_cycle(crack_length=1.0, base_input=base_input)

        self.assertGreater(zone, 0.0)
        self.assertIsNotNone(model.state)
        self.assertAlmostEqual(model.state.plastic_zone_size, zone)

    def test_wheeler_model_applies_retardation_inside_saved_zone(self) -> None:
        model = WheelerModel(sigma_y=300.0, m=1.0)
        overload_input = CrackGrowthInput.from_Kmax_and_R(30.0, 0.0)
        current_input = CrackGrowthInput.from_Kmax_and_R(10.0, 0.0)
        cycle = LoadCycle(stress_min=0.0, stress_max=100.0)

        model.update_after_cycle(crack_length=1.0, base_input=overload_input)
        adjusted = model.interaction(
            geometry=None,
            crack_length=1.0002,
            cycle=cycle,
            base_input=current_input,
        )

        self.assertLess(adjusted.rate_multiplier, 1.0)
        self.assertTrue(adjusted.interaction_active)


 


if __name__ == "__main__":
    unittest.main()
