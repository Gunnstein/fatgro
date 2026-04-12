import unittest
from dataclasses import replace

from lefm import InfinitePlateGeometry, LoadCycle, ParisLaw, simulate_crack_growth
from lefm.cracklaws import CrackGrowthLaw
from lefm.interaction import LoadInteractionModel
from lefm.types import CrackGrowthInput


class ConstantRateLaw(CrackGrowthLaw):
    def crack_growth_rate(self, inp: CrackGrowthInput) -> float:
        return 3.0


class HalfRateInteractionModel(LoadInteractionModel):
    def reset(self) -> None:
        super().reset()

    def interaction(
        self,
        *,
        geometry,
        crack_length: float,
        cycle: LoadCycle,
        base_input: CrackGrowthInput,
    ) -> CrackGrowthInput:
        return replace(
            base_input,
            rate_multiplier=base_input.rate_multiplier * 0.5,
            interaction_active=True,
        )

    def update_after_cycle(
        self,
        *,
        crack_length: float,
        base_input: CrackGrowthInput,
    ) -> None:
        return None


class TestSimulation(unittest.TestCase):
    def test_simulation_stops_when_K_c_is_reached(self) -> None:
        geometry = InfinitePlateGeometry(Y0=1.12)
        law = ParisLaw(C=1e-10, m=3.0)
        history = [LoadCycle(stress_min=0.0, stress_max=100.0)]

        result = simulate_crack_growth(
            geometry=geometry,
            law=law,
            history=history,
            initial_crack_length=1.0e-3,
            K_c=5.0,
        )

        self.assertTrue(result.terminated_by_fracture)
        self.assertEqual(result.fracture_index, 0)
        self.assertEqual(len(result.steps), 0)
        self.assertEqual(result.final_crack_length, result.initial_crack_length)

    def test_simulation_uses_law_K_c_when_K_c_is_omitted(self) -> None:
        geometry = InfinitePlateGeometry(Y0=1.12)
        law = ParisLaw(C=1e-10, m=3.0, K_c=5.0)
        history = [LoadCycle(stress_min=0.0, stress_max=100.0)]

        result = simulate_crack_growth(
            geometry=geometry,
            law=law,
            history=history,
            initial_crack_length=1.0e-3,
        )

        self.assertTrue(result.terminated_by_fracture)
        self.assertEqual(result.fracture_index, 0)
        self.assertEqual(len(result.steps), 0)
        self.assertEqual(result.final_crack_length, result.initial_crack_length)

    def test_simulation_applies_interaction_rate_multiplier(self) -> None:
        geometry = InfinitePlateGeometry(Y0=1.12)
        law = ConstantRateLaw()
        history = [LoadCycle(stress_min=0.0, stress_max=100.0, count=2.0)]

        result = simulate_crack_growth(
            geometry=geometry,
            law=law,
            history=history,
            initial_crack_length=1.0e-3,
            interaction_model=HalfRateInteractionModel(),
        )

        self.assertEqual(len(result.steps), 1)
        self.assertAlmostEqual(result.steps[0].rate, 1.5)
        self.assertAlmostEqual(result.steps[0].crack_growth, 3.0)
        self.assertAlmostEqual(result.rate_multipliers[0], 0.5)
        self.assertTrue(result.steps[0].input.interaction_active)


if __name__ == "__main__":
    unittest.main()
