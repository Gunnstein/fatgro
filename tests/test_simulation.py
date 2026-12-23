import unittest
from dataclasses import replace

from fatgro import (
    GeneralizedWillenborgModel,
    HuangMoanModel,
    InfinitePlateGeometry,
    LoadCycle,
    ModifiedWillenborgModel,
    NasgroWillenborgModel,
    ParisLaw,
    WalkerLaw,
    WheelerModel,
    WillenborgModel,
    simulate_crack_growth,
)
from fatgro.cracklaws import CrackGrowthLaw
from fatgro.interaction import LoadInteractionModel
from fatgro.types import CrackGrowthInput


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
        inp: CrackGrowthInput,
    ) -> CrackGrowthInput:
        return replace(
            inp,
            rate_multiplier=inp.rate_multiplier * 0.5,
        )

    def update_after_cycle(
        self,
        *,
        crack_length: float,
        inp: CrackGrowthInput,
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
        self.assertTrue(result.steps[0].interaction_active)

    def test_compressive_cycles_do_not_grow_crack(self) -> None:
        for law in (ParisLaw(C=1e-10, m=3.0), WalkerLaw(C=1e-10, m=3.0, gamma=0.5)):
            for stress_max in (-50.0, 0.0):
                with self.subTest(law=law, stress_max=stress_max):
                    result = simulate_crack_growth(
                        geometry=InfinitePlateGeometry(Y0=1.12),
                        law=law,
                        history=[LoadCycle(stress_min=-150.0, stress_max=stress_max)] * 2,
                        initial_crack_length=5.0e-3,
                    )
                    self.assertEqual(result.final_crack_length, 5.0e-3)

    def test_zero_range_cycle_only_fractures_when_K_c_is_reached(self) -> None:
        # K_max = 1.12 * 100 * sqrt(pi * 0.005) = 14.04
        for stress, K_c, fracture_index in (
            (100.0, 100.0, None),
            (-100.0, 100.0, None),
            (100.0, 14.1, None),
            (100.0, 14.0, 0),
        ):
            with self.subTest(stress=stress, K_c=K_c):
                result = simulate_crack_growth(
                    geometry=InfinitePlateGeometry(Y0=1.12),
                    law=ParisLaw(C=6.9e-12, m=3.0, K_c=K_c),
                    history=[LoadCycle(stress_min=stress, stress_max=stress)],
                    initial_crack_length=5.0e-3,
                )
                self.assertEqual(result.fracture_index, fracture_index)
                self.assertEqual(result.final_crack_length, 5.0e-3)

    def test_zero_range_cycle_does_not_affect_interaction_models(self) -> None:
        zero_range = LoadCycle(stress_min=100.0, stress_max=100.0)
        cycles = [LoadCycle(stress_min=0.0, stress_max=200.0)]
        cycles += [LoadCycle(stress_min=10.0, stress_max=100.0)] * 3
        for model in (
            WheelerModel(sigma_y=350.0, m=1.5),
            WillenborgModel(sigma_y=350.0),
            GeneralizedWillenborgModel(sigma_y=350.0, SOLR=3.0),
            NasgroWillenborgModel(sigma_y=350.0, SOLR=3.0, threshold=lambda R: 2.0),
            ModifiedWillenborgModel(sigma_y=350.0, phi_0=0.5),
            HuangMoanModel(sigma_y=350.0, thickness=0.01, n=0.5, beta=0.3, beta1=0.5),
        ):
            with self.subTest(model=type(model).__name__):
                expected, actual = (
                    simulate_crack_growth(
                        geometry=InfinitePlateGeometry(Y0=1.12),
                        law=WalkerLaw(C=6.9e-12, m=3.0, gamma=0.5),
                        history=history,
                        initial_crack_length=5.0e-3,
                        interaction_model=model,
                    )
                    for history in (cycles, [zero_range, cycles[0], zero_range, *cycles[1:]])
                )
                self.assertEqual(actual.final_crack_length, expected.final_crack_length)
                self.assertEqual(len(actual.steps), 6)


if __name__ == "__main__":
    unittest.main()
