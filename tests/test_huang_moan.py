import math
import unittest

from fatgro import (
    CenterCrackFiniteWidthGeometry,
    HuangMoanModel,
    InfinitePlateGeometry,
    KlesnilLukasLaw,
    LoadCycle,
    simulate_crack_growth,
)
from fatgro.types import CrackGrowthInput

GEOMETRY = InfinitePlateGeometry(Y0=1.0)
BASE = LoadCycle(stress_min=10.0, stress_max=100.0)


def al7075_model() -> HuangMoanModel:
    return HuangMoanModel(sigma_y=520.0, thickness=4.1e-3, n=0.3, beta=0.7, beta1=0.84)


def apply(model: HuangMoanModel, cycles, a: float = 0.01) -> CrackGrowthInput:
    """Apply cycles at a fixed crack length, return the last effective input."""
    for cycle in cycles:
        inp = GEOMETRY.crack_growth_input(a, cycle)
        effective = model.interaction(geometry=GEOMETRY, crack_length=a, cycle=cycle, inp=inp)
        model.update_after_cycle(crack_length=a, inp=inp)
    return effective


class TestHuangMoanModel(unittest.TestCase):
    def test_stress_ratio_factor(self) -> None:
        model = al7075_model()
        self.assertEqual(model.stress_ratio_factor(0.0), 1.0)
        self.assertAlmostEqual(model.stress_ratio_factor(-1.0), 2.0**-0.84)
        self.assertAlmostEqual(model.stress_ratio_factor(0.3), 0.7**-0.7)
        self.assertAlmostEqual(model.stress_ratio_factor(0.7), 0.364**-0.7)
        self.assertAlmostEqual(
            model.stress_ratio_factor(0.5 - 1e-12), model.stress_ratio_factor(0.5)
        )

    def test_plastic_zone_size_limits(self) -> None:
        inp = CrackGrowthInput(delta_K=52.0, R=0.0)  # (K_max / sigma_y)**2 = 0.01
        for thickness, alpha in ((1e-6, 0.35), (1e3, 0.06)):
            model = HuangMoanModel(520.0, thickness, n=0.3, beta=0.7, beta1=0.84)
            self.assertAlmostEqual(model.plastic_zone_size(inp), alpha * 0.01, places=6)

    def test_constant_amplitude_has_only_stress_ratio_effect(self) -> None:
        effective = apply(al7075_model(), [BASE] * 5)
        delta_K = GEOMETRY.crack_growth_input(0.01, BASE).delta_K
        self.assertAlmostEqual(effective.delta_K, 0.9**-0.7 * delta_K)
        self.assertEqual(effective.R, 0.0)

    def test_load_sequence_factor_after_overload(self) -> None:
        model = al7075_model()
        overload = LoadCycle(stress_min=10.0, stress_max=180.0)
        apply(model, [BASE, overload])
        inp = GEOMETRY.crack_growth_input(0.0101, BASE)
        r_ol = model.plastic_zone_size(GEOMETRY.crack_growth_input(0.01, overload))
        expected = (model.plastic_zone_size(inp) / (r_ol - 0.0001)) ** 0.3
        self.assertLess(expected, 1.0)
        self.assertAlmostEqual(model.load_sequence_factor(0.0101, inp), expected)
        # No effect once the crack has left the overload zone.
        self.assertEqual(model.load_sequence_factor(0.01 + r_ol, inp), 1.0)

    def test_underload_after_overload_reduces_retardation(self) -> None:
        overload = LoadCycle(stress_min=10.0, stress_max=180.0)
        underload = LoadCycle(stress_min=-80.0, stress_max=100.0)
        overload_underload = LoadCycle(stress_min=-80.0, stress_max=180.0)

        only_overload = apply(al7075_model(), [BASE, overload, BASE]).delta_K
        before = apply(al7075_model(), [BASE, underload, overload, BASE]).delta_K
        same_cycle = apply(al7075_model(), [BASE, overload_underload, BASE]).delta_K
        later = apply(al7075_model(), [BASE, overload, BASE, underload, BASE]).delta_K
        baseline = apply(al7075_model(), [BASE]).delta_K

        self.assertAlmostEqual(before, only_overload)
        self.assertGreater(same_cycle, only_overload)
        self.assertLess(same_cycle, baseline)
        self.assertAlmostEqual(later, same_cycle)

    def test_overload_can_arrest_crack(self) -> None:
        law = KlesnilLukasLaw(C=6.85e-11, m=3.21, delta_K_th=13.0)
        history = [BASE, LoadCycle(10.0, 300.0)] + [BASE] * 10
        result = simulate_crack_growth(
            GEOMETRY, law, history, initial_crack_length=0.01, interaction_model=al7075_model()
        )
        self.assertGreater(result.rates[0], 0.0)
        self.assertTrue((result.rates[2:] == 0.0).all())

    def test_compressive_cycles_do_not_grow_crack(self) -> None:
        for cycle in (LoadCycle(-100.0, 0.0), LoadCycle(-100.0, -50.0)):
            model = al7075_model()
            effective = apply(model, [BASE, LoadCycle(10.0, 180.0), cycle])
            self.assertEqual(effective.delta_K, 0.0)
            self.assertGreater(model.state.underload_zone_size, 0.0)

    def test_fracture_uses_applied_K_max(self) -> None:
        K_max = 100.0 * math.sqrt(math.pi * 0.01)
        history = [BASE, LoadCycle(10.0, 180.0), BASE]
        law = KlesnilLukasLaw(C=1e-11, m=3.0, delta_K_th=2.0)
        for K_c, index in ((K_max * 0.99, 0), (K_max * 1.5, 1)):
            result = simulate_crack_growth(
                GEOMETRY, law, history, initial_crack_length=0.01, K_c=K_c,
                interaction_model=al7075_model(),
            )
            self.assertEqual(result.fracture_index, index)

    def test_reset_clears_memory(self) -> None:
        model = al7075_model()
        apply(model, [BASE, LoadCycle(-80.0, 180.0)])
        model.reset()
        self.assertAlmostEqual(
            apply(model, [BASE]).delta_K, apply(al7075_model(), [BASE]).delta_K
        )

    def test_rejects_non_positive_parameters(self) -> None:
        with self.assertRaises(ValueError):
            HuangMoanModel(520.0, 0.0, n=0.3, beta=0.7, beta1=0.84)

    def test_published_predictions_al7075(self) -> None:
        """Life to 2a=110 mm, read from the predicted curves in Fig. 7 of the paper."""
        geometry = CenterCrackFiniteWidthGeometry(W=0.305)
        law = KlesnilLukasLaw(C=6.85e-11, m=3.21, delta_K_th=2.2)
        base, overload = LoadCycle(3.45, 68.95), LoadCycle(3.45, 103.43)
        for p, q, published in ((50, 0, 77e3), (50, 50, 38e3), (50, 3, 149e3)):
            blocks = int(1.1 * published) // (p + q)
            result = simulate_crack_growth(
                geometry, law, ([base] * p + [overload] * q) * blocks,
                initial_crack_length=6.35e-3, K_c=80.0, interaction_model=al7075_model(),
            )
            life = int((result.crack_lengths < 0.055).sum())
            self.assertLess(life, len(result.steps))
            self.assertLess(abs(life / published - 1.0), 0.05, (p, q, life))

    def test_measured_life_350wt_with_underload(self) -> None:
        """Specimen VAL 5 in Taheri et al. (2003), measured life 223 000 cycles.

        Overloads were applied at a = 15 and 25 mm, the last one was by accident
        followed by a compressive load of 115 kN. Parameters from Huang et al.
        """
        geometry = CenterCrackFiniteWidthGeometry(W=0.1)
        law = KlesnilLukasLaw(C=1.5e-11, m=2.8, delta_K_th=10.0)
        model = HuangMoanModel(sigma_y=350.0, thickness=5e-3, n=0.5, beta=0.3, beta1=0.5)
        base = LoadCycle(11.4, 114.0)
        events = [(0.015, LoadCycle(11.4, 190.95)), (0.025, LoadCycle(-230.0, 190.95))]
        a, cycles = 11.25e-3, 0
        while a < 35.19e-3 and cycles < 400_000:
            cycle = events.pop(0)[1] if events and a >= events[0][0] else base
            inp = geometry.crack_growth_input(a, cycle)
            effective = model.interaction(
                geometry=geometry, crack_length=a, cycle=cycle, inp=inp
            )
            model.update_after_cycle(crack_length=a, inp=inp)
            a += law.crack_growth_rate(effective)
            cycles += 1
        self.assertLess(abs(cycles / 223e3 - 1.0), 0.10)


if __name__ == "__main__":
    unittest.main()
