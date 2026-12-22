import math
import unittest

from fatgro import (
    CenterCrackFiniteWidthGeometry,
    InfinitePlateGeometry,
    ParisLaw,
    WalkerLaw,
    baseline_overload_history,
    simulate_crack_growth,
)
from fatgro.interaction import GeneralizedWillenborgModel, WheelerModel, WillenborgModel
from fatgro.types import CrackGrowthInput, LoadCycle


class TestInteractionModels(unittest.TestCase):
    def test_crack_growth_input_has_default_rate_multiplier(self) -> None:
        inp = CrackGrowthInput(delta_K=12.0, R=0.1)

        self.assertEqual(inp.rate_multiplier, 1.0)

    def test_wheeler_model_returns_inp_without_saved_state(self) -> None:
        model = WheelerModel(sigma_y=300.0, m=1.5)
        cycle = LoadCycle(stress_min=0.0, stress_max=100.0)
        inp = CrackGrowthInput.from_Kmax_and_R(10.0, 0.0)

        adjusted = model.interaction(
            geometry=None,
            crack_length=1.0,
            cycle=cycle,
            inp=inp,
        )

        self.assertEqual(adjusted, inp)

    def test_wheeler_model_uses_builtin_irwin_estimate(self) -> None:
        model = WheelerModel(sigma_y=300.0, m=1.5)
        inp = CrackGrowthInput.from_Kmax_and_R(10.0, 0.0)

        zone = model.plastic_zone_size(inp)
        model.update_after_cycle(crack_length=1.0, inp=inp)

        self.assertGreater(zone, 0.0)
        self.assertIsNotNone(model.state)
        self.assertAlmostEqual(model.state.plastic_zone_size, zone)

    def test_wheeler_model_applies_retardation_inside_saved_zone(self) -> None:
        model = WheelerModel(sigma_y=300.0, m=1.0)
        overload_input = CrackGrowthInput.from_Kmax_and_R(30.0, 0.0)
        current_input = CrackGrowthInput.from_Kmax_and_R(10.0, 0.0)
        cycle = LoadCycle(stress_min=0.0, stress_max=100.0)

        model.update_after_cycle(crack_length=1.0, inp=overload_input)
        adjusted = model.interaction(
            geometry=None,
            crack_length=1.0002,
            cycle=cycle,
            inp=current_input,
        )

        self.assertLess(adjusted.rate_multiplier, 1.0)


class TestWillenborgModels(unittest.TestCase):
    def interaction(self, model, K_max, crack_length, R=0.1):
        return model.interaction(
            geometry=None,
            crack_length=crack_length,
            cycle=None,
            inp=CrackGrowthInput.from_Kmax_and_R(K_max, R),
        )

    def overloaded(self, model, K_max=30.0):
        inp = CrackGrowthInput.from_Kmax_and_R(K_max, 0.0)
        model.update_after_cycle(crack_length=1.0, inp=inp)
        return model

    def test_residual_K_brings_plastic_zone_to_overload_boundary(self) -> None:
        model = self.overloaded(WillenborgModel(sigma_y=300.0))
        a = 1.0 + 0.5 * model.state.plastic_zone_size
        inp = CrackGrowthInput.from_Kmax_and_R(20.0, 0.1)

        KR = model.KR(a, inp)

        self.assertAlmostEqual(KR, 30.0 * math.sqrt(0.5) - 20.0)
        required = CrackGrowthInput.from_Kmax_and_R(20.0 + KR, 0.0)
        self.assertAlmostEqual(
            a + model.plastic_zone_size(required), model.state.zone_boundary
        )

    def test_effective_input(self) -> None:
        model = self.overloaded(WillenborgModel(sigma_y=300.0))
        # K_max = 20 gives K_R = 10. Negative effective K_min is set to zero.
        for R, K_min_eff in ((0.6, 2.0), (0.1, 0.0), (-1.0, 0.0)):
            effective = self.interaction(model, 20.0, 1.0, R=R)
            self.assertAlmostEqual(effective.K_max, 10.0)
            self.assertAlmostEqual(effective.K_min, K_min_eff)
            self.assertAlmostEqual(effective.delta_K, 10.0 - K_min_eff)

    def test_R_cutoff_keeps_delta_K(self) -> None:
        model = self.overloaded(WillenborgModel(sigma_y=300.0, R_cutoff=-0.5))
        # K_max = 20 gives K_R = 10 and K_max_eff = 10. The last applied R is
        # below the cutoff, and is not raised to it.
        for R, R_eff in ((0.6, 0.2), (0.4, -0.2), (0.1, -0.5), (-1.0, -1.0)):
            effective = self.interaction(model, 20.0, 1.0, R=R)
            self.assertAlmostEqual(effective.delta_K, 20.0 * (1.0 - R))
            self.assertAlmostEqual(effective.R, R_eff)

    def test_R_cutoff_arrest(self) -> None:
        model = self.overloaded(WillenborgModel(sigma_y=300.0, R_cutoff=-0.5), 40.0)
        self.assertEqual(self.interaction(model, 20.0, 1.0).delta_K, 0.0)

    def test_R_cutoff_generalized(self) -> None:
        model = GeneralizedWillenborgModel(sigma_y=300.0, SOLR=3.0, R_cutoff=-0.5)
        self.overloaded(model)  # K_R = 0.5 * 10
        effective = self.interaction(model, 20.0, 1.0, R=0.1)
        self.assertAlmostEqual(effective.delta_K, 18.0)
        self.assertAlmostEqual(effective.R, -3.0 / 15.0)

    def test_R_cutoff_must_not_be_positive(self) -> None:
        for R_cutoff in (0.1, math.nan):
            with self.assertRaises(ValueError):
                WillenborgModel(sigma_y=300.0, R_cutoff=R_cutoff)

    def test_no_effect_outside_overload_zone(self) -> None:
        model = self.overloaded(WillenborgModel(sigma_y=300.0))
        effective = self.interaction(model, 20.0, model.state.zone_boundary)
        self.assertEqual(effective, CrackGrowthInput.from_Kmax_and_R(20.0, 0.1))

    def test_arrest_when_effective_K_max_is_not_positive(self) -> None:
        for K_max_overload in (40.0, 50.0):  # K_max_eff = 0 and -10
            model = self.overloaded(WillenborgModel(sigma_y=300.0), K_max_overload)
            self.assertEqual(self.interaction(model, 20.0, 1.0).delta_K, 0.0)

    def test_generalized_reaches_threshold_at_shut_off_ratio(self) -> None:
        model = GeneralizedWillenborgModel(sigma_y=300.0, SOLR=2.5, K_max_th=4.0)
        self.overloaded(model, 50.0)  # overload ratio 50 / 20 = SOLR
        effective = self.interaction(model, 20.0, 1.0)
        self.assertAlmostEqual(effective.K_max, 4.0)
        self.assertAlmostEqual(effective.delta_K, 4.0)

    def test_generalized_published_delay_cycles(self) -> None:
        """Tables V and VI in Gallagher and Hughes (1974), ksi and inch.

        Cycles to grow through the overload zone after a 100% overload, at
        constant K_max=20 and K_min=2. The original model predicts arrest.
        """
        base = CrackGrowthInput.from_Kmax_and_Kmin(20.0, 2.0)
        overload = CrackGrowthInput.from_Kmax_and_Kmin(40.0, 2.0)
        for sigma_y, C, published in ((120.0, 1.376e-10, 31750), (220.0, 3.46e-10, 3780)):
            original = WillenborgModel(sigma_y)
            original.update_after_cycle(crack_length=1.0, inp=overload)
            self.assertEqual(self.interaction(original, 20.0, 1.0).delta_K, 0.0)

            model = GeneralizedWillenborgModel(sigma_y, SOLR=2.3, K_max_th=6.0)
            model.update_after_cycle(crack_length=1.0, inp=overload)
            law = ParisLaw(C=C, m=3.2)
            a, cycles = 1.0, 0
            end = model.state.zone_boundary
            while a < end and cycles < 2 * published:
                effective = model.interaction(
                    geometry=None, crack_length=a, cycle=None, inp=base
                )
                model.update_after_cycle(crack_length=a, inp=base)
                a += law.crack_growth_rate(effective)
                cycles += 1
            self.assertLess(abs(cycles / published - 1.0), 0.02)

    def test_published_analysis_al7075(self) -> None:
        """Fig. 6 in Willenborg et al. (1971), 50 cycles at 10 ksi and 50 at 15 ksi.

        The growth law is not given in the report. C and m are here fitted to
        its constant amplitude curves, 61.5 and 15 kcycles to 2a = 5 inch.
        """
        inch, ksi = 0.0254, 6.894757
        base, overload = LoadCycle(0.0, 10.0 * ksi), LoadCycle(0.0, 15.0 * ksi)
        for block, model, published in (
            ([base], None, 61.5e3),
            ([overload], None, 15e3),
            ([base] * 50 + [overload] * 50, WillenborgModel(sigma_y=75.0 * ksi), 30e3),
        ):
            result = simulate_crack_growth(
                CenterCrackFiniteWidthGeometry(W=12.0 * inch),
                ParisLaw(C=3.993e-11, m=3.48),
                block * (int(1.1 * published) // len(block)),
                initial_crack_length=0.25 * inch,
                K_c=150.0,
                interaction_model=model,
            )
            life = int((result.crack_lengths < 2.5 * inch).sum())
            self.assertLess(life, len(result.steps))
            self.assertLess(abs(life / published - 1.0), 0.05)

    def test_large_overload_simulation(self) -> None:
        law = WalkerLaw(C=1e-11, m=3.0, gamma=0.5)
        growth_after = []
        for overload in (100.0, 150.0, 180.0, 250.0):
            history = baseline_overload_history(
                10.0, 100.0, 5, overload_stress_max=overload, n_post=500
            )
            result = simulate_crack_growth(
                InfinitePlateGeometry(), law, history, initial_crack_length=5e-3,
                interaction_model=WillenborgModel(sigma_y=300.0),
            )
            growth_after.append(result.final_crack_length - result.crack_lengths[6])
            if overload == 250.0:
                self.assertTrue((result.rates[6:] == 0.0).all())
        self.assertEqual(growth_after, sorted(growth_after, reverse=True))


if __name__ == "__main__":
    unittest.main()
