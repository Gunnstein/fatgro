import math
import unittest

from fatgro import (
    InfinitePlateGeometry,
    ModifiedWillenborgModel,
    NasgroLaw,
    NasgroWillenborgModel,
    baseline_overload_history,
    simulate_crack_growth,
)
from fatgro.types import CrackGrowthInput

LAW = NasgroLaw(
    C=0.132e-8, n=2.95, p=0.5, q=0.5, delta_K_0=5.0, K_c=60.0, alpha=2.5,
    S_max_ratio=0.3, C_th_plus=1.506, C_th_minus=0.1, R_cl=0.7,
)


def interact(model, K_max, R, crack_length=1.0):
    return model.interaction(
        geometry=None,
        crack_length=crack_length,
        cycle=None,
        inp=CrackGrowthInput.from_Kmax_and_R(K_max, R),
    )


def overloaded(model, K_max, K_min=0.0):
    inp = CrackGrowthInput.from_Kmax_and_Kmin(K_max, K_min)
    model.update_after_cycle(crack_length=1.0, inp=inp)
    return model


class TestNasgroWillenborgModel(unittest.TestCase):
    def model(self, SOLR=3.0, **kwargs):
        return NasgroWillenborgModel(130.0, SOLR, LAW.threshold, **kwargs)

    def test_zone_size(self) -> None:
        inp = CrackGrowthInput.from_Kmax_and_R(26.0, 0.0)  # K_max / sigma_y = 0.2
        for kwargs, alpha_g in (
            ({}, 1.15),
            ({"constraint": "plane_strain"}, 2.55),
            ({"thickness": 1e-9}, 1.15),
            ({"thickness": 1e9}, 2.55),
            ({"thickness": 0.04}, 1.15 + 1.4 * math.exp(-0.95)),
        ):
            zone = self.model(**kwargs).plastic_zone_size(inp)
            self.assertAlmostEqual(zone / (math.pi / 8 * (0.2 / alpha_g) ** 2), 1.0, 5)

    def test_effective_stress_ratio_satisfies_equations(self) -> None:
        model = overloaded(self.model(), 40.0)
        for R in (-1.0, 0.0, 0.1, 0.5):
            effective = interact(model, 20.0, R)
            delta_K = 20.0 * (1.0 - R)
            KR = (1 - LAW.threshold(effective.R) / delta_K) / 2.0 * 20.0
            self.assertAlmostEqual(effective.delta_K, delta_K)
            self.assertAlmostEqual(effective.R, (20.0 * R - KR) / (20.0 - KR))
            self.assertLess(effective.R, R)

    def test_arrest_at_shut_off_ratio(self) -> None:
        self.assertEqual(interact(overloaded(self.model(), 60.0), 20.0, 0.1).delta_K, 0.0)
        effective = interact(overloaded(self.model(), 59.9), 20.0, 0.1)
        self.assertGreater(effective.delta_K, 0.0)

    def test_no_effect_outside_overload_zone_or_below_threshold(self) -> None:
        model = overloaded(self.model(), 40.0)
        for K_max, a in ((20.0, model.state.zone_boundary), (4.0, 1.0), (45.0, 1.0)):
            self.assertEqual(
                interact(model, K_max, 0.1, a), CrackGrowthInput.from_Kmax_and_R(K_max, 0.1)
            )

    def test_rejects_invalid_arguments(self) -> None:
        for kwargs in ({"SOLR": 1.0}, {"constraint": "plain_strain"}, {"thickness": 0.0}):
            with self.assertRaises(ValueError):
                self.model(**kwargs)


class TestModifiedWillenborgModel(unittest.TestCase):
    def test_phi(self) -> None:
        # The coefficients are such that phi = phi_0 without underload stress.
        self.assertAlmostEqual(
            overloaded(ModifiedWillenborgModel(130.0, 0.4), 40.0).phi(), 0.4, places=3
        )
        for K_min, phi in ((10.0, 1.0), (-30.0, 2.523 * 0.4 / 4.5)):  # R_U = 0.25, -0.75
            model = overloaded(ModifiedWillenborgModel(130.0, 0.4), 40.0, K_min)
            self.assertAlmostEqual(model.phi(), phi)

    def test_effective_input(self) -> None:
        # R_U = 0.25 gives phi = 1 and K_R = 5.
        model = overloaded(ModifiedWillenborgModel(130.0, 0.4), 25.0, 6.25)
        for K_min, K_min_eff in ((10.0, 5.0), (2.0, 0.0), (-4.0, -4.0)):
            effective = interact(model, 20.0, K_min / 20.0)
            self.assertAlmostEqual(effective.K_max, 15.0)
            self.assertAlmostEqual(effective.K_min, K_min_eff)

    def test_underload_is_retained_until_next_overload(self) -> None:
        model = overloaded(ModifiedWillenborgModel(130.0, 0.4), 40.0)
        before = model.phi()
        model.update_after_cycle(
            crack_length=1.0, inp=CrackGrowthInput.from_Kmax_and_Kmin(20.0, -20.0)
        )
        reduced = model.phi()
        self.assertLess(reduced, before)
        model.update_after_cycle(
            crack_length=1.0, inp=CrackGrowthInput.from_Kmax_and_Kmin(20.0, 0.0)
        )
        self.assertEqual(model.phi(), reduced)
        self.assertAlmostEqual(overloaded(model, 41.0).phi(), before)
        model.reset()
        self.assertEqual(model.phi(), 0.0)


class TestSimulation(unittest.TestCase):
    def test_overload_retards_and_underload_reduces_it(self) -> None:
        def growth(model, overload, overload_min=2.0):
            history = baseline_overload_history(
                2.0, 20.0, 5, overload_stress_min=overload_min,
                overload_stress_max=overload, n_post=3000,
            )
            result = simulate_crack_growth(
                InfinitePlateGeometry(), LAW, history, initial_crack_length=0.3,
                interaction_model=model,
            )
            self.assertFalse(result.terminated_by_fracture)
            return result.final_crack_length - result.crack_lengths[6]

        def modified():
            return ModifiedWillenborgModel(130.0, 0.3)

        nasgro = NasgroWillenborgModel(130.0, 3.0, LAW.threshold)
        self.assertLess(growth(nasgro, 35.0), 0.9 * growth(None, 35.0))
        self.assertLess(growth(modified(), 35.0), growth(modified(), 35.0, -35.0))
        self.assertLess(growth(modified(), 35.0, -35.0), growth(None, 35.0))


if __name__ == "__main__":
    unittest.main()
