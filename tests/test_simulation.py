import unittest

from lefm import (
    InfinitePlateGeometry,
    LoadCycle,
    ParisLaw,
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

if __name__ == "__main__":
    unittest.main()
