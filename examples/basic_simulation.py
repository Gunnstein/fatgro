"""Basic crack-growth simulation example.

This example is based on Example 11.4 in:
Dowling, N.E., 2013. Mechanical Behavior of Materials, Engineering Methods
for Deformation, Fracture and Fatigue, 4th edition. Pearson Education
Limited, Essex, England.
"""

from pathlib import Path
import sys

try:
    from lefm import (
        CenterCrackFiniteWidthGeometry,
        LoadCycle,
        find_roots,
        WalkerLaw,
        YieldZoneModel,
        WheelerModel,
        baseline_overload_history,
        simulate_crack_growth,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from lefm import (
        CenterCrackFiniteWidthGeometry,
        LoadCycle,
        find_roots,
        WalkerLaw,
        YieldZoneModel,
        WheelerModel,
        baseline_overload_history,
        simulate_crack_growth,
    )


def main() -> None:
    b = 38 / 1000
    t = 6 / 1000
    ai = 1 / 1000
    KIc = 130
    s0 = 1255
    su = 1296   
    
    W = 2*b
    geometry = CenterCrackFiniteWidthGeometry(W)
    
    Pmin, Pmax = 80e3, 240e3
    Smin, Smax = Pmin / (W*t)*1e-6, Pmax / (W*t)*1e-6
    
    # Problem a)
    ac = geometry.critical_crack_length(Smax, KIc, ai, 20./1000)
    print(f"a) The critical crack length is {ac*1000:.2f}mm")

    # Problem b), CA, find rate and invert.
    law = WalkerLaw(C=5.11e-13, m=3.24, gamma=0.42)
    lc = LoadCycle(Smin, Smax)
    a = ai
    
    for N in range(10000000):
        if a >= ac:
            print(f"b) Failure after {N} cycles.")
            break
        inp = geometry.crack_growth_input(a, lc)
        da = law.crack_growth_rate(inp) 
        a += da

    simulation = simulate_crack_growth(
        geometry=geometry,
        crack_growth_law=law,
        load_history=baseline_overload_history(Smin, Smax, overload_factor=1.5, overload_cycle=1000, total_cycles=10000000),
        initial_crack_length=ai,
        crack_length_min=ai,
        crack_length_max=20./1000,
        num_samples=1000,
    )


if __name__ == "__main__":
    main()
