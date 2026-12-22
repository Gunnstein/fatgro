"""Basic crack-growth simulation example.

This example is based on Example 11.4 in:
Dowling, N.E., 2013. Mechanical Behavior of Materials, Engineering Methods
for Deformation, Fracture and Fatigue, 4th edition. Pearson Education
Limited, Essex, England.
"""

from pathlib import Path
import sys

try:
    import fatgro
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import fatgro


def main() -> None:
    b = 38 / 1000
    t = 6 / 1000
    ai = 1 / 1000
    KIc = 130
    s0 = 1255
    su = 1296   
    
    W = 2*b
    geometry = fatgro.CenterCrackFiniteWidthGeometry(W)
    
    Pmin, Pmax = 80e3, 240e3
    Smin, Smax = Pmin / (W*t)*1e-6, Pmax / (W*t)*1e-6
    
    # Problem a)
    ac = geometry.critical_crack_length(Smax, KIc, ai, 20./1000)
    print(f"a) The critical crack length is {ac*1000:.2f}mm")

    # Problem b)
    law = fatgro.WalkerLaw(C=5.11e-13, m=3.24, gamma=0.42)
    lc = fatgro.LoadCycle(stress_min=Smin, stress_max=Smax)
    a = ai
    
    for N in range(10000000):
        if a >= ac:
            print(f"Fracture after {N} cycles.")
            print(f"Fracture at crack length {a*1000:.3f}mm.")
            break
        inp = geometry.crack_growth_input(a, lc)
        da = law.crack_growth_rate(inp) 
        a += da
        if N % 1000 == 0 and N>0:
            print(f"Crack size after {N} cycles: {a*1000:.3f}mm.")
        

    # alternatively simulate_crack_growth and a load generator can be used
    import matplotlib.pyplot as plt

    from fatgro import simulate_crack_growth, constant_amplitude_history

    load_history =constant_amplitude_history(Smin, Smax, 1000000)
    cgh = simulate_crack_growth(geometry, law, load_history, initial_crack_length=ai, K_c=KIc)
    
    if cgh.terminated_by_fracture:
        print(f"Fracture after {cgh.fracture_index} cycles.")
        print(f"Fracture at crack length {cgh.final_crack_length*1000:.3f}mm.")
        
    plt.plot(cgh.crack_lengths)
    plt.show(block=True)

    # The discrepancy with Dowlings solution is due to changing geometry factor
    # not included in the hand calculated solution.
    
if __name__ == "__main__":
    main()
