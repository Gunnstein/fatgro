<img src="https://raw.githubusercontent.com/gunnstein/fatgro/main/docs/logo/fatgro_logo.svg" width="256" alt="fatgro">

# fatgro

Linear-elastic fracture mechanics utilities for fatigue crack growth, load interaction, and overload-retardation studies.

## Installation

```bash
pip install .
```

## Quick start

```python
from fatgro import (
    InfinitePlateGeometry,
    ParisLaw,
    WheelerModel,
    baseline_overload_history,
    simulate_crack_growth,
)

geom = InfinitePlateGeometry(Y0=1.12)
law = ParisLaw(C=1e-10, m=3.0)
history = baseline_overload_history(
    stress_min=10.0,
    stress_max=100.0,
    n_pre=5,
    overload_stress_min=10.0,
    overload_stress_max=150.0,
    n_post=20,
)

interaction_model = WheelerModel(
    sigma_y=300.0,
    m=1.5,
)
result = simulate_crack_growth(
    geometry=geom,
    law=law,
    history=history,
    initial_crack_length=1e-3,
    interaction_model=interaction_model,
)

print(result.final_crack_length)
```

## Overloads and underloads

`HuangMoanModel` accounts for stress ratio, overload retardation and the effect
of an underload following an overload. It works with any growth law whose
parameters are valid at R=0, e.g. `ParisLaw`. `KlesnilLukasLaw`, used by Huang et
al., also includes the threshold, which matters for large overloads and low loads.
Here with parameters for Al 7075-T6 (MPa, m):

```python
from fatgro import HuangMoanModel, KlesnilLukasLaw

law = KlesnilLukasLaw(C=6.85e-11, m=3.21, delta_K_th=2.2)
interaction_model = HuangMoanModel(
    sigma_y=520.0, thickness=4.1e-3, n=0.3, beta=0.7, beta1=0.84
)
```

The order of the cycles matters: each cycle is taken as a peak followed by its
valley.

## NASGRO

`NasgroLaw` with the threshold coefficients `C_th_plus` and `C_th_minus` is the
growth law of NASGRO 3.0, here with parameters for Ti BT14 (ksi, inch; the value
of `C_th_minus` is not given for this material and only matters for R < 0):

```python
from fatgro import NasgroLaw, NasgroWillenborgModel

law = NasgroLaw(
    C=0.132e-8, n=2.95, p=0.5, q=0.5, delta_K_0=5.0, K_c=60.0, alpha=2.5,
    S_max_ratio=0.3, C_th_plus=1.506, C_th_minus=0.0, R_cl=0.7,
)
interaction_model = NasgroWillenborgModel(
    sigma_y=130.0, SOLR=3.0, threshold=law.threshold
)
```

`ModifiedWillenborgModel` also accounts for underloads. The strip yield,
constant closure and Walker-Chang models of NASGRO, its short crack threshold and
its thickness dependent `K_c` are not included.

## Rainflow counting

```python
from fatgro import find_rainflow_loadcycles

signal = [0.0, 50.0, 10.0, 100.0, 30.0, 80.0, 0.0]
cycles = find_rainflow_loadcycles(signal)
print(len(cycles), cycles[0].stress_min, cycles[0].stress_max)
```

Use `preserve_order=True` with load interaction models. The cycles are then
returned in the order of their peaks, otherwise the overloads come too late.
Small cycles can be left out with `min_range`:

```python
cycles = find_rainflow_loadcycles(signal, preserve_order=True, min_range=20.0)
```

The valley of a rainflow cycle may occur before its peak. `HuangMoanModel` takes
the valley as following the peak, so pair each peak with the next valley instead
if underloads are important.

## Benchmarking

Benchmark/profiling scripts:

```bash
python benchmarks/bench_simple.py
python benchmarks/profile_sim.py
```

## License

MIT. See LICENSE.
