<img src="https://raw.githubusercontent.com/gunnstein/lefm/main/docs/logo/lefm_logo.svg" width="256" alt="lefm">

# lefm

Linear-elastic fracture mechanics utilities for fatigue crack growth, load interaction, and overload-retardation studies.

## Installation

```bash
pip install .
```

## Quick start

```python
from lefm import (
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

## Rainflow counting

```python
from lefm import find_rainflow_loadcycles

signal = [0.0, 50.0, 10.0, 100.0, 30.0, 80.0, 0.0]
cycles = find_rainflow_loadcycles(signal)
print(len(cycles), cycles[0].stress_min, cycles[0].stress_max)
```

## Benchmarking

Benchmark/profiling scripts:

```bash
python benchmarks/bench_simple.py
python benchmarks/profile_sim.py
```

## License

MIT. See LICENSE.
