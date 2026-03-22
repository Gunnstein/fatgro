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
    YieldZoneModel,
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
    yield_zone=YieldZoneModel(sigma_y=300.0),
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

## Benchmarking

Run a dedicated micro-benchmark for the modified rainflow counter:

```bash
python benchmarks/bench_rainflow.py
```

Additional benchmark/profiling scripts:

```bash
python benchmarks/bench_simple.py
python benchmarks/bench_detail.py
python benchmarks/profile_sim.py
```

With cProfile on the largest block count:

```bash
python benchmarks/bench_rainflow.py --profile
```

## License

MIT. See LICENSE.
