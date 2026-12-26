<img src="https://raw.githubusercontent.com/gunnstein/fatgro/main/docs/logo/fatgro_logo.svg" width="256" alt="fatgro">

# fatgro

[![PyPI](https://img.shields.io/pypi/v/fatgro)](https://pypi.org/project/fatgro/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25560235.svg)](https://doi.org/10.5281/zenodo.25560235)

fatgro is a Python package for simulating fatigue crack growth with linear-elastic
fracture mechanics. Given a cracked component, a material and a load history, it
advances the crack cycle by cycle and answers questions such as:

- How many cycles does it take for a crack to grow from an initial to a critical size?
- What is the critical crack length for a given load and fracture toughness?
- How much do overloads and underloads retard or accelerate the growth?
- How much damage does a measured, irregular load signal cause?

It is intended for engineers and researchers who work with damage tolerance,
remaining life or variable amplitude loading, and who want to compare models or
add their own. The simulation loop is plain Python with small, replaceable parts.

## What is included

| Part | Available |
| --- | --- |
| Geometries | `InfinitePlateGeometry`, `CenterCrackFiniteWidthGeometry`, `SingleEdgeCrackTensionGeometry` |
| Crack growth laws | `ParisLaw`, `KlesnilLukasLaw`, `WalkerLaw`, `FormanLaw`, `NasgroLaw` |
| Load interaction models | `WheelerModel`, `WillenborgModel`, `GeneralizedWillenborgModel`, `NasgroWillenborgModel`, `ModifiedWillenborgModel`, `HuangMoanModel` |
| Load histories | `constant_amplitude_history`, `baseline_overload_history`, `find_rainflow_loadcycles`, `find_peak_valley_loadcycles` |

The equations, parameters and references of each model are given in its docstring,
e.g. `help(fatgro.HuangMoanModel)`.

fatgro covers mode I cracks described by a single crack length. Calculation of
stress intensity factors by finite elements, crack initiation and mixed mode
growth are outside its scope.

## Installation

fatgro requires Python 3.11 or later, and depends on `numpy` and `fatpack`. Install
it from [PyPI](https://pypi.org/project/fatgro/):

```bash
pip install fatgro
```

## Quick start

Find the fatigue life of a 200 mm wide plate with a central crack under constant
amplitude loading:

```python
from fatgro import (
    CenterCrackFiniteWidthGeometry,
    ParisLaw,
    constant_amplitude_history,
    simulate_crack_growth,
)

geometry = CenterCrackFiniteWidthGeometry(W=0.2)
law = ParisLaw(C=6.9e-12, m=3.0, delta_K_th=2.0, K_c=100.0)
history = constant_amplitude_history(stress_min=10.0, stress_max=110.0, n_cycles=600_000)

result = simulate_crack_growth(geometry, law, history, initial_crack_length=5e-3)

print(result.terminated_by_fracture)  # True
print(result.fracture_index)  # 494982
print(f"{result.final_crack_length * 1e3:.1f} mm")  # 80.1 mm
```

The simulation stops at fracture, when `K_max` reaches `K_c`, or when the load
history ends. The material parameters in the examples are for illustration only.

### Units

fatgro does not convert units, so use a consistent set. With stresses in MPa and
lengths in m, stress intensities are in MPa√m and growth rates in m/cycle. The
parameter `C` depends on the units.

The crack length is the *half* length for a center crack, and the full depth for an
edge crack. `W` is the full width of the plate in both cases.

## Examples

### Inspecting the results

The result holds every cycle and gives the history as NumPy arrays. Continuing from
the quick start:

```python
a = result.crack_lengths  # at the start of each cycle
rates = result.rates  # da/dN
delta_K = result.delta_K

# Number of cycles until the crack is 20 mm
print((a < 20e-3).sum())  # 361832
```

With `matplotlib` installed, the crack growth curve is plotted by:

```python
import matplotlib.pyplot as plt

plt.plot(a * 1e3)
plt.xlabel("Cycles")
plt.ylabel("Crack length [mm]")
plt.show()
```

### Critical crack length

```python
from fatgro import SingleEdgeCrackTensionGeometry

geometry = SingleEdgeCrackTensionGeometry(W=0.1)
a_c = geometry.critical_crack_length(
    sigma_max=150.0, K_c=60.0, crack_length_min=1e-3, crack_length_max=60e-3
)
print(f"{a_c * 1e3:.1f} mm")  # 23.9 mm
```

`None` is returned if `K_c` is not reached between the given limits.

### Comparing load interaction models

A single overload slows the crack down afterwards. The models differ in how much, and
their parameters must be calibrated for the material and load spectrum:

```python
from fatgro import (
    CenterCrackFiniteWidthGeometry,
    GeneralizedWillenborgModel,
    HuangMoanModel,
    WalkerLaw,
    WheelerModel,
    baseline_overload_history,
    simulate_crack_growth,
)

geometry = CenterCrackFiniteWidthGeometry(W=0.2)
law = WalkerLaw(C=6.9e-12, m=3.0, gamma=0.5)
history = baseline_overload_history(
    stress_min=10.0, stress_max=100.0, n_pre=1_000, overload_stress_max=200.0, n_post=50_000
)

models = {
    "No interaction": None,
    "Wheeler": WheelerModel(sigma_y=350.0, m=1.5),
    "Generalized Willenborg": GeneralizedWillenborgModel(sigma_y=350.0, SOLR=3.0, K_max_th=3.0),
    "Huang-Moan": HuangMoanModel(sigma_y=350.0, thickness=0.01, n=0.5, beta=0.3, beta1=0.5),
}
for name, model in models.items():
    result = simulate_crack_growth(
        geometry, law, history, initial_crack_length=10e-3, interaction_model=model
    )
    print(f"{name}: {result.final_crack_length * 1e3:.2f} mm")
# No interaction: 11.95 mm
# Wheeler: 10.28 mm
# Generalized Willenborg: 10.64 mm
# Huang-Moan: 10.07 mm
```

The Willenborg models act on the stress ratio, and should be used with a law that
depends on it, e.g. `WalkerLaw`, `FormanLaw` or `NasgroLaw`.

### Overloads and underloads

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

### NASGRO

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

### Crack growth from a measured load signal

Rainflow counting turns an irregular signal into load cycles, here a synthetic one
that is repeated 200 times:

```python
import numpy as np

from fatgro import (
    InfinitePlateGeometry,
    WalkerLaw,
    WheelerModel,
    find_rainflow_loadcycles,
    simulate_crack_growth,
)

rng = np.random.default_rng(seed=1)
signal = 60.0 + 25.0 * rng.standard_normal(2_000)

cycles = find_rainflow_loadcycles(signal, preserve_order=True, min_range=10.0)
result = simulate_crack_growth(
    InfinitePlateGeometry(Y0=1.12),
    WalkerLaw(C=6.9e-12, m=3.0, gamma=0.5),
    cycles * 200,
    initial_crack_length=5e-3,
    interaction_model=WheelerModel(sigma_y=350.0, m=1.5),
)
print(f"{result.final_crack_length * 1e3:.2f} mm")  # 5.28 mm
```

Use `preserve_order=True` with load interaction models. The cycles are then
returned in the order of their peaks, otherwise the overloads come too late.
Small cycles are left out with `min_range`.

The valley of a rainflow cycle may occur before its peak. `HuangMoanModel` takes
the valley as following the peak, so use `find_peak_valley_loadcycles` instead if
underloads are important. It pairs each peak with the next valley:

```python
from fatgro import find_peak_valley_loadcycles

signal = [10.0, 100.0, -50.0, 200.0, 10.0, 100.0, 10.0]
for cycle in find_peak_valley_loadcycles(signal, min_range=10.0):
    print(f"{cycle.stress_max:.0f} -> {cycle.stress_min:.0f}")
# 100 -> -50
# 200 -> 10
# 100 -> 10
```

This is not a rainflow count. Small cycles split the large ranges and must be
removed with `min_range`, otherwise the crack growth is underestimated.

### Adding your own geometry or growth law

Subclass `Geometry` and implement the geometry factor `Y`, or subclass
`CrackGrowthLaw` and implement `crack_growth_rate`. They then work with the rest of
the package:

```python
import math
from dataclasses import dataclass

from fatgro import CrackGrowthLaw, Geometry, constant_amplitude_history, simulate_crack_growth


@dataclass(frozen=True)
class SecantGeometry(Geometry):
    """Center crack in a plate of width W, with the secant width correction."""

    W: float

    def Y(self, crack_length: float) -> float:
        return math.sqrt(1.0 / math.cos(math.pi * crack_length / self.W))


@dataclass(frozen=True)
class TwoStageLaw(CrackGrowthLaw):
    """The lowest rate of two Paris lines."""

    C1: float
    m1: float
    C2: float
    m2: float

    def crack_growth_rate(self, inp) -> float:
        if inp.delta_K <= 0.0:
            return 0.0
        return min(self.C1 * inp.delta_K**self.m1, self.C2 * inp.delta_K**self.m2)


result = simulate_crack_growth(
    SecantGeometry(W=0.2),
    TwoStageLaw(C1=2.0e-14, m1=5.0, C2=6.9e-12, m2=3.0),
    constant_amplitude_history(stress_min=10.0, stress_max=100.0, n_cycles=100_000),
    initial_crack_length=5e-3,
)
print(f"{result.final_crack_length * 1e3:.2f} mm")  # 5.41 mm
```

Override `stress_intensity` when K is not proportional to the stress, for example
with a residual stress. The stress ratio is then calculated from K, not from the
nominal stresses:

```python
from fatgro import InfinitePlateGeometry, LoadCycle


@dataclass(frozen=True)
class ResidualStressGeometry(InfinitePlateGeometry):
    """Infinite plate with a uniform residual stress."""

    residual_stress: float = 0.0

    def stress_intensity(self, sigma: float, crack_length: float) -> float:
        return super().stress_intensity(sigma + self.residual_stress, crack_length)


geometry = ResidualStressGeometry(Y0=1.12, residual_stress=100.0)
cycle = LoadCycle(stress_min=0.0, stress_max=100.0)
print(f"{geometry.crack_growth_input(5e-3, cycle).R:.2f}")  # 0.50
```

New load interaction models subclass `LoadInteractionModel` and implement
`interaction`, which returns the modified crack growth input, and
`update_after_cycle`, which updates the memory of earlier cycles.

A worked textbook problem is found in
[examples/basic_simulation.py](examples/basic_simulation.py). It requires
`matplotlib`.

## Contributing

Bug reports, questions, corrections and new models are welcome. Open an
[issue](https://github.com/gunnstein/fatgro/issues) to report a bug, preferably with
a short script that reproduces it and the result you expected. Please also open an
issue before starting on a larger change, so the approach can be agreed first.

To contribute code:

1. Fork and clone the repository, and create a branch for the change.
2. Install the package in editable mode, together with `pytest`:

   ```bash
   pip install -e .
   pip install pytest
   ```

3. Make the change and add tests for it in `tests/`.
4. Check that all tests pass:

   ```bash
   python -m pytest
   ```

5. Open a pull request that explains what is changed and why.

For new laws, geometries and interaction models, please:

- give the equations, parameters, validity limits and a reference to the source in
  the docstring, and state any assumption made where the source is unclear,
- test against published values or a hand calculation where possible,
- export the class in `fatgro/__init__.py` and add it to the table in this README.

Comparisons with test data are particularly useful, also when the agreement is poor.

Note that `.gitignore` ignores everything that is not explicitly listed. New files
in `fatgro/` and `tests/` are included, but other files and folders must be added to
the list.

## License

MIT. See [LICENSE](LICENSE). Contributions are made under the same license.
