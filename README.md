# GreKIC

GreKIC is a NumPy package for greedy kernel interpolation and collocation.
Given point values or linear functional conditions, it selects a subset,
constructs a Newton basis incrementally and returns a solution in the
standard basis. Training needs the diagonal and selected kernel columns.

## Install

Use Python 3.10 or later. From a checkout run `python -m pip install -e .`.
Check the loaded version with `python -c "import grekic; print(grekic.__file__)"`.
NumPy is the only runtime dependency.

## Interpolation

```python
import numpy as np
from grekic import GaussianKernel, GreKInterpolator, point_selection_rule_from_config

X = np.linspace(-1, 1, 41)[:, None]
y = np.sin(3 * X[:, 0])
solver = GreKInterpolator(
    GaussianKernel(gamma=2), point_selection_rule_from_config("f_greedy"),
    max_centers=12, residual_max_tol=1e-8,
).fit(X, y)
values = solver.predict([[0.15], [0.35]])
print(solver.selected_indices_, solver.retained_quality_)
```

## Collocation

At the same point, impose a value and a first derivative. Each group
specifies points, an operator and the corresponding scalar targets.

```python
from grekic import GaussianKernel, GreKCollocator, Operator, BetaGreedyPointSelectionRule

solver = GreKCollocator(
    GaussianKernel(gamma=2), BetaGreedyPointSelectionRule(1),
    max_functionals=2, normalize_conditions=True,
)
solver.fit(
    X=([[0.0]], [[0.0]]),
    L=(Operator(value=1), Operator(gradient=[1])),
    y=([3.0], [4.0]),
)
print(solver.predict([[0.0]]), solver.evaluate(Operator(gradient=[1]), [[0.0]]))
```

See [Usage](docs/USAGE.md) for grouped inputs, stopping and model selection,
custom kernels, analysis, persistence and migration. See [Tests](tests/README.md)
for independent numerical checks and the test suite.
