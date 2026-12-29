# GreKIC

GreKIC is a NumPy package for greedy kernel methods. Fit a function from
point samples, solve a generalized interpolation problem with linear
observations, or assemble and study the numerical components separately.

## Install

Use Python 3.10 or later. From a checkout, install into the environment that
runs your experiments.

```bash
python -m pip install -e .
```

For an installation from the published repository, use
`python -m pip install git+https://github.com/oY-w-Yo/grekic.git`. The only
runtime dependency is NumPy. The source package lives in `src/grekic`.
After upgrading an older editable checkout, reinstall it and check
`python -c "import grekic; print(grekic.__file__)"`.

## Approximate a function

```python
import numpy as np
from grekic import BetaGreedyPointSelectionRule, GaussianKernel, GreKInterpolator

X = np.linspace(-1, 1, 101)[:, None]
y = np.sin(3 * X[:, 0])
model = GreKInterpolator(
    kernel=GaussianKernel(gamma=2.0),
    point_selection_rule=BetaGreedyPointSelectionRule(beta=1.0),
    max_centers=20,
    residual_max_tol=1e-8,
).fit(X, y)

query = np.array([[-0.7], [0.15], [0.45]])
prediction = model.predict(query)
print(prediction, model.n_selected_, model.stop_reason_)
print(model.result_summary()["model"]["quality"])
```

Each successful step adds one representer to an ordered Newton basis.
The default model rule keeps the earliest prefix with the smallest maximum
training residual. `model.predict` evaluates that retained prefix. Request
`KeepLastModelSelectionRule()` to use the terminal prefix.

If observations may repeat, [check or clean them explicitly](grekic_usage_note.md#checking-repeated-observations)
before fitting. Both solvers preserve the supplied rows.

## Where to start

- [Using the solvers](grekic_usage_note.md#point-samples) covers preselected
  observations, stopping, history and persistence.
- [Generalized collocation](grekic_usage_note.md#generalized-collocation)
  fits a value and a partial derivative at one site and checks the exact answer.
- [Expansions](grekic_usage_note.md#independent-expansions) constructs kernel
  sums and ordered orthonormal bases without training data.
- [Extending GreKIC](grekic_usage_note.md#extension-points) explains
  mathematical assumptions, user-defined rules and reusable components.
- [Migration](grekic_usage_note.md#migration-from-the-flat-layout) lists
  behavior changes relevant to existing experiments.

## Tests

```bash
python -m pip install -e '.[test]'
python -m pytest
python -m pytest tests/unit
python -m pytest tests/behavior
python -m pytest -m "not slow"
```

The default run includes the slower numerical checks. The
[test guide](tests/README.md) lists the independent references and the
scope of each group. Cross-package experiments have their own environments.
