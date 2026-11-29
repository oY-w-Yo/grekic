# GreKIC

Greedy Kernel Interpolation and Generalized Collocation. Pure NumPy, with no
scikit-learn dependency.

## Install

Install directly from GitHub:

```bash
pip install git+https://github.com/oY-w-Yo/grekic.git
```

Or clone the repo and run from the project root:

```bash
pip install -e .
```

After installation, `from grekic import GreKInterpolator` works from anywhere.

## Quick start

```python
import numpy as np
from grekic import GreKInterpolator, BetaGreedyPointSelectionRule, kernel_from_config

# training data
X = np.random.randn(200, 3)
y = np.sin(X[:, 0])

# solver
model = GreKInterpolator(
    kernel=kernel_from_config("matern32", gamma=1.0),
    point_selection_rule=BetaGreedyPointSelectionRule(beta=1.0),
    max_centers=50,
)
model.fit(X, y)

# predict
pred = model.predict(X)
rmse = np.sqrt(np.mean((pred - y) ** 2))
print(f"RMSE: {rmse:.6e}, centers: {model.n_selected_}")
```

For the detailed working usage note, see
[`grekic_usage_note.md`](grekic_usage_note.md).

## Package structure

- `kernel`: kernel families and differential evaluation
- `utils`: validation and distance utilities
- `greedy`: the shared greedy process, candidate selection, and model selection
- `interpolation`: function-approximation data and `GreKInterpolator`
- `collocation`: generalized functional data, functional kernels, and
  `GreKCollocator`

The package root is the primary public import surface; module-specific imports
use the `kernel`, `greedy`, `interpolation`, `collocation`, and `utils`
subpackages.

## Dependencies

- Python >= 3.10
- NumPy

## Tests

From the repository root, run:

```bash
python -m pytest -q
```
