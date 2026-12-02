# GreKIC Usage Note

GreKIC provides greedy kernel interpolation and greedy generalized kernel
collocation. Both solvers use the same Newton-basis greedy process while
keeping their data and evaluation semantics separate.

## 1. Public solvers

- `GreKInterpolator`: point-value function approximation from training pairs
  `(X, y)`.
- `GreKCollocator`: generalized collocation from named groups of linear
  functional conditions.

The package root is the main public import surface:

```python
from grekic import GreKCollocator, GreKInterpolator, GaussianKernel
```

The solver-specific package imports are also public:

```python
from grekic.interpolation import GreKInterpolator
from grekic.collocation import GreKCollocator
from grekic.kernel import GaussianKernel
```

## 2. Package structure

```text
grekic/
├── kernel/
│   ├── kernels.py
│   └── differentiation.py
├── utils/
│   ├── distances.py
│   └── validation.py
├── greedy/
│   ├── process.py
│   ├── history.py
│   ├── candidate_selection.py
│   └── model_selection.py
├── interpolation/
│   ├── data.py
│   └── interpolator.py
└── collocation/
    ├── data.py
    ├── functional_registry.py
    ├── generalized_kernel.py
    └── collocator.py
```

Responsibilities:

- `kernel`: kernel families and differential kernel evaluation;
- `utils`: shared validation and distance computations;
- `greedy`: the solver-independent greedy path, history, candidate selection,
  and retained-model selection;
- `interpolation`: point-value training data and `GreKInterpolator`;
- `collocation`: linear-functional conditions, functional-kernel evaluation,
  and `GreKCollocator`.

The dependency direction is:

```text
kernel + utils + greedy
          ├── interpolation
          └── collocation
```

Interpolation and collocation do not depend on each other.

## 3. Greedy kernel interpolation

### 3.1 Construction and fitting

```python
import numpy as np

from grekic import (
    GreKInterpolator,
    Matern32Kernel,
    model_selection_rule_from_config,
    point_selection_rule_from_config,
)

X = np.linspace(-1.0, 1.0, 201)[:, None]
y = np.sin(3.0 * X[:, 0])

model = GreKInterpolator(
    kernel=Matern32Kernel(gamma=1.0),
    point_selection_rule=point_selection_rule_from_config("f_greedy"),
    model_selection_rule=model_selection_rule_from_config("keep_best_rmax"),
    max_centers=40,
)

model.fit(X, y)
y_pred = model.predict(X)
summary = model.result_summary()
```

`fit(X, y)` selects centers from the rows of `X`. Model selection retains a
prefix of the generated greedy path; it does not refit the selected centers
with a different objective.

### 3.2 Important fitted results

```text
training_data_                  validated interpolation data
history_                        scalar records for the full greedy path
retained_iteration_             retained prefix length
retained_state_                 numerical state of the retained prefix
n_selected_                     retained center count
n_selected_full_                full greedy-path center count
selected_centers_               retained center coordinates
selected_kernel_coefficients_   coefficients in the selected-kernel basis
fit_time_sec                    fit wall time
```

Prediction uses the selected-kernel representation directly:

```text
kernel.eval_prod(X_query, selected_centers_,
                 selected_kernel_coefficients_)
```

## 4. Greedy generalized collocation

### 4.1 Conditions and functional kernel

One collocation problem is a `CollocationData` object containing named
`FunctionalConditions` groups. Each group specifies:

- collocation points;
- target values;
- one linear functional family.

`CollocationData.condition(global_index)` resolves one flattened entry to a
`CollocationCondition`, containing its group and local identity, point, target,
and a functional whose point-dependent metadata has been restricted to that
point.

The following example combines an elliptic interior operator with Dirichlet
point values:

```python
import numpy as np

from grekic import (
    CollocationData,
    FunctionalConditions,
    GeneralizedKernelEvaluator,
    GaussianKernel,
    GreKCollocator,
    ValueFunctional,
    point_selection_rule_from_config,
    second_order_elliptic_functional,
)

interior_points = np.linspace(0.1, 0.9, 9)[:, None]
boundary_points = np.array([[0.0], [1.0]])

data = CollocationData((
    FunctionalConditions(
        name="interior",
        collocation_points=interior_points,
        targets=np.ones(len(interior_points)),
        functional=second_order_elliptic_functional(
            diffusion=1.0,
            reaction=0.0,
        ),
    ),
    FunctionalConditions(
        name="dirichlet",
        collocation_points=boundary_points,
        targets=np.zeros(len(boundary_points)),
        functional=ValueFunctional(),
    ),
))

kernel = GaussianKernel(gamma=1.0)
model = GreKCollocator(
    generalized_kernel_evaluator=GeneralizedKernelEvaluator(kernel),
    point_selection_rule=point_selection_rule_from_config("f_greedy"),
    max_terms=10,
    normalize_conditions=True,
)

model.fit(data)
u = model.predict(np.linspace(0.0, 1.0, 101)[:, None])
summary = model.result_summary()
```

`predict(points)` evaluates point values. The more general interface

```python
model.evaluate(functional, points)
```

evaluates the retained approximation under any functional pair supported by
`GeneralizedKernelEvaluator`.

### 4.2 Implemented functional system

The current functional building blocks are:

- `ValueFunctional`;
- `DirectionalDerivativeFunctional`;
- `LaplacianFunctional`;
- `FunctionalTerm`;
- `LinearCombinationFunctional`;
- `second_order_elliptic_functional(diffusion, reaction)`;
- `neumann_functional(normals)`;
- `robin_functional(normals, alpha=..., beta=...)`.

`GeneralizedKernelEvaluator` evaluates all primitive pairs among
`ValueFunctional`, `DirectionalDerivativeFunctional`, and `LaplacianFunctional`
(for `GaussianKernel` and `Matern52Kernel`). Primitive pair evaluation is
supplied by `FunctionalPairRegistry`; constant-coefficient linear combinations
are expanded recursively by the evaluator.

### 4.3 Selected conditions and diagnostics

```text
collocation_data_                     validated condition groups
history_                              full greedy-path history
retained_iteration_                   retained prefix length
n_selected_                           retained condition count
n_selected_full_                      full greedy-path condition count
selected_condition_indices_           flattened retained indices
selected_representer_coefficients_    retained representer coefficients
condition_scales_                     normalization scales
selected_condition_scales_            retained-condition scales
fit_time_sec                          fit wall time
```

`CollocationData.condition(global_index)` maps a flattened selected index back
to its complete scalar condition. This keeps the greedy process flat while
preserving the semantic identity and point-aligned functional metadata of every
selected condition.

With `normalize_conditions=True`, each condition is scaled by the square root
of its generalized-kernel diagonal before the shared greedy process runs.

## 5. Shared greedy process

Both public solvers use `grekic.greedy.process` for:

1. initialization of residual and power candidates;
2. candidate eligibility and selection;
3. Newton-basis construction and state updates;
4. scalar history recording;
5. stopping decisions;
6. retained-prefix extraction.

Solver wrappers supply the problem-specific pieces:

```text
GreKInterpolator:
    point-value targets and ordinary kernel columns

GreKCollocator:
    functional targets and generalized-kernel columns
```

Candidate selection and model selection remain separate policies.

## 6. Selection rules

Named candidate-selection rules:

```text
p_greedy          beta = 0
f_times_p_greedy  beta = 0.5
f_greedy          beta = 1
f_over_p_greedy   beta = infinity
beta_greedy       user-specified beta
```

For finite beta, the score is

```text
score_beta(x) = |r(x)|^beta * P(x)^(1-beta).
```

The implementation compares logarithmic scores for numerical stability and
stores the ordinary score for diagnostics.

Model selection chooses the retained prefix after the greedy path has been
generated. Available policies include `KeepLastModelSelectionRule` and
`BestScoreModelSelectionRule`.

## 7. Result summaries

Both solvers provide JSON-safe `result_summary()` output containing:

- validated data metadata;
- solver configuration;
- stop reason and fit time;
- retained-model size and selected indices;
- coefficient statistics;
- residual and power quality indicators;
- full scalar training history.

`GreKInterpolator.predict_summary()` additionally reports the point count,
center count, and wall time of the most recent prediction.

## 8. Canonical imports

Public objects are available from the package root. Module-specific imports use
the canonical subpackages:

```python
from grekic.interpolation import GreKInterpolator, TrainingData
from grekic.collocation import GreKCollocator, GeneralizedKernelEvaluator
from grekic.kernel import GaussianKernel
from grekic.greedy import (
    GreedyHistory,
    model_selection_rule_from_config,
    point_selection_rule_from_config,
)
```
