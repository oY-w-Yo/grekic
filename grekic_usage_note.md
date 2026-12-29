# GreKIC usage guide

GreKIC approximates a scalar function from finitely many observations.
`GreKInterpolator` handles point values. `GreKCollocator` handles linear
functionals, including point values. A solver is a model after a successful
`fit`. Use a fresh solver for the next experiment.

## Point samples

Provide a finite real point matrix of shape `(n, d)` and a length-`n`
vector of scalar targets. Both dimensions must be positive. Distinct sites
are needed for the usual strict positive definiteness guarantee. Queries
can contain repeated points or zero rows.

```python
import numpy as np
from grekic import (
    GaussianKernel, GreKInterpolator, KeepLastModelSelectionRule,
    point_selection_rule_from_config,
)

X = np.linspace(-1, 1, 17)[:, None]
y = np.sin(2 * X[:, 0])
s = GreKInterpolator(
    kernel=GaussianKernel(gamma=1.5),
    point_selection_rule=point_selection_rule_from_config("p_greedy"),
    max_centers=9,
    model_selection_rule=KeepLastModelSelectionRule(),
    retain_fit_state=True,
).fit(X, y, preselected_indices={0, 16})

q = np.array([[-0.8], [-0.1], [0.4]])
np.testing.assert_allclose(s.predict(q), s.kernel_expansion_.eval(q))
np.testing.assert_allclose(s.predict(q), s.get_newton_expansion().eval(q), atol=1e-10)
print(s.selected_centers_, s.selected_kernel_coefficients_)
print(s.result_summary()["model"]["selected_candidate_indices"])
```

`max_centers` is the total model budget, including the two endpoints.
The selected sites and coefficients are returned as independent arrays.
`predict(q)` returns a vector with one element per row. Use
`kernel_expansion_.evaluate(functional, q)` for a supported derivative of
the fitted point model.

## Checking repeated observations

Both solvers fit the supplied rows in their original order. They do not
scan for duplicates, merge rows or resolve conflicting targets. Repeated
observations are linearly dependent and can change the greedy path,
stopping point or residual statistics. Check data once before fitting
if duplicates are possible.

```python
import numpy as np
from grekic import build_training_data

rows = build_training_data([[0.], [1.], [0.]], [2., 3., 2.])
group, = rows.duplicate_groups()
assert group.indices == (0, 2) and not group.conflicting_targets
clean, keep, inverse = rows.deduplicate()
np.testing.assert_array_equal(keep, [0, 1])
np.testing.assert_array_equal(inverse, [0, 1, 0])
np.testing.assert_array_equal(clean.X_candidates[inverse], rows.X_candidates)
np.testing.assert_array_equal(clean.y_candidates[inverse], rows.y_candidates)
```

Pass `clean.X_candidates` and `clean.y_candidates` to the interpolator to
fit the reduced data. `keep` gives the original index of each retained row.
`inverse` maps each original index to the reduced data, including any
preselected indices. Only exact matches count. If targets disagree,
`deduplicate()` raises `ValueError` and the report identifies the group.
Inspect the data source before deciding how to handle the conflict.

## Generalized collocation

Take the Gaussian kernel `exp(-(x-y)²)`. At the origin, the value and first
derivative representers are `exp(-x²)` and `2x exp(-x²)`. Observations
`u(0)=1` and `u′(0)=2` select their sum.

```python
import numpy as np
from grekic import (
    BetaGreedyPointSelectionRule, CollocationData, FunctionalConditions,
    GaussianKernel, GeneralizedKernelEvaluator, GreKCollocator,
    KeepLastModelSelectionRule, PartialDerivativeFunctional, ValueFunctional,
)

dx = PartialDerivativeFunctional((1,))
data = CollocationData((
    FunctionalConditions("value", [[0.0]], [1.0], ValueFunctional()),
    FunctionalConditions("slope", [[0.0]], [2.0], dx),
))
ev = GeneralizedKernelEvaluator(GaussianKernel(gamma=1.0))
model = GreKCollocator(
    ev, BetaGreedyPointSelectionRule(beta=0.0), max_terms=2,
    model_selection_rule=KeepLastModelSelectionRule(),
    normalize_conditions=True,
    retain_fit_state=True,
).fit(data)

x = np.linspace(-1, 1, 5)
g = np.exp(-x**2)
np.testing.assert_allclose(model.predict(x[:, None]), (1 + 2*x)*g, atol=1e-14)
np.testing.assert_allclose(model.evaluate(dx, x[:, None]), (2 - 2*x - 4*x*x)*g, atol=1e-14)
np.testing.assert_allclose(ev.assemble_matrix(data, data), np.diag([1., 2.]))
```

Groups have distinct, nonempty names. Global indices follow group order
and then row order. `data.condition(i)` resolves one scalar constraint.
A point may carry several types of observation. For `CollocationData`,
`data.duplicate_groups()` and `clean, keep, inverse = data.deduplicate()`
use global indices across groups. Pass `clean` directly to `fit`. Cleaning
keeps the first occurrence and its bound parameters, dropping empty groups.
Built-in observations match by point, functional type and bound parameters.
Custom functionals require a reliable identity or equality comparison.
A duplicate-free report does not establish linear independence.

### Operators and coefficients

- `ValueFunctional()` takes a value. `PartialDerivativeFunctional((1, 0))`
  takes the first coordinate derivative in two dimensions.
- `DirectionalDerivativeFunctional(directions)` takes one direction per row.
  `neumann_functional(normals)` requires nonzero normals and preserves their
  lengths. `robin_functional(normals, alpha=a, beta=b)` applies
  `a u + b ∂ₙu`. At least one multiplier must be nonzero at each site.
- `LaplacianFunctional()` takes the Laplacian.
  `second_order_elliptic_functional(diffusion, reaction)` applies
  `−diffusion(x) Δu + reaction(x) u`. Coefficients multiply the observed
  values. No derivative acts on a coefficient.
- `LinearCombinationFunctional` accepts a tuple of `FunctionalTerm`
  instances. Coefficients can be real scalars, aligned vectors or callables
  taking a point matrix and returning a scalar or vector. Training binds
  these values to their sites. A query binds its own values.

For a two-dimensional elliptic problem, build interior and boundary groups
separately. Here, the boundary condition uses a different multiplier at
each point.

```python
from grekic import robin_functional, second_order_elliptic_functional

pde = second_order_elliptic_functional(lambda X: 1 + X[:, 0]**2, 0.5)
bc = robin_functional([[1., 0.], [0., 1.]], alpha=[1., 0.], beta=1.)
```

### Normalization and external reconstruction

For observations λᵢ with representers vᵢ, let Gᵢⱼ be their Gram matrix
and D the diagonal matrix with entries √Gᵢᵢ. Normalization requires a
finite, positive diagonal. The switches are mutually exclusive.

| Options | Linear system | Inputs to point selection | Accuracy tests |
|---|---|---|---|
| Both off, the default | G, y | Original | Original |
| `normalize_conditions=True` | D⁻¹GD⁻¹, D⁻¹y | Normalized | Normalized |
| `normalize_selection_only=True` | G, y | Normalized | Original |

`selected_condition_indices_`, `selected_representer_coefficients_` and
`selected_condition_scales_` are in the same selection order. The latter
two describe the system that was solved. Divide coefficients by the
selected scales to multiply a query matrix in original units. The scales
are ones unless the whole system was normalized.
`model.kernel_expansion_.coefficients` provides that quotient directly.

## Selection, continuation and stopping

`BetaGreedyPointSelectionRule(beta=...)` maximizes
`|r|^β P^(1−β)` for finite positive β and uses the following named rules.

| Factory name | β | Ranking quantity |
|---|---:|---|
| `p_greedy` | 0 | Current power P |
| `f_times_p_greedy` | 0.5 | Geometric mean of absolute residual and power |
| `f_greedy` | 1 | Absolute residual |
| `f_over_p_greedy` | ∞ | Absolute residual divided by power |

Use `point_selection_rule_from_config("beta_greedy", beta=2.0)` for a
specific exponent. Logarithms preserve ranking at extreme scales. No
score floor is enabled by default. An explicit `residual_floor` or
`power_floor` applies to mixed scoring. For pure residual or power
selection the floor affects only the reported score. Rules dividing by
power require P>0 even with a floor. A tie favors positive power, then
the smallest original index.

Both solvers accept `fit(..., preselected_indices=...)`. Use a set, a
sequence or a one-dimensional integer array. Repeated indices count once.
The solver constructs the entire set in descending current pivot order,
breaking ties by index. Enumeration order has no effect. Every index
counts toward `max_centers` or `max_terms`. An invalid initial pivot
rejects the fit. A small positive relative pivot at or below machine
epsilon in squared units produces a numerical warning. Preselection does
not apply the greedy `power_tol` cutoff.

For m preselected observations, successful greedy step t gives size m+t.
An initial nonempty set is model 0. It can stop immediately, win model
selection, or be extended. An empty start must complete one successful
extension before a model can be retained.

| Constructor argument | Criterion on the current solve scale |
|---|---|
| `residual_tol` | Training residual RMSE ≤ threshold |
| `residual_max_tol` | Largest absolute training residual ≤ threshold |
| `power_max_tol` | Largest remaining power ≤ threshold |

Each threshold defaults to zero, which disables its test.
`stopping_mode="all"` requires all active tests at the same step.
`"any"` suffices when one active test passes. Separately, `power_tol`
defaults to `1e-14` and guards the selected pivot before the Newton
update. A failed extension adds no record. If the actual new diagonal
is nonpositive, GreKIC warns and stops before adding it. A dividing rule
without an eligible candidate stops the path. Direct `select` raises
`ValueError` in that case. If no model can be retained, `fit` raises
`ValueError`. A failed fit can be retried.

### Which model is kept?

The default minimizes `residual_max`, keeping the earliest minimum.
`BestScoreModelSelectionRule(score_name="residual_rmse")` changes the
metric. `KeepLastModelSelectionRule()` keeps the terminal prefix. Each
candidate must supply a valid metric. With preselection the initial
model has no single-step scores. Without preselection, selecting by
`selection_log_score` admits negative infinity at a true zero.
A retained prefix need not meet an accuracy target reached by the last
step. Check `result_summary()["model"]["meets_tolerance"]` when a target
was enabled.

## Diagnostics and persistence

- `n_selected_` is the retained size, `n_selected_full_` the terminal
  size. `retained_iteration_` counts greedy additions to the initial set.
  `stop_reason_` describes the full path.
- `history_.records` holds one immutable record per successful extension.
  Scores, selected residual and selected power describe the input to
  selection. The normalizer and signed Newton coefficient refer to the
  update. Quality indicators are measured afterwards. When either
  normalization is active, `raw_` and `normalized_` fields give both scales.
- `result_summary()` contains `initial_model`, `terminal_model`, `model`,
  `training_history` and metadata. It supports
  `json.dumps(summary, allow_nan=False)`. Infinite scores serialize as
  `"inf"` or `"-inf"`. Missing scores serialize as `null`.
  `predict_summary()` describes the most recent successful point prediction.
- `retain_fit_state=True` keeps data and the retained numerical state.
  `retained_state_.at_iteration(t)` reconstructs a prefix up through the
  retained step. The initial vectors refer to the zero approximation.
  Use `at_iteration(0)` for a complete preselected model. Later discarded
  steps have scalar records only. For `n` observations and `k` retained
  terms, the stored basis uses `8 * n * k` bytes. Its read-only prefixes
  share storage. Fitting allocates working space for the full budget,
  capped at the number of observations. If a writable view is still live,
  finalization copies the retained columns to protect the model.
- `GreKInterpolator.estimate_cond()` estimates the retained Gram condition
  number using a dense eigendecomposition. `store_cond=True` enables a
  potentially very expensive estimate at each supported step, for up to
  2,000 centers with a strict positive definiteness guarantee. An unresolved
  nonpositive minimum eigenvalue produces a warning and `NaN`, or
  `None` in history. This does not certify singularity.

Save with `s.save(path)` and restore with `GreKInterpolator.load(path)` or
`GreKCollocator.load(path)`. Load only trusted pickle files. The default
keeps prediction, supported functional evaluation, the kernel expansion
and lightweight metadata. Native pickle behaves the same way.
`s.save(path, mode="full")` also keeps history and fit diagnostics.
It may be very slow and consume substantial memory and disk space.
Recovering the Newton expansion requires both `retain_fit_state=True`
at fit time and a full save. Every load is an independent fitted instance.

## Independent expansions

A representation requires ordered terms and coefficients. A Newton basis
additionally requires a positive definite ordered Gram matrix. Positive
rescaling of each term leaves this orthonormal basis unchanged.

```python
import numpy as np
from grekic import GaussianKernel, KernelExpansion, NewtonBasis, NewtonExpansion

k = GaussianKernel(gamma=1.0)
centers = np.array([[0.], [1.]])
c = np.array([0.3, -0.5])
s = KernelExpansion.from_kernel(k, centers, c)
basis = NewtonBasis.from_kernel(k, centers)
L = np.linalg.cholesky(k.eval(centers, centers))
n = NewtonExpansion(basis, L.T @ c)
q = np.array([[0.1], [0.8]])
np.testing.assert_allclose(s.eval(q), n.eval(q), atol=2e-15)
```

For generalized terms, use `ObservationGroup` and `Observations` from
`grekic.kernel` to bind a functional to sites without targets.

```python
from grekic import (
    GaussianKernel, GeneralizedKernelEvaluator, KernelExpansion,
    NewtonBasis, PartialDerivativeFunctional, ValueFunctional,
)
from grekic.kernel import ObservationGroup, Observations

terms = Observations((
    ObservationGroup(ValueFunctional(), [[0.]]),
    ObservationGroup(PartialDerivativeFunctional((1,)), [[0.]]),
))
ev = GeneralizedKernelEvaluator(GaussianKernel(gamma=1.0))
s = KernelExpansion.from_generalized_kernel(ev, terms, [1., 1.])
b = NewtonBasis.from_generalized_kernel(ev, terms)
assert b.eval([[0.], [0.5]]).shape == (2, 2)
```

Each representation supports `eval(X)` and `evaluate(functional, X)`.
For m query points the two expansions return length m vectors and the
basis returns an m by n matrix. Native pickle preserves the three objects.
A fitted solver already supplies its kernel expansion and can extract
a retained Newton expansion without reassembling the Gram matrix.

## Extension points

`grekic.kernel` provides `Kernel`, `RBFKernel`, differential function
classes and the directed `FunctionalPairRegistry`. Register a pair for
each required orientation. A formula takes the kernel, row functional,
row points, column functional and column points, in that order. An
optional diagonal formula takes the kernel, both functionals and one
point matrix. Use `create_default_functional_pair_registry()` for an
independent set of built-ins. An explicit pair takes precedence over
generic partial derivatives. Use `assemble_matrix`, `assemble_column`,
`assemble_diagonal` or `eval_prod` on the evaluator. Optional
`row_chunk_size` and `column_chunk_size` bound intermediate blocks.

The standard projection and error bounds assume a positive semidefinite
kernel, continuous linear observations and a target in the corresponding
RKHS. For such a target the pointwise error is at most the power times
the RKHS norm of the residual. A successful numerical fit alone does not
establish these assumptions. For half-integer Matérn kernels at positive
inverse length scale, the maximum RKHS observation orders for 3/2, 5/2,
7/2 and 9/2 are 1, 2, 3 and 4 respectively. Built-in mixed partial
evaluation supports up to two derivatives per side within that range.
`ValueError` signals a known mathematical restriction. An admissible
operation without a formula raises `NotImplementedError` or the more
specific missing-derivative exception. Custom radial profiles must
supply analytical differentiation for generalized assembly. Their legacy
finite-difference entry points warn. The Gaussian convention is
`exp(−gamma r²)`, while Matérn uses `gamma` as inverse length scale.

`grekic.greedy` supplies `BasePointSelectionRule` and
`BaseModelSelectionRule`. A rule provides `rule_name`, `to_dict()` and
`select(...)`. A point rule receives absolute residuals, powers and a
selected mask and returns `PointSelectionResult` with the candidate
index, corresponding residual magnitude and power, and rule name. A model
rule receives a list of scalar records, including step 0 when applicable,
and returns `ModelSelectionResult` with a consistent step and size.
There is no need to change the fitted solver to implement either policy.
The mutable path workspace and loop are implementation details.
Use `preselected_indices` to start from an initial space. To inspect
retained prefixes, request `retain_fit_state=True` and call
`retained_state_.at_iteration(t)`. Keep custom definitions consistent throughout a
fit and any subsequent queries. Custom components must themselves be
pickleable for persistence.

## Migration from the flat layout

1. Reinstall the checkout, or add `Codebase/grekic/src` alongside the
   path used for sibling packages. Verify `grekic.__file__`. Old public
   imports remain available, including `grekic.interpolation.data`,
   `grekic.greedy.process` and the collocation data, registry and
   generalized-kernel modules.
2. Create a new solver for each successful fit. Use copies for mutable
   analysis and `history_.records_to_dicts()` for independent records.
   Use actual Python booleans for switches and finite real tolerances.
   Complex inputs, zero-dimensional sites and nonfinite queries are rejected.
   [Check for duplicates](#checking-repeated-observations) separately if needed.
3. For experiments relying on the old small-residual floor, explicitly
   request `residual_floor=1e-300`. Distances use coordinate differences.
   Selected powers are set to exact zero. Near ties or stopping thresholds
   may yield different paths. Exceeding the number of candidates can now
   report `all_candidates_selected` in both solvers.
4. With preselected observations, use `iteration` for additions
   and `n_selected` for cumulative size. Use the original solver for a
   full save. Missing diagnostics on a compact load raise `RuntimeError`.
