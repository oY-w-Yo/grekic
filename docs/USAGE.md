# GreKIC usage guide

GreKIC approximates a scalar function from finitely many observations.
`GreKInterpolator` handles point values. `GreKCollocator` handles linear
functionals, including point values. A solver is a model after a successful
`fit`. Use a fresh solver for the next experiment.

## Migrating polynomial kernels

The built-in `PolynomialKernel` and the `"polynomial"` factory option have
been removed. To reopen a trusted model that stored this class, use the
GreKIC revision that created it in a separate environment. Revision
`12b8e97` also contains the class. For new experiments, use the public
`Kernel` interface to supply a custom kernel. Changing the kernel family
changes the interpolation problem.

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
  takes the first coordinate derivative in two dimensions. Use one
  multi-index per group, with one nonnegative integer per dimension.
  An all-zero index is valid.
- `DirectionalDerivativeFunctional(directions)` takes one direction per row.
  Lengths are preserved. A zero direction gives a zero observation.
  `neumann_functional(normals)` requires nonzero normals and preserves their
  lengths. `robin_functional(normals, alpha=a, beta=b)` applies
  `a u + b ∂ₙu`. At least one multiplier must be nonzero at each site.
- `LaplacianFunctional()` takes the Laplacian.
  `second_order_elliptic_functional(diffusion, reaction)` applies
  `−diffusion(x) Δu + reaction(x) u`. Coefficients multiply the observed
  values. No derivative acts on a coefficient.
- `LinearCombinationFunctional` accepts a tuple of `FunctionalTerm`
  instances, including nested combinations. Each coefficient is a finite
  real scalar, an aligned vector of shape `(n,)` or a callable returning
  either. Binding calls it once on the full ordered point matrix. For
  nonlocal observations without anchor points, use scalars or vectors.
  Subsets, permutations, blocks and saved models keep the bound values.
  Bind a new observation when parameters change.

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
specific exponent. Mixed rules rank candidates by floating-point log scores
computed from the factors. For β > 2 and ratios close to one, the ordinary
score also uses the stable log ratio to avoid magnifying a rounding error
in the ratio. A raw score can round to zero while its log score
remains finite. Rounding can separate an algebraic tie or collapse nearby
scores to the same value. The tie rule applies to the actual comparison
values, with no tolerance or higher-precision second pass. No score floor
is enabled by default. An explicit `residual_floor` or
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
Model selection compares the requested recorded field. The first equal
minimum wins. Rounding can change the order of nearly equal scores.
With selection-only normalization, `selection_score` and
`selection_log_score` use normalized inputs, while `residual_max` and
`residual_rmse` stay in the original units.

A retained prefix can precede the step that triggered an accuracy stop.
The stop uses the recurrence, which can lose significant digits even
for a well-conditioned selected system. Use the independent evaluation
below when accuracy matters.

## Checking a particular iteration

Set `retain_fit_state=True` before fitting either solver. Verification
runs only on request. For example, to inspect the delivered model, use

```python
report = model.verify_iteration(model.retained_iteration_)
raw = report["raw"]
for source in ("recorded", "newton", "representer"):
    print(source, raw[source]["residual_rmse"], raw[source]["residual_max"])
print(raw["discrepancy_rmse"], raw["discrepancy_max"], raw["discrepancy_argmax"])
```

Step zero is the complete initial model, or the zero function without
preselection. Any step through the retained step is available. The solver
uses the original record at that step and evaluates each expansion on
all training observations. Earlier prefixes require their own triangular
solve. If division during that solve rounds a nonzero coefficient to
zero, verification raises `FloatingPointError` for that step. The fitted
model remains usable. Newton evaluation can be expensive at large budgets.

`newton_residual` and `representer_residual` contain targets minus computed
values in original training order and units. Discrepancies compare the two
predictions directly. The index is the first global row attaining the
largest absolute difference. With either collocation normalization mode,
`report["normalized"]` gives the same metrics after row-wise scaling.
Agreement between expansions alone cannot certify accuracy. The report
does not change stopping, selection, history, or prediction metadata.

The solver checks for loss of required signals during normalization,
nonfinite coefficients, and divisions that round a nonzero numerator to
zero. During fitting, a detected failure leaves the solver unfitted and
available for a retry. During `verify_iteration(t)`, a nonzero coefficient
lost in back substitution or in restoring the original scale raises
`FloatingPointError` with the step and operation. That call produces no
report. The fitted model remains usable.
A product can already have rounded to zero inside a dot product
before the division, even when the exact final coefficient is representable.
Verification cannot detect every such loss.

### Floating-point limits

GreKIC uses standard double precision. It combines matching derivative
terms [when permitted](#which-terms-can-be-combined) and uses scaled
norms or logarithms where useful.
It does not recover individual underflowed products or reconstruct the
tails of exponentials. A tiny squared distance may round to zero even if
the distance remains representable. A Gaussian or Matérn exponential may
vanish before multiplication by a large polynomial or derivative factor.
For example, at distance 2⁻²⁰⁰ with Gaussian gamma = 800 × 2⁴⁰⁰, the
exponential rounds to zero. At (0, 2⁻²⁰⁰) the first two derivatives in
the first coordinate are about 9.43 × 10⁻²⁸⁵ and 2.42 × 10⁻²²¹. Both
can be lost in a derivative observation even though each fits in binary64.
If these scales matter, compare the affected quantities with an independent
reference. Agreement between two expansions that share a kernel cannot
rule out a common kernel error.

## Diagnostics and persistence

- `n_selected_` is the retained size, `n_selected_full_` the terminal
  size. `retained_iteration_` counts greedy additions to the initial set.
  `stop_reason_` describes the full path.
- `history_.records` holds one immutable record per successful extension.
  Scores, selected residual and selected power describe the input to
  selection. The normalizer and signed Newton coefficient refer to the
  update. Quality indicators are measured afterwards. When either
  normalization is active, `raw_` and `normalized_` fields give both scales.
- `result_summary()` builds a snapshot of `initial_model`, `terminal_model`,
  `model`, the full `training_history` and fit metadata on demand. The result
  supports `json.dumps(summary, allow_nan=False)`. Missing values become
  `null`, NaN becomes `"nan"` and infinities become `"inf"` or `"-inf"`.
  Integers beyond Python's current decimal conversion limit become
  `"int_overflow"` or `"-int_overflow"`.
- Sets become lists in unspecified order. Mapping keys become strings,
  with a suffix on converted keys when needed to preserve distinct entries.
  Unsupported values use their text or a type label such as `"<MyType>"`.
  These substitutions affect only the summary.
- Model selection and `history_.records` keep the exact numbers. Use
  `history_.records_to_dicts()` for exact integer scores. The convenience
  array from `history_.get_field_values()` converts to float and can lose
  precision or overflow for large integers.
- `predict_summary()` describes the most recent successful point prediction.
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
  Custom radial kernels, including subclasses of built-in families,
  default to no strict positive definiteness guarantee. Pass `is_spd=True`
  only if the definition guarantees it on every set of distinct points.

Save with `s.save(path)` and restore with `GreKInterpolator.load(path)` or
`GreKCollocator.load(path)`. Load only trusted pickle files. The default
keeps prediction, supported functional evaluation, the kernel expansion
and lightweight metadata. Native pickle behaves the same way.
`s.save(path, mode="full")` also keeps history and fit diagnostics.
It may be very slow and consume substantial memory and disk space.
Recovering the Newton expansion requires both `retain_fit_state=True`
at fit time and a full save. Every load is an independent fitted instance.
A compact reload lacks the original history. Trying to save it in full
mode raises `RuntimeError`. Use the original solver for a full save.
Both formats preserve the original selected observations, their bound
parameters and the origin of registered formulas. A readable older
registry without origin information is treated as manually populated.
Its queries may require additional derivatives.

Older full pickles from `d42e234` lack the fit configuration snapshot
required by `result_summary()`. To recover the original summary, open the
trusted file in its original environment and export the summary there.

## Independent expansions

A nonempty query requires the directed pairs for every term in the
supplied kernel sum, even when a coefficient is zero. An empty point
query requires no pairs.

For either standalone `NewtonBasis` constructor, supply observations
whose representers are linearly independent. Distinct observations alone
do not guarantee this. The constructors check the numerical factorization.
They do not screen for duplicates or certify independence. Positive
rescaling of each term leaves the orthonormal basis unchanged.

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

For row observations λᵢ and column observations μⱼ,
`GeneralizedKernelEvaluator` computes Gᵢⱼ = λᵢˣ μⱼʸ K(x,y). The row
acts on the first argument. A model places the query on the left and
the selected observations on the right, returning G times the coefficients
in original units.

- `evaluate(row, X, column, Y)` returns a rectangular block.
  `assemble_matrix`, `assemble_column` and `assemble_diagonal` preserve
  global observation order. The self-pairing includes all cross terms.
- `cross_diagonal(row, column, X, column_points=Y)` pairs corresponding
  rows only. X and Y must have the same shape. Omit `column_points` to
  reuse X. Different sites use the matrix formula for each aligned pair.
  Cross-diagonal entries can be negative.
- `eval_prod` computes a matrix-vector product. Use `row_chunk_size` and
  `column_chunk_size` to bound intermediate blocks.

### Registering a directed formula

Use `grekic.kernel.create_default_functional_pair_registry()` to extend
the built-ins.
Start with `FunctionalPairRegistry()` to supply your own table. Keys are
ordered pairs of concrete functional types. `supports` and `resolve`
look up exact keys. GreKIC adds neither a transpose nor missing defaults.

Call `registry.register(RowType, ColumnType, pair)`. The formula
`pair(kernel, row, X, column, Y)` must return a
finite matrix of shape `(len(X), len(Y))` for the supplied kernel,
including its weights. GreKIC multiplies by the outer combination
coefficients. The optional `diagonal_evaluator(kernel, row, column, X)`
returns a vector of shape `(len(X),)` on common sites.
The matrix formula can supply aligned values when needed. Registering
two built-in types emits a `UserWarning`. You are responsible for
consistency across all formulas, including batch and diagonal methods.

Add new keys before or after fitting. Existing keys cannot be replaced.
Models sharing the registry use new formulas on subsequent queries.
Selection, coefficients and history stay fixed. For example, to apply a
new functional F to a model with only value centers, register F × value.
Use `registry.copy()` for an independent table with the same origins.

### Which terms can be combined?

GreKIC checks each requested pair of sites separately. A term with a
zero coefficient at that site can be skipped. Two nonzero terms that
cancel may still require both formulas.

- On a concrete built-in kernel with the default registry, matching
  built-in terms may be combined before and after applying weights.
  User weights, directions and variable coefficients preserve this option.
- With external functionals, only the built-in × built-in part can be
  simplified. In two dimensions, pairing `Δ − ∂₁₁` with `I + F` may use
  `∂₂₂ × I` for the value part. The F part still needs `Δ × F` and
  `∂₁₁ × F` in the original expression.
- Custom kernels, including user subclasses, and tables built from
  scratch use the original terms. Manually registering a default function
  counts as explicit registration. An active explicit built-in pair
  keeps the entire directed observation pair in its original form.

The base kernel determines eligibility under weighting. Unrelated rows,
registrations and block sizes do not affect it. A failed simplification
does not trigger a retry with the original terms. To supply one formula
for an entire combination, define a distinct external functional type.

### What must a custom kernel implement?

Implement the operations your requests need. Each ordered pair of
basic terms follows these rules independently.

1. Use a matching direct formula on the current kernel, including its
   weights. A newly registered formula takes priority over an earlier
   expansion or product rule.
2. If needed, expand directional derivatives and Laplacians on both
   sides once into coordinate partials. Every active combination must
   have a direct formula on this kernel. Discard the whole expansion if
   one is missing. Point values, explicit partials and opaque external
   functionals keep their types. In particular, a zero-order partial
   and a point value have different registry keys, even after weighting.
3. For a weighted kernel, if both sides support the product rule, apply
   it to the pair from step 1. Remove one outer weight and repeat from
   step 1 for each resulting pair on the inner kernel. Each weight acts
   once on each side. Its derivatives may contribute where its value is
   zero. External combination coefficients are never differentiated.

Only a missing formula or `NotImplementedError` permits the next step.
Raise it explicitly if your formula receives an unsupported weighted
kernel. This preserves fallback without changing which terms may combine.
Missing weight derivatives (`DerivativeUnavailableError`), invalid shapes,
nonfinite results and other execution errors stop evaluation. A batch
reported as unsupported need not be retried point by point. A failed
fit publishes no partial model. A failed query leaves the model intact.

For example, a 1D kernel with partials through total order three and a
`bilaplacian` can pair `∂₁ + Δ` with itself. An explicit `∂₁₁ × ∂₁₁`
still needs the fourth partial or a registered formula. In two dimensions,
a kernel with formulas for `Δ × I` and `∂₁₁ × I` can evaluate
`(Δ − ∂₁₁) × I` without supporting `∂₂₂ × I`. GreKIC does not infer a
partial from a unit direction or a trace. For `w(x) = 1 + x₁`,
`∂₁₂ˣ K_w = w(y) [w(x) ∂₁₂ˣ K + ∂₂ˣ K]` requires the indicated
coordinate partials when using the product rule on a custom base.

### Cancellation in separately evaluated formulas

When GreKIC evaluates the original terms separately, each result is
rounded before summation. This can affect selection, stopping and the
delivered function. For example, in two dimensions
`m D_(1,1/m) − m ∂₁` acts as `∂₂`. For the feature map `(1, x₁, 5x₂/4)`,
the exact self-pairing is `25/16`. At `m = 2²⁶`, computing the directional
self-pairing first in binary64 can give a final value of `2`. For a unit
target at the origin the fitted slope is then `0.78125` instead of `1`.
The reported residual can still be zero if verification uses the same
pairings as training.

When possible, request `PartialDerivativeFunctional((0, 1))` directly or
simplify the expression inside your formula. Check accuracy against an
independent derivative or an analytic reference. Agreement across matrix,
column and diagonal evaluation alone cannot detect a shared error.

### Observation order and smoothness

Symmetric collocation assumes a real symmetric positive semidefinite
kernel and continuous linear observations on its RKHS. The candidate
Gram matrix may be singular. A zero representer retains its index but
cannot extend the approximation space. For a target in the RKHS the
pointwise error is bounded by the power times the RKHS norm of the
residual. A successful fit alone does not establish these assumptions.

Before assembly, GreKIC checks every bound training observation against
the known single-side limit `kernel.max_observation_order`. It combines
like partials in input order using ordinary floating-point addition.
Only exact zeros disappear. In 1D, `I + Δ − ∂₁₁` has order zero, but
evaluating the original terms can still require higher derivatives.
Zeros of a weight do not relax the base kernel's training limit.

| Kernel | Training order per side | Total order for a pair or query |
|---|---:|---:|
| Gaussian or zero-scale constant kernel | Unlimited | Unlimited |
| Matérn 3/2 | 1 | 2 |
| Matérn 5/2 | 2 | 4 |
| Matérn 7/2 | 3 | 6 |
| Matérn 9/2 | 4 | 8 |

The Matérn rows assume positive inverse length scale `gamma`. The total
order bound covers coincident points too. For example, Matérn 3/2 allows
a Laplacian against a value in a query. It excludes a Laplacian as a
training observation. General built-in Matérn partials support at most
two derivatives on each side within the total bound. A known order
violation raises `ValueError` even with a custom formula. A mathematically
admissible request without an implementation raises `NotImplementedError`.

User kernels default to an unknown training limit (`None`). Supply
analytical derivatives for generalized evaluation. Overriding a built-in
kernel value does not supply derivatives for the new kernel. Legacy
radial finite-difference entry points warn and are never selected
implicitly. The radial classes in `grekic.kernel.radial_kernels` are also
available through `grekic`, `grekic.kernel` and `grekic.kernel.kernels`.
Gaussian uses `exp(−gamma r²)`.

### Selection rules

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
