# Using GreKIC

Run the Python examples below in order. Fit a new solver for each problem.
The three required constructor arguments are the kernel, a selection rule
and a total budget. All other options are keyword-only.

## Sample points and selected centers

```python
import numpy as np
import grekic as g

X = np.linspace(-1, 1, 33)[:, None]
y = np.sin(2 * X[:, 0])
Z = np.array([[-0.4], [0.3], [0.3]])
kernel = g.GaussianKernel(gamma=1.5)
rule = g.point_selection_rule_from_config("f_times_p_greedy")
s = g.GreKInterpolator(
    kernel, rule, max_centers=12, residual_tol=1e-7, retain_fit_state=True
).fit(X, y, preselected_indices=[0, 16])
values = s.predict(Z)
np.testing.assert_allclose(values, s.get_kernel_expansion().eval(Z))
print(s.selected_centers_, s.selected_kernel_coefficients_)
```

Use finite real arrays with shapes `(n,d)` and `(n,)`, even when `d=1`.
Use at least one training row. Point predictions have shape `(q,)`.
Repeated evaluation points keep their positions. An empty `(0,d)` request
returns an empty vector. Keep inputs stable during fitting. After it returns,
the retained model owns the data needed for evaluation.

## Grouped linear functional conditions

A row supplies a point \(x_i\), a linear operator \(L_i\), and a target
value \(y_i\) for the functional \(\delta_{x_i}\circ L_i\).
For a single group, pass `fit(X, L, y)` with one `Operator`. For multiple
groups, use parallel sequences. Here the exact solution is \(u(x)=e^{-1.5x^2}\).
The second group supplies boundary values.

```python
interior = np.array([[-0.5], [0.0], [0.5]])
boundary = np.array([[-1.0], [1.0]])
x = interior[:, 0]
equation = g.Operator(laplacian=-1, value=1)
value = g.Operator(value=1)
target = (4 - 9*x*x) * np.exp(-1.5*x*x)
c = g.GreKCollocator(
    kernel, rule, max_functionals=5, normalize_conditions=True,
    model_selection_rule=g.KeepLastModelSelectionRule(), retain_fit_state=True,
)
c.fit((interior, boundary), (equation, value),
      (target, np.exp(-1.5 * boundary[:, 0])), names=["interior", "boundary"])
np.testing.assert_allclose(c.evaluate(equation, interior), target, atol=1e-12)
solution = c.get_kernel_expansion()
np.testing.assert_allclose(c.evaluate(equation, Z), solution.evaluate(Z, equation))
print(c.selected_indices_, c.selected_points_)
```

Global indices start at zero and follow group order, then row order. Here
the first three indices belong to the interior. Optional names must be
nonempty and unique after trimming. Each group has the same spatial dimension.
The same point can carry different functionals. Supply distinct, consistent
conditions and an independent initial set. GreKIC preserves your row order
and performs no deduplication or general rank test.

Operators act on the unknown function. Evaluate any variable coefficients
yourself at the appropriate points. Supply fresh row data at new points.

| Field | Contribution | Input |
|---|---|---|
| `value` | \(a u\) | scalar or `(n,)` |
| `gradient` | \(b^\top\nabla u\) | `(d,)` or `(n,d)`, including the magnitude |
| `laplacian` | \(c\Delta u\) | scalar or `(n,)` |
| `partials` | sum of weighted partial derivatives | multi-index to scalar or `(n,)` |

Combine fields by addition. For a Robin condition use `Operator(value=alpha,
gradient=beta[:, None]*normals)` with rowwise arrays. For a Laplacian use
`Operator(laplacian=1)` to request the specialized calculation. Explicit
`partials={(2,0): 1, (0,2): 1}` request the coordinate derivatives.
Linearize nonlinear equations outside GreKIC.

With `normalize_conditions=True` the entire condition, including its
target, is divided by \(s_i=\sqrt{G_{ii}}>0\), where \(G\) is the original
kernel matrix. The greedy loop works on \(G_{ij}/(s_i s_j)\).
This removes the magnitude of independent row scalings. Groups receive no
additional balancing. The default is `False`. Diagnostics and stopping use
the solve units. Signed Newton coefficients can change sign under a negative
row scaling. Delivered kernel coefficients always use the original units.

## Selection, stopping and model selection

The budget counts all selected centers or functionals. Optional
`preselected_indices` is an ordered integer sequence. It must fit the
budget. The complete prefix is the initial model at iteration 0. Failure to
construct any part of it fails the fit. There is no partial initial model.

- `p_greedy` maximizes power, `f_greedy` absolute residual,
  `f_times_p_greedy` their geometric mean and `f_over_p_greedy` their ratio
  with power in the denominator. `BetaGreedyPointSelectionRule(beta)`
  generalizes these choices. Equal highest scores favor positive power,
  then the lowest index. `power_tol` defaults to `1e-14` and checks the
  chosen candidate before requesting its column in an ordinary extension.
- `residual_tol`, `residual_max_tol` and `power_max_tol` control RMS residual,
  maximum absolute residual and maximum power. Zero disables a threshold.
  Combine enabled thresholds with `stopping_mode="all"` or `"any"`.
  The terminal iteration explains `stop_reason_`. No successful extension
  from an empty start means no model can be published.
- The default `keep_best_rmax` retains the earliest model minimizing the
  maximum absolute residual. A nonempty initial model participates in this
  comparison. Use `model_selection_rule_from_config("keep_best_rmse")`
  for RMS residual or `KeepLastModelSelectionRule()` for the terminal model.
  `BestScoreModelSelectionRule(score_name=...)` minimizes a recorded field
  that must be available at every eligible iteration.
- Set `verbose=True` to print progress. `report_every` defaults to 10.
  Pass `step_observer=callback` to `fit` for a record after every successful
  greedy extension, including the stopping step. No callback occurs at step 0.
  A failed fit can be retried on the same instance. A successful one is final.

Use `selected_indices_` and `selected_kernel_coefficients_` in selection order.
Interpolation supplies `selected_centers_` and collocation supplies
`selected_points_`. For a preselection of size \(m\), `n_selected_` is
\(m+t_*\) and `n_selected_terminal_` is \(m+T\). The complete history
has \(T\) records, one per extension, even if an earlier model was retained.

## Independent expansions and kernels

```python
approx = g.KernelExpansion(kernel, s.selected_centers_, s.selected_kernel_coefficients_)
dx = g.Operator(gradient=[1])
print(approx.eval(Z), approx.evaluate(Z, dx))
combined = g.KernelExpansion(kernel, ([[0.]], [[0.]]), ([1.], [0.5]), (value, dx))
print(combined.eval(Z))
first = kernel.partial_derivative(Z, X, (1,), (0,))
blocks = list(kernel.partial_derivatives(Z, X, [((1,), (0,)), ((0,), (1,))]))
np.testing.assert_allclose(first, blocks[0])
```

`KernelExpansion(kernel, X, c, L=None)` needs no targets. Supply aligned
coefficient groups for grouped operators. The solver creates its expansion
on request. Collocation groups selected rows by their input group, preserving
selection order within each group. Use `expansion.X`, `expansion.L` and
`expansion.c` together. The solver's flat arrays can have a different order.
Solver `evaluate(M, Z)` takes the operator first. Expansion
`evaluate(Z, M)` takes points first. Use an expansion to differentiate an
interpolant. Keep the kernel and any external mathematical definitions stable.

A subclass of `grekic.kernel.Kernel` need only implement `eval(X,Y)` for
interpolation. Inputs to low-level calculations must already be valid NumPy
arrays. Return an `(n,m)` block. Override `diagonal(X)` or `eval_prod(X,Y,c)`
for efficiency. Default products use blocks. Full matrix assembly is optional.

For derivatives, implement `partial_derivative(X,Y,alpha,beta)` or provide
the ordered batch interface `partial_derivatives(X,Y,requests)`. A full
gradient can be assembled from the individual coordinate partials.
`op_eval(X,Y,L,M)` applies L on the first argument and M on the second.
Use `op_diagonal(X,L)` for self-pairings, `op_cross_diagonal(X,Y,L,M)` for
aligned pairs and `op_eval_prod(X,Y,c,L,M)` for a product.

The optional `op_eval_direct` hook handles one ordered pairing of value,
gradient or Laplacian components at a time. Include both coefficients.
Raise `NotImplementedError` for an unsupported pairing so the default
implementation can try the partial derivatives. Unrelated errors propagate.
Custom kernels control their own algebraic simplifications. Do not rely on
cancellation of separately supplied terms to supply a missing formula.
For `WeightedKernel(base_kernel=kernel, weight=weight)` supply `weight(X, alpha)` returning a
vector of derivatives of the weight, including zeros for known zero derivatives.

For positive scales, Matérn 3/2 through 9/2 support orders 1 through 4
respectively on each side in symmetric training. A separate evaluation
can use up to twice that order in total. Check `max_collocation_order`.
Gaussian has no finite order bound. At zero scale the radial kernel is
constant. A mathematically available derivative can still be outside
floating-point range.

## Records, analysis and saving

```python
import json
from grekic.analysis import verify_iteration
from grekic.utils import estimate_cond

print(s.fit_config_, s.retained_quality_, s.stop_reason_)
print(s.history_.get_field_values("residual_max"))
report = verify_iteration(s, s.retained_iteration_)
print(report["raw"]["discrepancy_max"])
S = s.selected_centers_
print(estimate_cond(kernel.eval(S, S)))
json.dumps(s.result_summary(), allow_nan=False)
s.predict(Z)
print(s.predict_summary())
```

`fit_config_` captures the effective configuration. `result_summary()`
exports recorded results including history in strict JSON. Non-finite
values use text markers. `predict_summary()` reports only the last successful
prediction, including `predict_time_sec`. An operator evaluation or
verification leaves this timing unchanged.

Use `retain_fit_state=True` for the original `training_data_` or
`collocation_data_` and retained Newton data. The basis alone needs about
\(8N(m+t_*)\) bytes after fitting. `retained_state_.at_iteration(t)` accepts
steps from 0 through the retained iteration. `slice_prefix(k)` counts
columns. The initial arrays refer to the zero approximation before
preselection. For discarded steps, rerun a reproducible problem with
`keep_last`. `verify_iteration(solver,t)` compares recorded residual metrics
with two evaluations on the training rows. Discrepancy is the Newton value
minus the kernel value. Inspect `raw` and, where applicable, `normalized`
separately. Reconstructing an earlier prefix can fail even when the retained
coefficients are representable. Verification leaves the model usable.

Use `estimate_cond(A)` on an explicitly chosen real symmetric positive
definite matrix. It symmetrizes and estimates the eigenvalue ratio.
A nonpositive smallest eigenvalue yields a warning and NaN.

`s.save(path)` and native pickle use compact mode. Restore trusted files only,
with `GreKInterpolator.load(path)` or `GreKCollocator.load(path)`. The compact
file contains the solution, effective settings, retained quality and stopping
metadata. `s.save(path, mode="full")` also saves history, prediction timing
and any fit state still held. A compact reload cannot produce a full save.
Custom definitions must be serializable.

## Independent greedy loop

```python
from grekic.greedy import GreedyState, run_greedy_process

state = GreedyState.from_initial_data(
    targets=y, initial_power_candidates_sq=kernel.diagonal(X), max_centers=8,
)
def column(j):
    return kernel.eval(X, X[j:j+1])[:, 0]

state.update(0, column(0))
segment = run_greedy_process(
    state=state, column=column, selection_rule=rule, max_steps=7,
)
print(segment.stop_reason, state.kernel_coefficients())
```

The standalone loop updates the supplied workspace in place. A new call
numbers its own extensions from 1. Its caller owns preselection, model
selection and back substitution. After an exception discard that workspace.
An external selection rule implements `rule_name`, `to_dict()` and
`select(abs_residual, power, selected_mask)` returning `PointSelectionResult`.
A model selection rule instead implements `select(records)` and returns
`ModelSelectionResult`. An external callback can update additional fields
between extensions without replacing the linear residual in the recurrence.

## Migration

- Use `selection_rule`, `max_functionals` for collocation, and
  `n_selected_terminal_`. Replace unordered preselection with explicit
  index order. Remove duplicate handling and selection-only normalization.
- Replace registry-based formulas with `Operator` and kernel methods.
  Supply numerical coefficients at the points of each request. Use
  coordinate partials or the `op_` methods for spatial derivatives.
- Use `get_kernel_expansion()` for a standalone solution and retained state
  for Newton data. Replace solver condition tracing with `estimate_cond(A)`.
- Change `mode="default"` to `"compact"`. Older full files can refer to
  removed Python modules and classes. Open them in the producing version,
  then export the points, operators and coefficients needed for a new
  expansion. Historical polynomial models require their original version.
