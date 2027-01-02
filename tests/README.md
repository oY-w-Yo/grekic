# GreKIC tests

Install with `python -m pip install -e '.[test]'`. Run `python -m pytest`
for the entire package including slow tests. Use `-m "not slow"` for
short runs or `-m slow` for the expensive cases alone. To check a wheel,
install it in a clean environment and run against a copy of `tests/`
outside the source tree. Check `grekic.__file__` first.

## Where to look

`unit/` checks one component at a time. `behavior/` exercises mathematical
and user-facing contracts. Shared independent references live in
`behavior/references.py`. The numerical assumptions and error criteria
are in the [Acceptance Spec](../docs/specs/ACCEPTANCE_SPEC.md).

| Layer | Tests and reference |
|---|---|
| A. Applications and paths | `test_interpolation`, `test_collocation`, `test_solver_projection` and `test_point_collocation_equivalence` compare analytic solutions, independent projection and prefix solves. `test_expansions` checks block sizes. |
| B. Solver | `test_model_delivery`, `test_solver_numerics`, `test_solver_stopping` and `test_verification` distinguish selection, stopping, delivery, prefix reconstruction and breakdown. `unit/test_solver_lifecycle` covers publication, summaries and reloading. |
| C. Greedy algorithm | `test_greedy_path` and `test_greedy_scores` exercise independent continuation, the observer and scoring against numerical references. |
| D. Components | Kernel, operator, product, weight and expansion tests check ordered pairings, partials, direct formulas, missing capabilities and chunked evaluation. |
| E. Numerical foundations | `test_pairwise_geometry`, `test_kernel_limits`, `test_solver_numerics` and validation tests exercise coincident points, near neighbors, scale limits and failures. |

## Migration of regression checks

The public API tests exercise the supported imports and signatures.
The old export list pinned private module locations and removed APIs.
Grouped data and scale checks replace registry and condition-container
tests. Duplicate inputs retain their indices. Tests for automatic cleaning
and selection-only normalization no longer apply. Tests for independent
Newton constructors move to the retained workspace, standalone loop and
verification. Independent expansions still check ordering, evaluation and
ownership. The fitted kernel, raw coefficients and complete history are
checked independently of summary formatting.

Multi-package checks and paper protocols live in the sibling
`Codebase/cross_package_validation/`. Their assets are outside this package.
