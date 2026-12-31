# Testing GreKIC

Install with `python -m pip install -e '.[test]'`. Run `python -m pytest` from
the checkout for the full suite. Use `-m "not slow"` for a quick pass or
`-m slow` for the longer derivative and PDE sweeps. Tests that require other
research repositories or paper archives live outside this package.

## Where a regression belongs

Choose the file by the claim that could fail. A module test checks the
interface directly. A behavior test starts with a mathematical result or a
research workflow and checks the observable outcome.

For example, if a row contains both a Laplacian and a cancelling partial,
check the **surviving operator** in [observation algebra](behavior/test_observation_algebra.py).
Check **which supplied formula runs** in [dispatch](behavior/test_operator_dispatch.py).
Use a direct value query or an analytic feature map to check a **fitted
solution**. Two public paths can agree because they share a wrong formula.

### Module tests

| Component | Files in `unit/` |
|---|---|
| Public names, signatures, legacy imports | [public API](unit/test_public_api.py), [baseline inventory](unit/public_d42e234.json) |
| Sample arrays, collocation groups and explicit cleaning | [samples](unit/test_samples.py), [conditions](unit/test_conditions.py), [validation](unit/test_validation.py) |
| Kernel configuration, profiles, columns and weights | [kernels](unit/test_kernels.py), [radial kernels](unit/test_radial_kernels.py), [weighted kernel](unit/test_weighted_kernel.py) |
| Derivative requests, observation binding, registry and assembly | [differentiation](unit/test_differentiation.py), [functionals](unit/test_functionals.py), [registry](unit/test_functional_registry.py), [generalized kernel](unit/test_generalized_kernel.py) |
| Selection, Newton updates, history and retention | [candidates](unit/test_candidate_selection.py), [path construction](unit/test_path_construction.py), [history](unit/test_history.py), [model selection](unit/test_model_selection.py) |
| Solver entry points and state | [interpolator](unit/test_interpolator.py), [collocator](unit/test_collocator.py), [lifecycle](unit/test_solver_lifecycle.py) |

The import inventory preserves the original public objects across moves.
The compatibility check also verifies that the retired `PolynomialKernel` is absent.

### Behavior tests

| Layer | Claim | Files in `behavior/` |
|---|---|---|
| A · Research use | Recover a solution, reproduce a boundary value problem or bound off-grid error | [interpolation](behavior/test_interpolation.py), [collocation](behavior/test_collocation.py), [projection](behavior/test_solver_projection.py) |
| B · Solver | Compare front ends, explain stopping, reconstruct a retained prefix | [point equivalence](behavior/test_point_collocation_equivalence.py), [stopping](behavior/test_solver_stopping.py), [verification](behavior/test_verification.py) |
| C · Greedy algorithm | Choose a candidate, grow the space and select a prefix | [scores](behavior/test_greedy_scores.py), [path](behavior/test_greedy_path.py) |
| D · Kernels | Derive the formula and exercise public overrides | [identities](behavior/test_kernel_identities.py), [evaluation paths](behavior/test_kernel_paths.py), [products](behavior/test_product_derivatives.py), [weights](behavior/test_weighted_observations.py) |
| D · Observations and bases | Distinguish pair values, algebraic reduction, available formulas and expansions | [ordered pairs](behavior/test_observation_pairs.py), [algebra](behavior/test_observation_algebra.py), [dispatch](behavior/test_operator_dispatch.py), [expansions](behavior/test_expansions.py) |
| E · Numerics | Check geometry, limiting formulas, conditioning and representability | [geometry](behavior/test_pairwise_geometry.py), [kernel limits](behavior/test_kernel_limits.py), [solver numerics](behavior/test_solver_numerics.py) |

## Independent evidence

[References](behavior/references.py) provides QR projection, direct Gram
solves and finite differences without importing GreKIC. [Path checks](behavior/paths.py)
compare evaluations against supplied values or lower-order differences.
[Kernel examples](kernels.py) and [solver factories](factories.py) construct
fresh inputs. Comparisons between named and scalar derivatives check API
consistency. Use independent mathematics for the derivative itself.

Keep each regression's inputs, precision and protected claim. Preserve
exact assertions when reorganizing the suite. Check floating-point ties
separately from algebraic ties. For iteration verification compare the two
predictions directly, since rounding their residuals can hide a difference.
