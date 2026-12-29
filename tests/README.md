# Testing GreKIC

Install with `python -m pip install -e '.[test]'`. Run `python -m pytest`
in the checkout to include every package test. Add `-m "not slow"` for a
quick pass, or `-m slow` for the longer derivative and PDE sweeps.

## Two ways to locate a test

`unit/` checks one module at a time, including contracts for invalid inputs,
storage and serialization. `unit/public_d42e234.json` lists the import
surface to preserve during the move to `src/grekic`.

`behavior/` checks what a researcher can conclude from the computed result.
The following groups follow the mathematical and numerical dependencies.
Files can support multiple claims.

| Layer | Question | Examples in `behavior/` |
|---|---|---|
| A · Research use | Is the approximation correct away from its training sites? Can a user replace a strategy? | `test_solver_projection.py`, `test_interpolation_recovery.py`, `test_mixed_problem.py` |
| B · Solver | Are history, the kept prefix, diagnostics and prediction consistent? | `test_fitted_interpolator.py`, `test_boundary_conditions.py`, `test_point_collocation_equivalence.py`, `test_stop_all_candidates.py` |
| C · Greedy algorithm | Which point won? Did the span, projection and error change correctly? | `test_greedy_contract.py` |
| D · Mathematical components | Do kernel derivatives, weighted observations and both bases agree with independent formulas? | `test_kernel_identities.py`, `test_kernel_contract.py`, `test_product_derivatives.py`, `test_weighted_observations.py`, `test_generalized_contract.py`, `test_point_observations.py`, `test_expansions.py` |
| E · Numerics | How do coincidence, translations, cancellation and representable extremes affect results? | `test_pairwise_geometry.py`, `test_kernel_contract.py`, `test_solver_projection.py` |

## References

`behavior/references.py` uses QR on finite-dimensional representers and
direct solves on the original Gram system. Test cases supply their own
problem, assumptions and error scales. Other checks derive marginal,
directional and mixed derivatives analytically or in higher precision.
An agreement test between two public entry points can detect inconsistent
ordering. Use an independent calculation to detect an error shared by both.

Preserve a regression's original inputs and protected claim when moving it.
If an expectation changes, document the mathematical or API reason, and
retain an example that distinguishes the old and new behavior. Keep tests
requiring other research repositories or paper archives outside this suite.
