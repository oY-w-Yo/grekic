"""B2–B3. First extension, ordered prefixes and retained kernel expansions."""

import numpy as np
import pytest

import grekic as g
from grekic.greedy import GreedyState
from grekic.kernel import Kernel
from grekic.utils import estimate_cond

from ..factories import solver_for_values
from ..kernels import FeatureKernel


class Dyadic(Kernel):
    """Exact block entries at integer distances 0, 1, 2."""

    def eval(self, X, Y):
        return np.array([1.0, 0.5, 1.0 / 16])[np.abs(X - Y.T).astype(int)]


@pytest.mark.parametrize("kind", ["point", "raw"])
@pytest.mark.parametrize("retain", [False, True])
def test_one_back_substitution_on_retained_prefix(kind, retain, monkeypatch):
    x = np.arange(3.0)[:, None]
    solver, data = solver_for_values(
        kind,
        x,
        [1.0, 1.5, -15.0 / 16],
        kernel=Dyadic(),
        budget=2,
        retain_fit_state=retain,
    )
    calls = []
    solve = GreedyState.kernel_coefficients

    def track(state, n_selected=None):
        calls.append((state.n_selected, n_selected))
        return solve(state, n_selected)

    monkeypatch.setattr(GreedyState, "kernel_coefficients", track)
    solver.fit(*data, preselected_indices=[0])
    assert calls == [(2, 1)]
    assert solver.n_selected_terminal_ == 2 and solver.retained_iteration_ == 0
    (record,) = solver.history_.records
    assert (record.iteration, record.n_selected, record.selected_candidate_index) == (
        1,
        2,
        1,
    )
    assert record.residual_max == pytest.approx(13 / 8, abs=1e-15, rel=0.0)
    assert solver.retained_quality_ == {"residual_max": 1.0}
    np.testing.assert_array_equal(solver.selected_indices_, [0])
    np.testing.assert_array_equal(solver.selected_kernel_coefficients_, [1.0])
    np.testing.assert_array_equal(solver.predict(x), [1.0, 0.5, 1.0 / 16])
    assert estimate_cond(np.ones((1, 1))) == 1.0
    assert estimate_cond(np.array([[1.0, 0.5], [0.5, 1.0]])) == 3.0
    if retain:
        with pytest.raises(ValueError, match="iteration"):
            solver.retained_state_.at_iteration(1)


@pytest.mark.parametrize("normalized", [False, True])
def test_interleaved_selection_grouped_once_in_original_units(normalized, monkeypatch):
    from grekic.collocation import collocator

    # Gaussian gamma=1/2. Value rows 0,1 and directional derivatives 2,3,4.
    x = np.array([0.0, 2.0, 0.0, 1.0, 3.0])
    factors = np.array([2.0, -1.0, 3.0, 1.0, -2.0])
    y = np.array([0.5, -1.0, 2.0, 3.0, 1.0])
    z = x[:, None] - x
    G = np.exp(-0.5 * z * z) * np.outer(factors, factors)
    G[:2, 2:] *= z[:2, 2:]
    G[2:, :2] *= -z[2:, :2]
    G[2:, 2:] *= 1 - z[2:, 2:] ** 2
    J = [4, 1, 2, 0]
    sub = G[np.ix_(J, J)]
    c = np.linalg.solve(sub, y[J])
    eps = 32 * len(J) * np.finfo(float).eps * np.linalg.cond(sub)
    calls, divisions = [], []
    original = collocator._selected_blocks
    divide = collocator._divide_by_scales

    def group(*args):
        calls.append(1)
        return original(*args)

    def scale(*args, name, **kwargs):
        divisions.append(name)
        return divide(*args, name=name, **kwargs)

    monkeypatch.setattr(collocator, "_selected_blocks", group)
    monkeypatch.setattr(collocator, "_divide_by_scales", scale)
    model = g.GreKCollocator(
        g.GaussianKernel(gamma=0.5),
        g.BetaGreedyPointSelectionRule(1),
        4,
        normalize_conditions=normalized,
        retain_fit_state=True,
    )
    model.fit(
        (x[:2, None], x[2:, None]),
        (g.Operator(value=factors[:2]), g.Operator(gradient=factors[2:, None])),
        (y[:2], y[2:]),
        preselected_indices=J,
    )
    assert len(divisions) == (2 if normalized else 0)
    np.testing.assert_array_equal(model.selected_indices_, J)
    np.testing.assert_array_equal(model.selected_points_, x[J, None])
    assert model.selected_kernel_coefficients_.dtype == np.float64
    np.testing.assert_allclose(
        model.selected_kernel_coefficients_, c, atol=eps, rtol=eps
    )
    state = model.retained_state_
    d = abs(factors[J]) if normalized else np.ones(4)
    np.testing.assert_allclose(
        state.basis_values[J].T @ (d * c), state.newton_coefficients, atol=eps, rtol=eps
    )
    expansion = model.get_kernel_expansion()
    np.testing.assert_array_equal(expansion.L[0].value, factors[[1, 0]])
    np.testing.assert_array_equal(expansion.L[1].gradient, factors[[4, 2], None])
    for k, order in enumerate(([1, 0], [4, 2])):
        np.testing.assert_array_equal(expansion.X[k], x[order, None])
        np.testing.assert_allclose(
            expansion.c[k], c[[J.index(j) for j in order]], atol=eps, rtol=eps
        )
    points = x[:, None].copy()
    expected = G[:, J] @ c
    # Value outputs at derivative rows require value-derivative blocks.
    expected[:2] /= factors[:2]
    x[:] = factors[:] = y[:] = 0.0
    model.normalize_conditions = not normalized
    for _ in range(2):
        np.testing.assert_allclose(
            model.predict(points[:2]), expected[:2], atol=eps, rtol=eps
        )
        np.testing.assert_allclose(
            expansion.eval(points[:2]), expected[:2], atol=eps, rtol=eps
        )
    assert calls == [1]


@pytest.mark.parametrize("kind", ["point", "raw"])
def test_first_power_rejection_precedes_access_and_model_selection(kind):
    class Checked(FeatureKernel):
        def eval(self, X, Y):
            if len(X) > 1:
                pytest.fail("A column was requested at the power threshold")
            return super().eval(X, Y)

    class Never(g.KeepLastModelSelectionRule):
        def select(self, records):
            pytest.fail("No prefix exists to select")

    solver, args = solver_for_values(
        kind,
        np.eye(2),
        [1.0, 0.0],
        kernel=Checked(),
        power_tol=1.0,
        model_selection_rule=Never(),
    )
    with pytest.raises(ValueError, match="power_too_small"):
        solver.fit(*args)
    assert not solver.is_fitted_
    with pytest.raises(RuntimeError):
        _ = solver.history_
    solver.model_selection_rule = g.KeepLastModelSelectionRule()
    solver.kernel = FeatureKernel()
    assert solver.fit(*args, preselected_indices=[1]) is solver
    assert solver.retained_iteration_ == len(solver.history_) == 0
    assert solver.stop_reason_ == "power_too_small"
    np.testing.assert_array_equal(solver.selected_indices_, [1])


@pytest.mark.parametrize("kind", ["point", "raw"])
def test_failed_second_update_is_not_a_usable_fit_and_can_be_retried(kind):
    # A controlled bad second column overflows when squaring the Newton values.
    class Overflow(FeatureKernel):
        def eval(self, X, Y):
            if len(X) == 3 and Y[0, 1] == 1.0:
                return np.array([[0.0], [1.0], [1e200]])
            return super().eval(X, Y)

    solver, args = solver_for_values(
        kind, np.eye(3), [3.0, 2.0, 1.0], kernel=Overflow(), beta=0
    )
    seen = []
    with pytest.raises(
        FloatingPointError,
        match=r"Newton update.*iteration 2.*index 1.*n_selected=1.*overflow",
    ):
        solver.fit(*args, step_observer=seen.append)
    assert len(seen) == 1 and not solver.is_fitted_
    with pytest.raises(RuntimeError):
        solver.result_summary()
    solver.kernel = FeatureKernel()
    assert solver.fit(*args) is solver
    assert len(solver.history_) == 3
