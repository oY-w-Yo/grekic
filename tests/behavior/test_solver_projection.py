"""A1–A3. Solver-level checks against independent finite-span projections."""

from decimal import Decimal, localcontext

import numpy as np
import pytest

import grekic as g

from .references import gaussian, solve_prefix


class ReverseOrder:
    rule_name = "reverse"

    def select(self, abs_residual, power, selected_mask):
        j = int(np.flatnonzero(~selected_mask)[-1])
        return g.PointSelectionResult(
            j, abs_residual=abs_residual[j], power=power[j], rule_name=self.rule_name
        )

    def to_dict(self):
        return {"rule_name": self.rule_name}


class ReverseBeta(g.BetaGreedyPointSelectionRule):
    select = ReverseOrder.select


class First:
    rule_name = "first"

    def select(self, records):
        self.seen = [
            (r["iteration"], r["n_selected"], r["residual_max"]) for r in records
        ]
        row = records[0]
        return g.ModelSelectionResult(
            row["iteration"],
            row["n_selected"],
            "residual_max",
            row["residual_max"],
            self.rule_name,
        )

    def to_dict(self):
        return {"rule_name": self.rule_name}


@pytest.mark.parametrize("point_rule", [ReverseOrder(), ReverseBeta(0.0)])
@pytest.mark.parametrize("pre", [[], [0]])
@pytest.mark.parametrize("generalized", [False, True])
def test_user_select_controls_actual_path_and_prefix(point_rule, pre, generalized):
    kernel = g.GaussianKernel(gamma=1.5)
    X = np.arange(5.0)[:, None]
    y = np.array([1.0, 2.0, -3.0, 0.5, 0.1])
    data = (X, g.Operator(value=1), y)
    models = []
    for rule in (First(), g.KeepLastModelSelectionRule()):
        if generalized:
            s = g.GreKCollocator(kernel, point_rule, 4, model_selection_rule=rule)
            s.fit(*data, preselected_indices=pre)
        else:
            s = g.GreKInterpolator(kernel, point_rule, 4, model_selection_rule=rule)
            s.fit(X, y, preselected_indices=pre)
        if isinstance(rule, First):
            expected = [
                (r.iteration, r.n_selected, r.residual_max) for r in s.history_.records
            ]
            if pre:
                initial = s.retained_quality_
                expected.insert(0, (0, len(pre), initial["residual_max"]))
            assert rule.seen == expected
        models.append(s)
        mask = np.zeros(5, dtype=bool)
        mask[pre] = True
        I = list(pre)
        for row in s.history_.records:
            G = gaussian(X[:, 0], X[:, 0], 1.5)
            _, r, p2 = solve_prefix(G, y, I)
            chosen = point_rule.select(abs(r), np.sqrt(np.maximum(p2, 0)), mask)
            j = chosen.candidate_index
            assert row.selected_candidate_index == j == max(set(range(5)) - set(I))
            assert row.selection_score is row.selection_log_score is None
            np.testing.assert_allclose(
                [row.selected_abs_residual, row.selected_power],
                [abs(r[j]), np.sqrt(p2[j])],
                rtol=3e-14,
                atol=2e-15,
            )
            I.append(j)
            mask[j] = True
    first, last = models
    assert first.history_ == last.history_
    assert first.n_selected_ == 1 and last.n_selected_ == 4
    i = 0 if pre else 4
    np.testing.assert_allclose(
        first.predict(X), y[i] * np.exp(-1.5 * (X[:, 0] - i) ** 2), rtol=0.0, atol=3e-15
    )


@pytest.mark.parametrize("inside", [False, True])
def test_off_grid_value_and_derivative_error_bounds_for_retained_subspace(inside):
    X = np.array([-0.9, -0.35, 0.2, 0.65, 1.1])
    centers = np.array([X[0], X[3], 0.38])
    a = np.array([-0.4, 1.25, 0.0 if inside else 0.8])

    def K(z, w):
        return gaussian(z, w, 1.25)

    y = K(X, centers) @ a
    s = g.GreKInterpolator(
        g.GaussianKernel(gamma=1.25),
        g.BetaGreedyPointSelectionRule(0.0),
        5,
        model_selection_rule=First(),
        retain_fit_state=True,
    ).fit(X[:, None], y, preselected_indices=[0, 3])
    assert (
        s.n_selected_ == 2
        and s.n_selected_terminal_ == 5
        and s.retained_iteration_ == 0
    )
    I = [0, 3]
    b = X[I]
    c = np.linalg.solve(K(b, b), y[I])
    np.testing.assert_allclose(
        s.selected_kernel_coefficients_, c, rtol=1e-14, atol=1e-14
    )
    norm_sq = a @ K(centers, centers) @ a - c @ K(b, b) @ c
    if inside:
        assert abs(norm_sq) < 3e-15
    else:
        assert norm_sq > 0.01
    state = s.retained_state_
    initial = state.at_iteration(0)
    np.testing.assert_allclose(initial.residual, y - K(X, b) @ c, rtol=0.0, atol=2e-15)
    with pytest.raises((IndexError, ValueError)):
        state.at_iteration(1)
    z = np.r_[X, [-0.5, 0.0, 0.27, 0.87, 1.34]]
    for derivative in (False, True):

        def Q(w, derivative=derivative):
            q = K(z, w)
            return -2.5 * (z[:, None] - w) * q if derivative else q

        if derivative:
            pred = s.get_kernel_expansion().evaluate(
                z[:, None], g.Operator(partials={(1,): 1})
            )
        else:
            pred = s.predict(z[:, None])
        np.testing.assert_allclose(pred, Q(b) @ c, atol=4e-15, rtol=4e-15)
        err = abs(pred - Q(centers) @ a)
        if inside:
            assert max(err) < 5e-15
        else:
            power2 = (2.5 if derivative else 1.0) - np.diag(
                Q(b) @ np.linalg.solve(K(b, b), Q(b).T)
            )
            assert power2.min() >= -1e-15
            assert (err <= np.sqrt(np.maximum(0, power2) * norm_sq) + 2e-14).all()
            assert err.max() > 0.05


def test_sensitive_two_site_interpolant_separates_three_error_sources():
    # A two-site system with known eigendirections. High precision uses
    # the exact binary inputs. No evaluation, distance or solver helper is shared.
    h = 2.0**-15
    x = 0.625
    model = g.GreKInterpolator(
        g.GaussianKernel(gamma=1.0),
        g.BetaGreedyPointSelectionRule(0.0),
        2,
        model_selection_rule=g.KeepLastModelSelectionRule(),
    ).fit([[0.0], [h]], [1.0, -1.0])
    c = model.selected_kernel_coefficients_

    def reference(precision):
        with localcontext() as ctx:
            ctx.prec = precision
            d = Decimal.from_float(h)
            z = Decimal.from_float(x)
            k0 = (-z * z).exp()
            k1 = (-((z - d) ** 2)).exp()
            scale = 1 / (1 - (-d * d).exp())
            exact = (k0 - k1) * scale
            stored = k0 * Decimal.from_float(float(c[0])) + k1 * Decimal.from_float(
                float(c[1])
            )
            # Add the component orthogonal to the two chosen representers.
            rho = (-d * d).exp()
            p2 = 1 - (k0 * k0 + k1 * k1 - 2 * rho * k0 * k1) / (1 - rho * rho)
            return tuple(map(float, (exact, stored, p2, scale)))

    assert reference(54) == reference(87)
    exact, stored, p2, scale = reference(87)
    assert 0.1 < p2 < 0.3
    np.testing.assert_allclose(c, [scale, -scale], rtol=4 * np.finfo(float).eps * scale)
    actual = model.predict([[x]])[0]
    # Losing O(eps*cond) relative precision in the coefficients is possible.
    # Bound evaluation roundoff separately by the absolute sum of term magnitudes.
    assert abs(stored - exact) <= 5 * np.finfo(float).eps * scale * abs(exact)
    assert abs(actual - stored) <= 8 * np.finfo(float).eps * sum(abs(c))


@pytest.mark.parametrize("kind", ["point", "raw"])
def test_custom_rules_compare_the_full_path_and_retain_seven_terms(kind):
    from ..factories import solver_for_values

    class PickFourth:
        rule_name = "fourth"

        def to_dict(self):
            return {"rule_name": self.rule_name}

        def select(self, records):
            self.seen = [(r["iteration"], r["n_selected"]) for r in records]
            assert records[0]["selected_candidate_index"] is None
            return g.ModelSelectionResult(4, 7, "iteration", 4, self.rule_name)

    x = np.arange(15.0)[:, None]
    y = np.sin(x[:, 0])
    custom = PickFourth()
    models = []
    for rule in (custom, g.KeepLastModelSelectionRule()):
        model, data = solver_for_values(
            kind,
            x,
            y,
            kernel=g.GaussianKernel(gamma=1.5),
            rule=ReverseOrder(),
            model_selection_rule=rule,
            budget=13,
        )
        models.append(model.fit(*data, preselected_indices=[4, 0, 2]))
    early, last = models
    assert custom.seen == [(i, i + 3) for i in range(11)]
    assert early.history_ == last.history_ and len(early.history_) == 10
    assert early.stop_reason_ == last.stop_reason_ == "max_centers"
    assert early.n_selected_terminal_ == last.n_selected_ == 13
    assert early.retained_iteration_ == 4 and early.n_selected_ == 7
    expected = [4, 0, 2, 14, 13, 12, 11]
    np.testing.assert_array_equal(early.selected_indices_, expected)
    gram = gaussian(x[:, 0], x[:, 0], 1.5)
    c, _, _ = solve_prefix(gram, y, expected)
    # Strictly diagonally dominant, off-diagonal row sum below 0.46.
    eps = 32 * len(c) * np.finfo(float).eps
    np.testing.assert_allclose(
        early.selected_kernel_coefficients_, c, atol=eps, rtol=eps
    )
    np.testing.assert_allclose(
        early.predict(x), gram[:, expected] @ c, atol=eps, rtol=eps
    )


@pytest.mark.parametrize("kind", ["point", "raw"])
def test_budget_path_and_convergence_from_independent_projections(kind):
    from ..factories import solver_for_values
    from ..kernels import FeatureKernel

    # H = R^4. Selecting e_1 improves the orthogonal projection but makes
    # the remaining residual and the independent pointwise error larger.
    W = np.eye(4)
    W[2, 1:3] = [0.5, np.sqrt(0.75)]
    f = np.array([2.0, 1.0, -1.6, 0.125])
    y = W @ f
    G = W @ W.T
    z = np.array([[0.0, 1.0, 0.5, 0.0]])
    pre = [3, 0]
    # All selected systems have condition number at most 3. Absolute
    # tolerances cover projection, solve and evaluation, including cancellation.
    eps = 64 * len(W) * np.finfo(float).eps

    def train(budget, **options):
        model, args = solver_for_values(
            kind, W, y, kernel=FeatureKernel(), beta=np.inf, budget=budget, **options
        )
        return model.fit(*args, preselected_indices=pre)

    for budget, retained in ((2, 0), (3, 0), (4, 2)):
        model = train(budget)
        replay = train(
            budget,
            model_selection_rule=g.KeepLastModelSelectionRule(),
            retain_fit_state=True,
        )
        assert replay.history_ == model.history_
        summary = model.result_summary()
        assert summary["initial_model"] == {"n_selected": 2}
        assert (
            summary["terminal_model"]["n_selected"]
            == budget
            == model.n_selected_terminal_
        )
        assert summary["stop_reason"] == "max_centers"
        assert (
            summary["retained_model"]["iteration"]
            == model.retained_iteration_
            == retained
        )
        assert model.n_selected_ == len(pre) + retained
        assert len(summary["history"]) == budget - len(pre)
        J = pre.copy()
        powers, errors, test_errors, rmse, rmax = [], [], [], [], []
        for t in range(budget - len(pre) + 1):
            c, r, q = solve_prefix(G, y, J)
            p = np.sqrt(q)
            approximation = W[J].T @ c
            error = np.linalg.norm(f - approximation)
            projection = W[J].T @ np.linalg.solve(G[np.ix_(J, J)], W[J])
            z_power = np.linalg.norm(z - z @ projection)
            test_error = abs((z @ (f - approximation)).item())
            assert test_error <= error * z_power + eps
            assert np.all(abs(r) <= error * p + eps)
            state = replay.retained_state_.at_iteration(t)
            np.testing.assert_allclose(state.residual, r, rtol=0, atol=eps)
            np.testing.assert_allclose(state.power_candidates_sq, q, rtol=0, atol=eps)
            np.testing.assert_allclose(state.kernel_coefficients(), c, atol=eps, rtol=0)
            powers.append(np.r_[p, p.max(), z_power])
            errors.append(error)
            test_errors.append(test_error)
            rmse.append(np.linalg.norm(r) / 2)
            rmax.append(max(abs(r)))
            if t:
                row = summary["history"][t - 1]
                np.testing.assert_allclose(
                    [row["residual_max"], row["residual_rmse"], row["power_max"]],
                    [rmax[-1], rmse[-1], p.max()],
                    rtol=0,
                    atol=eps,
                )
            if t == retained:
                np.testing.assert_array_equal(
                    J, summary["retained_model"]["selected_indices"]
                )
                np.testing.assert_allclose(
                    summary["retained_model"]["kernel_coefficients"],
                    c,
                    rtol=0,
                    atol=eps,
                )
                np.testing.assert_allclose(y - model.predict(W), r, rtol=0, atol=eps)
                np.testing.assert_allclose(
                    model.predict(z), z @ approximation, rtol=0, atol=eps
                )
            if t < len(summary["history"]):
                row = summary["history"][t]
                eligible = np.flatnonzero(p > 0)
                scores = abs(r[eligible]) / p[eligible]
                j = eligible[np.argmax(scores)]
                assert row["selected_candidate_index"] == j
                np.testing.assert_allclose(
                    [
                        row["selected_abs_residual"],
                        row["selected_power"],
                        row["selection_score"],
                    ],
                    [abs(r[j]), p[j], max(scores)],
                    rtol=0,
                    atol=eps,
                )
                J.append(j)
        assert np.all(np.diff(errors) <= eps)
        assert np.all(np.diff(powers, axis=0) <= eps)
        if budget > 2:
            assert all(v[1] > v[0] for v in (rmse, rmax, test_errors))


def test_sensitive_two_site_perturbation_amplifies_relative_errors():
    from grekic.utils import estimate_cond

    # Differential perturbation to a constant target. The two exact
    # eigendirections of [[1,rho],[rho,1]] attain its condition number.
    h, delta = 2.0**-15, 2.0**-20
    x = np.array([[0.0], [h]])
    with localcontext() as ctx:
        ctx.prec = 70
        rho = (-(Decimal.from_float(h) ** 2)).exp()
        exact = float((1 + rho) / (1 - rho))
    kernel = g.GaussianKernel(gamma=1.0)
    condition = estimate_cond(kernel.eval(x, x))
    # Eigenvalues of order 1/condition incur relative errors O(u*condition).
    tolerance = 16 * np.finfo(float).eps * exact
    assert condition == pytest.approx(exact, rel=tolerance)

    def fit(change):
        solver = g.GreKInterpolator(
            kernel,
            g.BetaGreedyPointSelectionRule(0),
            2,
            model_selection_rule=g.KeepLastModelSelectionRule(),
        )
        return solver.fit(x, [1.0 + change, 1.0 - change]).selected_kernel_coefficients_

    c = fit(0.0)
    amplification = np.linalg.norm(fit(delta) - c) / np.linalg.norm(c) / delta
    assert amplification == pytest.approx(exact, rel=tolerance)


@pytest.mark.parametrize("kind", ["point", "raw"])
def test_full_path_only_requests_diagonal_and_selected_columns(kind):
    from ..factories import solver_for_values
    from ..kernels import FeatureKernel

    requested = []
    operators = []

    class Columns(FeatureKernel):
        def eval(self, X, Y):
            assert Y.shape[0] == 1
            if len(X) > 1:
                requested.append(int(Y[0].argmax()))
            return super().eval(X, Y)

        def op_eval(self, X, Y, L, M):
            if len(X) > 1:
                operators.append(L)
            return super().op_eval(X, Y, L, M)

    x = np.eye(7)
    model, data = solver_for_values(
        kind,
        x,
        np.arange(7.0),
        kernel=Columns(),
        model_selection_rule=g.KeepLastModelSelectionRule(),
    )
    model.fit(*data, preselected_indices=[3, 1])
    assert len(requested) == 7
    np.testing.assert_array_equal(requested, model.selected_indices_)
    if kind == "raw":
        assert len(operators) == 7 and all(L is operators[0] for L in operators)
