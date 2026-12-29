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
        row = records[0]
        return g.ModelSelectionResult(
            row["iteration"], row["n_selected"], "residual_max", row["residual_max"], self.rule_name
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
    data = g.CollocationData((g.FunctionalConditions("v", X, y, g.ValueFunctional()),))
    models = []
    for rule in (First(), g.KeepLastModelSelectionRule()):
        if generalized:
            s = g.GreKCollocator(g.GeneralizedKernelEvaluator(kernel), point_rule, 4, rule)
            s.fit(data, preselected_indices=pre)
        else:
            s = g.GreKInterpolator(kernel, point_rule, 4, rule)
            s.fit(X, y, preselected_indices=pre)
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
        First(),
        retain_fit_state=True,
    ).fit(X[:, None], y, preselected_indices={0, 3})
    assert s.n_selected_ == 2 and s.n_selected_full_ == 5 and s.retained_iteration_ == 0
    I = [0, 3]
    b = X[I]
    c = np.linalg.solve(K(b, b), y[I])
    np.testing.assert_allclose(s.selected_kernel_coefficients_, c, rtol=1e-14, atol=1e-14)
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

        def Q(w):
            q = K(z, w)
            return -2.5 * (z[:, None] - w) * q if derivative else q

        if derivative:
            pred = s.kernel_expansion_.evaluate(g.PartialDerivativeFunctional((1,)), z[:, None])
        else:
            pred = s.predict(z[:, None])
        np.testing.assert_allclose(pred, Q(b) @ c, atol=4e-15, rtol=4e-15)
        err = abs(pred - Q(centers) @ a)
        if inside:
            assert max(err) < 5e-15
        else:
            power2 = (2.5 if derivative else 1.0) - np.diag(Q(b) @ np.linalg.solve(K(b, b), Q(b).T))
            assert power2.min() >= -1e-15
            assert (err <= np.sqrt(np.maximum(0, power2) * norm_sq) + 2e-14).all()
            assert err.max() > 0.05


def test_condition_diagnostic_is_optional_and_cannot_change_path(monkeypatch):
    x = np.arange(3.0)[:, None]
    y = np.array([1.0, -2.0, 0.5])

    def fit(enabled):
        return g.GreKInterpolator(
            g.GaussianKernel(gamma=1.0),
            g.BetaGreedyPointSelectionRule(1.0),
            3,
            g.KeepLastModelSelectionRule(),
            store_cond=enabled,
        ).fit(x, y)

    s = fit(True)
    I = []
    for row in s.history_.records:
        I.append(row.selected_candidate_index)
        G = np.exp(-((x[I] - x[I].T) ** 2))
        np.testing.assert_allclose(row.condition_number, np.linalg.cond(G), rtol=5e-15)
    np.testing.assert_allclose(s.estimate_cond(), np.linalg.cond(G), rtol=5e-15)
    monkeypatch.setattr(np.linalg, "eigvalsh", lambda M: np.arange(len(M), dtype=float))
    with pytest.warns(RuntimeWarning, match="eigenvalue") as warnings:
        missing = fit(True)
        assert np.isnan(missing.estimate_cond())
    assert len(warnings) == 4
    disabled = fit(False)
    assert disabled.history_ == missing.history_
    for other in (disabled, missing):
        assert all(r.condition_number is None for r in other.history_.records)
        assert other.stop_reason_ == s.stop_reason_
        np.testing.assert_array_equal(other.selected_centers_, s.selected_centers_)
        np.testing.assert_array_equal(
            other.selected_kernel_coefficients_, s.selected_kernel_coefficients_
        )


def test_sensitive_two_site_interpolant_separates_three_error_sources():
    # A two-site system with known eigendirections. High precision uses
    # the exact binary inputs. No evaluation, distance or solver helper is shared.
    h = 2.0**-15
    x = 0.625
    model = g.GreKInterpolator(
        g.GaussianKernel(gamma=1.0),
        g.BetaGreedyPointSelectionRule(0.0),
        2,
        g.KeepLastModelSelectionRule(),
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
            stored = k0 * Decimal.from_float(float(c[0])) + k1 * Decimal.from_float(float(c[1]))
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
    # Bound query roundoff separately by the absolute sum of term magnitudes.
    assert abs(stored - exact) <= 5 * np.finfo(float).eps * scale * abs(exact)
    assert abs(actual - stored) <= 8 * np.finfo(float).eps * sum(abs(c))
