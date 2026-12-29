"""A1.2, B2–B5. Direct reference systems and a manufactured PDE."""

import json

import numpy as np
import pytest

from grekic import (
    CollocationData,
    FunctionalConditions,
    GaussianKernel,
    GeneralizedKernelEvaluator,
    GreKCollocator,
    KeepLastModelSelectionRule,
    ModelSelectionResult,
    PartialDerivativeFunctional,
    ValueFunctional,
    neumann_functional,
    point_selection_rule_from_config,
    second_order_elliptic_functional,
)

from .references import solve_prefix


class RetainThree:
    rule_name = "three"

    def to_dict(self):
        return {"name": self.rule_name}

    def select(self, records):
        row = next(r for r in records if r["n_selected"] == 3)
        return ModelSelectionResult(
            row["iteration"], 3, "residual_max", row["residual_max"], self.rule_name
        )


def _problem():
    # K, its two first derivatives, and the mixed derivative.
    x = np.array([-1.0, 0.0, 0.9, -0.5, 0.25, 1.1])
    y = np.array([2.2, -1.0, 0.35, 2.7, -2.0, 0.7])
    data = CollocationData(
        (
            FunctionalConditions("u", x[:3, None], y[:3], ValueFunctional()),
            FunctionalConditions("dx", x[3:, None], y[3:], PartialDerivativeFunctional((1,))),
        )
    )

    def query(z):
        d = z[:, None] - x
        G = np.exp(-2 * d * d)
        G[:, 3:] *= 4 * d[:, 3:]
        return G

    G = query(x)
    d = x[3:, None] - x
    G[3:, :3] *= -4 * d[:, :3]
    G[3:, 3:] = ((4 - 16 * d * d) * np.exp(-2 * d * d))[:, 3:]
    return data, y, G, query


@pytest.mark.parametrize("mode", ["raw", "solve", "selection"])
@pytest.mark.parametrize("pre", [(), (3, 0)])
def test_mixed_prefix_original_system_and_diagnostics(mode, pre):
    data, y, G, Q = _problem()
    solver = GreKCollocator(
        GeneralizedKernelEvaluator(GaussianKernel(gamma=2.0)),
        point_selection_rule_from_config("f_greedy"),
        5,
        RetainThree(),
        normalize_conditions=mode == "solve",
        normalize_selection_only=mode == "selection",
        retain_fit_state=True,
    ).fit(data, preselected_indices=pre)
    D = np.sqrt(G.diagonal())
    scales = D if mode == "solve" else np.ones(6)
    I = list(pre if mode != "solve" else sorted(pre))

    def solve(indices):
        c, r, p2 = solve_prefix(G, y, indices)
        return c, r, np.sqrt(p2)

    def quality(row, r, p):
        for prefix, unit in [("", scales), ("raw_", np.ones(6)), ("normalized_", D)]:
            if prefix and mode == "raw":
                continue
            expected = [
                np.linalg.norm(r / unit) / np.sqrt(len(r)),
                max(abs(r / unit)),
                max(p / unit),
            ]
            fields = ["residual_rmse", "residual_max", "power_max"]
            np.testing.assert_allclose(
                [row[prefix + f] for f in fields], expected, atol=3e-13, rtol=3e-13
            )

    summary = solver.result_summary()
    json.dumps(summary, allow_nan=False)
    _, r, p = solve(I)
    quality(summary["initial_model"]["quality"], r, p)
    for step, row in enumerate(summary["training_history"], start=1):
        scoring = D if mode != "raw" else np.ones(6)
        score = abs(r / scoring)
        score[I] = -np.inf
        index = int(score.argmax())
        assert row["iteration"] == step and row["n_selected"] == step + len(pre)
        assert row["selected_candidate_index"] == index
        np.testing.assert_allclose(row["selection_score"], score[index], rtol=3e-13, atol=3e-13)
        np.testing.assert_allclose(row["normalizer"], p[index] / scales[index], rtol=3e-13)
        I.append(index)
        c, r, p = solve(I)
        quality(row, r, p)
        if len(I) == 3:
            quality(summary["model"]["quality"], r, p)
            np.testing.assert_array_equal(solver.selected_condition_indices_, I)
            np.testing.assert_allclose(
                solver.selected_representer_coefficients_, scales[I] * c, atol=4e-13, rtol=4e-13
            )
            np.testing.assert_allclose(
                solver.kernel_expansion_.coefficients, c, atol=4e-13, rtol=4e-13
            )
            newton = solver.get_newton_expansion()
            L = np.linalg.cholesky(G[np.ix_(I, I)] / scales[I, None] / scales[I])
            np.testing.assert_allclose(
                newton.coefficients, L.T @ (c * scales[I]), atol=4e-13, rtol=4e-13
            )
            z = np.array([0.5, -1.0, 0.5, 0.25])
            expected = Q(z)[:, I] @ c
            for predict in (solver.predict, newton.eval):
                np.testing.assert_allclose(predict(z[:, None]), expected, rtol=4e-13, atol=4e-13)
    quality(summary["terminal_model"]["quality"], r, p)
    assert (solver.retained_iteration_, solver.n_selected_, solver.n_selected_full_) == (
        3 - len(pre),
        3,
        5,
    )


@pytest.mark.parametrize("normalize", [True, False])
def test_manufactured_elliptic_with_dirichlet_and_neumann(normalize):
    # u is a kernel section at a prescribed Dirichlet site. The full span
    # contains it exactly, so no approximation error is hidden in the tolerance.
    center = np.array([0.0, 0.45])

    def exact(X):
        d = X - center
        r2 = (d * d).sum(axis=1)
        u = np.exp(-2 * r2)
        return u, (9 - 16 * r2) * u, -4 * d[:, 0] * u

    interior = np.array([[0.3, 0.25], [0.5, 0.6], [0.6, 0.15], [0.65, 0.85]])
    left = np.array([center, [0.0, 0.9]])
    right = np.array([[1.0, 0.25], [1.0, 0.75]])

    def normal(X):
        return neumann_functional(np.tile([1.0, 0.0], (len(X), 1)))

    op = second_order_elliptic_functional(1.0, 1.0)
    data = CollocationData(
        (
            FunctionalConditions("lu", interior, exact(interior)[1], op),
            FunctionalConditions("u", left, exact(left)[0], ValueFunctional()),
            FunctionalConditions("du", right, exact(right)[2], normal(right)),
        )
    )
    model = GreKCollocator(
        GeneralizedKernelEvaluator(GaussianKernel(gamma=2.0)),
        point_selection_rule_from_config("p_greedy"),
        8,
        KeepLastModelSelectionRule(),
        normalize_conditions=normalize,
    ).fit(data)
    checks = np.array([[0.1, 0.7], [0.4, 0.4], [0.9, 0.55], [0.75, 0.3]])
    t = np.linspace(0.05, 0.95, 9)
    L = np.column_stack((np.zeros_like(t), t))
    R = np.column_stack((np.ones_like(t), t))
    assert model.n_selected_ == 8
    for actual, expected in (
        (model.predict(checks), exact(checks)[0]),
        (model.evaluate(op, checks), exact(checks)[1]),
        (model.predict(L), exact(L)[0]),
        (model.evaluate(normal(R), R), exact(R)[2]),
    ):
        np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-13)
