"""A and B. Mixed conditions, normalization and boundary value problems."""

import json

import numpy as np
import pytest

from grekic import (
    GaussianKernel,
    GreKCollocator,
    KeepLastModelSelectionRule,
    Matern52Kernel,
    ModelSelectionResult,
    Operator,
    point_selection_rule_from_config,
)

from .references import solve_prefix


def _groups(rows):
    _, points, targets, operators = zip(*rows)
    return points, operators, targets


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
    data = _groups(
        (
            ("u", x[:3, None], y[:3], Operator(value=1)),
            ("dx", x[3:, None], y[3:], Operator(partials={(1,): 1})),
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


@pytest.mark.parametrize("mode", ["raw", "solve"])
@pytest.mark.parametrize("pre", [(), (3, 0)])
def test_mixed_prefix_original_system_and_diagnostics(mode, pre):
    data, y, G, Q = _problem()
    solver = GreKCollocator(
        GaussianKernel(gamma=2.0),
        point_selection_rule_from_config("f_greedy"),
        5,
        model_selection_rule=RetainThree(),
        normalize_conditions=mode == "solve",
        retain_fit_state=True,
    ).fit(*data, preselected_indices=pre)
    D = np.sqrt(G.diagonal())
    scales = D if mode == "solve" else np.ones(6)
    I = list(pre)

    def solve(indices):
        c, r, p2 = solve_prefix(G, y, indices)
        return c, r, np.sqrt(p2)

    def quality(row, r, p):
        expected = [
            np.linalg.norm(r / scales) / np.sqrt(len(r)),
            max(abs(r / scales)),
            max(p / scales),
        ]
        fields = ["residual_rmse", "residual_max", "power_max"]
        np.testing.assert_allclose(
            [row[f] for f in fields], expected, atol=3e-13, rtol=3e-13
        )

    summary = solver.result_summary()
    json.dumps(summary, allow_nan=False)
    _, r, p = solve(I)
    assert summary["initial_model"] == {"n_selected": len(pre)}
    for step, row in enumerate(summary["history"], start=1):
        scoring = D if mode != "raw" else np.ones(6)
        score = abs(r / scoring)
        score[I] = -np.inf
        index = int(score.argmax())
        assert row["iteration"] == step and row["n_selected"] == step + len(pre)
        assert row["selected_candidate_index"] == index
        np.testing.assert_allclose(
            row["selection_score"], score[index], rtol=3e-13, atol=3e-13
        )
        np.testing.assert_allclose(
            row["normalizer"], p[index] / scales[index], rtol=3e-13
        )
        I.append(index)
        c, r, p = solve(I)
        quality(row, r, p)
        if len(I) == 3:
            quality(summary["retained_model"]["quality"], r, p)
            np.testing.assert_array_equal(solver.selected_indices_, I)
            np.testing.assert_allclose(
                solver.selected_kernel_coefficients_, c, atol=4e-13, rtol=4e-13
            )
            expansion = solver.get_kernel_expansion()
            L = np.linalg.cholesky(G[np.ix_(I, I)] / scales[I, None] / scales[I])
            np.testing.assert_allclose(
                solver.retained_state_.newton_coefficients,
                L.T @ (c * scales[I]),
                atol=4e-13,
                rtol=4e-13,
            )
            z = np.array([0.5, -1.0, 0.5, 0.25])
            expected = Q(z)[:, I] @ c
            for predict in (solver.predict, expansion.eval):
                np.testing.assert_allclose(
                    predict(z[:, None]), expected, rtol=4e-13, atol=4e-13
                )
    quality(summary["terminal_model"]["quality"], r, p)
    assert (
        solver.retained_iteration_,
        solver.n_selected_,
        solver.n_selected_terminal_,
    ) == (
        3 - len(pre),
        3,
        5,
    )


@pytest.mark.parametrize("normalize", [True, False])
def test_manufactured_elliptic_with_dirichlet_and_neumann(normalize):
    # u is a kernel translate at a prescribed Dirichlet site. The full span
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
        return Operator(gradient=np.tile([1.0, 0.0], (len(X), 1)))

    op = Operator(laplacian=-1, value=1)
    data = _groups(
        (
            ("lu", interior, exact(interior)[1], op),
            ("u", left, exact(left)[0], Operator(value=1)),
            ("du", right, exact(right)[2], normal(right)),
        )
    )
    model = GreKCollocator(
        GaussianKernel(gamma=2.0),
        point_selection_rule_from_config("p_greedy"),
        8,
        model_selection_rule=KeepLastModelSelectionRule(),
        normalize_conditions=normalize,
    ).fit(*data)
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


def test_mixed_pde_projection_outside_the_selected_space():
    # L = -Delta + 1 in the unit square. B = d/dx on the right edge.
    # The target is a Gaussian section centered away from all training sites.
    value, equation, normal = range(3)
    ops = (
        Operator(value=1),
        Operator(laplacian=-1, value=1),
        Operator(gradient=np.array([[1.0, 0.0]])),
    )
    sites = np.array([[0.2, 0.3], [0.7, 0.7], [0, 0.5], [0.5, 0], [0.5, 1], [1, 0.4]])
    kinds = np.array([equation, equation, value, value, value, normal])
    center = np.array([[0.33, 0.68]])

    def cross(x, left, z, right):
        # Apply (I, L, B) to exp(-t) in each argument, in row-major order.
        delta = x[:, None] - z
        t = np.sum(delta**2, axis=2)
        a, b = 5 - 4 * t, 2 * delta[:, :, 0]
        factors = [
            1,
            a,
            b,
            a,
            16 * t**2 - 72 * t + 41,
            b * (a + 4),
            -b,
            -b * (a + 4),
            2 - b**2,
        ]
        pairs = 3 * np.broadcast_to(left, len(x))[:, None] + right
        return np.choose(pairs, factors) * np.exp(-t)

    y = cross(sites, kinds, center, value)[:, 0]
    gram = cross(sites, kinds, sites, kinds)
    c = np.linalg.solve(gram, y)
    error_sq = 1 - y @ c
    assert error_sq > 1e-3
    # Account for the six-term solve, evaluation and independent reference.
    tol = 64 * len(y) * np.finfo(float).eps * np.linalg.cond(gram)
    data = _groups(
        tuple(
            (str(k), sites[kinds == k], y[kinds == k], ops[k])
            for k in (equation, value, normal)
        )
    )
    model = GreKCollocator(
        GaussianKernel(gamma=1.0),
        point_selection_rule_from_config("f_greedy"),
        len(y),
        model_selection_rule=KeepLastModelSelectionRule(),
        normalize_conditions=True,
    ).fit(*data)
    assert model.n_selected_ == len(y)
    for k, points in (
        (value, [[0.42, 0.52], [0.6, 0.6]]),
        (equation, [[0.4, 0.2], [0.6, 0.35]]),
        (value, [[0, 0.32], [0.27, 0], [0.55, 1]]),
        (normal, [[1, 0.76]]),
    ):
        q = np.array(points)
        actual = model.predict(q) if k == value else model.evaluate(ops[k], q)
        block = cross(q, k, sites, kinds)
        budget = tol * (1 + abs(block) @ abs(c))
        assert np.all(abs(actual - block @ c) <= budget)
        exact = cross(q, k, center, value)[:, 0]
        power_sq = np.diag(cross(q, k, q, k) - block @ np.linalg.solve(gram, block.T))
        assert np.all(abs(actual - exact) <= np.sqrt(error_sq * power_sq) + budget)


def test_mixed_value_laplacian_conditions_run_through_collocator():
    X_laplacian = np.array([[-0.6], [0.0], [0.55]])
    X_value = np.array([[-1.0], [1.0]])

    def exact(X):
        x = X[:, 0]
        return np.sin(1.2 * x) + 0.2 * x

    def exact_laplacian(X):
        x = X[:, 0]
        return -(1.2**2) * np.sin(1.2 * x)

    data = _groups(
        (
            (
                "interior_laplacian",
                X_laplacian,
                exact_laplacian(X_laplacian),
                Operator(laplacian=1),
            ),
            (
                "boundary_values",
                X_value,
                exact(X_value),
                Operator(value=1),
            ),
        )
    )
    collocator = GreKCollocator(
        kernel=GaussianKernel(gamma=0.8),
        selection_rule=point_selection_rule_from_config("f_greedy"),
        max_functionals=sum(map(len, data[0])),
        model_selection_rule=KeepLastModelSelectionRule(),
    ).fit(*data)

    assert collocator.n_selected_ == sum(map(len, data[0]))
    np.testing.assert_allclose(
        collocator.evaluate(Operator(laplacian=1), X_laplacian),
        exact_laplacian(X_laplacian),
        rtol=0.0,
        atol=1e-11,
    )
    np.testing.assert_allclose(
        collocator.predict(X_value),
        exact(X_value),
        rtol=0.0,
        atol=1e-11,
    )


def _normalized_models():
    X_laplacian = np.array([[-0.6], [0.0], [0.55]])
    X_value = np.array([[-1.0], [1.0]])

    def exact(X):
        x = X[:, 0]
        return np.sin(1.2 * x) + 0.2 * x

    data = _groups(
        (
            (
                "interior_laplacian",
                X_laplacian,
                -(1.2**2) * np.sin(1.2 * X_laplacian[:, 0]),
                Operator(laplacian=1),
            ),
            (
                "boundary_values",
                X_value,
                exact(X_value),
                Operator(value=1),
            ),
        )
    )
    kernel = GaussianKernel(gamma=0.8)
    options = {
        "kernel": kernel,
        "selection_rule": point_selection_rule_from_config("p_greedy"),
        "max_functionals": sum(map(len, data[0])),
        "model_selection_rule": KeepLastModelSelectionRule(),
    }
    unnormalized = GreKCollocator(**options).fit(*data)
    normalized = GreKCollocator(
        **options,
        normalize_conditions=True,
        retain_fit_state=True,
    ).fit(*data)
    return kernel, data, normalized, unnormalized


def test_unit_initial_power():
    kernel, data, normalized, _ = _normalized_models()
    np.testing.assert_array_equal(
        normalized.retained_state_.initial_power_candidates_sq, 1.0
    )
    diag = np.concatenate([kernel.op_diagonal(X, L) for X, L in zip(*data[:2])])
    np.testing.assert_allclose(
        normalized.retained_state_.initial_residual,
        np.concatenate(data[2]) / np.sqrt(diag),
        rtol=0,
        atol=1e-14,
    )


def test_same_solution_with_normalization():
    _, _, normalized, unnormalized = _normalized_models()
    X_query = np.linspace(-0.9, 0.9, 21)[:, None]
    np.testing.assert_allclose(
        normalized.predict(X_query),
        unnormalized.predict(X_query),
        rtol=1e-11,
        atol=1e-11,
    )
    np.testing.assert_allclose(
        normalized.evaluate(Operator(laplacian=1), X_query),
        unnormalized.evaluate(Operator(laplacian=1), X_query),
        rtol=1e-11,
        atol=1e-11,
    )


@pytest.mark.parametrize(
    "kernel",
    [
        GaussianKernel(gamma=1.5),
        Matern52Kernel(gamma=2.0),
    ],
)
@pytest.mark.parametrize(
    "bc_mode", ["mixed_dirichlet_neumann", "pure_robin", "mixed_dirichlet_robin"]
)
@pytest.mark.slow
def test_2d_elliptic_bvp_with_neumann_and_robin_bcs(kernel, bc_mode):
    # Exact solution: u(x, y) = sin(pi x) * cos(pi y / 2) + 0.2 * x^2
    def u_exact(pts):
        x, y = pts[:, 0], pts[:, 1]
        return np.sin(np.pi * x) * np.cos(0.5 * np.pi * y) + 0.2 * x * x

    def grad_u_exact(pts):
        x, y = pts[:, 0], pts[:, 1]
        ux = np.pi * np.cos(np.pi * x) * np.cos(0.5 * np.pi * y) + 0.4 * x
        uy = -0.5 * np.pi * np.sin(np.pi * x) * np.sin(0.5 * np.pi * y)
        return np.column_stack((ux, uy))

    def op_u_exact(pts):
        # (-Delta + 1.5 I) u
        x, y = pts[:, 0], pts[:, 1]
        lap = -1.25 * (np.pi**2) * np.sin(np.pi * x) * np.cos(0.5 * np.pi * y) + 0.4
        return -lap + 1.5 * u_exact(pts)

    ax = np.linspace(0.0, 1.0, 13)[1:-1]
    xx, yy = np.meshgrid(ax, ax, indexing="ij")
    X_int = np.column_stack((xx.ravel(), yy.ravel()))

    b_ax = np.linspace(0.0, 1.0, 13)[1:-1]
    X_left = np.column_stack((np.zeros_like(b_ax), b_ax))
    X_right = np.column_stack((np.ones_like(b_ax), b_ax))
    X_bottom = np.column_stack((b_ax, np.zeros_like(b_ax)))
    X_top = np.column_stack((b_ax, np.ones_like(b_ax)))
    N_left = np.tile([-1.0, 0.0], (len(X_left), 1))
    N_right = np.tile([1.0, 0.0], (len(X_right), 1))
    N_bottom = np.tile([0.0, -1.0], (len(X_bottom), 1))
    N_top = np.tile([0.0, 1.0], (len(X_top), 1))

    op = Operator(laplacian=-1, value=1.5)
    groups = [
        ("interior", X_int, op_u_exact(X_int), op),
    ]

    if bc_mode == "mixed_dirichlet_neumann":
        X_dir = np.vstack((X_left, X_bottom))
        X_neu = np.vstack((X_right, X_top))
        N_neu = np.vstack((N_right, N_top))
        groups.append(("dirichlet", X_dir, u_exact(X_dir), Operator(value=1)))
        groups.append(
            (
                "neumann",
                X_neu,
                np.sum(N_neu * grad_u_exact(X_neu), axis=1),
                Operator(gradient=N_neu),
            )
        )
    elif bc_mode == "pure_robin":
        X_rob = np.vstack((X_left, X_right, X_bottom, X_top))
        N_rob = np.vstack((N_left, N_right, N_bottom, N_top))
        alpha, beta = 2.0, 1.0
        targets_rob = alpha * u_exact(X_rob) + beta * np.sum(
            N_rob * grad_u_exact(X_rob), axis=1
        )
        groups.append(
            (
                "robin",
                X_rob,
                targets_rob,
                Operator(value=alpha, gradient=beta * N_rob),
            )
        )
    else:
        X_dir = np.vstack((X_left, X_right))
        X_rob = np.vstack((X_bottom, X_top))
        N_rob = np.vstack((N_bottom, N_top))
        alpha, beta = 1.5, 0.75
        targets_rob = alpha * u_exact(X_rob) + beta * np.sum(
            N_rob * grad_u_exact(X_rob), axis=1
        )
        groups.append(("dirichlet", X_dir, u_exact(X_dir), Operator(value=1)))
        groups.append(
            (
                "robin",
                X_rob,
                targets_rob,
                Operator(value=alpha, gradient=beta * N_rob),
            )
        )

    data = _groups(tuple(groups))
    collocator = GreKCollocator(
        kernel=kernel,
        selection_rule=point_selection_rule_from_config("f_greedy"),
        max_functionals=sum(map(len, data[0])),
        model_selection_rule=KeepLastModelSelectionRule(),
        normalize_conditions=True,
        power_tol=1e-12,
        residual_tol=1e-10,
    ).fit(*data)

    test_pts = np.array([[0.25, 0.25], [0.5, 0.5], [0.75, 0.25], [0.3, 0.7]])
    pred = collocator.predict(test_pts)
    tol = 1e-4 if isinstance(kernel, GaussianKernel) else 5e-3
    np.testing.assert_allclose(pred, u_exact(test_pts), rtol=0.0, atol=tol)

    # Also verify grouped evaluate() on Neumann & elliptic functionals
    n_test = np.array([[1.0, 0.0], [0.0, 1.0], [-0.6, 0.8], [0.5, -0.5]])
    neu_pred = collocator.evaluate(Operator(gradient=n_test), test_pts)
    neu_exact = np.sum(n_test * grad_u_exact(test_pts), axis=1)
    np.testing.assert_allclose(
        neu_pred,
        neu_exact,
        rtol=0.0,
        atol=5e-2 if isinstance(kernel, Matern52Kernel) else 2e-3,
    )
