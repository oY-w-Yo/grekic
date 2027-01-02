"""D. Independent sums of translates or representers and A2–A3 evaluation paths."""

import pickle

import numpy as np
import pytest

import grekic as g
from grekic import GaussianKernel, KernelExpansion, Operator
from grekic.greedy import GreedyState
from grekic.kernel import Kernel

from ..kernels import FeatureKernel, quadratic_features


class Affine(Kernel):
    """Use only the formulas needed for values and first derivatives."""

    def eval(self, X, Y):
        return 1 + X @ Y.T

    def partial_derivative(self, X, Y, alpha, beta):
        if alpha == (1,) and beta == (0,):
            return np.broadcast_to(Y.T, (len(X), len(Y)))
        return super().partial_derivative(X, Y, alpha, beta)


@pytest.mark.parametrize("kind", ["points", "single", "multiple"])
def test_inputs_and_public_arrays_do_not_alias_an_expansion(kind):
    x = np.array([[1.0]])
    c = np.array([2.0])
    weights = np.array([1.0])
    op = Operator(value=weights)
    kernel = Affine()
    if kind == "points":
        model = KernelExpansion(kernel, x, c)
        assert model.L is None
    elif kind == "single":
        model = KernelExpansion(kernel, x, c, op)
    else:
        model = KernelExpansion(
            kernel,
            (x, [[0.0], [2.0]]),
            (c, [2.0, -1.0]),
            (op, Operator(value=[1.0, 2.0])),
        )
    assert model.kernel is kernel
    x[0, 0], c[0], weights[0] = 9.0, 3.0, 8.0
    z = np.array([[1.0], [2.0], [1.0]])
    slope = -2.0 if kind == "multiple" else 2.0
    for stored in (model, pickle.loads(pickle.dumps(model))):
        for item in (stored.X, stored.c):
            array = item[0] if kind == "multiple" else item
            array[:] = -100.0
            array.shape = (1, 1)
        if stored.L is not None:
            operator = stored.L[0] if kind == "multiple" else stored.L
            operator.value[:] = -1.0
        np.testing.assert_array_equal(stored.eval(z), 2 + slope * z[:, 0])
        np.testing.assert_array_equal(
            stored.evaluate(z, Operator(gradient=[1.0])), np.full(3, slope)
        )
        assert not hasattr(stored, "predict")


def test_default_products_split_columns_and_rows(monkeypatch):
    from grekic.kernel import generalized_kernels

    calls = []

    class Traced(FeatureKernel):
        def eval(self, X, Y):
            calls.append((len(X), len(Y)))
            return super().eval(X, Y)

    monkeypatch.setattr(generalized_kernels, "_PRODUCT_ELEMENTS", 4)
    x = np.arange(10.0).reshape(5, 2)
    for centers in (np.eye(2), np.arange(12.0).reshape(6, 2)):
        c = np.arange(len(centers), dtype=float) + 1.0
        for op in (None, Operator(value=1.0)):
            series = KernelExpansion(Traced(), centers, c, op)
            for evaluate in (
                series.eval,
                lambda z, model=series: model.evaluate(z, Operator(value=1.0)),
            ):
                calls.clear()
                np.testing.assert_array_equal(evaluate(x), (x @ centers.T) @ c)
                assert len(calls) > 1 and all(n * m <= 4 for n, m in calls)


def test_empty_point_evaluation_skips_pairing_after_dimension_validation():
    class Nonempty(FeatureKernel):
        def eval(self, X, Y):
            assert len(X) and len(Y)
            return super().eval(X, Y)

    x = np.eye(2)
    solver = g.GreKInterpolator(
        Nonempty(),
        g.BetaGreedyPointSelectionRule(0),
        2,
        model_selection_rule=g.KeepLastModelSelectionRule(),
        retain_fit_state=True,
    ).fit(x, [1.0, 2.0])
    for evaluate in (solver.predict, solver.get_kernel_expansion().eval):
        with pytest.raises(ValueError):
            evaluate(np.empty((0, 3)))
        assert evaluate(x[:0]).shape == (0,)
    assert solver.predict_summary()["n_points"] == 0


def test_nonempty_expansion_keeps_pair_requirements_of_zero_coefficients():
    series = KernelExpansion(
        FeatureKernel(),
        ([[0.0]], [[0.0]]),
        ([1.0], [0.0]),
        (Operator(value=1), Operator(gradient=[1.0])),
    )
    assert series.eval(np.empty((0, 1))).shape == (0,)
    with pytest.raises(NotImplementedError):
        series.eval([[0.0]])


@pytest.mark.parametrize("reverse", [False, True])
def test_value_and_derivative_representers_at_one_center(reverse):
    center = np.array([[0.0]])
    derivative = Operator(partials={(1,): 1})
    operators = [Operator(value=1), derivative]
    order = [1, 0] if reverse else [0, 1]
    model = KernelExpansion(
        GaussianKernel(gamma=1.0),
        (center, center),
        ([1.0], [1.0]),
        [operators[i] for i in order],
    )
    center[:] = 100.0
    x = np.array([-0.5, 0.3, 1.0, 0.0, 1.0])
    z = x[:, None]
    profile = np.exp(-x * x)
    values = np.column_stack((profile, np.sqrt(2.0) * x * profile))[:, order]
    derivatives = np.column_stack(
        (-2 * x * profile, np.sqrt(2.0) * (1 - 2 * x * x) * profile)
    )[:, order]
    # The ordered family is orthogonal with norms 1 and sqrt(2).
    G = np.diag(np.array([1.0, 2.0])[order])
    state = GreedyState.from_initial_data(
        targets=G.diagonal(), initial_power_candidates_sq=G.diagonal(), max_centers=2
    )
    for j in range(2):
        state.update(j, G[:, j])
    np.testing.assert_allclose(
        state.newton_coefficients,
        np.array([1.0, np.sqrt(2.0)])[order],
        atol=2e-15,
        rtol=2e-15,
    )
    for series in (model, pickle.loads(pickle.dumps(model))):
        v = series.eval(z)
        dv = series.evaluate(z, derivative)
        np.testing.assert_allclose(v, profile * (1 + 2 * x), rtol=2e-15, atol=2e-15)
        np.testing.assert_allclose(
            dv, profile * (2 - 2 * x - 4 * x * x), atol=3e-15, rtol=3e-15
        )
        np.testing.assert_allclose(
            v, values @ state.newton_coefficients, atol=2e-15, rtol=2e-15
        )
        np.testing.assert_allclose(
            dv, derivatives @ state.newton_coefficients, atol=2e-15, rtol=2e-15
        )
        assert series.evaluate(z[:0], derivative).shape == (0,)


def test_ordered_point_basis_matches_direct_nonorthogonal_factor():
    centers = np.array([[1.0], [-0.4], [0.2]])
    kernel = GaussianKernel(gamma=1.7)
    a = np.array([2.0, -3.0, 0.4])
    X = np.array([[0.2], [0.0], [0.9], [1.0]])
    diff = X - centers.T
    Q = np.exp(-1.7 * diff**2)
    G = np.exp(-1.7 * (centers - centers.T) ** 2)
    L = np.linalg.cholesky(G)
    state = GreedyState.from_initial_data(
        targets=G @ a, initial_power_candidates_sq=G.diagonal(), max_centers=3
    )
    for j in range(3):
        state.update(j, G[:, j])
    model = KernelExpansion(kernel, centers, a)
    np.testing.assert_allclose(state.basis_values, L, atol=2e-15, rtol=5e-15)
    np.testing.assert_allclose(
        state.newton_coefficients, L.T @ a, atol=2e-15, rtol=5e-15
    )
    centers[:] = 0
    a[:] = 0
    np.testing.assert_allclose(
        model.eval(X), Q @ [2.0, -3.0, 0.4], atol=5e-15, rtol=5e-15
    )
    expected = (-3.4 * diff * Q) @ [2.0, -3.0, 0.4]
    np.testing.assert_allclose(
        model.evaluate(X, Operator(partials={(1,): 1})),
        expected,
        atol=5e-15,
        rtol=5e-15,
    )
    assert model.eval(X[:0]).shape == (0,)


def test_affine_order_and_one_term_prefix():
    x = np.array([[1.0], [0.0]])
    z = np.array([1.0, 0.0, -2.0])
    series = KernelExpansion(Affine(), x, [2.0, -1.0])
    np.testing.assert_array_equal(series.eval(z[:, None]), 1 + 2 * z)
    G = 1 + x @ x.T
    for order in ([0, 1], [1, 0]):
        state = GreedyState.from_initial_data(
            targets=[3.0, 1.0], initial_power_candidates_sq=G.diagonal(), max_centers=2
        )
        for j in order:
            state.update(j, G[:, j])
        if order[0] == 0:
            U = np.column_stack((1 + z, 1 - z)) / np.sqrt(2.0)
            expected = np.array([3.0, -1.0]) / np.sqrt(2.0)
            assert state.kernel_coefficients(1)[0] == pytest.approx(
                1.5, abs=1e-15, rel=0
            )
        else:
            U = np.column_stack((np.ones_like(z), z))
            expected = np.array([1.0, 2.0])
        Q = 1 + z[:, None] * x[order].T
        np.testing.assert_allclose(
            state.newton_coefficients, expected, rtol=2e-15, atol=0.0
        )
        np.testing.assert_allclose(
            U @ state.basis_values[order].T, Q, rtol=2e-15, atol=2e-15
        )
        np.testing.assert_allclose(
            U @ state.newton_coefficients, 1 + 2 * z, rtol=2e-15, atol=2e-15
        )


def test_rank_deficient_and_repeated_representers():
    centers = np.zeros((2, 1))
    model = KernelExpansion(GaussianKernel(gamma=1.0), centers, [2.0, -2.0])
    np.testing.assert_array_equal(model.eval([[0.0], [0.3]]), [0.0, 0.0])
    constant = KernelExpansion(GaussianKernel(gamma=0.0), [[0.0], [1.0]], [2.0, -1.0])
    np.testing.assert_array_equal(constant.eval([[0.0], [0.3]]), [1.0, 1.0])
    for coeff in ([np.nan, 1], [0.0], [[1], [2]], [1 + 1j, 1]):
        with pytest.raises((ValueError, TypeError)):
            KernelExpansion(GaussianKernel(), centers, coeff)


def test_given_coefficients_do_not_require_unused_gram_pair():
    class ValueLaplaceOnly(FeatureKernel):
        def op_eval_direct(self, X, Y, L, M):
            if L.value is not None and M.laplacian is not None:
                return 2 * X**2 + np.zeros(len(Y))
            raise NotImplementedError

    model = KernelExpansion(
        ValueLaplaceOnly(quadratic_features), [[0.5]], [1.0], Operator(laplacian=1.0)
    )
    z = [[-2.0], [0.25]]
    np.testing.assert_array_equal(model.eval(z), [8.0, 0.125])
    with pytest.raises(NotImplementedError):
        model.evaluate(z, Operator(laplacian=1.0))
    np.testing.assert_array_equal(model.eval(z), [8.0, 0.125])


@pytest.mark.parametrize("n", [2, 3])
def test_unexpected_pair_shape_is_rejected_before_broadcast(n):
    class Bad(FeatureKernel):
        def op_eval(self, X, Y, L, M):
            return np.zeros((1, 1))

    model = KernelExpansion(Bad(), [[0.0], [1.0]], [1.0, 2.0], Operator(value=1))
    with pytest.raises(ValueError, match="shape"):
        model.eval(np.ones((n, 1)))


def test_matern32_one_sided_evaluation_requires_no_gram_matrix():
    series = KernelExpansion(
        g.Matern32Kernel(gamma=1.0), [[0.0]], [1.0], Operator(laplacian=1.0)
    )
    x = np.array([-2.0, 0.0, 0.5, 1.0])
    expected = (abs(x) - 1) * np.exp(-abs(x))
    np.testing.assert_allclose(series.eval(x[:, None]), expected, rtol=4e-15, atol=0)
    with pytest.raises(ValueError):
        series.evaluate(x[:, None], Operator(laplacian=1.0))


@pytest.mark.slow
def test_default_radial_prediction_and_expansion_split_large_inputs(monkeypatch):
    for option in (
        "VKOGA_EVAL_PROD_CHUNK_SIZE",
        "GREKIC_EVAL_PROD_MEMORY_MB",
        "VKOGA_EVAL_PROD_MEMORY_MB",
    ):
        monkeypatch.delenv(option, raising=False)
    # Off-diagonal Gaussian values round to zero, including after a 1/4 shift.
    x = 32.0 * np.arange(128)[:, None]
    y = np.arange(1.0, len(x) + 1)
    kernel = GaussianKernel(gamma=1.0)
    args = (kernel, g.BetaGreedyPointSelectionRule(1.0), len(x))
    last = g.KeepLastModelSelectionRule()
    model = g.GreKInterpolator(*args, model_selection_rule=last).fit(x, y)
    grad = Operator(gradient=[1.0])
    value = Operator(value=1.0)
    collocator = g.GreKCollocator(*args, model_selection_rule=last).fit(x, grad, y)
    order = np.arange(12000) % len(x)
    z = x[order]
    shifted = z + 0.25
    centers, c = model.selected_centers_, model.selected_kernel_coefficients_
    reference = kernel.eval(z, centers) @ c
    np.testing.assert_array_equal(reference, y[order])
    points, d = collocator.selected_points_, collocator.selected_kernel_coefficients_
    values = kernel.op_eval(shifted, points, value, grad) @ d
    derivatives = kernel.op_eval(shifted, points, grad, grad) @ d
    sizes = []

    def trace(original):
        def watched(self, X, Y, *args):
            sizes.append((len(X), len(Y)))
            return original(self, X, Y, *args)

        return watched

    monkeypatch.setattr(
        GaussianKernel, "_eval_points", trace(GaussianKernel._eval_points)
    )
    monkeypatch.setattr(GaussianKernel, "op_eval", trace(GaussianKernel.op_eval))
    expansion = collocator.get_kernel_expansion()
    for compute, expected in (
        (lambda: kernel.eval_prod(z, centers, c), reference),
        (lambda: model.predict(z), reference),
        (lambda: model.get_kernel_expansion().eval(z), reference),
        (lambda: kernel.op_eval_prod(shifted, points, d, value, grad), values),
        (lambda: collocator.predict(shifted), values),
        (lambda: expansion.eval(shifted), values),
        (lambda: collocator.evaluate(grad, shifted), derivatives),
        (lambda: expansion.evaluate(shifted, grad), derivatives),
    ):
        sizes.clear()
        np.testing.assert_array_equal(compute(), expected)
        assert sum(n * m for n, m in sizes) == len(z) * len(x)
        assert max(n * m for n, m in sizes) < len(z) * len(x)
