"""D. Target-free group assembly and the formulas actually needed by each block."""

import numpy as np
import pytest

from grekic.collocation import Group
from grekic.collocation.evaluation import diagonal, matrix, product, training_columns
from grekic.kernel import GaussianKernel, Kernel, Operator, WeightedKernel


def test_point_blocks_preserve_exact_matrix_diagonal_and_column_values():
    value = Operator(value=1)
    x = np.array([[-1.0], [-0.2], [0.7]])
    y = np.array([[-0.8], [0.1], [1.0], [1.4]])
    k = GaussianKernel(gamma=0.8)
    np.testing.assert_array_equal(k.op_eval(x, y, value, value), k.eval(x, y))
    x = np.array([[-1.0, 0.0], [0.2, 0.5], [1.0, -0.3]])
    k = GaussianKernel(gamma=1.3)
    np.testing.assert_array_equal(k.op_diagonal(x, value), k.diagonal(x))
    x = np.array([[-0.7], [0.0], [0.4], [1.0]])
    block = GaussianKernel(gamma=0.6).op_eval(x, x, value, value)
    np.testing.assert_array_equal(block, block.T)

    x = np.array([[-1.0], [-0.4], [0.2], [0.8], [1.0]])
    k = GaussianKernel(gamma=0.75)
    groups = (Group(x[:2], value), Group(x[2:], value))
    block = matrix(k, groups, groups)
    ref = np.exp(-0.75 * (x - x.T) ** 2)
    np.testing.assert_allclose(block, ref, rtol=1e-15, atol=0)
    np.testing.assert_array_equal(diagonal(k, groups), k.diagonal(x))
    np.testing.assert_array_equal(diagonal(k, groups), np.diag(block))
    column = training_columns(k, groups, [0, 2, 5])
    for j in range(len(x)):
        np.testing.assert_array_equal(column(j), k.eval(x, x[j : j + 1])[:, 0])
        np.testing.assert_allclose(column(j), block[:, j], rtol=1e-15, atol=1e-15)


def test_grouped_mixed_columns_and_products_preserve_repeated_rows():
    # The feature map is (1,x). Applying a value or derivative gives each row below.
    class Affine(Kernel):
        def eval(self, x, y):
            return 1 + x @ y.T

        def partial_derivative(self, x, y, a, b):
            if a == b == (1,):
                return np.ones((len(x), len(y)))
            if a == (1,) and b == (0,):
                return np.broadcast_to(y.T, (len(x), len(y)))
            if a == (0,) and b == (1,):
                return np.broadcast_to(x, (len(x), len(y)))
            return super().partial_derivative(x, y, a, b)

    k = Affine()
    x = np.array([[2.0], [-1.0], [2.0]])
    L = Operator(value=[2, -3, 2])
    groups = (Group(x, L), Group(x[:2], Operator(gradient=[[-2], [3]])))
    features = np.array([[2, 4], [-3, 3], [2, 4], [0, -2], [0, 3]])
    ref = features @ features.T
    np.testing.assert_array_equal(matrix(k, groups, groups), ref)
    np.testing.assert_array_equal(diagonal(k, groups), np.diag(ref))
    column = training_columns(k, groups, [0, 3, 5])
    for j in range(5):
        np.testing.assert_array_equal(column(j), ref[:, j])
    c = np.array([1.0, 3.0, -2.0, 0.0, 4.0])
    np.testing.assert_array_equal(product(k, x, L, groups, (c[:3], c[3:])), ref[:3] @ c)


def test_weighted_rectangles_skip_inactive_rows_and_columns():
    def weight(points, alpha):
        assert alpha == (0,)
        assert not np.isin(points, [1, 4]).any()
        return 1 + points[:, 0]

    k = WeightedKernel(base_kernel=GaussianKernel(), weight=weight)
    rows = (Group(np.array([[0.0], [1.0], [2.0]]), Operator(value=[1, 0, 2])),)
    cols = (Group(np.array([[3.0], [4.0]]), Operator(value=[1, 0])),)
    ref = np.array([[4 * np.exp(-9), 0], [0, 0], [24 / np.e, 0]])
    np.testing.assert_allclose(matrix(k, rows, cols), ref, rtol=2e-13, atol=0)
    np.testing.assert_array_equal(diagonal(k, rows), [1, 0, 36])
    np.testing.assert_allclose(
        training_columns(k, rows, [0, 3])(0), [1, 0, 6 * np.exp(-4)], rtol=2e-13, atol=0
    )
    c = np.array([2.0, -1.0])
    np.testing.assert_allclose(
        product(k, rows[0].X, rows[0].L, cols, (c,)), ref @ c, rtol=2e-13, atol=0
    )


def test_refused_batch_is_not_retried_as_singletons():
    calls = []

    class Singles(Kernel):
        def eval(self, x, y):
            return x @ y.T

        def op_eval_direct(self, x, y, L, M):
            calls.append(len(x))
            if len(x) > 1:
                raise NotImplementedError("singletons only")
            return (
                np.broadcast_to(L.gradient, x.shape)
                @ np.broadcast_to(M.gradient, y.shape).T
            )

    x = np.eye(2)
    op = Operator(gradient=[1, 1])
    groups = (Group(x, op),)
    k = Singles()
    with pytest.raises(NotImplementedError):
        matrix(k, groups, groups)
    assert calls == [2]
    np.testing.assert_array_equal(diagonal(k, groups), [2, 2])


def test_weighted_laplacian_keeps_both_specialized_base_paths():
    calls = []

    class Quadratic(Kernel):
        def eval(self, x, y):
            return 1 + x @ y.T + x**2 @ (y**2).T

        @staticmethod
        def transformed(op):
            # ((1+x)(1,x,x²))''(0) = (0,2,2).
            assert op.laplacian is not None and not op.partials
            return np.array([[0.0, op.gradient.item(), 2 * op.laplacian.item()]])

        def op_eval(self, x, y, L, M):
            calls.append("matrix")
            return self.transformed(L) @ self.transformed(M).T

        def op_cross_diagonal(self, x, y, L, M):
            calls.append("cross")
            return np.sum(self.transformed(L) * self.transformed(M), axis=1)

    def weight(x, a):
        return (1 + x[:, 0], np.ones(len(x)), np.zeros(len(x)))[a[0]]

    k = WeightedKernel(base_kernel=Quadratic(), weight=weight)
    lap = Operator(laplacian=1)
    x = np.zeros((1, 1))
    np.testing.assert_array_equal(k.op_eval(x, x, lap, lap), [[8.0]])
    np.testing.assert_array_equal(k.op_cross_diagonal(x, x, lap, lap), [8.0])
    assert calls == ["matrix", "cross"]


def test_large_cancellation_cannot_hide_a_false_accuracy_stop():
    from grekic import BetaGreedyPointSelectionRule, GreKCollocator

    m = 2.0**26
    x = np.array([[0.0], [8.0]])
    op = Operator(value=[3, 1], laplacian=[m, 0], partials={(2,): [-m, 0]})
    k = GaussianKernel()
    # The first row is exactly three times point evaluation.
    off = 3 * np.exp(-64.0)
    np.testing.assert_allclose(
        k.op_eval(x, x, op, op), [[9.0, off], [off, 1.0]], rtol=2e-14, atol=0
    )
    solver = GreKCollocator(
        k, BetaGreedyPointSelectionRule(1), 2, residual_max_tol=1e-6
    ).fit(x, op, [3.0, 0.0])
    assert solver.stop_reason_ == "accuracy_reached"
    assert solver.retained_iteration_ == 1
    assert solver.selected_kernel_coefficients_.item() == pytest.approx(
        1 / 3, rel=2e-14
    )
    assert abs(3 - 3 * solver.predict(x[:1]).item()) < 2e-14


def test_sparse_partial_pair_needed_only_by_first_column():
    # K(x,y) = phi(x)^T G phi(y), with phi(x) = (x1²,x2²)/2.
    G = np.array([[1.0, 1.25], [1.25, 2.0]])
    orders = [(2, 0), (0, 2)]

    class Sparse(Kernel):
        def eval(self, x, y):
            return (x**2 / 2) @ G @ (y**2 / 2).T

        def partial_derivative(self, x, y, a, b):
            if a == b == orders[0]:
                raise NotImplementedError("first coordinate")
            return np.full((len(x), len(y)), G[orders.index(a), orders.index(b)])

    x = np.eye(2)
    op = Operator(partials={orders[0]: [1, 0], orders[1]: [0, 1]})
    k = Sparse()
    groups = (Group(x, op),)
    column = training_columns(k, groups, [0, 2])
    np.testing.assert_array_equal(column(1), G[:, 1])
    for request in (
        lambda: column(0),
        lambda: matrix(k, groups, groups),
        lambda: diagonal(k, groups),
        lambda: product(k, x, op, groups, (np.ones(2),)),
    ):
        with pytest.raises(NotImplementedError):
            request()
