"""Tests for multiplicatively weighted kernels."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from grekic.kernel import (
    DerivativeUnavailableError,
    GaussianKernel,
    Kernel,
    Matern52Kernel,
    Operator,
    WeightedKernel,
)

from ..kernels import (
    AnalyticWeight,
    QuadraticWeight,
    first_coordinate_kernel,
    gradients_from_partials,
    laplacians_from_partials,
)


def test_reject_bad_weighted_kernel_before_broadcast():
    class Row(GaussianKernel):
        def eval(self, x, y):
            return super().eval(x, y)[:1]

    weight = AnalyticWeight(dimension=1, derivatives={(0,): lambda x: np.ones(len(x))})
    k = WeightedKernel(base_kernel=Row(), weight=weight)
    with pytest.raises(ValueError):
        k.eval([[0.0], [1.0]], [[0.0], [1.0]])


@pytest.mark.parametrize("order", [0, 1])
def test_product_rejects_a_missing_factor_row_before_multiplication(order):
    x = np.array([[0.0], [1.0]])
    derivatives = {(0,): lambda q: 1 + q[:, 0]}
    derivatives[(order,)] = lambda q: np.ones(1)
    bad = AnalyticWeight(dimension=1, derivatives=derivatives)
    k = WeightedKernel(base_kernel=GaussianKernel(), weight=bad)
    with pytest.raises(ValueError, match="shape"):
        if order:
            k.partial_derivative(x, x, (1,), (0,))
        else:
            k.eval(x, x)


def test_weight_cache_is_local_even_for_same_readonly_view():
    calls = Counter()

    def coordinate(x):
        calls["w"] += 1
        return x[:, 0]

    def first(x):
        calls["first"] += 1
        return np.ones(len(x))

    w = AnalyticWeight(dimension=2, derivatives={(0, 0): coordinate, (1, 0): first})
    k = WeightedKernel(base_kernel=GaussianKernel(), weight=w)
    backing = np.zeros((1, 2))
    readonly = backing.view()
    readonly.setflags(write=False)
    e1 = np.array([[1.0, 0.0]])
    for n, x in enumerate((0.0, 2.0), start=1):
        backing[0, 0] = x
        got = k.op_cross_diagonal(
            readonly, readonly, Operator(gradient=e1), Operator(gradient=e1)
        )
        np.testing.assert_array_equal(got, [1.0 + 2.0 * x * x])
        assert calls == {"first": n, "w": n}
    with pytest.raises(DerivativeUnavailableError):
        k.op_eval(
            readonly, readonly, Operator(gradient=[[0.0, 1.0]]), Operator(value=1)
        )


def test_identity_weight_preserves_missing_coordinate_partial():
    class Linear(Kernel):
        name = "linear"

        def eval(self, x, y):
            return 1 + x @ y.T

        def diagonal(self, x):
            return 1 + np.sum(x**2, axis=1)

        def get_params(self):
            return {}

        def to_dict(self):
            return {"name": self.name}

        def op_eval_direct(self, x, y, L, M):
            if L.gradient is None or M.value is None:
                raise NotImplementedError
            calls.append("direction")
            return L.gradient @ y.T * M.value

    calls = []
    one = AnalyticWeight(
        dimension=2,
        derivatives={
            (0, 0): lambda x: np.ones(len(x)),
            (1, 0): lambda x: np.zeros(len(x)),
        },
    )
    x, y = np.zeros((1, 2)), np.array([[3.0, 2.0]])
    k = Linear()
    for depth in range(3):
        if depth:
            k = WeightedKernel(base_kernel=k, weight=one)
        calls.clear()
        with pytest.raises(NotImplementedError):
            k.partial_derivative(x, y, (1, 0), (0, 0))
        assert not calls
        value = k.op_eval(
            x, y, Operator(gradient=np.array([[1.0, 0.0]])), Operator(value=1)
        )
        np.testing.assert_array_equal(value, [[3.0]])
        assert calls


def test_weighted_batch_reuses_base_geometry_and_preserves_order(monkeypatch):
    calls = []
    evaluate = GaussianKernel._eval_points

    def counted(self, x, y):
        calls.append((len(x), len(y)))
        return evaluate(self, x, y)

    monkeypatch.setattr(GaussianKernel, "_eval_points", counted)

    weight = AnalyticWeight(
        dimension=1,
        derivatives={(0,): lambda x: x[:, 0], (1,): lambda x: np.ones(len(x))},
    )
    k = WeightedKernel(base_kernel=GaussianKernel(), weight=weight)
    requests = [((1,), (1,)), ((0,), (0,)), ((1,), (1,))]
    blocks = list(k.partial_derivatives([[2.0]], [[2.0]], iter(requests)))
    assert calls == [(1, 1)]
    np.testing.assert_array_equal(np.array(blocks).ravel(), [9.0, 4.0, 9.0])


@pytest.mark.parametrize("weight", ["linear", "quadratic"])
def test_weighted_operations_match_partials(weight):
    if weight == "linear":
        kernel = first_coordinate_kernel()
        X = np.array([[0.2, -0.5], [0.7, 0.4]])
        Y = np.array([[0.3, 0.1], [0.8, -0.2], [1.1, 0.6]])
        tolerance = {"rtol": 1e-7, "atol": 0.0}
    else:
        kernel = WeightedKernel(
            base_kernel=GaussianKernel(gamma=0.7), weight=QuadraticWeight()
        )
        X = np.array([[0.0, 0.0], [0.1, 0.9], [0.63, 0.42], [1.0, 1.0], [-0.2, 0.7]])
        Y = np.array([[0.3, 0.1], [0.8, -0.2], [0.05, 0.95], [1.1, 0.6]])
        tolerance = {"rtol": 1e-12, "atol": 1e-13}
    gx, gy = gradients_from_partials(kernel, X, Y)
    lx, ly, both = laplacians_from_partials(kernel, X, Y)
    np.testing.assert_allclose(
        np.stack(
            [
                kernel.op_eval(X, Y, Operator(gradient=e), Operator(value=1))
                for e in np.eye(np.shape(X)[1])
            ],
            axis=-1,
        ),
        gx,
        **tolerance,
    )
    np.testing.assert_allclose(
        np.stack(
            [
                kernel.op_eval(X, Y, Operator(value=1), Operator(gradient=e))
                for e in np.eye(np.shape(X)[1])
            ],
            axis=-1,
        ),
        gy,
        **tolerance,
    )
    np.testing.assert_allclose(
        kernel.op_eval(X, Y, Operator(laplacian=1), Operator(value=1)), lx, **tolerance
    )
    np.testing.assert_allclose(
        kernel.op_eval(X, Y, Operator(value=1), Operator(laplacian=1)), ly, **tolerance
    )
    np.testing.assert_allclose(
        kernel.op_eval(X, Y, Operator(laplacian=1), Operator(laplacian=1)),
        both,
        **tolerance,
    )


def test_weight_values_are_local_to_call():
    kernel = WeightedKernel(
        base_kernel=Matern52Kernel(gamma=1.5),
        weight=QuadraticWeight(),
    )
    X_mut = np.array([[0.2, 0.4], [0.7, 0.5]])
    d1 = kernel.op_cross_diagonal(
        X_mut, X_mut, Operator(laplacian=1), Operator(laplacian=1)
    )
    X_mut[0, 0] = 0.9
    d2 = kernel.op_cross_diagonal(
        X_mut, X_mut, Operator(laplacian=1), Operator(laplacian=1)
    )
    assert not np.allclose(d1, d2)

    backing = np.array([[0.2, 0.4], [0.7, 0.5]])
    readonly = backing.view()
    readonly.setflags(write=False)
    np.testing.assert_array_equal(
        kernel.op_cross_diagonal(
            readonly, readonly, Operator(laplacian=1), Operator(laplacian=1)
        ),
        d1,
    )
    backing[0, 0] = 0.9
    np.testing.assert_array_equal(
        kernel.op_cross_diagonal(
            readonly, readonly, Operator(laplacian=1), Operator(laplacian=1)
        ),
        d2,
    )


def test_mixed_partial_lowering_cancels_the_matching_explicit_coordinate():
    calls = []

    class MixedOnly(Kernel):
        def eval(self, x, y):
            return np.zeros((len(x), len(y)))

        def partial_derivative(self, x, y, a, b):
            calls.append((a, b))
            if a != b or a != (1, 1):
                raise NotImplementedError
            return np.ones((len(x), len(y)))

    def weight(x, a):
        return np.full(len(x), float(a in [(0, 0), (1, 0)]))

    k = WeightedKernel(base_kernel=MixedOnly(), weight=weight)
    op = Operator(partials={(1, 1): 1, (0, 1): -1})
    np.testing.assert_array_equal(k.op_diagonal(np.zeros((1, 2)), op), [1.0])
    assert calls == [((1, 1), (1, 1))]


def test_batch_uses_only_active_sites_and_reuses_all_base_radial_factors(monkeypatch):
    calls = []
    factory = GaussianKernel._factor_function

    def counted(self, r):
        calls.append(r.shape)
        return factory(self, r)

    monkeypatch.setattr(GaussianKernel, "_factor_function", counted)
    w = AnalyticWeight(1, {(0,): lambda x: x[:, 0], (1,): lambda x: np.ones(len(x))})
    kernel = WeightedKernel(base_kernel=GaussianKernel(), weight=w)
    x = np.array([[1.0], [2.0]])
    requests = [((1,), (0,)), ((1,), (1,)), ((0,), (1,)), ((1,), (1,))]
    blocks = list(kernel.partial_derivatives(x, x, requests))
    assert calls == [(2, 2)]
    np.testing.assert_array_equal(blocks[1], blocks[3])
    np.testing.assert_array_equal(blocks[2], blocks[0].T)


def test_weighted_base_receives_an_ordered_sequence():
    class Indexed(Kernel):
        def eval(self, x, y):
            return x @ y.T

        def partial_derivatives(self, x, y, requests):
            for i in range(len(requests)):
                assert requests[i] == ((0,), (0,))
                yield self.eval(x, y)

    w = WeightedKernel(base_kernel=Indexed(), weight=lambda x, a: np.ones(len(x)))
    x = np.array([[1.0], [2.0]])
    values = list(w.partial_derivatives(x, x, [((0,), (0,))] * 2))
    np.testing.assert_array_equal(values, [x @ x.T] * 2)


def test_nested_weights_share_each_derivative_only_within_one_evaluation():
    calls = []

    def weight(x, a):
        calls.append(a)
        return np.ones(len(x))

    k = WeightedKernel(
        base_kernel=WeightedKernel(base_kernel=GaussianKernel(), weight=weight),
        weight=weight,
    )
    op = Operator(gradient=[1])
    x = np.array([[0.0], [1.0]])
    for _ in range(2):
        calls.clear()
        k.op_diagonal(x, op)
        assert Counter(calls) == {(0,): 1, (1,): 1}
    calls.clear()
    k.partial_derivative(x, x, (1,), (1,))
    assert Counter(calls) == {(0,): 1, (1,): 1}
    calls.clear()
    k.eval(x, x)
    k.diagonal(x)
    assert calls == [(0,), (0,)]


def test_nonfinite_products_fail_at_direct_kernel_entry():
    x = np.eye(2)
    op = Operator(value=1e200)
    k = GaussianKernel()
    w = WeightedKernel(base_kernel=k, weight=lambda x, a: np.full(len(x), 1e200))
    with np.errstate(all="ignore"):
        for evaluate in (
            lambda: k.op_diagonal(x, op),
            lambda: k.op_eval(x, x, op, op),
            lambda: w.diagonal(x),
            lambda: w.eval(x, x),
        ):
            with pytest.raises(FloatingPointError):
                evaluate()


def test_weighted_partial_skips_only_inactive_sites_on_each_side():
    seen = []

    class Limited(GaussianKernel):
        def partial_derivative(self, x, y, alpha, beta):
            for a, points in ((alpha, x), (beta, y)):
                if a == (1,):
                    if np.any(points == 0):
                        raise NotImplementedError("first derivative at zero")
                    seen.extend(points[:, 0])
            return super().partial_derivative(x, y, alpha, beta)

    weight = AnalyticWeight(
        1,
        {
            (0,): lambda x: 1 + x[:, 0] ** 2,
            (1,): lambda x: 2 * x[:, 0],
            (2,): lambda x: np.full(len(x), 2.0),
        },
    )
    k = WeightedKernel(base_kernel=Limited(), weight=weight)
    x = np.array([[0.0], [1.0]])
    expected = np.array([[0.0], [-2 / np.e]])
    for u, v, r, target in (
        (x, x[:1], ((2,), (0,)), expected),
        (x[:1], x, ((0,), (2,)), expected.T),
    ):
        seen.clear()
        (batch,) = k.partial_derivatives(u, v, [r])
        assert set(seen) == {1.0}
        values = k.op_eval(
            u, v, Operator(partials={r[0]: 1}), Operator(partials={r[1]: 1})
        )
        for result in (batch, k.partial_derivative(u, v, *r), values):
            np.testing.assert_allclose(result, target, atol=1e-15, rtol=2e-14)
    with pytest.raises(NotImplementedError, match="first derivative at zero"):
        k.partial_derivative(x, x[:1], (1,), (0,))


def test_nested_sparse_partial_reuses_original_rows():
    calls = []

    def weight(x, a):
        calls.append((a, tuple(x[:, 0])))
        return x[:, 0] if not any(a) else np.ones(len(x))

    k = WeightedKernel(
        base_kernel=WeightedKernel(base_kernel=GaussianKernel(), weight=weight),
        weight=weight,
    )
    x = np.array([[0.0], [2.0]])
    # Differentiate x² y² exp(-(x-y)²) in both arguments.
    result = k.partial_derivative(x, x, (1,), (1,))
    np.testing.assert_array_equal(result, [[0.0, 0.0], [0.0, 48.0]])
    assert sorted(calls) == [((0,), (0.0, 2.0)), ((1,), (0.0, 2.0))]
