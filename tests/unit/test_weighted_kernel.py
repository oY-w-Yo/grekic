"""Tests for multiplicatively weighted kernels."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from grekic.kernel import (
    AnalyticDifferentiableFunction,
    DerivativeUnavailableError,
    GaussianKernel,
    Kernel,
    Matern52Kernel,
    MultiplicativelyWeightedKernel,
)

from ..kernels import (
    QuadraticWeight,
    first_coordinate_kernel,
    gradients_from_partials,
    laplacians_from_partials,
)


def test_reject_bad_weighted_kernel_before_broadcast():
    class Row(GaussianKernel):
        def eval(self, x, y):
            return super().eval(x, y)[:1]

    weight = AnalyticDifferentiableFunction(
        dimension=1, derivatives={(0,): lambda x: np.ones(len(x))}
    )
    k = MultiplicativelyWeightedKernel(base_kernel=Row(), weight=weight)
    with pytest.raises(ValueError):
        k.eval([[0.0], [1.0]], [[0.0], [1.0]])


@pytest.mark.parametrize("order", [0, 1])
def test_product_rejects_a_missing_factor_row_before_multiplication(order):
    x = np.array([[0.0], [1.0]])
    good = AnalyticDifferentiableFunction(
        dimension=1, derivatives={(0,): lambda q: 1 + q[:, 0], (1,): lambda q: np.ones(len(q))}
    )
    derivatives = {(0,): lambda q: 1 + q[:, 0]}
    derivatives[(order,)] = lambda q: np.ones(1)
    bad = AnalyticDifferentiableFunction(dimension=1, derivatives=derivatives)
    k = MultiplicativelyWeightedKernel(base_kernel=GaussianKernel(), weight=good * (bad * good))
    with pytest.raises(ValueError, match="one scalar per point"):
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

    w = AnalyticDifferentiableFunction(dimension=2, derivatives={(0, 0): coordinate, (1, 0): first})
    k = MultiplicativelyWeightedKernel(base_kernel=GaussianKernel(), weight=w)
    backing = np.zeros((1, 2))
    readonly = backing.view()
    readonly.setflags(write=False)
    e1 = np.array([[1.0, 0.0]])
    for n, x in enumerate((0.0, 2.0), start=1):
        backing[0, 0] = x
        got = k.diagonal_directional_second(readonly, e1, e1)
        np.testing.assert_array_equal(got, [1.0 + 2.0 * x * x])
        assert calls == {"first": n, "w": n}
    with pytest.raises(DerivativeUnavailableError):
        k.directional_derivative_wrt_first(readonly, readonly, [[0.0, 1.0]])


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

        def directional_derivative_wrt_first(self, x, y, directions_first):
            calls.append("direction")
            return directions_first @ y.T

    calls = []
    one = AnalyticDifferentiableFunction(
        dimension=2,
        derivatives={(0, 0): lambda x: np.ones(len(x)), (1, 0): lambda x: np.zeros(len(x))},
    )
    x, y = np.zeros((1, 2)), np.array([[3.0, 2.0]])
    k = Linear()
    for depth in range(3):
        if depth:
            k = MultiplicativelyWeightedKernel(base_kernel=k, weight=one)
        calls.clear()
        with pytest.raises(NotImplementedError):
            k.partial_derivative(x, y, (1, 0), (0, 0))
        assert not calls
        value = k.directional_derivative_wrt_first(x, y, np.array([[1.0, 0.0]]))
        np.testing.assert_array_equal(value, [[3.0]])
        assert calls


def test_weighted_batch_reuses_base_geometry_and_preserves_order(monkeypatch):
    calls = []
    evaluate = GaussianKernel._eval_points

    def counted(self, x, y):
        calls.append((len(x), len(y)))
        return evaluate(self, x, y)

    monkeypatch.setattr(GaussianKernel, "_eval_points", counted)

    weight = AnalyticDifferentiableFunction(
        dimension=1,
        derivatives={(0,): lambda x: x[:, 0], (1,): lambda x: np.ones(len(x))},
    )
    k = MultiplicativelyWeightedKernel(base_kernel=GaussianKernel(), weight=weight)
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
        kernel = MultiplicativelyWeightedKernel(
            base_kernel=GaussianKernel(gamma=0.7), weight=QuadraticWeight()
        )
        X = np.array([[0.0, 0.0], [0.1, 0.9], [0.63, 0.42], [1.0, 1.0], [-0.2, 0.7]])
        Y = np.array([[0.3, 0.1], [0.8, -0.2], [0.05, 0.95], [1.1, 0.6]])
        tolerance = {"rtol": 1e-12, "atol": 1e-13}
    gx, gy = gradients_from_partials(kernel, X, Y)
    lx, ly, both = laplacians_from_partials(kernel, X, Y)
    np.testing.assert_allclose(kernel.gradient_wrt_first(X, Y), gx, **tolerance)
    np.testing.assert_allclose(kernel.gradient_wrt_second(X, Y), gy, **tolerance)
    np.testing.assert_allclose(kernel.laplacian_wrt_first(X, Y), lx, **tolerance)
    np.testing.assert_allclose(kernel.laplacian_wrt_second(X, Y), ly, **tolerance)
    np.testing.assert_allclose(kernel.bilaplacian(X, Y), both, **tolerance)


def test_weight_values_are_local_to_call():
    kernel = MultiplicativelyWeightedKernel(
        base_kernel=Matern52Kernel(gamma=1.5),
        weight=QuadraticWeight(),
    )
    X_mut = np.array([[0.2, 0.4], [0.7, 0.5]])
    d1 = kernel.diagonal_bilaplacian(X_mut)
    X_mut[0, 0] = 0.9
    d2 = kernel.diagonal_bilaplacian(X_mut)
    assert not np.allclose(d1, d2)

    backing = np.array([[0.2, 0.4], [0.7, 0.5]])
    readonly = backing.view()
    readonly.setflags(write=False)
    np.testing.assert_array_equal(kernel.diagonal_bilaplacian(readonly), d1)
    backing[0, 0] = 0.9
    np.testing.assert_array_equal(kernel.diagonal_bilaplacian(readonly), d2)
