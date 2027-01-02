"""D. Differentiate nested weights against independent product identities."""

import math

import numpy as np
import pytest

from grekic.kernel import (
    DerivativeUnavailableError,
    GaussianKernel,
    Operator,
    WeightedKernel,
)


def _nested(*weights):
    kernel = GaussianKernel(gamma=0)
    for weight in weights:
        kernel = WeightedKernel(base_kernel=kernel, weight=weight)
    return kernel


def _monomial(degree):
    def weight(points, alpha):
        n = alpha[0]
        if n > degree:
            return np.zeros(len(points))
        return math.perm(degree, n) * points[:, 0] ** (degree - n)

    return weight


def test_second_derivative_of_product_uses_supplied_derivatives():
    def sine(points, alpha):
        x = points[:, 0]
        return (np.sin(x), np.cos(x), -np.sin(x))[alpha[0]]

    kernel = _nested(_monomial(2), sine)
    x = np.linspace(-0.8, 0.9, 11)
    actual = kernel.partial_derivative(x[:, None], np.ones((1, 1)), (2,), (0,))
    expected = (2 * np.sin(x) + 4 * x * np.cos(x) - x**2 * np.sin(x)) * np.sin(1.0)
    np.testing.assert_allclose(actual[:, 0], expected, rtol=0.0, atol=1e-14)


def test_nested_products_respond_to_higher_order_partials():
    kernel = _nested(*map(_monomial, [1, 2, 3]))
    x = np.linspace(-0.7, 0.8, 9)
    actual = kernel.partial_derivative(x[:, None], np.ones((1, 1)), (3,), (0,))
    np.testing.assert_allclose(actual[:, 0], 120 * x**3, rtol=0, atol=2e-14)


def test_multivariate_mixed_derivative_uses_multi_index_product_rule():
    def polynomial(points, alpha):
        x, y = points.T
        return {(0, 0): x * x * y, (1, 0): 2 * x * y, (0, 1): x * x, (1, 1): 2 * x}[
            alpha
        ]

    def exponential(points, alpha):
        return np.exp(points.sum(axis=1))

    points = np.array([[-0.4, 0.2], [0.3, -0.1], [0.8, 0.6]])
    x, y = points.T
    kernel = _nested(exponential, polynomial)
    actual = kernel.partial_derivative(points, np.ones((1, 2)), (1, 1), (0, 0))
    expected = np.exp(x + y) * (2 * x * y + x**2 * y + 2 * x + x**2)
    np.testing.assert_allclose(actual[:, 0] / np.exp(2), expected, rtol=0.0, atol=2e-14)


def test_weight_derivatives_are_shared_only_within_one_request():
    calls = []

    def weight(x, a):
        calls.append(a)
        if a == (0,):
            return (x[:, 0] + 1) * (x[:, 0] + 2)
        if a == (1,):
            return 2 * x[:, 0] + 3
        raise DerivativeUnavailableError("missing curvature")

    kernel = _nested(weight)
    x = np.arange(3.0)[:, None]
    np.testing.assert_array_equal(kernel.diagonal(x), [4, 36, 144])
    value = Operator(value=1)
    first = Operator(gradient=[1])
    np.testing.assert_array_equal(
        kernel.op_cross_diagonal(x, x, first, value), [6, 30, 84]
    )
    assert calls == [(0,), (0,), (1,)]
    with pytest.raises(DerivativeUnavailableError, match="missing curvature"):
        kernel.op_diagonal(x, Operator(laplacian=1))


@pytest.mark.parametrize(
    "bad", [np.ones((2, 1)), np.ones((2, 1, 1)), [False, 1], [1j, 1], [np.inf, 0]]
)
def test_weight_shape_and_type_are_checked_for_each_order(bad):
    x = np.ones((2, 1))
    for order in [(0,), (1,)]:
        k = _nested(lambda z, a, order=order: bad if a == order else np.ones(len(z)))
        with pytest.raises(ValueError, match="weight"):
            k.op_diagonal(x, Operator(gradient=[1]))
