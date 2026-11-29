"""Tests for multiplicatively weighted kernels."""

from __future__ import annotations

import numpy as np

from grekic.kernel.differentiation import DifferentiableFunction
from grekic.kernel.kernels import GaussianKernel
from grekic.kernel.weighted_kernel import MultiplicativelyWeightedKernel
from grekic.interpolation.interpolator import GreKInterpolator
from grekic.greedy.candidate_selection import BetaGreedyPointSelectionRule


class FirstCoordinateWeight(DifferentiableFunction):
    """The two-dimensional test weight ``w(x) = x_1``."""

    def __init__(self) -> None:
        super().__init__(dimension=2)

    def _evaluate_derivative(self, argument, multi_index, cache):
        del cache
        points = np.asarray(argument, dtype=float)
        if multi_index == (0, 0):
            return points[:, 0]
        if multi_index == (1, 0):
            return np.ones(len(points), dtype=float)
        return np.zeros(len(points), dtype=float)


class QuadraticWeight(DifferentiableFunction):
    """The two-dimensional test weight ``w(x) = x_1**2 * x_2**2``.

    Unlike ``FirstCoordinateWeight``, this weight has a nonzero Laplacian and
    nonzero mixed derivatives, so it exercises every term of the structured
    product rule.
    """

    def __init__(self) -> None:
        super().__init__(dimension=2)

    def _evaluate_derivative(self, argument, multi_index, cache):
        del cache
        points = np.asarray(argument, dtype=float)
        x1 = points[:, 0]
        x2 = points[:, 1]
        derivatives = {
            (0, 0): x1**2 * x2**2,
            (1, 0): 2.0 * x1 * x2**2,
            (0, 1): 2.0 * x1**2 * x2,
            (2, 0): 2.0 * x2**2,
            (0, 2): 2.0 * x1**2,
            (1, 1): 4.0 * x1 * x2,
            (2, 1): 4.0 * x2,
            (1, 2): 4.0 * x1,
        }
        return derivatives.get(
            tuple(multi_index),
            np.zeros(len(points), dtype=float),
        )


def _kernel() -> MultiplicativelyWeightedKernel:
    return MultiplicativelyWeightedKernel(
        base_kernel=GaussianKernel(gamma=0.7),
        weight=FirstCoordinateWeight(),
    )


def test_value_and_diagonal_are_multiplicatively_weighted():
    kernel = _kernel()
    X = np.array([[0.2, -0.5], [0.7, 0.4]])
    Y = np.array([[0.3, 0.1], [0.8, -0.2], [1.1, 0.6]])
    base = kernel.base_kernel

    np.testing.assert_allclose(
        kernel.eval(X, Y),
        X[:, 0, None] * base.eval(X, Y) * Y[None, :, 0],
    )
    np.testing.assert_allclose(
        kernel.diagonal(X),
        X[:, 0] ** 2 * base.diagonal(X),
    )


def test_gradients_agree_with_partial_derivatives():
    kernel = _kernel()
    X = np.array([[0.2, -0.5], [0.7, 0.4]])
    Y = np.array([[0.3, 0.1], [0.8, -0.2], [1.1, 0.6]])
    zero = (0, 0)

    for coordinate in range(2):
        derivative = [0, 0]
        derivative[coordinate] = 1
        np.testing.assert_allclose(
            kernel.gradient_wrt_first(X, Y)[:, :, coordinate],
            kernel.partial_derivative(X, Y, tuple(derivative), zero),
        )
        np.testing.assert_allclose(
            kernel.gradient_wrt_second(X, Y)[:, :, coordinate],
            kernel.partial_derivative(X, Y, zero, tuple(derivative)),
        )


def test_laplacians_are_sums_of_pure_second_derivatives():
    kernel = _kernel()
    X = np.array([[0.2, -0.5], [0.7, 0.4]])
    Y = np.array([[0.3, 0.1], [0.8, -0.2], [1.1, 0.6]])
    zero = (0, 0)
    pure_seconds = ((2, 0), (0, 2))

    expected_first = sum(
        kernel.partial_derivative(X, Y, alpha, zero)
        for alpha in pure_seconds
    )
    expected_second = sum(
        kernel.partial_derivative(X, Y, zero, beta)
        for beta in pure_seconds
    )
    expected_both = sum(
        kernel.partial_derivative(X, Y, alpha, beta)
        for alpha in pure_seconds
        for beta in pure_seconds
    )

    np.testing.assert_allclose(kernel.laplacian_wrt_first(X, Y), expected_first)
    np.testing.assert_allclose(kernel.laplacian_wrt_second(X, Y), expected_second)
    np.testing.assert_allclose(kernel.bilaplacian(X, Y), expected_both)


def test_structured_derivative_apis_match_partial_derivatives():
    kernel = MultiplicativelyWeightedKernel(
        base_kernel=GaussianKernel(gamma=0.7),
        weight=QuadraticWeight(),
    )
    X = np.array(
        [
            [0.0, 0.0],
            [0.1, 0.9],
            [0.63, 0.42],
            [1.0, 1.0],
            [-0.2, 0.7],
        ]
    )
    Y = np.array(
        [
            [0.3, 0.1],
            [0.8, -0.2],
            [0.05, 0.95],
            [1.1, 0.6],
        ]
    )
    zero = (0, 0)
    first = ((1, 0), (0, 1))
    second = ((2, 0), (0, 2))

    expected_gradient_first = np.stack(
        [kernel.partial_derivative(X, Y, order, zero) for order in first],
        axis=2,
    )
    expected_gradient_second = np.stack(
        [kernel.partial_derivative(X, Y, zero, order) for order in first],
        axis=2,
    )
    expected_laplacian_first = sum(
        kernel.partial_derivative(X, Y, order, zero) for order in second
    )
    expected_laplacian_second = sum(
        kernel.partial_derivative(X, Y, zero, order) for order in second
    )
    expected_bilaplacian = sum(
        kernel.partial_derivative(X, Y, left, right)
        for left in second
        for right in second
    )

    np.testing.assert_allclose(
        kernel.gradient_wrt_first(X, Y),
        expected_gradient_first,
        rtol=1e-12,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        kernel.gradient_wrt_second(X, Y),
        expected_gradient_second,
        rtol=1e-12,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        kernel.laplacian_wrt_first(X, Y),
        expected_laplacian_first,
        rtol=1e-12,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        kernel.laplacian_wrt_second(X, Y),
        expected_laplacian_second,
        rtol=1e-12,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        kernel.bilaplacian(X, Y),
        expected_bilaplacian,
        rtol=1e-12,
        atol=1e-13,
    )


def test_spd_guarantee_depends_on_the_point_set_without_changing_global_flag():
    kernel = _kernel()
    interior = np.array([[0.2, -0.5], [0.7, 0.4], [1.1, 0.6]])
    with_zero_weight = np.array([[0.0, -0.5], [0.7, 0.4]])

    assert kernel.is_spd is False
    assert kernel.is_spd_on(interior) is True
    assert kernel.is_spd is False
    assert kernel.is_spd_on(with_zero_weight) is False
    assert kernel.is_spd is False
    assert kernel.minimum_absolute_weight(interior) == 0.2
    assert kernel.minimum_absolute_weight(with_zero_weight) == 0.0


def test_interpolator_uses_point_set_spd_guarantee_for_condition_numbers():
    kernel = _kernel()
    points = np.array([[0.2, -0.5], [0.7, 0.4], [1.1, 0.6]])
    targets = np.array([1.0, -0.3, 0.8])
    interpolator = GreKInterpolator(
        kernel=kernel,
        point_selection_rule=BetaGreedyPointSelectionRule(beta=0.0),
        max_centers=3,
        store_cond=True,
    )

    interpolator.fit(points, targets)

    assert interpolator.history_.records
    assert all(
        record.condition_number is not None
        for record in interpolator.history_.records
    )
