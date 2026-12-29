"""Tests for multiplicatively weighted kernels."""

from __future__ import annotations

import numpy as np

from grekic.kernel.kernels import GaussianKernel, Matern52Kernel
from grekic.kernel.weighted_kernel import MultiplicativelyWeightedKernel

from ..weights import FirstCoordinateWeight, QuadraticWeight


def _kernel() -> MultiplicativelyWeightedKernel:
    return MultiplicativelyWeightedKernel(
        base_kernel=GaussianKernel(gamma=0.7),
        weight=FirstCoordinateWeight(),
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

    expected_first = sum(kernel.partial_derivative(X, Y, alpha, zero) for alpha in pure_seconds)
    expected_second = sum(kernel.partial_derivative(X, Y, zero, beta) for beta in pure_seconds)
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
    expected_laplacian_first = sum(kernel.partial_derivative(X, Y, order, zero) for order in second)
    expected_laplacian_second = sum(
        kernel.partial_derivative(X, Y, zero, order) for order in second
    )
    expected_bilaplacian = sum(
        kernel.partial_derivative(X, Y, left, right) for left in second for right in second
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
