import numpy as np
import pytest

import grekic
from grekic.kernel import (
    DifferentiableFunction,
    GaussianKernel,
    KernelDifferentiableFunction,
    Matern32Kernel,
)


def test_kernel_adapter_is_a_flat_differentiable_function():
    kernel = GaussianKernel(gamma=0.8)
    adapter = KernelDifferentiableFunction(kernel, spatial_dimension=2)

    assert isinstance(adapter, DifferentiableFunction)
    assert adapter.kernel is kernel
    assert adapter.spatial_dimension == 2
    assert adapter.dimension == 4
    assert grekic.KernelDifferentiableFunction is KernelDifferentiableFunction


def test_kernel_adapter_splits_flat_multi_index_into_two_arguments():
    kernel = GaussianKernel(gamma=0.7)
    adapter = KernelDifferentiableFunction(kernel, spatial_dimension=2)
    X = np.array([[-0.7, 0.2], [0.4, -0.1]])
    Y = np.array([[-0.5, 0.6], [0.3, -0.8], [0.9, 0.1]])
    alpha = (2, 0)
    beta = (0, 1)

    actual = adapter.derivative((X, Y), alpha + beta)
    expected = kernel.partial_derivative(X, Y, alpha, beta)

    np.testing.assert_array_equal(actual, expected)


def test_zero_flat_multi_index_equals_kernel_evaluation():
    kernel = GaussianKernel(gamma=1.1)
    adapter = KernelDifferentiableFunction(kernel, spatial_dimension=1)
    X = np.array([[-0.6], [0.2]])
    Y = np.array([[-0.1], [0.8]])

    np.testing.assert_array_equal(
        adapter.derivative((X, Y), (0, 0)),
        kernel.eval(X, Y),
    )


def test_kernel_adapter_participates_in_recursive_product_rule():
    kernel = GaussianKernel(gamma=0.9)
    adapter = KernelDifferentiableFunction(kernel, spatial_dimension=1)
    squared_kernel = adapter * adapter
    X = np.array([[-0.4], [0.5]])
    Y = np.array([[-0.2], [0.7], [1.0]])

    actual = squared_kernel.derivative((X, Y), (1, 0))
    expected = (
        2.0
        * kernel.eval(X, Y)
        * kernel.partial_derivative(X, Y, alpha=(1,), beta=(0,))
    )

    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-14)


@pytest.mark.parametrize(
    "argument,exception,match",
    [
        (np.array([[0.0]]), TypeError, r"pair \(X, Y\)"),
        ((np.array([[0.0]]),), TypeError, r"pair \(X, Y\)"),
        (
            (np.array([[0.0]]), np.array([[0.0, 1.0]])),
            ValueError,
            "Y dimension",
        ),
    ],
)
def test_kernel_adapter_validates_pairwise_argument(argument, exception, match):
    adapter = KernelDifferentiableFunction(
        GaussianKernel(gamma=1.0),
        spatial_dimension=1,
    )

    with pytest.raises(exception, match=match):
        adapter.derivative(argument, (0, 0))


def test_kernel_adapter_propagates_unavailable_partial_derivative():
    adapter = KernelDifferentiableFunction(
        Matern32Kernel(gamma=1.0),
        spatial_dimension=1,
    )

    with pytest.raises(NotImplementedError, match="partial_derivative"):
        adapter.derivative(
            (np.array([[0.0]]), np.array([[0.5]])),
            (1, 0),
        )
