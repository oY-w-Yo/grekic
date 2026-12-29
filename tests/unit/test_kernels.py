import json

import numpy as np
import pytest

from grekic.kernel import (
    GaussianKernel,
    Matern32Kernel,
    PolynomialKernel,
    kernel_from_config,
)
from grekic.utils import (
    as_valid_point_matrix,
    pairwise_distance,
    pairwise_euclidean_distance,
)


def test_pairwise_distance_rejects_unknown_metric():
    X = np.zeros((1, 2))
    with pytest.raises(ValueError, match="Unsupported distance metric"):
        pairwise_distance(X, X, metric="manhattan")


def test_pairwise_distance_rejects_shape_mismatch():
    X = np.zeros((2, 2))
    Y = np.zeros((3, 3))
    with pytest.raises(ValueError, match="same feature dimension"):
        pairwise_euclidean_distance(X, Y)


def test_pairwise_distance_rejects_non_matrix_input():
    with pytest.raises(ValueError, match=r"shape \(n, d\)"):
        pairwise_euclidean_distance(np.array([0.0, 1.0]), np.zeros((2, 2)))


def test_public_validation_helper_accepts_point_matrix():
    X = np.array([[1.0, 2.0]])
    out = as_valid_point_matrix(X, name="X")
    np.testing.assert_allclose(out, X)


def test_matern32_eval_prod_matches_eval_matvec_with_and_without_chunking():
    rng = np.random.default_rng(123)
    X = rng.normal(size=(17, 3))
    Y = rng.normal(size=(11, 3))
    v = rng.normal(size=11)
    kernel = Matern32Kernel(gamma=2.7)

    expected = kernel.eval(X, Y) @ v

    np.testing.assert_allclose(kernel.eval_prod(X, Y, v), expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        kernel.eval_prod(X, Y, v, chunk_size=5),
        expected,
        rtol=1e-12,
        atol=1e-12,
    )


def test_factory_supported_kernel_types():
    assert isinstance(kernel_from_config("gaussian", gamma=1.5), GaussianKernel)
    assert isinstance(kernel_from_config("matern32", gamma=2.5), Matern32Kernel)
    assert isinstance(kernel_from_config("polynomial", degree=2, offset=1.0), PolynomialKernel)


def test_factory_rejects_unknown_kernel_type():
    with pytest.raises(ValueError, match="Unsupported kernel_type"):
        kernel_from_config("not_a_kernel")


def test_kernel_objects_are_immutable():
    kernel = GaussianKernel(gamma=1.0)
    with pytest.raises(Exception):
        kernel.gamma = 2.0

    poly = PolynomialKernel(degree=2, offset=1.0)
    with pytest.raises(Exception):
        poly.degree = 3


@pytest.mark.parametrize("gamma", [-1.0, np.inf])
def test_gaussian_rejects_invalid_gamma(gamma):
    with pytest.raises(ValueError):
        GaussianKernel(gamma=gamma)


def test_matern32_rejects_nan_gamma():
    with pytest.raises(ValueError):
        Matern32Kernel(gamma=np.nan)


@pytest.mark.parametrize("degree", [0, -1, 2.5, True])
def test_polynomial_rejects_invalid_degree(degree):
    with pytest.raises(ValueError):
        PolynomialKernel(degree=degree, offset=1.0)


@pytest.mark.parametrize("offset", [-1.0, np.inf])
def test_polynomial_rejects_invalid_offset(offset):
    with pytest.raises(ValueError):
        PolynomialKernel(degree=2, offset=offset)


def test_reconstruction_from_get_params_for_all_kernel_types():
    X = np.array([[0.0, 1.0], [2.0, 3.0]])
    Y = np.array([[1.0, 0.0], [4.0, 5.0]])
    kernels = [
        GaussianKernel(gamma=2.0),
        Matern32Kernel(gamma=3.0),
        PolynomialKernel(degree=3, offset=0.5),
    ]
    for kernel in kernels:
        rebuilt = kernel_from_config(**kernel.get_params())
        np.testing.assert_allclose(rebuilt.eval(X, Y), kernel.eval(X, Y))


@pytest.mark.parametrize(
    "kernel,kind,keys,convention",
    [
        (
            GaussianKernel(gamma=2.0),
            "gaussian",
            {"gamma", "distance_metric"},
            "gamma is the coefficient in exp(-gamma * r^2)",
        ),
        (
            Matern32Kernel(gamma=3.0),
            "matern32",
            {"gamma", "distance_metric"},
            "gamma = inverse length scale",
        ),
        (PolynomialKernel(degree=3, offset=0.5), "polynomial", {"degree", "offset"}, None),
        (PolynomialKernel(degree=2, offset=1.0), "polynomial", {"degree", "offset"}, None),
    ],
)
def test_kernel_metadata(kernel, kind, keys, convention):
    metadata = kernel.to_dict()
    json.dumps(metadata)
    assert metadata["kernel_type"] == kind
    assert set(metadata["parameters"]) == keys
    assert "kernel_type" not in metadata["parameters"]
    if convention:
        assert metadata["parameter_convention"] == convention
    assert not hasattr(kernel, "set_params")


def test_unknown_distance_metric_raises_through_kernel_eval():
    X = np.zeros((2, 2))
    Y = np.zeros((3, 2))
    kernel = GaussianKernel(gamma=1.0, distance_metric="bad_metric")
    with pytest.raises(ValueError, match="Unsupported distance metric"):
        kernel.eval(X, Y)


def test_gaussian_partial_derivatives_reconstruct_named_derivative_apis():
    X = np.array([[-0.7, 0.2], [0.1, -0.4], [0.8, 0.6]])
    Y = np.array([[-0.5, -0.1], [0.4, 0.9]])
    kernel = GaussianKernel(gamma=0.7)
    dimension = X.shape[1]
    zero = (0,) * dimension

    np.testing.assert_array_equal(
        kernel.partial_derivative(X, Y, zero, zero),
        kernel.eval(X, Y),
    )

    gradient_first = np.stack(
        [
            kernel.partial_derivative(
                X,
                Y,
                tuple(1 if coordinate == i else 0 for coordinate in range(dimension)),
                zero,
            )
            for i in range(dimension)
        ],
        axis=2,
    )
    gradient_second = np.stack(
        [
            kernel.partial_derivative(
                X,
                Y,
                zero,
                tuple(1 if coordinate == i else 0 for coordinate in range(dimension)),
            )
            for i in range(dimension)
        ],
        axis=2,
    )
    np.testing.assert_allclose(
        gradient_first,
        kernel.gradient_wrt_first(X, Y),
        rtol=0.0,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        gradient_second,
        kernel.gradient_wrt_second(X, Y),
        rtol=0.0,
        atol=1e-14,
    )

    second_orders = [
        tuple(2 if coordinate == i else 0 for coordinate in range(dimension))
        for i in range(dimension)
    ]
    laplacian_first = sum(kernel.partial_derivative(X, Y, order, zero) for order in second_orders)
    laplacian_second = sum(kernel.partial_derivative(X, Y, zero, order) for order in second_orders)
    bilaplacian = sum(
        kernel.partial_derivative(X, Y, left_order, right_order)
        for left_order in second_orders
        for right_order in second_orders
    )
    np.testing.assert_allclose(
        laplacian_first,
        kernel.laplacian_wrt_first(X, Y),
        rtol=0.0,
        atol=2e-14,
    )
    np.testing.assert_allclose(
        laplacian_second,
        kernel.laplacian_wrt_second(X, Y),
        rtol=0.0,
        atol=2e-14,
    )
    np.testing.assert_allclose(
        bilaplacian,
        kernel.bilaplacian(X, Y),
        rtol=1e-14,
        atol=5e-14,
    )


def test_gaussian_partial_derivatives_match_individual_calls():
    kernel = GaussianKernel(gamma=0.7)
    X = np.array([[-0.7, 0.2], [0.1, -0.4], [0.8, 0.6]])
    Y = np.array([[-0.5, -0.1], [0.4, 0.9]])
    zero = (0, 0)
    first = ((1, 0), (0, 1))
    second = ((2, 0), (0, 2))
    orders = (zero, *first, *second)
    requests = [(alpha, beta) for alpha in orders for beta in orders]

    blocks = list(kernel.partial_derivatives(X, Y, requests))

    assert len(blocks) == len(requests)
    for block, (alpha, beta) in zip(blocks, requests):
        np.testing.assert_allclose(
            block,
            kernel.partial_derivative(X, Y, alpha, beta),
            rtol=1e-13,
            atol=1e-14,
        )


def test_partial_derivative_validates_multi_index_dimensions():
    kernel = GaussianKernel(gamma=1.0)
    X = np.array([[0.0, 0.0]])
    Y = np.array([[1.0, 1.0]])

    with pytest.raises(ValueError, match="alpha must have length 2"):
        kernel.partial_derivative(X, Y, alpha=(1,), beta=(0, 0))
    with pytest.raises(ValueError, match="beta must have length 2"):
        kernel.partial_derivative(X, Y, alpha=(0, 0), beta=(1,))


def test_non_gaussian_bilaplacian_not_implemented_for_now():
    kernel = Matern32Kernel(gamma=1.0)

    with pytest.raises(NotImplementedError, match="bilaplacian"):
        kernel.bilaplacian(np.array([[0.0]]), np.array([[1.0]]))

    x, y = np.array([[0.0]]), np.array([[1.0]])
    np.testing.assert_allclose(
        kernel.directional_derivative_wrt_first(x, y, y), [[np.exp(-1.0)]], rtol=2e-15
    )
    np.testing.assert_allclose(
        kernel.partial_derivative(x, y, alpha=(1,), beta=(0,)), [[np.exp(-1.0)]], rtol=2e-15
    )


def test_gaussian_factory():
    X = np.array([[0.0], [2.0]])
    Y = np.array([[1.0], [3.0]])
    gamma = 2.0
    kernel = GaussianKernel(gamma=gamma)

    r = pairwise_euclidean_distance(X, Y)
    expected = np.exp(-gamma * r * r)
    rebuilt = kernel_from_config(**kernel.get_params())
    np.testing.assert_allclose(rebuilt.eval(X, Y), expected)


def test_matern32_factory():
    X = np.array([[0.0], [2.0]])
    Y = np.array([[1.0], [3.0]])
    gamma = 3.0
    kernel = Matern32Kernel(gamma=gamma)

    r = pairwise_euclidean_distance(X, Y)
    expected = (1.0 + gamma * r) * np.exp(-gamma * r)
    rebuilt = kernel_from_config(**kernel.get_params())
    np.testing.assert_allclose(rebuilt.eval(X, Y), expected)


def test_polynomial_factory():
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    Y = np.array([[0.5, 1.0], [2.0, 0.0]])
    kernel = PolynomialKernel(degree=3, offset=0.5)

    expected = (0.5 + X @ Y.T) ** 3
    np.testing.assert_allclose(kernel.eval(X, Y), expected)
    factory_kernel = kernel_from_config("polynomial", degree=3, offset=0.5)
    np.testing.assert_allclose(factory_kernel.eval(X, Y), expected)
