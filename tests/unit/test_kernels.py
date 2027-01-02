import json
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from grekic.kernel import (
    GaussianKernel,
    Matern32Kernel,
    Matern52Kernel,
    Matern72Kernel,
    Matern92Kernel,
    Operator,
    kernel_from_config,
)
from grekic.utils import pairwise_euclidean_distance

from ..kernels import gradients_from_partials, laplacians_from_partials


def test_radial_product_uses_one_tile_unless_row_count_is_explicit(monkeypatch):
    from grekic.utils import distances

    x = np.arange(7.0)[:, None]
    y = x[:3]
    kernel = GaussianKernel(gamma=1.0)
    sizes = []
    evaluate = GaussianKernel._eval_points

    def trace(self, points, centers):
        sizes.append(len(points))
        return evaluate(self, points, centers)

    def blocks(chunk_size=None):
        sizes.clear()
        kernel.eval_prod(x, y, np.ones(len(y)), chunk_size=chunk_size)
        return sizes

    monkeypatch.setattr(GaussianKernel, "_eval_points", trace)
    monkeypatch.setattr(distances, "_DISTANCE_TILE_ELEMENTS", 10)
    monkeypatch.delenv("VKOGA_EVAL_PROD_CHUNK_SIZE", raising=False)
    monkeypatch.setenv("GREKIC_EVAL_PROD_MEMORY_MB", "64")
    assert blocks() == [3, 3, 1]
    monkeypatch.setenv("GREKIC_EVAL_PROD_MEMORY_MB", "0.0003")
    assert blocks() == [2, 2, 2, 1]
    monkeypatch.setenv("VKOGA_EVAL_PROD_CHUNK_SIZE", "4")
    assert blocks() == [4, 3]
    assert blocks(5) == [5, 2]


def test_matern32_eval_prod_matches_eval_matvec_with_and_without_chunking():
    rng = np.random.default_rng(123)
    X = rng.normal(size=(17, 3))
    Y = rng.normal(size=(11, 3))
    v = rng.normal(size=11)
    kernel = Matern32Kernel(gamma=2.7)

    expected = kernel.eval(X, Y) @ v

    np.testing.assert_allclose(
        kernel.eval_prod(X, Y, v), expected, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        kernel.eval_prod(X, Y, v, chunk_size=5),
        expected,
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "kind, cls, gamma, direct_gamma",
    [
        ("gaussian", GaussianKernel, 2.0, 1.5),
        ("matern32", Matern32Kernel, 3.0, 2.5),
        ("matern52", Matern52Kernel, 3.0, 2.5),
        ("matern72", Matern72Kernel, 3.0, 2.5),
        ("matern92", Matern92Kernel, 3.0, 2.5),
    ],
    ids=["gaussian", "matern32", "matern52", "matern72", "matern92"],
)
def test_kernel_configuration_roundtrip(kind, cls, gamma, direct_gamma):
    direct = kernel_from_config(kind, gamma=direct_gamma)
    assert type(direct) is cls
    assert direct.gamma == direct_gamma

    kernel = cls(gamma=gamma)
    metadata = kernel.to_dict()
    json.dumps(metadata)
    assert metadata["kernel_type"] == kind
    assert set(metadata["parameters"]) == {"gamma"}
    assert "kernel_type" not in metadata["parameters"]
    convention = (
        "gamma is the coefficient in exp(-gamma * r^2)"
        if cls is GaussianKernel
        else "gamma = inverse length scale"
    )
    assert metadata["parameter_convention"] == convention
    assert not hasattr(kernel, "set_params")

    x = np.array([[0.0, 1.0], [2.0, 3.0]])
    y = np.array([[1.0, 0.0], [4.0, 5.0]])
    rebuilt = kernel_from_config(**kernel.get_params())
    assert type(rebuilt) is cls
    assert rebuilt.get_params() == kernel.get_params()
    np.testing.assert_allclose(rebuilt.eval(x, y), kernel.eval(x, y))


@pytest.mark.parametrize("name", ["not_a_kernel", "polynomial"])
def test_factory_rejects_unknown_kernel_type(name):
    with pytest.raises(ValueError, match="Unsupported kernel_type"):
        kernel_from_config(name)


def test_kernel_objects_are_immutable():
    kernel = GaussianKernel(gamma=1.0)
    with pytest.raises(FrozenInstanceError):
        kernel.gamma = 2.0


@pytest.mark.parametrize("gamma", [-1.0, np.inf])
def test_gaussian_rejects_invalid_gamma(gamma):
    with pytest.raises(ValueError):
        GaussianKernel(gamma=gamma)


def test_matern32_rejects_nan_gamma():
    with pytest.raises(ValueError):
        Matern32Kernel(gamma=np.nan)


def test_removed_metric_keyword():
    with pytest.raises(TypeError):
        GaussianKernel(distance_metric="euclidean")


def test_gaussian_partial_derivatives_reconstruct_operator_formulas():
    X = np.array([[-0.7, 0.2], [0.1, -0.4], [0.8, 0.6]])
    Y = np.array([[-0.5, -0.1], [0.4, 0.9]])
    kernel = GaussianKernel(gamma=0.7)
    zero = (0, 0)
    np.testing.assert_array_equal(
        kernel.partial_derivative(X, Y, zero, zero), kernel.eval(X, Y)
    )

    gx, gy = gradients_from_partials(kernel, X, Y)
    lx, ly, both = laplacians_from_partials(kernel, X, Y)
    np.testing.assert_allclose(
        gx,
        np.stack(
            [
                kernel.op_eval(X, Y, Operator(gradient=e), Operator(value=1))
                for e in np.eye(np.shape(X)[1])
            ],
            axis=-1,
        ),
        rtol=0.0,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        gy,
        np.stack(
            [
                kernel.op_eval(X, Y, Operator(value=1), Operator(gradient=e))
                for e in np.eye(np.shape(X)[1])
            ],
            axis=-1,
        ),
        rtol=0.0,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        lx,
        kernel.op_eval(X, Y, Operator(laplacian=1), Operator(value=1)),
        rtol=0.0,
        atol=2e-14,
    )
    np.testing.assert_allclose(
        ly,
        kernel.op_eval(X, Y, Operator(value=1), Operator(laplacian=1)),
        rtol=0.0,
        atol=2e-14,
    )
    np.testing.assert_allclose(
        both,
        kernel.op_eval(X, Y, Operator(laplacian=1), Operator(laplacian=1)),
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


@pytest.mark.parametrize(
    "bad, error",
    [
        ((-1,), ValueError),
        ((True,), ValueError),
        ((1.0,), ValueError),
        ((), ValueError),
        ((0, 0), ValueError),
    ],
)
def test_inherited_batch_checks_indices_before_calling_custom_partial(bad, error):
    calls = []

    class Constant(GaussianKernel):
        def partial_derivative(self, x, y, alpha, beta):
            calls.append((alpha, beta))
            return np.full((len(x), len(y)), float(not any(alpha + beta)))

    x = np.array([[0.0]])
    zero = (0,)
    for invalid in [(bad, zero), (zero, bad)]:
        calls.clear()
        blocks = Constant(gamma=0).partial_derivatives(x, x, [(zero, zero), invalid])
        np.testing.assert_array_equal(next(blocks), [[1.0]])
        with pytest.raises(error):
            next(blocks)
        assert calls == [(zero, zero)]


def test_matern32_supports_first_derivatives_but_not_bilaplacian():
    kernel = Matern32Kernel(gamma=1.0)

    with pytest.raises(ValueError, match="total order"):
        kernel.op_eval(
            np.array([[0.0]]),
            np.array([[1.0]]),
            Operator(laplacian=1),
            Operator(laplacian=1),
        )

    x, y = np.array([[0.0]]), np.array([[1.0]])
    np.testing.assert_allclose(
        kernel.op_eval(x, y, Operator(gradient=y), Operator(value=1)),
        [[np.exp(-1.0)]],
        rtol=2e-15,
    )
    np.testing.assert_allclose(
        kernel.partial_derivative(x, y, alpha=(1,), beta=(0,)),
        [[np.exp(-1.0)]],
        rtol=2e-15,
    )


@pytest.mark.parametrize(
    "kernel", [GaussianKernel(gamma=2.0), Matern32Kernel(gamma=3.0)]
)
def test_factory_reproduces_analytic_values(kernel):
    X = np.array([[0.0], [2.0]])
    Y = np.array([[1.0], [3.0]])
    r = pairwise_euclidean_distance(X, Y)
    if isinstance(kernel, GaussianKernel):
        expected = np.exp(-2.0 * r * r)
    else:
        expected = (1.0 + 3.0 * r) * np.exp(-3.0 * r)
    rebuilt = kernel_from_config(**kernel.get_params())
    np.testing.assert_allclose(rebuilt.eval(X, Y), expected)


def test_kernel_product_checks_mixed_boolean_values_before_conversion():
    class Mixed(GaussianKernel):
        def eval(self, x, y):
            return [[True, 0.5], [0.5, True]]

    x = np.array([[0.0], [1.0]])
    with pytest.raises(ValueError, match="real"):
        Mixed().eval_prod(x, x, [1.0, 1.0])


@pytest.mark.parametrize("bad", [np.zeros((1, 1)), np.full((2, 1), np.nan)])
def test_partial_adapters_validate_each_external_block(bad):
    class Values(GaussianKernel):
        def eval(self, x, y):
            return bad

    class Derivatives(GaussianKernel):
        def partial_derivative(self, x, y, alpha, beta):
            return bad

    x = np.array([[0.0], [1.0]])
    for kernel in (Values(), Derivatives()):
        with pytest.raises(ValueError):
            next(kernel.partial_derivatives(x, x[:1], [((0,), (0,))]))
