"""Tests for multiplicatively weighted kernels."""

from __future__ import annotations

import numpy as np

from grekic.kernel.differentiation import DifferentiableFunction
from grekic.kernel.kernels import GaussianKernel, Matern52Kernel
from grekic.kernel.weighted_kernel import MultiplicativelyWeightedKernel
from grekic import (
    CollocationData,
    DirectionalDerivativeFunctional,
    FunctionalConditions,
    GeneralizedKernelEvaluator,
    GreKCollocator,
    KeepLastModelSelectionRule,
    LaplacianFunctional,
    ValueFunctional,
    point_selection_rule_from_config,
    robin_functional,
)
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


def test_weighted_matern52_and_directional_derivatives_and_diagonals():
    for base in (GaussianKernel(gamma=0.9), Matern52Kernel(gamma=1.4)):
        kernel = MultiplicativelyWeightedKernel(
            base_kernel=base,
            weight=QuadraticWeight(),
        )
        X = np.array([[0.2, 0.3], [0.7, 0.4], [0.4, 0.8]])
        Y = np.array([[0.3, 0.1], [0.8, 0.5]])
        A = np.array([[1.0, 0.0], [0.6, -0.8], [0.0, 2.0]])
        B = np.array([[0.0, 1.0], [-1.0, 1.0]])

        # Finite-difference checks for directional derivatives & bilaplacian
        h = 1e-5
        dfirst_fd = np.empty((len(X), len(Y)))
        for i in range(len(X)):
            dfirst_fd[i] = (
                kernel.eval(X[i:i + 1] + h * A[i:i + 1], Y)[0]
                - kernel.eval(X[i:i + 1] - h * A[i:i + 1], Y)[0]
            ) / (2.0 * h)
        np.testing.assert_allclose(
            kernel.directional_derivative_wrt_first(X, Y, A),
            dfirst_fd,
            rtol=1e-7,
            atol=1e-8,
        )

        dsecond_fd = np.empty((len(X), len(Y)))
        for j in range(len(Y)):
            dsecond_fd[:, j] = (
                kernel.eval(X, Y[j:j + 1] + h * B[j:j + 1])[:, 0]
                - kernel.eval(X, Y[j:j + 1] - h * B[j:j + 1])[:, 0]
            ) / (2.0 * h)
        np.testing.assert_allclose(
            kernel.directional_derivative_wrt_second(X, Y, B),
            dsecond_fd,
            rtol=1e-7,
            atol=1e-8,
        )

        d2_fd = np.empty((len(X), len(Y)))
        for i in range(len(X)):
            d2_fd[i] = (
                kernel.directional_derivative_wrt_second(X[i:i + 1] + h * A[i:i + 1], Y, B)[0]
                - kernel.directional_derivative_wrt_second(X[i:i + 1] - h * A[i:i + 1], Y, B)[0]
            ) / (2.0 * h)
        np.testing.assert_allclose(
            kernel.directional_second_derivative(X, Y, A, B),
            d2_fd,
            rtol=1e-6,
            atol=1e-7,
        )

        lap_d_fd = np.empty((len(X), len(Y)))
        for j in range(len(Y)):
            lap_d_fd[:, j] = (
                kernel.laplacian_wrt_first(X, Y[j:j + 1] + h * B[j:j + 1])[:, 0]
                - kernel.laplacian_wrt_first(X, Y[j:j + 1] - h * B[j:j + 1])[:, 0]
            ) / (2.0 * h)
        np.testing.assert_allclose(
            kernel.laplacian_directional_derivative(X, Y, B),
            lap_d_fd,
            rtol=1e-6,
            atol=1e-7,
        )

        d_lap_fd = np.empty((len(X), len(Y)))
        for i in range(len(X)):
            d_lap_fd[i] = (
                kernel.laplacian_wrt_second(X[i:i + 1] + h * A[i:i + 1], Y)[0]
                - kernel.laplacian_wrt_second(X[i:i + 1] - h * A[i:i + 1], Y)[0]
            ) / (2.0 * h)
        np.testing.assert_allclose(
            kernel.directional_derivative_laplacian(X, Y, A),
            d_lap_fd,
            rtol=1e-6,
            atol=1e-7,
        )

        # Bilaplacian vs 2nd-order central FD of laplacian_wrt_second
        bilap_fd = np.zeros((len(X), len(Y)))
        h_lap = 1e-4
        for coord in range(2):
            step = np.zeros_like(X)
            step[:, coord] = h_lap
            bilap_fd += (
                kernel.laplacian_wrt_second(X + step, Y)
                - 2.0 * kernel.laplacian_wrt_second(X, Y)
                + kernel.laplacian_wrt_second(X - step, Y)
            ) / (h_lap * h_lap)
        np.testing.assert_allclose(
            kernel.bilaplacian(X, Y),
            bilap_fd,
            rtol=2e-4,
            atol=1e-4,
        )

        # All 9 diagonal pairs via GeneralizedKernelEvaluator
        evaluator = GeneralizedKernelEvaluator(kernel)
        for func in (
            ValueFunctional(),
            LaplacianFunctional(),
            DirectionalDerivativeFunctional(A),
            robin_functional(A, alpha=1.5, beta=0.4),
        ):
            np.testing.assert_allclose(
                evaluator.diagonal(func, X),
                np.diag(evaluator.evaluate(func, X, func, X)),
                rtol=1e-13,
                atol=1e-13,
            )


def test_weighted_kernel_weight_cache_respects_mutability_and_collocator():
    kernel = MultiplicativelyWeightedKernel(
        base_kernel=Matern52Kernel(gamma=1.5),
        weight=QuadraticWeight(),
    )
    X_mut = np.array([[0.2, 0.4], [0.7, 0.5]])
    d1 = kernel.diagonal_bilaplacian(X_mut)
    X_mut[0, 0] = 0.9
    d2 = kernel.diagonal_bilaplacian(X_mut)
    assert not np.allclose(d1, d2)

    X_imm = np.array([[0.2, 0.4], [0.7, 0.5]])
    X_imm.setflags(write=False)
    _ = kernel.diagonal_bilaplacian(X_imm)
    assert len(kernel._weight_cache) == 1

    data = CollocationData((
        FunctionalConditions(
            "interior",
            np.array([[0.25, 0.25], [0.5, 0.5], [0.75, 0.75]]),
            np.array([1.0, 2.0, 1.5]),
            LaplacianFunctional(),
        ),
        FunctionalConditions(
            "robin",
            np.array([[0.2, 0.8], [0.8, 0.2]]),
            np.array([0.5, -0.5]),
            robin_functional(np.array([[0.0, 1.0], [1.0, 0.0]]), alpha=1.0, beta=0.5),
        ),
    ))
    collocator = GreKCollocator(
        generalized_kernel_evaluator=GeneralizedKernelEvaluator(kernel),
        point_selection_rule=point_selection_rule_from_config("f_greedy"),
        max_terms=data.n_conditions,
        model_selection_rule=KeepLastModelSelectionRule(),
        normalize_conditions=True,
    ).fit(data)
    assert collocator.n_selected_ == data.n_conditions
    assert np.all(np.isfinite(collocator.predict(np.array([[0.4, 0.6]]))))
