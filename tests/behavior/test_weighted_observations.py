"""Tests for multiplicatively weighted kernels."""

from __future__ import annotations

import pickle
from dataclasses import dataclass

import numpy as np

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
from grekic.greedy.candidate_selection import BetaGreedyPointSelectionRule
from grekic.interpolation.interpolator import GreKInterpolator
from grekic.kernel.kernels import GaussianKernel, Matern52Kernel
from grekic.kernel.weighted_kernel import MultiplicativelyWeightedKernel

from ..weights import FirstCoordinateWeight, QuadraticWeight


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
    assert all(record.condition_number is not None for record in interpolator.history_.records)


def test_weighted_directional_derivatives_and_bilaplacian():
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
                kernel.eval(X[i : i + 1] + h * A[i : i + 1], Y)[0]
                - kernel.eval(X[i : i + 1] - h * A[i : i + 1], Y)[0]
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
                kernel.eval(X, Y[j : j + 1] + h * B[j : j + 1])[:, 0]
                - kernel.eval(X, Y[j : j + 1] - h * B[j : j + 1])[:, 0]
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
                kernel.directional_derivative_wrt_second(X[i : i + 1] + h * A[i : i + 1], Y, B)[0]
                - kernel.directional_derivative_wrt_second(X[i : i + 1] - h * A[i : i + 1], Y, B)[0]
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
                kernel.laplacian_wrt_first(X, Y[j : j + 1] + h * B[j : j + 1])[:, 0]
                - kernel.laplacian_wrt_first(X, Y[j : j + 1] - h * B[j : j + 1])[:, 0]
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
                kernel.laplacian_wrt_second(X[i : i + 1] + h * A[i : i + 1], Y)[0]
                - kernel.laplacian_wrt_second(X[i : i + 1] - h * A[i : i + 1], Y)[0]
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


def test_weighted_self_pairs():
    for base in (GaussianKernel(gamma=0.9), Matern52Kernel(gamma=1.4)):
        kernel = MultiplicativelyWeightedKernel(
            base_kernel=base,
            weight=QuadraticWeight(),
        )
        X = np.array([[0.2, 0.3], [0.7, 0.4], [0.4, 0.8]])
        A = np.array([[1.0, 0.0], [0.6, -0.8], [0.0, 2.0]])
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


def test_weighted_collocation_predictions():
    kernel = MultiplicativelyWeightedKernel(
        base_kernel=Matern52Kernel(gamma=1.5),
        weight=QuadraticWeight(),
    )
    data = CollocationData(
        (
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
        )
    )
    collocator = GreKCollocator(
        generalized_kernel_evaluator=GeneralizedKernelEvaluator(kernel),
        point_selection_rule=point_selection_rule_from_config("f_greedy"),
        max_terms=data.n_conditions,
        model_selection_rule=KeepLastModelSelectionRule(),
        normalize_conditions=True,
    ).fit(data)
    assert collocator.n_selected_ == data.n_conditions
    assert np.all(np.isfinite(collocator.predict(np.array([[0.4, 0.6]]))))


@dataclass(frozen=True, kw_only=True)
class ScaledWeightedKernel(MultiplicativelyWeightedKernel):
    amplitude: float = 1.0

    def eval(self, X, Y):
        return self.amplitude * super().eval(X, Y)

    def diagonal(self, X):
        return self.amplitude * super().diagonal(X)


def test_weighted_subclass_state_survives_solver_roundtrip():
    kernel = ScaledWeightedKernel(
        base_kernel=GaussianKernel(gamma=1.0),
        weight=FirstCoordinateWeight(),
        amplitude=2.0,
    )
    model = GreKInterpolator(kernel, BetaGreedyPointSelectionRule(1.0), 1)
    model.fit([[1.0, 0.0]], [4.0])
    restored = pickle.loads(pickle.dumps(model))
    assert restored.kernel.amplitude == 2.0
    expected = [4.0, 8.0 * np.exp(-1.0)]
    points = [[1.0, 0.0], [2.0, 0.0]]
    for solver in (model, restored):
        np.testing.assert_allclose(solver.predict(points), expected, rtol=2e-15, atol=0)
