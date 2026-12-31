"""Tests for multiplicatively weighted kernels."""

from __future__ import annotations

import pickle
from dataclasses import dataclass

import numpy as np
import pytest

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
from grekic.kernel import (
    AnalyticDifferentiableFunction,
    GaussianKernel,
    Matern32Kernel,
    Matern52Kernel,
    Matern72Kernel,
    Matern92Kernel,
    MultiplicativelyWeightedKernel,
)

from ..kernels import FirstCoordinateWeight, QuadraticWeight, first_coordinate_kernel
from .paths import check_directional_derivatives


def test_weighted_constant_base_keeps_weight_derivatives():
    weight = AnalyticDifferentiableFunction(
        dimension=1,
        derivatives={
            (0,): lambda x: x[:, 0] ** 2,
            (1,): lambda x: 2 * x[:, 0],
            (2,): lambda x: np.full(len(x), 2.0),
        },
    )
    k = MultiplicativelyWeightedKernel(base_kernel=Matern32Kernel(gamma=0.0), weight=weight)
    x = np.array([[0.0], [2.0]])
    np.testing.assert_array_equal(k.bilaplacian(x, x), np.full((2, 2), 4.0))
    np.testing.assert_array_equal(k.diagonal_bilaplacian(x), [4.0, 4.0])


def test_weighted_constant_multiple_and_gram_positivity():
    weight = AnalyticDifferentiableFunction(
        dimension=1,
        derivatives={
            (0,): lambda x: np.full(len(x), -3.0),
            (1,): lambda x: np.zeros(len(x)),
            (2,): lambda x: np.zeros(len(x)),
        },
    )
    x = np.array([[-0.5], [0.0], [0.5], [1.0]])
    for family in (GaussianKernel, Matern52Kernel, Matern72Kernel, Matern92Kernel):
        base = family(gamma=1.0)
        wrapped = MultiplicativelyWeightedKernel(base_kernel=base, weight=weight)
        gram = wrapped.eval(x, x)
        np.testing.assert_allclose(gram, 9 * base.eval(x, x), rtol=4e-15)
        np.testing.assert_allclose(
            wrapped.bilaplacian(x, x),
            9 * base.bilaplacian(x, x),
            rtol=5e-15,
            atol=2e-14,
        )
        assert np.linalg.eigvalsh(gram)[0] > 0
        assert wrapped.is_spd_on(x)
        assert not wrapped.is_spd_on(x[[0, 1, 0]])


def test_value_and_diagonal_are_multiplicatively_weighted():
    kernel = first_coordinate_kernel()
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
    kernel = first_coordinate_kernel()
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
    kernel = first_coordinate_kernel()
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
        check_directional_derivatives(kernel, X, Y, A, B)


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


def test_weighted_subclass_cannot_inherit_derivatives_of_a_different_kernel():
    class Changed(MultiplicativelyWeightedKernel):
        def eval(self, X, Y):
            return super().eval(X, Y) + 1

    k = Changed(base_kernel=GaussianKernel(), weight=FirstCoordinateWeight())
    x = np.array([[0.0, 0.0], [1.0, 0.0]])
    np.testing.assert_allclose(k.diagonal(x), [1, 2])
    np.testing.assert_allclose(k.partial_derivative(x, x, (0, 0), (0, 0)), k.eval(x, x))
    with pytest.raises(NotImplementedError):
        k.partial_derivative(x, x, (1, 0), (0, 0))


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
