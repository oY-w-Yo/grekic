"""Tests for multiplicatively weighted kernels."""

from __future__ import annotations

import pickle
from dataclasses import dataclass

import numpy as np
import pytest

from grekic import (
    BetaGreedyPointSelectionRule,
    GreKCollocator,
    KeepLastModelSelectionRule,
)
from grekic.interpolation.interpolator import GreKInterpolator
from grekic.kernel import (
    GaussianKernel,
    Matern32Kernel,
    Matern52Kernel,
    Matern72Kernel,
    Matern92Kernel,
    Operator,
    WeightedKernel,
)

from ..kernels import (
    AnalyticWeight,
    FirstCoordinateWeight,
    QuadraticWeight,
    first_coordinate_kernel,
)
from .paths import check_directional_derivatives


def test_weighted_constant_base_keeps_weight_derivatives():
    weight = AnalyticWeight(
        dimension=1,
        derivatives={
            (0,): lambda x: x[:, 0] ** 2,
            (1,): lambda x: 2 * x[:, 0],
            (2,): lambda x: np.full(len(x), 2.0),
        },
    )
    k = WeightedKernel(base_kernel=Matern32Kernel(gamma=0.0), weight=weight)
    x = np.array([[0.0], [2.0]])
    np.testing.assert_array_equal(
        k.op_eval(x, x, Operator(laplacian=1), Operator(laplacian=1)),
        np.full((2, 2), 4.0),
    )
    np.testing.assert_array_equal(
        k.op_cross_diagonal(x, x, Operator(laplacian=1), Operator(laplacian=1)),
        [4.0, 4.0],
    )


def test_weighted_constant_multiple_and_gram_positivity():
    weight = AnalyticWeight(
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
        wrapped = WeightedKernel(base_kernel=base, weight=weight)
        gram = wrapped.eval(x, x)
        np.testing.assert_allclose(gram, 9 * base.eval(x, x), rtol=4e-15)
        np.testing.assert_allclose(
            wrapped.op_eval(x, x, Operator(laplacian=1), Operator(laplacian=1)),
            9 * base.op_eval(x, x, Operator(laplacian=1), Operator(laplacian=1)),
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


def test_weighted_spd_gram_condition_number():
    from grekic.utils import estimate_cond

    kernel = first_coordinate_kernel()
    points = np.array([[0.2, -0.5], [0.7, 0.4], [1.1, 0.6]])
    targets = np.array([1.0, -0.3, 0.8])
    model = GreKInterpolator(
        kernel,
        BetaGreedyPointSelectionRule(0),
        3,
        model_selection_rule=KeepLastModelSelectionRule(),
    ).fit(points, targets)
    np.testing.assert_allclose(
        estimate_cond(kernel.eval(model.selected_centers_, model.selected_centers_)),
        np.linalg.cond(kernel.eval(points, points)),
        rtol=1e-12,
    )


def test_weighted_directional_derivatives_and_bilaplacian():
    for base in (GaussianKernel(gamma=0.9), Matern52Kernel(gamma=1.4)):
        kernel = WeightedKernel(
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
        kernel = WeightedKernel(
            base_kernel=base,
            weight=QuadraticWeight(),
        )
        X = np.array([[0.2, 0.3], [0.7, 0.4], [0.4, 0.8]])
        A = np.array([[1.0, 0.0], [0.6, -0.8], [0.0, 2.0]])

        for func in (
            Operator(value=1),
            Operator(laplacian=1),
            Operator(gradient=A),
            Operator(gradient=0.4 * A, value=1.5),
        ):
            np.testing.assert_allclose(
                kernel.op_diagonal(X, func),
                np.diag(kernel.op_eval(X, X, func, func)),
                rtol=1e-13,
                atol=1e-13,
            )


def test_weighted_collocation_predictions():
    kernel = WeightedKernel(
        base_kernel=Matern52Kernel(gamma=1.5),
        weight=QuadraticWeight(),
    )
    x = [[[0.25, 0.25], [0.5, 0.5], [0.75, 0.75]], [[0.2, 0.8], [0.8, 0.2]]]
    L = [Operator(laplacian=1), Operator(value=1, gradient=[[0, 0.5], [0.5, 0]])]
    y = [[1, 2, 1.5], [0.5, -0.5]]
    collocator = GreKCollocator(
        kernel,
        BetaGreedyPointSelectionRule(1),
        5,
        model_selection_rule=KeepLastModelSelectionRule(),
        normalize_conditions=True,
    ).fit(x, L, y)
    assert collocator.n_selected_ == 5
    assert np.all(np.isfinite(collocator.predict(np.array([[0.4, 0.6]]))))


@dataclass(frozen=True, kw_only=True)
class ScaledWeightedKernel(WeightedKernel):
    amplitude: float = 1.0

    def eval(self, X, Y):
        return self.amplitude * super().eval(X, Y)

    def diagonal(self, X):
        return self.amplitude * super().diagonal(X)


def test_weighted_subclass_cannot_inherit_derivatives_of_a_different_kernel():
    class Changed(WeightedKernel):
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
