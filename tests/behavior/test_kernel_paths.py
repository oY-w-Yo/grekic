"""One definition per kernel, across public operations and actual greedy training."""

import math

import numpy as np
import pytest

from grekic import (
    BetaGreedyPointSelectionRule,
    GreKCollocator,
    GreKInterpolator,
    KeepLastModelSelectionRule,
    KernelExpansion,
)
from grekic.kernel import (
    GaussianKernel,
    Matern32Kernel,
    Matern52Kernel,
    Matern72Kernel,
    Matern92Kernel,
    Operator,
    WeightedKernel,
)

from ..kernels import AnalyticWeight
from .paths import check_operator_paths, check_paths


def test_weighted_subclass_cannot_inherit_a_guarantee_about_a_different_kernel():
    class Constant(WeightedKernel):
        def eval(self, X, Y):
            return np.ones((len(X), len(Y)))

    weight = AnalyticWeight(dimension=1, derivatives={(0,): lambda x: np.ones(len(x))})
    x = np.arange(3.0)[:, None]
    kernel = Constant(base_kernel=GaussianKernel(), weight=weight)
    assert np.linalg.matrix_rank(kernel.eval(x, x)) == 1
    assert not kernel.is_spd_on(x)
    assert kernel.max_collocation_order is None


@pytest.mark.parametrize(
    "bad", [np.ones(3), np.ones((3, 2), complex), np.full((3, 2), np.nan)]
)
@pytest.mark.parametrize("family", [GaussianKernel, WeightedKernel])
def test_check_external_blocks_before_gradient_stacking_or_adaptation(family, bad):
    class Invalid(family):
        def partial_derivative(self, X, Y, alpha, beta):
            return bad

    if family is GaussianKernel:
        kernel = Invalid()
    else:
        weight = AnalyticWeight(
            dimension=1, derivatives={(0,): lambda x: np.ones(len(x))}
        )
        kernel = Invalid(base_kernel=GaussianKernel(), weight=weight)
    x = np.arange(3.0)[:, None]
    for L, M in [
        (Operator(gradient=[1]), Operator(value=1)),
        (Operator(value=1), Operator(gradient=[1])),
    ]:
        with pytest.raises(ValueError):
            kernel.op_eval(x, x[:2], L, M)


# At distance one and gamma two, these are the multipliers of exp(-2).
RADIAL = [
    (GaussianKernel, 1),
    (Matern32Kernel, 3),
    (Matern52Kernel, 13 / 3),
    (Matern72Kernel, 77 / 15),
    (Matern92Kernel, 197 / 35),
]


WEIGHTS = [
    pytest.param(False, id="direct"),
    pytest.param(True, id="public-method"),
]


def check_point_values(kernel, gram):
    x = np.array([[0.0], [1.0]])
    vec = np.array([1.0, -0.25])
    zero = (0,)
    value = Operator(value=1)
    expansion = KernelExpansion(kernel, x, vec)
    generalized = KernelExpansion(kernel, x, vec, value)
    # Check that both the training columns and the published prediction agree with
    # the analytic matrix. Predictions alone can hide a common scale error.
    y = np.array([1.0, 0.0])
    model = GreKInterpolator(
        kernel,
        BetaGreedyPointSelectionRule(0.5),
        2,
        model_selection_rule=KeepLastModelSelectionRule(),
    ).fit(x, y)
    order = model.selected_centers_[:, 0].astype(int)
    coeff = np.linalg.solve(gram, y)
    (batch,) = kernel.partial_derivatives(x, x, [(zero, zero)])
    check_paths(
        {
            "matrix": (kernel.eval(x, x), gram),
            "diagonal": (kernel.diagonal(x), gram.diagonal()),
            "first column": (kernel.eval(x, x[:1]), gram[:, :1]),
            "zero partial": (kernel.partial_derivative(x, x, zero, zero), gram),
            "batched zero partial": (batch, gram),
            "product": (kernel.eval_prod(x, x, vec), gram @ vec),
            "direct expansion": (expansion.eval(x).ravel(), gram @ vec),
            "generalized expansion": (generalized.eval(x).ravel(), gram @ vec),
            "operator matrix": (kernel.op_eval(x, x, value, value), gram),
            "operator diagonal": (kernel.op_diagonal(x, value), gram.diagonal()),
            "operator second column": (
                kernel.op_eval(x, x[1:], value, value)[:, 0],
                gram[:, 1],
            ),
            "selected points": (np.sort(model.selected_centers_[:, 0]), x[:, 0]),
            "fitted coefficients": (
                model.selected_kernel_coefficients_.ravel(),
                coeff[order],
            ),
            "training predictions": (model.predict(x).ravel(), y),
        }
    )


@pytest.mark.parametrize(
    "family,factor", RADIAL, ids=[cls.__name__ for cls, _ in RADIAL]
)
@pytest.mark.parametrize(
    "override",
    [
        pytest.param(False, id="builtin"),
        pytest.param(True, id="double-profile"),
    ],
)
def test_profile_defines_all_point_values(family, factor, override):
    class Doubled(family):
        def evaluate_distances(self, r):
            return 2 * super().evaluate_distances(r)

    kernel = (Doubled if override else family)(gamma=2.0)
    b = factor * math.exp(-2.0)
    gram = (2.0 if override else 1.0) * np.array([[1.0, b], [b, 1.0]])
    np.testing.assert_allclose(
        kernel.evaluate_distances(np.array([0.0, 1.0])), gram[0], rtol=1e-12, atol=0.0
    )
    check_point_values(kernel, gram)


class DoubledWeight(AnalyticWeight):
    def __call__(self, argument, multi_index):
        return 2 * super().__call__(argument, multi_index)


@pytest.mark.parametrize("override", WEIGHTS)
def test_weight_controls_point_values(override):
    cls = DoubledWeight if override else AnalyticWeight
    w = cls(
        dimension=1,
        derivatives={(0,): lambda x: np.full(len(x), 1.0 if override else 2.0)},
    )
    kernel = WeightedKernel(base_kernel=GaussianKernel(gamma=2.0), weight=w)
    b = math.exp(-2.0)
    check_point_values(kernel, 4 * np.array([[1.0, b], [b, 1.0]]))


@pytest.mark.parametrize("override", WEIGHTS)
def test_weight_derivatives_are_independent_of_active_rows_and_chunks(override):
    # w=2*x1. At the origin only dw/dx1 survives. At (1,0), dw/dx2=0
    # and w=2. The Gaussian mixed second derivative there is 2.
    cls = DoubledWeight if override else AnalyticWeight
    a = 1.0 if override else 2.0
    w = cls(
        dimension=2,
        derivatives={
            (0, 0): lambda x: a * x[:, 0],
            (1, 0): lambda x: np.full(len(x), a),
            (0, 1): lambda x: np.zeros(len(x)),
        },
    )
    kernel = WeightedKernel(base_kernel=GaussianKernel(gamma=1.0), weight=w)
    x = np.array([[0.0, 0.0], [1.0, 0.0]])
    directions = np.eye(2)
    gram = np.diag([4.0, 8.0])
    check_operator_paths(kernel, Operator(gradient=directions), x, gram)
    np.testing.assert_array_equal(
        kernel.partial_derivative(x[:1], x[:1], (1, 0), (1, 0)), gram[:1, :1]
    )


@pytest.mark.parametrize("family", [GaussianKernel, Matern32Kernel])
@pytest.mark.parametrize("dimension", [2, 3])
def test_large_training_column_matches_scalar_profile(family, dimension):
    # With one nonzero target, f-greedy chooses its unit-diagonal representer.
    # The first-step residual therefore checks the actual optimized column.
    x = np.random.default_rng(42).random((1024, dimension))
    j = 131
    y = np.zeros(len(x))
    y[j] = 1.0
    k = family(gamma=1.5)
    distances = [math.dist(point, x[j]) for point in x]
    if family is GaussianKernel:
        ref = np.array([math.exp(-1.5 * r * r) for r in distances])
    else:
        ref = np.array([(1 + 1.5 * r) * math.exp(-1.5 * r) for r in distances])
    model = GreKInterpolator(
        k,
        BetaGreedyPointSelectionRule(1.0),
        1,
        model_selection_rule=KeepLastModelSelectionRule(),
        retain_fit_state=True,
    ).fit(x, y)
    check_paths(
        {
            "center": (model.selected_centers_, x[j : j + 1]),
            "training column": (model.retained_state_.basis_values[:, 0], ref),
            "first residual": (model.retained_state_.residual, y - ref),
            "prediction": (model.predict(x).ravel(), ref),
            "first residual RMSE": (
                model.history_.records[0].residual_rmse,
                np.linalg.norm(y - ref) / math.sqrt(len(y)),
            ),
            "first residual max": (
                model.history_.records[0].residual_max,
                np.max(abs(y - ref)),
            ),
            "product with row chunks": (
                k.eval_prod(x, x[j : j + 1], [1.0], chunk_size=31),
                ref,
            ),
        }
    )


@pytest.mark.parametrize(
    "family,curvature",
    [
        (GaussianKernel, 2),
        (Matern32Kernel, 1),
        (Matern52Kernel, 1 / 3),
        (Matern72Kernel, 1 / 5),
        (Matern92Kernel, 1 / 7),
    ],
)
def test_shifted_weighted_kernel_operator_keeps_zeroth_term(family, curvature):
    class Shifted(family):
        def evaluate_distances(self, r):
            return 1 + super().evaluate_distances(r)

        def partial_derivative(self, X, Y, alpha, beta):
            # The constant shift leaves every positive derivative unchanged.
            return super().partial_derivative(X, Y, alpha, beta)

    x = np.zeros((1, 1))
    w = AnalyticWeight(
        dimension=1,
        derivatives={(0,): lambda z: 1 + z[:, 0], (1,): lambda z: np.ones(len(z))},
    )
    k = WeightedKernel(base_kernel=Shifted(), weight=w)
    d = Operator(gradient=[1.0])
    # At zero the two first derivatives vanish. The w' w' term contributes 2.
    value = 2 + curvature
    model = GreKCollocator(
        k,
        BetaGreedyPointSelectionRule(1.0),
        1,
        model_selection_rule=KeepLastModelSelectionRule(),
    ).fit(x, d, [1.0])
    check_operator_paths(k, d, x, np.array([[value]]))
    check_paths(
        {
            "direction": (
                k.op_eval(x, x, Operator(gradient=[[1.0]]), Operator(gradient=[[1.0]])),
                [[value]],
            ),
            "partial": (k.partial_derivative(x, x, (1,), (1,)), [[value]]),
            "coefficient": (model.selected_kernel_coefficients_.ravel(), [1 / value]),
            "prediction": (model.predict(x).ravel(), [2 / value]),
        }
    )


def test_single_partial_override_controls_batch_and_operator_paths():
    class Doubled(Matern32Kernel):
        def evaluate_distances(self, r):
            return 2 * super().evaluate_distances(r)

        def partial_derivative(self, X, Y, alpha, beta):
            if not any(alpha + beta):
                return self.eval(X, Y)
            return 2 * super().partial_derivative(X, Y, alpha, beta)

    x = np.array([[0.0], [0.5]])
    k = Doubled()
    expected = np.array([[2.0, math.exp(-0.5)], [math.exp(-0.5), 2.0]])
    for f in (Operator(partials={(1,): 1}), Operator(gradient=np.ones_like(x))):
        check_operator_paths(k, f, x, expected)
    (mixed,) = k.partial_derivatives(x, x, [((1,), (1,))])
    np.testing.assert_allclose(mixed, expected)
    np.testing.assert_allclose(
        np.stack(
            [
                k.op_eval(x, x, Operator(gradient=e), Operator(value=1))
                for e in np.eye(np.shape(x)[1])
            ],
            axis=-1,
        )[0, 1, 0],
        math.exp(-0.5),
    )


def test_explicit_partial_override_under_weight_at_distinct_points():
    class Shifted(Matern32Kernel):
        def evaluate_distances(self, r):
            return 1 + super().evaluate_distances(r)

        def partial_derivative(self, X, Y, alpha, beta):
            z = X[:, 0, None] - Y[None, :, 0]
            r = np.abs(z)
            v = np.exp(-r)
            return {
                (0, 0): 1 + (1 + r) * v,
                (1, 0): -z * v,
                (0, 1): z * v,
                (1, 1): (1 - r) * v,
            }[alpha[0], beta[0]]

    x = np.array([[0.0], [1.0]])
    w = AnalyticWeight(
        dimension=1,
        derivatives={(0,): lambda z: 1 + z[:, 0], (1,): lambda z: np.ones(len(z))},
    )
    k = WeightedKernel(base_kernel=Shifted(), weight=w)
    # At (0,1), the three nonzero product terms are 1+2/e, 1/e and -2/e.
    cross = 1 + 1 / math.e
    gram = np.array([[3.0, cross], [cross, 6.0]])
    for f in (Operator(partials={(1,): 1}), Operator(gradient=np.ones_like(x))):
        check_operator_paths(k, f, x, gram)


@pytest.mark.parametrize("family,curvature", [(GaussianKernel, 2), (Matern32Kernel, 1)])
def test_public_batch_override_also_controls_single_and_directional_derivatives(
    family, curvature
):
    class Doubled(family):
        def evaluate_distances(self, r):
            return 2 * super().evaluate_distances(r)

        def partial_derivatives(self, X, Y, requests):
            requests = list(requests)
            for (a, b), value in zip(
                requests, super().partial_derivatives(X, Y, requests)
            ):
                yield 2 * value if any(a + b) else value

    x = np.array([[0.0]])
    k = Doubled()
    expected = [[2 * curvature]]
    np.testing.assert_array_equal(k.partial_derivative(x, x, (1,), (1,)), expected)
    np.testing.assert_array_equal(
        k.op_eval(x, x, Operator(gradient=[[1.0]]), Operator(gradient=[[1.0]])),
        expected,
    )
    zero, mixed = k.partial_derivatives(x, x, [((0,), (0,)), ((1,), (1,))])
    np.testing.assert_array_equal(zero, [[2.0]])
    np.testing.assert_array_equal(mixed, expected)
