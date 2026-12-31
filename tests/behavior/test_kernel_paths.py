"""One definition per kernel, across public operations and actual greedy training."""

import math

import numpy as np
import pytest

from grekic import (
    BetaGreedyPointSelectionRule,
    CollocationData,
    FunctionalConditions,
    GreKCollocator,
    GreKInterpolator,
    KeepLastModelSelectionRule,
    KernelExpansion,
)
from grekic.kernel import (
    AnalyticDifferentiableFunction,
    DirectionalDerivativeFunctional,
    GaussianKernel,
    GeneralizedKernelEvaluator,
    KernelDifferentiableFunction,
    Matern32Kernel,
    Matern52Kernel,
    Matern72Kernel,
    Matern92Kernel,
    MultiplicativelyWeightedKernel,
    ObservationGroup,
    Observations,
    PartialDerivativeFunctional,
    ValueFunctional,
)

from .paths import check_observation_paths, check_paths


def test_weighted_subclass_cannot_inherit_a_guarantee_about_a_different_kernel():
    class Constant(MultiplicativelyWeightedKernel):
        def eval(self, X, Y):
            return np.ones((len(X), len(Y)))

    weight = AnalyticDifferentiableFunction(
        dimension=1, derivatives={(0,): lambda x: np.ones(len(x))}
    )
    x = np.arange(3.0)[:, None]
    kernel = Constant(base_kernel=GaussianKernel(), weight=weight)
    assert np.linalg.matrix_rank(kernel.eval(x, x)) == 1
    assert not kernel.is_spd_on(x)
    model = GreKInterpolator(kernel, BetaGreedyPointSelectionRule(0), 2, store_cond=True)
    model.fit(x, np.ones(3))
    assert model.history_.records[0].condition_number is None


@pytest.mark.parametrize("bad", [np.ones(3), np.ones((3, 2), complex), np.full((3, 2), np.nan)])
@pytest.mark.parametrize("family", [GaussianKernel, MultiplicativelyWeightedKernel])
def test_check_external_blocks_before_gradient_stacking_or_adaptation(family, bad):
    class Invalid(family):
        def partial_derivative(self, X, Y, alpha, beta):
            return bad

    if family is GaussianKernel:
        kernel = Invalid()
    else:
        weight = AnalyticDifferentiableFunction(
            dimension=1, derivatives={(0,): lambda x: np.ones(len(x))}
        )
        kernel = Invalid(base_kernel=GaussianKernel(), weight=weight)
    x = np.arange(3.0)[:, None]
    for gradient in (kernel.gradient_wrt_first, kernel.gradient_wrt_second):
        with pytest.raises(ValueError):
            gradient(x, x[:2])
    with pytest.raises(ValueError):
        KernelDifferentiableFunction(kernel, 1).derivative((x, x[:2]), (1, 0))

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
    obs = Observations((ObservationGroup(ValueFunctional(), x),))
    evaluator = GeneralizedKernelEvaluator(kernel)
    expansion = KernelExpansion.from_kernel(kernel, x, vec)
    generalized = KernelExpansion.from_generalized_kernel(evaluator, obs, vec)
    # Check that both the training columns and the published prediction agree with
    # the analytic matrix. Predictions alone can hide a common scale error.
    y = np.array([1.0, 0.0])
    model = GreKInterpolator(
        kernel, BetaGreedyPointSelectionRule(0.5), 2, KeepLastModelSelectionRule()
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
            "adapter": (KernelDifferentiableFunction(kernel, 1).derivative((x, x), (0, 0)), gram),
            "product": (kernel.eval_prod(x, x, vec), gram @ vec),
            "direct expansion": (expansion.eval(x).ravel(), gram @ vec),
            "generalized expansion": (generalized.eval(x).ravel(), gram @ vec),
            "generalized matrix": (evaluator.assemble_matrix(obs, obs), gram),
            "generalized diagonal": (evaluator.assemble_diagonal(obs), gram.diagonal()),
            "generalized second column": (evaluator.assemble_column(obs, 1), gram[:, 1]),
            "selected points": (np.sort(model.selected_centers_[:, 0]), x[:, 0]),
            "fitted coefficients": (model.selected_kernel_coefficients_.ravel(), coeff[order]),
            "training predictions": (model.predict(x).ravel(), y),
        }
    )


@pytest.mark.parametrize("family,factor", RADIAL, ids=[cls.__name__ for cls, _ in RADIAL])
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


class DoubledWeight(AnalyticDifferentiableFunction):
    def derivative(self, argument, multi_index):
        return 2 * super().derivative(argument, multi_index)


@pytest.mark.parametrize("override", WEIGHTS)
def test_weight_controls_point_values(override):
    cls = DoubledWeight if override else AnalyticDifferentiableFunction
    w = cls(dimension=1, derivatives={(0,): lambda x: np.full(len(x), 1.0 if override else 2.0)})
    kernel = MultiplicativelyWeightedKernel(base_kernel=GaussianKernel(gamma=2.0), weight=w)
    b = math.exp(-2.0)
    check_point_values(kernel, 4 * np.array([[1.0, b], [b, 1.0]]))


def test_product_weight_aligns_column_and_vector_derivatives_per_point():
    x = np.arange(3.0)[:, None]
    u = AnalyticDifferentiableFunction(
        dimension=1, derivatives={(0,): lambda p: 1 + p[:, 0], (1,): lambda p: np.ones_like(p)}
    )
    v = AnalyticDifferentiableFunction(
        dimension=1, derivatives={(0,): lambda p: 2 + p, (1,): lambda p: np.ones_like(p)}
    )
    for weight in (u * v, v * u):
        kernel = MultiplicativelyWeightedKernel(base_kernel=GaussianKernel(), weight=weight)
        np.testing.assert_allclose(kernel.diagonal(x), [4, 36, 144])
        derivative = kernel.partial_derivative(x, x, (1,), (0,))
        np.testing.assert_allclose(np.diag(derivative), [6, 30, 84])


def test_product_uses_public_derivative_of_each_factor():
    x = np.array([[0.0], [1.0]])
    factors = [
        DoubledWeight(dimension=1, derivatives={(0,): lambda x: np.ones(len(x))}),
        AnalyticDifferentiableFunction(dimension=1, derivatives={(0,): lambda x: np.ones(len(x))}),
    ]
    check_paths(
        {
            "left override": ((factors[0] * factors[1]).derivative(x, (0,)), [2.0, 2.0]),
            "right override": ((factors[1] * factors[0]).derivative(x, (0,)), [2.0, 2.0]),
        }
    )


@pytest.mark.parametrize("override", WEIGHTS)
def test_weight_derivatives_are_independent_of_active_rows_and_chunks(override):
    # w=2*x1. At the origin only dw/dx1 survives. At (1,0), dw/dx2=0
    # and w=2. The Gaussian mixed second derivative there is 2.
    cls = DoubledWeight if override else AnalyticDifferentiableFunction
    a = 1.0 if override else 2.0
    w = cls(
        dimension=2,
        derivatives={
            (0, 0): lambda x: a * x[:, 0],
            (1, 0): lambda x: np.full(len(x), a),
            (0, 1): lambda x: np.zeros(len(x)),
        },
    )
    kernel = MultiplicativelyWeightedKernel(base_kernel=GaussianKernel(gamma=1.0), weight=w)
    x = np.array([[0.0, 0.0], [1.0, 0.0]])
    directions = np.eye(2)
    obs = Observations((ObservationGroup(DirectionalDerivativeFunctional(directions), x),))
    e = GeneralizedKernelEvaluator(kernel)
    vec = np.array([1.0, -0.25])
    gram = np.diag([4.0, 8.0])
    cases = {
        "matrix": (e.assemble_matrix(obs, obs), gram),
        "diagonal": (e.assemble_diagonal(obs), gram.diagonal()),
        "mixed partial at origin": (
            kernel.partial_derivative(x[:1], x[:1], (1, 0), (1, 0)),
            gram[:1, :1],
        ),
    }
    for j in (0, 1):
        cases[f"column {j}"] = (e.assemble_column(obs, j), gram[:, j])
    for n, m in ((1, 1), (1, 2), (2, 1), (2, 2)):
        cases[f"product {n} x {m}"] = (
            e.eval_prod(obs, obs, vec, row_chunk_size=n, column_chunk_size=m),
            gram @ vec,
        )
    check_paths(cases)


@pytest.mark.parametrize("family", [GaussianKernel, Matern32Kernel])
def test_large_2d_training_column_matches_scalar_profile(family):
    # With one nonzero target, f-greedy chooses its unit-diagonal representer.
    # The first-step residual therefore checks the actual optimized column.
    x = np.random.default_rng(42).random((1024, 2))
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
        k, BetaGreedyPointSelectionRule(1.0), 1, KeepLastModelSelectionRule(), retain_fit_state=True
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
            "first residual max": (model.history_.records[0].residual_max, np.max(abs(y - ref))),
            "product with row chunks": (k.eval_prod(x, x[j : j + 1], [1.0], chunk_size=31), ref),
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
def test_shifted_weighted_kernel_observation_keeps_zeroth_term(family, curvature):
    class Shifted(family):
        def evaluate_distances(self, r):
            return 1 + super().evaluate_distances(r)

        def partial_derivative(self, X, Y, alpha, beta):
            # The constant shift leaves every positive derivative unchanged.
            return super().partial_derivative(X, Y, alpha, beta)

    x = np.zeros((1, 1))
    w = AnalyticDifferentiableFunction(
        dimension=1, derivatives={(0,): lambda z: 1 + z[:, 0], (1,): lambda z: np.ones(len(z))}
    )
    k = MultiplicativelyWeightedKernel(base_kernel=Shifted(), weight=w)
    e = GeneralizedKernelEvaluator(k)
    d = DirectionalDerivativeFunctional([[1.0]])
    obs = ObservationGroup(d, x)
    # At zero the two first derivatives vanish. The w' w' term contributes 2.
    value = 2 + curvature
    model = GreKCollocator(
        e,
        BetaGreedyPointSelectionRule(1.0),
        1,
        KeepLastModelSelectionRule(),
        normalize_conditions=False,
    ).fit(CollocationData((FunctionalConditions("d", x, [1.0], d),)))
    check_paths(
        {
            "direction": (k.directional_second_derivative(x, x, [[1.0]], [[1.0]]), [[value]]),
            "partial": (k.partial_derivative(x, x, (1,), (1,)), [[value]]),
            "matrix": (e.assemble_matrix(obs, obs), [[value]]),
            "diagonal": (e.assemble_diagonal(obs), [value]),
            "column": (e.assemble_column(obs, 0), [value]),
            "coefficient": (model.selected_representer_coefficients_.ravel(), [1 / value]),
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
    for f in (PartialDerivativeFunctional((1,)), DirectionalDerivativeFunctional(np.ones_like(x))):
        check_observation_paths(k, f, x, expected)
    (mixed,) = k.partial_derivatives(x, x, [((1,), (1,))])
    np.testing.assert_allclose(mixed, expected)
    np.testing.assert_allclose(k.gradient_wrt_first(x, x)[0, 1, 0], math.exp(-0.5))


def test_explicit_partial_override_under_weight_at_distinct_points():
    class Shifted(Matern32Kernel):
        def evaluate_distances(self, r):
            return 1 + super().evaluate_distances(r)

        def partial_derivative(self, X, Y, alpha, beta):
            z = X[:, 0, None] - Y[None, :, 0]
            r = np.abs(z)
            v = np.exp(-r)
            return {(0, 0): 1 + (1 + r) * v, (1, 0): -z * v, (0, 1): z * v, (1, 1): (1 - r) * v}[
                alpha[0], beta[0]
            ]

    x = np.array([[0.0], [1.0]])
    w = AnalyticDifferentiableFunction(
        dimension=1, derivatives={(0,): lambda z: 1 + z[:, 0], (1,): lambda z: np.ones(len(z))}
    )
    k = MultiplicativelyWeightedKernel(base_kernel=Shifted(), weight=w)
    # At (0,1), the three nonzero product terms are 1+2/e, 1/e and -2/e.
    cross = 1 + 1 / math.e
    gram = np.array([[3.0, cross], [cross, 6.0]])
    for f in (PartialDerivativeFunctional((1,)), DirectionalDerivativeFunctional(np.ones_like(x))):
        check_observation_paths(k, f, x, gram)


@pytest.mark.parametrize("family,curvature", [(GaussianKernel, 2), (Matern32Kernel, 1)])
def test_public_batch_override_also_controls_single_and_directional_derivatives(family, curvature):
    class Doubled(family):
        def evaluate_distances(self, r):
            return 2 * super().evaluate_distances(r)

        def partial_derivatives(self, X, Y, requests):
            requests = list(requests)
            for (a, b), value in zip(requests, super().partial_derivatives(X, Y, requests)):
                yield 2 * value if any(a + b) else value

    x = np.array([[0.0]])
    k = Doubled()
    expected = [[2 * curvature]]
    np.testing.assert_array_equal(k.partial_derivative(x, x, (1,), (1,)), expected)
    np.testing.assert_array_equal(k.directional_second_derivative(x, x, [[1.0]], [[1.0]]), expected)
    zero, mixed = k.partial_derivatives(x, x, [((0,), (0,)), ((1,), (1,))])
    np.testing.assert_array_equal(zero, [[2.0]])
    np.testing.assert_array_equal(mixed, expected)
