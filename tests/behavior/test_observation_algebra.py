"""D. Equivalent operators and inactive terms across rows, kernels and block sizes."""

import math

import numpy as np
import pytest

from grekic import (
    BetaGreedyPointSelectionRule,
    CollocationData,
    FunctionalConditions,
    GreKCollocator,
    KeepLastModelSelectionRule,
)
from grekic.kernel import (
    AnalyticDifferentiableFunction,
    DerivativeUnavailableError,
    DirectionalDerivativeFunctional,
    FunctionalPairRegistry,
    FunctionalTerm,
    GaussianKernel,
    GeneralizedKernelEvaluator,
    Kernel,
    LaplacianFunctional,
    LinearCombinationFunctional,
    Matern32Kernel,
    MultiplicativelyWeightedKernel,
    ObservationGroup,
    Observations,
    PartialDerivativeFunctional,
    ValueFunctional,
    robin_functional,
)

from .paths import check_observation_paths


def test_zero_derivative_coefficient_never_probes_nondifferentiable_site():
    def gradient(X):
        if np.any(X[:, 0] == 0):
            raise DerivativeUnavailableError("1+abs(x) has no derivative at zero")
        return np.sign(X[:, 0])

    w = AnalyticDifferentiableFunction(
        dimension=1, derivatives={(0,): lambda x: 1 + abs(x[:, 0]), (1,): gradient}
    )
    ev = GeneralizedKernelEvaluator(
        MultiplicativelyWeightedKernel(base_kernel=GaussianKernel(), weight=w)
    )
    f = robin_functional([[1.0], [1.0]], alpha=1.0, beta=[0.0, 1.0])
    x = np.array([[0.0], [1.0]])
    group = ObservationGroup(f, x)
    expected = np.array([[1.0, -1 / np.e], [-1 / np.e, 17.0]])
    np.testing.assert_allclose(ev.assemble_matrix(group, group), expected, rtol=3e-15)
    np.testing.assert_array_equal(ev.assemble_diagonal(group), expected.diagonal())
    np.testing.assert_allclose(
        ev.eval_prod(group, group, [1.0, 1.0], row_chunk_size=1, column_chunk_size=1),
        expected.sum(axis=1),
        rtol=3e-15,
    )


def test_zero_directional_coefficient_does_not_require_unused_mixed_partial():
    x = np.array([[0.0, 0.0], [1.0, 1.0]])
    w = AnalyticDifferentiableFunction(
        dimension=2,
        derivatives={
            (0, 0): lambda x: 1 + x[:, 0],
            (1, 0): lambda x: np.ones(len(x)),
            (2, 0): lambda x: np.zeros(len(x)),
        },
    )
    ev = GeneralizedKernelEvaluator(
        MultiplicativelyWeightedKernel(base_kernel=GaussianKernel(), weight=w)
    )
    f = robin_functional(np.eye(2), alpha=1.0, beta=[1.0, 0.0])
    h = PartialDerivativeFunctional((0, 0))
    expected = np.array([[2.0, 8 * np.exp(-2)], [2 * np.exp(-2), 4.0]])
    np.testing.assert_allclose(ev.evaluate(f, x, h, x), expected, rtol=3e-15)
    np.testing.assert_allclose(ev.evaluate(h, x, f, x), expected.T, rtol=3e-15)
    np.testing.assert_allclose(ev.cross_diagonal(f, h, x), expected.diagonal(), rtol=3e-15)


def test_each_sparse_direction_only_needs_its_active_axis():
    def gradient(X, i):
        if np.any(X[:, i] == 0.0):
            raise DerivativeUnavailableError("undefined derivative of abs at zero")
        return np.sign(X[:, i])

    w = AnalyticDifferentiableFunction(
        dimension=2,
        derivatives={
            (0, 0): lambda x: 1 + abs(x[:, 0]) + abs(x[:, 1]),
            (1, 0): lambda x: gradient(x, 0),
            (0, 1): lambda x: gradient(x, 1),
        },
    )
    k = MultiplicativelyWeightedKernel(base_kernel=GaussianKernel(), weight=w)
    ev = GeneralizedKernelEvaluator(k)
    x = np.array([[0.0, 1.0], [1.0, 0.0]])
    f = DirectionalDerivativeFunctional(x)
    expected = 9 * np.array([[1.0, np.exp(-2)], [np.exp(-2), 1.0]])
    np.testing.assert_allclose(k.directional_second_derivative(x, x, x, x), expected, rtol=3e-15)
    np.testing.assert_allclose(ev.evaluate(f, x, f, x), expected, rtol=3e-15)
    np.testing.assert_array_equal(ev.diagonal(f, x), expected.diagonal())
    partial = ev.evaluate(f, x, PartialDerivativeFunctional((0, 0)), x)
    np.testing.assert_allclose(partial, [[2, -6 * np.exp(-2)], [-6 * np.exp(-2), 2]], rtol=3e-15)


def test_disjoint_robin_terms_only_require_active_diagonal_pairs():
    x = np.array([[0.0], [1.0]])
    mixed = robin_functional([[1.0], [1.0]], alpha=[1.0, 0.0], beta=[0.0, 1.0])
    kernel = GaussianKernel(gamma=1.0)
    defaults = GeneralizedKernelEvaluator(kernel).pair_registry
    registry = FunctionalPairRegistry()
    for f in (ValueFunctional(), DirectionalDerivativeFunctional([[1.0]])):
        with pytest.warns(UserWarning, match="A custom formula for built-in observations"):
            registry.register(
                type(f),
                type(f),
                defaults.resolve(f, f),
                diagonal_evaluator=defaults.resolve_diagonal(f, f),
            )
    ev = GeneralizedKernelEvaluator(kernel, registry)
    # The point-value row contributes 1, the directional row contributes 2γ.
    np.testing.assert_array_equal(ev.diagonal(mixed, x), [1.0, 2.0])
    # Off-diagonal value/derivative interactions really do need both entries.
    with pytest.raises(NotImplementedError, match="functional-pair"):
        ev.evaluate(mixed, x, mixed, x)


def test_weighted_robin_cancellation_is_independent_of_neighboring_rows():
    t = 2.0**-30
    x = np.array([[t], [1.0]])

    def derivative(points):
        assert np.all(points[:, 0] == t)  # Only the Robin row requests it.
        return np.ones(len(points))

    w = AnalyticDifferentiableFunction(
        dimension=1, derivatives={(0,): lambda z: z[:, 0], (1,): derivative}
    )
    k = MultiplicativelyWeightedKernel(base_kernel=GaussianKernel(), weight=w)
    f = robin_functional(np.ones_like(x), alpha=[t**-2, 1], beta=[-1 / t, 0])
    # L(wu)(t)=-u'(t), and L(wu)(1)=u(1).
    v = -2 * (1 - t) * math.exp(-((1 - t) ** 2))
    check_observation_paths(k, f, x, np.array([[2.0, v], [v, 1.0]]))


@pytest.mark.parametrize("p", [10, 26, 27])
def test_equal_first_order_observations_recover_analytic_solution(p):
    m = 2.0**p
    x = np.array([[0.0, 0.0], [1.0, 0.0]])
    u = DirectionalDerivativeFunctional(np.tile([1, 1 / m], (2, 1)))
    k = GaussianKernel()
    gram = 2 * np.array([[1.0, 1 / math.e], [1 / math.e, 1.0]])
    target = np.array([1.0, 0.0])
    for v in (
        PartialDerivativeFunctional((1, 0)),
        DirectionalDerivativeFunctional(np.tile([1.0, 0.0], (2, 1))),
    ):
        f = LinearCombinationFunctional((FunctionalTerm(m, u), FunctionalTerm(-m, v)))
        check_observation_paths(k, f, x, gram)
        data = CollocationData((FunctionalConditions("dy", x, target, f),))
        model = GreKCollocator(
            GeneralizedKernelEvaluator(k),
            BetaGreedyPointSelectionRule(1),
            2,
            KeepLastModelSelectionRule(),
        ).fit(data)
        order = model.selected_condition_indices_
        c = model.kernel_expansion_.coefficients.ravel()
        np.testing.assert_allclose(gram[:, order] @ c, target, atol=1e-14, rtol=1e-14)
        np.testing.assert_allclose(
            model.predict(x + [0, 1]).ravel(), target / math.e, atol=1e-14, rtol=1e-14
        )


@pytest.mark.parametrize("power", [26, 27])
def test_unrelated_hessian_does_not_change_gradient_pairing(power):
    x = np.array([[0.0, 0.0], [1.0, 0.0], [3.0, 0.0]])
    m = 2.0**power
    # The first two rows reduce to d/dx_2. The third is d²/dx_1².
    f = LinearCombinationFunctional(
        (
            FunctionalTerm([m, m, 0.0], DirectionalDerivativeFunctional([[1.0, 1 / m]] * 3)),
            FunctionalTerm([-m, -m, 0.0], PartialDerivativeFunctional((1, 0))),
            FunctionalTerm([0.0, 0.0, 1.0], PartialDerivativeFunctional((2, 0))),
        )
    )
    g = ObservationGroup(f, x)
    e = GeneralizedKernelEvaluator(GaussianKernel())
    gram = np.array([[2, 2 / math.e, 0], [2 / math.e, 2, 0], [0, 0, 12]])
    v = np.array([1.0, -2.0, 3.0])
    for order in ([0, 1, 2], [2, 0, 1]):
        group = g.restrict(order)
        split = Observations((group.restrict([0]), group.restrict([1, 2])))
        expected = gram[np.ix_(order, order)]
        np.testing.assert_allclose(e.assemble_matrix(group, split), expected)
        np.testing.assert_allclose(e.assemble_matrix(group, group), expected)
        np.testing.assert_allclose(e.assemble_diagonal(group), expected.diagonal())
        np.testing.assert_allclose(e.assemble_column(group, 1), expected[:, 1])
        for rows, cols in [(1, 2), (2, 3), (3, 1), (3, 3)]:
            actual = e.eval_prod(group, group, v, row_chunk_size=rows, column_chunk_size=cols)
            np.testing.assert_allclose(actual, expected @ v)
    model = GreKCollocator(
        e,
        BetaGreedyPointSelectionRule(0.5),
        3,
        KeepLastModelSelectionRule(),
        normalize_conditions=False,
    ).fit(CollocationData((FunctionalConditions("mixed", x, v, f),)))
    coeff = model.selected_representer_coefficients_.ravel()
    np.testing.assert_allclose(gram[:, model.selected_condition_indices_] @ coeff, v)


def test_disjoint_cross_diagonal_needs_no_weight_derivatives():
    x = np.array([[0.0], [1.0]])
    w = AnalyticDifferentiableFunction(dimension=1, derivatives={(0,): lambda z: 1 + z[:, 0]})
    e = GeneralizedKernelEvaluator(
        MultiplicativelyWeightedKernel(base_kernel=GaussianKernel(), weight=w)
    )
    left = LinearCombinationFunctional(
        (FunctionalTerm([0.0, 1.0], PartialDerivativeFunctional((1,))),)
    )
    right = LinearCombinationFunctional((FunctionalTerm([1.0, 0.0], ValueFunctional()),))
    np.testing.assert_array_equal(e.cross_diagonal(left, right, x), [0.0, 0.0])


def test_nonlinear_weights_and_combined_zero_order_preserve_coefficients():
    # A combination containing only values must still scale its diagonal.
    x = np.array([[0.0], [1.0]])
    f = LinearCombinationFunctional((FunctionalTerm([2.0, -3.0], ValueFunctional()),))
    g = LinearCombinationFunctional((FunctionalTerm([5.0, 0.0], ValueFunctional()),))
    w = AnalyticDifferentiableFunction(dimension=1, derivatives={(0,): lambda z: 2 + z[:, 0] ** 2})
    e = GeneralizedKernelEvaluator(
        MultiplicativelyWeightedKernel(base_kernel=GaussianKernel(), weight=w)
    )
    np.testing.assert_array_equal(e.cross_diagonal(f, g, x), [40.0, 0.0])
    np.testing.assert_array_equal(e.diagonal(f, x), [16.0, 81.0])


def test_second_coordinate_partial_cancels_the_matching_laplacian_term():
    # L = M(Δ - D11 - D22) + D2 reduces to D2 in two dimensions.
    m = 2.0**30
    f = LinearCombinationFunctional(
        (
            FunctionalTerm(m, LaplacianFunctional()),
            FunctionalTerm(-m, PartialDerivativeFunctional((2, 0))),
            FunctionalTerm(-m, PartialDerivativeFunctional((0, 2))),
            FunctionalTerm(1.0, PartialDerivativeFunctional((0, 1))),
        )
    )
    x = np.array([[0.0, 0.0], [1.0, 0.0]])
    check_observation_paths(
        GaussianKernel(), f, x, np.array([[2.0, 2 / math.e], [2 / math.e, 2.0]])
    )


def test_weighted_robin_with_an_unrelated_hessian():
    h = 2.0**-30
    x = np.array([[h], [2.0]])
    f = LinearCombinationFunctional(
        (
            FunctionalTerm([h**-2, 0.0], ValueFunctional()),
            FunctionalTerm([-1 / h, 0.0], PartialDerivativeFunctional((1,))),
            FunctionalTerm([0.0, 1.0], PartialDerivativeFunctional((2,))),
        )
    )
    w = AnalyticDifferentiableFunction(
        dimension=1,
        derivatives={
            (0,): lambda z: z[:, 0],
            (1,): lambda z: np.ones(len(z)),
            (2,): lambda z: np.zeros(len(z)),
        },
    )
    # Applying these observations to x*u gives -u'(h) and 2u'(2)+2u''(2).
    z = h - 2.0
    off = (2 * (4 * z * z - 2) - 2 * (12 * z - 8 * z**3)) * math.exp(-z * z)
    k = MultiplicativelyWeightedKernel(base_kernel=GaussianKernel(), weight=w)
    check_observation_paths(k, f, x, np.array([[2.0, off], [off, 56.0]]))


class AffineKernel(Kernel):
    """Kernel with explicit feature vectors for values and all derivatives."""

    name = "affine"

    def get_params(self):
        return {}

    def to_dict(self):
        return {"name": self.name}

    @staticmethod
    def features(x, index=(0, 0)):
        if not any(index):
            return np.column_stack((np.ones(len(x)), x[:, 0], 1.25 * x[:, 1]))
        features = np.zeros((len(x), 3))
        if sum(index) == 1:
            features[:, 1:] = np.array(index) * [1.0, 1.25]
        return features

    def eval(self, x, y):
        return self.features(x) @ self.features(y).T

    def diagonal(self, x):
        return np.sum(self.features(x) ** 2, axis=1)

    def partial_derivative(self, x, y, alpha, beta):
        return self.features(x, alpha) @ self.features(y, beta).T


class DerivedGaussian(GaussianKernel):
    pass


def second_direction(n, m):
    # m (D_(1,1/m) - D_1) = D_2, including at the scale of the last bit.
    return LinearCombinationFunctional(
        (
            FunctionalTerm(m, DirectionalDerivativeFunctional([[1.0, 1 / m]] * n)),
            FunctionalTerm(-m, PartialDerivativeFunctional((1, 0))),
        )
    )


def _termwise(coefficients, blocks):
    """Floating-point control for separate formula calls, in expression order."""
    result = 0.0
    for a, row in zip(coefficients, blocks):
        for b, block in zip(coefficients, row):
            result = result + a * block * b
    return result


def _termwise_gradient_norm_sq(kernel, m):
    # At zero the mixed gradient matrix is diag(dx, dy). Only the D × D
    # formula sees dy / m², which can disappear before the outer cancellation.
    dx = 1.0 if isinstance(kernel, AffineKernel) else 25 / 16
    dy = 25 / 16
    return _termwise((m, -m), ((dx + dy / m**2, dx), (dx, dx)))


@pytest.mark.parametrize(
    "kernel", [AffineKernel(), DerivedGaussian(gamma=25 / 32), GaussianKernel(gamma=25 / 32)]
)
@pytest.mark.parametrize("m", [2.0, 2.0**26])
@pytest.mark.parametrize("mode", ["raw", "normalize_conditions", "normalize_selection_only"])
def test_gradient_gram_and_independent_slope_after_fit(kernel, m, mode):
    x = np.zeros((1, 2))
    f = second_direction(1, m)
    dy = PartialDerivativeFunctional((0, 1))
    exact = 25 / 16
    check_observation_paths(kernel, dy, x, np.array([[exact]]))
    gram = (
        exact if type(kernel) is GaussianKernel or m == 2 else _termwise_gradient_norm_sq(kernel, m)
    )
    check_observation_paths(kernel, f, x, np.array([[gram]]))
    data = CollocationData((FunctionalConditions("d", x, [1.0], f),))
    opts = {} if mode == "raw" else {mode: True}
    model = GreKCollocator(
        GeneralizedKernelEvaluator(kernel),
        BetaGreedyPointSelectionRule(0.5),
        1,
        residual_max_tol=1e-10,
        retain_fit_state=True,
        **opts,
    ).fit(data)
    # Internal verification shares the rounded Gram. The independent derivative
    # measures the actual slope, whose mathematical target is one.
    assert model.verify_iteration(1)["raw"]["representer"]["residual_max"] < 1e-12
    np.testing.assert_allclose(model.evaluate(dy, x), exact / gram, atol=1e-12, rtol=0)
    np.testing.assert_allclose(model.kernel_expansion_.coefficients, 1 / gram, rtol=1e-12)


@pytest.mark.parametrize("m", [2.0, 2.0**25, 2.0**26, 2.0**27])
def test_gradient_cancellation_affects_power_selection(m):
    x = np.zeros((2, 2))
    # Row 0 has feature vector (0,0,1.25), row 1 has (1.3,0,0).
    f = LinearCombinationFunctional(
        (
            FunctionalTerm([1, 0], second_direction(2, m)),
            FunctionalTerm([0, 1.3], ValueFunctional()),
        )
    )
    k = AffineKernel()
    norm_sq = 25 / 16 if m == 2 else _termwise_gradient_norm_sq(k, m)
    diagonal = np.array([norm_sq, 1.69])
    check_observation_paths(k, f, x, np.diag(diagonal))
    data = CollocationData((FunctionalConditions("mix", x, [1.0, 1.0], f),))
    model = GreKCollocator(
        GeneralizedKernelEvaluator(k),
        BetaGreedyPointSelectionRule(0),
        2,
        KeepLastModelSelectionRule(),
    ).fit(data)
    # Orthogonal features are chosen by decreasing positive squared norm.
    order = np.argsort(-diagonal)
    np.testing.assert_array_equal(model.selected_condition_indices_, order[diagonal[order] > 0])


def test_custom_weighted_gradient_requires_derivatives_for_original_terms():
    x = np.zeros((2, 2))
    derivatives = {(0, 0): lambda x: 1 + x[:, 1], (0, 1): lambda x: np.ones(len(x))}

    def weighted(base):
        w = AnalyticDifferentiableFunction(dimension=2, derivatives=derivatives)
        return MultiplicativelyWeightedKernel(base_kernel=base, weight=w)

    f = second_direction(2, 1.0)
    # Only the eligible built-in kernel may discard the x₁ terms before weighting.
    check_observation_paths(weighted(GaussianKernel(gamma=25 / 32)), f, x, np.full((2, 2), 41 / 16))
    k = weighted(AffineKernel())
    check_observation_paths(k, PartialDerivativeFunctional((0, 1)), x, np.full((2, 2), 41 / 16))
    ev = GeneralizedKernelEvaluator(k)
    with pytest.raises(DerivativeUnavailableError, match=r"derivative \(1, 0\)"):
        ev.evaluate(f, x, f, x)
    with pytest.raises(DerivativeUnavailableError, match=r"derivative \(1, 0\)"):
        ev.diagonal(f, x)

    derivatives[(1, 0)] = lambda x: np.zeros(len(x))
    k = weighted(AffineKernel())
    check_observation_paths(k, f, x, np.full((2, 2), 41 / 16))
    data = CollocationData((FunctionalConditions("d", x[:1], [1.0], f.restrict([0])),))
    model = GreKCollocator(GeneralizedKernelEvaluator(k), BetaGreedyPointSelectionRule(1), 1)
    model.fit(data)
    np.testing.assert_allclose(model.evaluate(PartialDerivativeFunctional((0, 1)), x), 1.0)


class NamedGaussian(Kernel):
    """Legacy kernel whose named formulas use no multi-index interface."""

    name = "named"

    def get_params(self):
        return {}

    def to_dict(self):
        return {"name": self.name}

    def eval(self, x, y):
        return np.exp(-((x - y.T) ** 2))

    def diagonal(self, x):
        return np.ones(len(x))

    def laplacian_wrt_first(self, x, y):
        return (4 * (x - y.T) ** 2 - 2) * self.eval(x, y)

    laplacian_wrt_second = laplacian_wrt_first

    def bilaplacian(self, x, y):
        d2 = (x - y.T) ** 2
        return (16 * d2**2 - 48 * d2 + 12) * self.eval(x, y)


@pytest.mark.parametrize("m", [2.0, 2.0**26])
def test_laplacian_cancellation_and_remaining_named_methods(m):
    x = np.array([[0.0], [1.0]])
    v, lap = ValueFunctional(), LaplacianFunctional()
    for remaining in (0, 1):
        op = LinearCombinationFunctional(
            (
                FunctionalTerm(1, v),
                FunctionalTerm(m + remaining, lap),
                FunctionalTerm(-m, lap),
            )
        )
        # At distance 0 and 1, (I + Δ_x)(I + Δ_y)K has values 9 and -15/e.
        gram = (
            np.array([[1, 1 / math.e], [1 / math.e, 1]])
            if not remaining
            else np.array([[9, -15 / math.e], [-15 / math.e, 9]])
        )
        check_observation_paths(GaussianKernel(), op, x, gram)
        named = NamedGaussian()
        simple = LinearCombinationFunctional((FunctionalTerm(1, v), FunctionalTerm(remaining, lap)))
        check_observation_paths(named, simple, x, gram)
        if m > 2:
            # At large scale the separately rounded nine contributions need
            # not recover the analytic Gram above.
            value = named.eval(x, x)
            trace = named.laplacian_wrt_first(x, x)
            both = named.bilaplacian(x, x)
            gram = _termwise(
                (1, m + remaining, -m),
                ((value, trace, trace), (trace, both, both), (trace, both, both)),
            )
        check_observation_paths(named, op, x, gram)


@pytest.mark.parametrize("forms", ["lap-lap", "partial-partial", "lap-partial"])
def test_matern_smoothness_applies_to_reduced_observation(forms):
    v = ValueFunctional()
    terms = {"lap": LaplacianFunctional(), "partial": PartialDerivativeFunctional((2,))}
    left, right = (terms[key] for key in forms.split("-"))
    op = LinearCombinationFunctional(
        (FunctionalTerm(1, v), FunctionalTerm(1, left), FunctionalTerm(-1, right))
    )
    x = np.array([[0.0], [1.0]])
    k = Matern32Kernel()
    check_observation_paths(k, op, x, np.array([[1, 2 / math.e], [2 / math.e, 1]]))
    data = CollocationData((FunctionalConditions("value", x, [1.0, 2.0], op),))
    model = GreKCollocator(
        GeneralizedKernelEvaluator(k),
        BetaGreedyPointSelectionRule(1),
        2,
        KeepLastModelSelectionRule(),
    ).fit(data)
    np.testing.assert_allclose(model.predict(x).ravel(), [1.0, 2.0])
    # Even a tiny surviving coefficient on a single row requires the derivative.
    bad = LinearCombinationFunctional((FunctionalTerm(1, op), FunctionalTerm([0, 1e-30], right)))
    with pytest.raises(ValueError, match="order 2"):
        GeneralizedKernelEvaluator(k).validate_observations(ObservationGroup(bad, x))
    # A zero of the weight at the affected site does not remove this requirement.
    weight = AnalyticDifferentiableFunction(dimension=1, derivatives={(0,): lambda z: z[:, 0] - 1})
    weighted = MultiplicativelyWeightedKernel(base_kernel=k, weight=weight)
    with pytest.raises(ValueError, match="order 2"):
        GeneralizedKernelEvaluator(weighted).validate_observations(ObservationGroup(bad, x))
