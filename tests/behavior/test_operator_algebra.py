"""D. Equivalent operators and inactive terms across rows, kernels and block sizes."""

import math

import numpy as np
import pytest

from grekic import (
    BetaGreedyPointSelectionRule,
    GreKCollocator,
    KeepLastModelSelectionRule,
)
from grekic.kernel import (
    DerivativeUnavailableError,
    GaussianKernel,
    Kernel,
    Matern32Kernel,
    Operator,
    WeightedKernel,
)

from ..kernels import AnalyticWeight
from .paths import check_operator_paths


def test_zero_derivative_coefficient_never_probes_nondifferentiable_site():
    def gradient(X):
        if np.any(X[:, 0] == 0):
            raise DerivativeUnavailableError("1+abs(x) has no derivative at zero")
        return np.sign(X[:, 0])

    w = AnalyticWeight(
        dimension=1, derivatives={(0,): lambda x: 1 + abs(x[:, 0]), (1,): gradient}
    )
    ev = WeightedKernel(base_kernel=GaussianKernel(), weight=w)
    f = Operator(value=1, gradient=[[0], [1]])
    x = np.array([[0.0], [1.0]])

    expected = np.array([[1.0, -1 / np.e], [-1 / np.e, 17.0]])
    np.testing.assert_allclose(ev.op_eval(x, x, f, f), expected, rtol=3e-15)
    np.testing.assert_array_equal(ev.op_diagonal(x, f), expected.diagonal())
    np.testing.assert_allclose(
        ev.op_eval_prod(x, x, [1.0, 1.0], f, f),
        expected.sum(axis=1),
        rtol=3e-15,
    )


def test_zero_directional_coefficient_does_not_require_unused_mixed_partial():
    x = np.array([[0.0, 0.0], [1.0, 1.0]])
    w = AnalyticWeight(
        dimension=2,
        derivatives={
            (0, 0): lambda x: 1 + x[:, 0],
            (1, 0): lambda x: np.ones(len(x)),
            (2, 0): lambda x: np.zeros(len(x)),
        },
    )
    ev = WeightedKernel(base_kernel=GaussianKernel(), weight=w)
    f = Operator(value=1, gradient=[[1, 0], [0, 0]])
    h = Operator(partials={(0, 0): 1})
    expected = np.array([[2.0, 8 * np.exp(-2)], [2 * np.exp(-2), 4.0]])
    np.testing.assert_allclose(ev.op_eval(x, x, f, h), expected, rtol=3e-15)
    np.testing.assert_allclose(ev.op_eval(x, x, h, f), expected.T, rtol=3e-15)
    np.testing.assert_allclose(
        ev.op_cross_diagonal(x, x, f, h), expected.diagonal(), rtol=3e-15
    )


def test_each_sparse_direction_only_needs_its_active_axis():
    def gradient(X, i):
        if np.any(X[:, i] == 0.0):
            raise DerivativeUnavailableError("undefined derivative of abs at zero")
        return np.sign(X[:, i])

    w = AnalyticWeight(
        dimension=2,
        derivatives={
            (0, 0): lambda x: 1 + abs(x[:, 0]) + abs(x[:, 1]),
            (1, 0): lambda x: gradient(x, 0),
            (0, 1): lambda x: gradient(x, 1),
        },
    )
    k = WeightedKernel(base_kernel=GaussianKernel(), weight=w)
    ev = k
    x = np.array([[0.0, 1.0], [1.0, 0.0]])
    f = Operator(gradient=x)
    expected = 9 * np.array([[1.0, np.exp(-2)], [np.exp(-2), 1.0]])
    np.testing.assert_allclose(
        k.op_eval(x, x, Operator(gradient=x), Operator(gradient=x)),
        expected,
        rtol=3e-15,
    )
    np.testing.assert_allclose(ev.op_eval(x, x, f, f), expected, rtol=3e-15)
    np.testing.assert_array_equal(ev.op_diagonal(x, f), expected.diagonal())
    partial = ev.op_eval(x, x, f, Operator(partials={(0, 0): 1}))
    np.testing.assert_allclose(
        partial, [[2, -6 * np.exp(-2)], [-6 * np.exp(-2), 2]], rtol=3e-15
    )


def test_disjoint_robin_terms_only_require_active_diagonal_pairs():
    x = np.array([[0.0], [1.0]])
    mixed = Operator(value=[1.0, 0.0], gradient=[[0.0], [1.0]])

    class Sparse(Kernel):
        def eval(self, x, y):
            return GaussianKernel().eval(x, y)

        def op_eval_direct(self, x, y, L, M):
            if L.gradient is None or M.gradient is None:
                raise NotImplementedError
            return GaussianKernel().op_eval(x, y, L, M)

    np.testing.assert_array_equal(Sparse().op_diagonal(x, mixed), [1.0, 2.0])
    with pytest.raises(NotImplementedError):
        Sparse().op_eval(x, x, mixed, mixed)


def test_weighted_robin_cancellation_is_independent_of_neighboring_rows():
    t = 2.0**-30
    x = np.array([[t], [1.0]])

    def derivative(points):
        assert np.all(points[:, 0] == t)  # Only the Robin row requests it.
        return np.ones(len(points))

    w = AnalyticWeight(
        dimension=1, derivatives={(0,): lambda z: z[:, 0], (1,): derivative}
    )
    k = WeightedKernel(base_kernel=GaussianKernel(), weight=w)
    f = Operator(value=[t**-2, 1], gradient=[[-1 / t], [0]])
    # L(wu)(t)=-u'(t), and L(wu)(1)=u(1).
    v = -2 * (1 - t) * math.exp(-((1 - t) ** 2))
    check_operator_paths(k, f, x, np.array([[2.0, v], [v, 1.0]]))


@pytest.mark.parametrize("p", [10, 26, 27])
def test_equal_first_order_operators_recover_analytic_solution(p):
    m = 2.0**p
    x = np.array([[0.0, 0.0], [1.0, 0.0]])
    k = GaussianKernel()
    gram = 2 * np.array([[1.0, 1 / math.e], [1 / math.e, 1.0]])
    target = np.array([1.0, 0.0])
    for f in (
        Operator(gradient=[m, 1], partials={(1, 0): -m}),
        Operator(gradient=[0, 1]),
    ):
        check_operator_paths(k, f, x, gram)
        model = GreKCollocator(
            k,
            BetaGreedyPointSelectionRule(1),
            2,
            model_selection_rule=KeepLastModelSelectionRule(),
        ).fit(x, f, target)
        order = model.selected_indices_
        c = model.selected_kernel_coefficients_
        np.testing.assert_allclose(gram[:, order] @ c, target, atol=1e-14, rtol=1e-14)
        np.testing.assert_allclose(
            model.predict(x + [0, 1]).ravel(), target / math.e, atol=1e-14, rtol=1e-14
        )


@pytest.mark.parametrize("power", [26, 27])
def test_unrelated_hessian_does_not_change_gradient_pairing(power):
    x = np.array([[0.0, 0.0], [1.0, 0.0], [3.0, 0.0]])
    m = 2.0**power
    # The first two rows reduce to d/dx_2. The third is d²/dx_1².
    f = Operator(
        gradient=[[m, 1], [m, 1], [0, 0]],
        partials={(1, 0): [-m, -m, 0], (2, 0): [0, 0, 1]},
    )
    gram = np.array([[2, 2 / math.e, 0], [2 / math.e, 2, 0], [0, 0, 12]])
    v = np.array([1.0, -2.0, 3.0])
    kernel = GaussianKernel()
    for order in ([0, 1, 2], [2, 0, 1]):
        check_operator_paths(
            kernel, f.restrict(order), x[order], gram[np.ix_(order, order)]
        )
    model = GreKCollocator(
        kernel,
        BetaGreedyPointSelectionRule(0.5),
        3,
        model_selection_rule=KeepLastModelSelectionRule(),
    ).fit(x, f, v)
    np.testing.assert_allclose(
        gram[:, model.selected_indices_] @ model.selected_kernel_coefficients_, v
    )


def test_disjoint_cross_diagonal_needs_no_weight_derivatives():
    x = np.array([[0.0], [1.0]])
    w = AnalyticWeight(dimension=1, derivatives={(0,): lambda z: 1 + z[:, 0]})
    e = WeightedKernel(base_kernel=GaussianKernel(), weight=w)
    left = Operator(partials={(1,): [0, 1]})
    right = Operator(value=[1, 0])
    np.testing.assert_array_equal(e.op_cross_diagonal(x, x, left, right), [0.0, 0.0])


def test_nonlinear_weights_and_combined_zero_order_preserve_coefficients():
    # A combination containing only values must still scale its diagonal.
    x = np.array([[0.0], [1.0]])
    f, g = Operator(value=[2, -3]), Operator(value=[5, 0])
    w = AnalyticWeight(dimension=1, derivatives={(0,): lambda z: 2 + z[:, 0] ** 2})
    e = WeightedKernel(base_kernel=GaussianKernel(), weight=w)
    np.testing.assert_array_equal(e.op_cross_diagonal(x, x, f, g), [40.0, 0.0])
    np.testing.assert_array_equal(e.op_diagonal(x, f), [16.0, 81.0])


def test_second_coordinate_partial_cancels_the_matching_laplacian_term():
    # L = M(Δ - D11 - D22) + D2 reduces to D2 in two dimensions.
    m = 2.0**30
    f = Operator(laplacian=m, partials={(2, 0): -m, (0, 2): -m, (0, 1): 1})
    x = np.array([[0.0, 0.0], [1.0, 0.0]])
    check_operator_paths(
        GaussianKernel(), f, x, np.array([[2.0, 2 / math.e], [2 / math.e, 2.0]])
    )


def test_weighted_robin_with_an_unrelated_hessian():
    h = 2.0**-30
    x = np.array([[h], [2.0]])
    f = Operator(value=[h**-2, 0], partials={(1,): [-1 / h, 0], (2,): [0, 1]})
    w = AnalyticWeight(
        dimension=1,
        derivatives={
            (0,): lambda z: z[:, 0],
            (1,): lambda z: np.ones(len(z)),
            (2,): lambda z: np.zeros(len(z)),
        },
    )
    # Applying these operators to x*u gives -u'(h) and 2u'(2)+2u''(2).
    z = h - 2.0
    off = (2 * (4 * z * z - 2) - 2 * (12 * z - 8 * z**3)) * math.exp(-z * z)
    k = WeightedKernel(base_kernel=GaussianKernel(), weight=w)
    check_operator_paths(k, f, x, np.array([[2.0, off], [off, 56.0]]))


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
    return Operator(gradient=[m, 1], partials={(1, 0): -m})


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
    "kernel",
    [AffineKernel(), DerivedGaussian(gamma=25 / 32), GaussianKernel(gamma=25 / 32)],
)
@pytest.mark.parametrize("m", [2.0, 2.0**26])
@pytest.mark.parametrize("mode", ["raw", "normalize_conditions"])
def test_gradient_gram_and_independent_slope_after_fit(kernel, m, mode):
    x = np.zeros((1, 2))
    f = second_direction(1, m)
    dy = Operator(partials={(0, 1): 1})
    exact = 25 / 16
    check_operator_paths(kernel, dy, x, np.array([[exact]]))
    gram = (
        exact
        if type(kernel) is GaussianKernel or m == 2
        else _termwise_gradient_norm_sq(kernel, m)
    )
    check_operator_paths(kernel, f, x, np.array([[gram]]))
    model = GreKCollocator(
        kernel,
        BetaGreedyPointSelectionRule(0.5),
        1,
        normalize_conditions=mode == "normalize_conditions",
        retain_fit_state=True,
    ).fit(x, f, [1.0])
    np.testing.assert_allclose(model.evaluate(f, x), [1.0], atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(model.evaluate(dy, x), exact / gram, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        model.selected_kernel_coefficients_, 1 / gram, rtol=1e-12
    )


@pytest.mark.parametrize("m", [2.0, 2.0**25, 2.0**26, 2.0**27])
def test_gradient_cancellation_affects_power_selection(m):
    x = np.zeros((2, 2))
    # Row 0 has feature vector (0,0,1.25), row 1 has (1.3,0,0).
    f = Operator(value=[0, 1.3], gradient=[[m, 1], [0, 0]], partials={(1, 0): [-m, 0]})
    k = AffineKernel()
    norm_sq = 25 / 16 if m == 2 else _termwise_gradient_norm_sq(k, m)
    diagonal = np.array([norm_sq, 1.69])
    check_operator_paths(k, f, x, np.diag(diagonal))
    model = GreKCollocator(
        k,
        BetaGreedyPointSelectionRule(0),
        2,
        model_selection_rule=KeepLastModelSelectionRule(),
    ).fit(x, f, [1.0, 1.0])
    # Orthogonal features are chosen by decreasing positive squared norm.
    order = np.argsort(-diagonal)
    np.testing.assert_array_equal(model.selected_indices_, order[diagonal[order] > 0])


def test_custom_weighted_gradient_requires_derivatives_for_original_terms():
    x = np.zeros((2, 2))
    derivatives = {(0, 0): lambda x: 1 + x[:, 1], (0, 1): lambda x: np.ones(len(x))}

    def weighted(base):
        w = AnalyticWeight(dimension=2, derivatives=derivatives)
        return WeightedKernel(base_kernel=base, weight=w)

    f = second_direction(2, 1.0)
    k = weighted(AffineKernel())
    check_operator_paths(k, Operator(partials={(0, 1): 1}), x, np.full((2, 2), 41 / 16))
    ev = k
    with pytest.raises(DerivativeUnavailableError, match=r"derivative \(1, 0\)"):
        ev.op_eval(x, x, f, f)
    with pytest.raises(DerivativeUnavailableError, match=r"derivative \(1, 0\)"):
        ev.op_diagonal(x, f)

    derivatives[(1, 0)] = lambda x: np.zeros(len(x))
    k = weighted(AffineKernel())
    check_operator_paths(k, f, x, np.full((2, 2), 41 / 16))
    model = GreKCollocator(k, BetaGreedyPointSelectionRule(1), 1).fit(x[:1], f, [1.0])
    np.testing.assert_allclose(model.evaluate(Operator(partials={(0, 1): 1}), x), 1.0)


@pytest.mark.parametrize("m", [2.0, 2.0**26])
def test_laplacian_cancellation_and_remaining_partial(m):
    x = np.arange(2.0)[:, None]
    for remaining in (0, 1):
        op = Operator(value=1, laplacian=m + remaining, partials={(2,): -m})
        gram = (
            np.array([[1, 1 / math.e], [1 / math.e, 1]])
            if not remaining
            else np.array([[9, -15 / math.e], [-15 / math.e, 9]])
        )
        check_operator_paths(GaussianKernel(), op, x, gram)


def test_matern_order_tracks_exact_cancellation():
    x = np.arange(2.0)[:, None]
    k = Matern32Kernel()
    f = Operator(value=1, laplacian=1, partials={(2,): -1})
    check_operator_paths(k, f, x, np.array([[1, 2 / math.e], [2 / math.e, 1]]))
    solver = GreKCollocator(
        k,
        BetaGreedyPointSelectionRule(1),
        2,
        model_selection_rule=KeepLastModelSelectionRule(),
    ).fit(x, f, [1.0, 2.0])
    np.testing.assert_allclose(solver.predict(x), [1.0, 2.0])
    for bad in [
        Operator(value=1, laplacian=1, partials={(2,): [-1, -1 + 2.0**-53]}),
        Operator(value=1, partials={(2,): [0, 1e-30]}),
    ]:
        for kernel in [
            k,
            WeightedKernel(base_kernel=k, weight=lambda z, a: z[:, 0] - 1),
        ]:
            with pytest.raises(ValueError, match="order 2"):
                kernel.check_collocation_order(x, bad)
