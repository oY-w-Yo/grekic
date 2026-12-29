"""D and E. Compare kernel calculations with independent scalar definitions."""

import math
from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from grekic.kernel import (
    AnalyticDifferentiableFunction,
    FunctionalTerm,
    GaussianKernel,
    GeneralizedKernelEvaluator,
    LinearCombinationFunctional,
    Matern32Kernel,
    Matern52Kernel,
    Matern72Kernel,
    Matern92Kernel,
    MultiplicativelyWeightedKernel,
    PolynomialKernel,
    ValueFunctional,
)
from grekic.utils.distances import (
    _direction_projection,
    pairwise_euclidean_distance,
    pairwise_squared_euclidean_distance,
)


def _verify_geometry(p, q, first, second):
    f = Fraction.from_float
    u = Fraction(1, 2**53)

    def eta(k):
        return k * u / (1 - k * u)

    d = p.shape[1]
    squared = pairwise_squared_euclidean_distance(p, q)
    distance = pairwise_euclidean_distance(p, q)
    left = _direction_projection(p, q, first)
    right = _direction_projection(p, q, second, second=True)
    for i, j in np.ndindex(squared.shape):
        z = [f(m) - f(n) for m, n in zip(p[i], q[j])]
        ref = sum(v * v for v in z)
        assert abs(f(squared[i, j]) - ref) <= eta(d + 2) * ref
        # Square the bound to compare rationals without rounding the square root.
        assert distance[i, j] >= 0
        assert (1 - eta(d + 3)) ** 2 * ref <= f(distance[i, j]) ** 2 <= (1 + eta(d + 3)) ** 2 * ref
        for value, direction in ((left[i, j], first[i]), (right[i, j], second[j])):
            terms = [v * f(w) for v, w in zip(z, direction)]
            assert abs(f(value) - sum(terms)) <= eta(d + 1) * sum(map(abs, terms))


def test_geometry_bounds_after_large_common_translations():
    rng = np.random.default_rng(42)
    for d in (1, 2, 8, 32):
        for offset in (0, 2**27):
            x = rng.standard_normal((7, d)) + offset
            y = np.vstack(
                (
                    x[[3, 0]],
                    np.nextafter(x[1], np.inf),
                    rng.standard_normal((5, d)) + offset,
                )
            )
            first = rng.standard_normal(x.shape)
            second = rng.standard_normal(y.shape)
            _verify_geometry(x, y, first, second)


def test_ordered_pair_geometry_from_exact_stored_coordinates():
    t = float(2**27)
    x = np.array([[t, t], [1.0, 1.0 + 2.0**-28], [0.2, 0.6], [1.0, 1.0]])
    y = np.array([[0.2, 0.6], [t - 1, t + 1], [1.0, 1.0], [0.2, 0.6]])
    a = np.tile([[1.0, 1.0 + 2.0**-27]], (len(x), 1))
    b = a[:, ::-1].copy()
    _verify_geometry(x, y, a, b)
    _verify_geometry(y, x, b, a)
    _verify_geometry(x[::-1], y[[1, 2, 0]], a[::-1], b[[1, 2, 0]])
    for i in range(len(x)):
        _verify_geometry(x[i : i + 1], y, a[i : i + 1], b)
        _verify_geometry(y, x[i : i + 1], b, a[i : i + 1])
    actual = GaussianKernel().directional_derivative_wrt_first(x, y, a)
    assert math.isclose(actual[0, 1], 2.0**-26 * math.exp(-2.0), rel_tol=1e-15)


@pytest.mark.parametrize("scale", [2.0**-540, 2.0**540])
def test_representable_distance_and_matern_value_despite_squared_range(scale):
    x, y = [[0.0]], [[scale]]
    assert pairwise_euclidean_distance(x, y)[0, 0] == scale
    assert pairwise_squared_euclidean_distance(x, y)[0, 0] == (0.0 if scale < 1 else math.inf)
    k = Matern32Kernel(gamma=1 / scale)
    assert math.isclose(k.eval(x, y)[0, 0], 2 / math.e, rel_tol=3e-16)
    assert GaussianKernel(gamma=0).eval(x, y)[0, 0] == 1.0


def test_extreme_gamma_with_unrepresentable_intermediate_square():
    x, y = [[0.0]], [[2.0**520]]
    observed = GaussianKernel(gamma=2.0**-1040).eval(x, y)[0, 0]
    assert math.isclose(observed, 1 / math.e, rel_tol=3e-16)
    assert Matern92Kernel().eval(x, y)[0, 0] == 0.0

    # The unscaled separation itself overflows, while gamma times it is 2.
    k = Matern32Kernel(gamma=1e-308)
    x, y = [[1e308]], [[-1e308]]
    expected = 3 * math.exp(-2)
    doubled = LinearCombinationFunctional((FunctionalTerm(2.0, ValueFunctional()),))
    mixed = GeneralizedKernelEvaluator(k).evaluate(doubled, x, ValueFunctional(), y)
    assert math.isclose(mixed[0, 0], 2 * expected, rel_tol=8e-16)
    assert math.isclose(k.partial_derivative(x, y, (0,), (0,))[0, 0], expected, rel_tol=8e-16)


def _reference(family, gamma, x, y, alpha, beta, weighted):
    """High precision repeated centered differences of the original scalar kernel."""
    variable_indices = [i for i, n in enumerate(alpha + beta) for _ in range(n)]
    with localcontext() as ctx:
        # Up to four differences lose ~64 digits. At coincidence the
        # least smooth tested profile has O(h) truncation error.
        ctx.prec = 110
        h = Decimal("1e-16")
        g = Decimal(gamma)
        result = Decimal(0)
        for signs in product((-1, 1), repeat=len(variable_indices)):
            coords = list(map(Decimal, (*x, *y)))
            for i, sign in zip(variable_indices, signs):
                coords[i] += h * sign
            a, b, c, d = coords
            r2 = (a - c) ** 2 + (b - d) ** 2
            if family is GaussianKernel:
                value = (-g * r2).exp()
            else:
                z = g * r2.sqrt()
                profile = 1 + z
                if family is Matern52Kernel:
                    profile += z**2 / 3
                if family is Matern72Kernel:
                    profile += 2 * z**2 / 5 + z**3 / 15
                if family is Matern92Kernel:
                    profile += 3 * z**2 / 7 + 2 * z**3 / 21 + z**4 / 105
                value = profile * (-z).exp()
            if weighted:
                value *= (a * a + b) * (c * c + d)
            result += math.prod(signs) * value
        return float(result / (2 * h) ** len(variable_indices))


@pytest.mark.parametrize(
    "family",
    [GaussianKernel, Matern32Kernel, Matern52Kernel, Matern72Kernel, Matern92Kernel],
)
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.slow
def test_analytic_mixed_partials_and_off_diagonal_coincidences(family, weighted):
    X = np.array([[0.2, 0.6], [0.3, -0.25], [0.0, 0.0]])
    Y = np.array([[0.3, -0.25], [0.2, 0.6]])
    k = family(gamma=1.6)
    if weighted:
        weight = AnalyticDifferentiableFunction(
            dimension=2,
            derivatives={
                (0, 0): lambda x: x[:, 0] ** 2 + x[:, 1],
                (1, 0): lambda x: 2 * x[:, 0],
                (0, 1): lambda x: np.ones(len(x)),
                (2, 0): lambda x: np.full(len(x), 2.0),
                (1, 1): lambda x: np.zeros(len(x)),
                (0, 2): lambda x: np.zeros(len(x)),
            },
        )
        k = MultiplicativelyWeightedKernel(base_kernel=k, weight=weight)
    orders = [(0, 0), (1, 0), (0, 1)]
    if family is not Matern32Kernel:
        orders += [(1, 1), (2, 0), (0, 2)]
    requests = list(product(orders, repeat=2)) + [((1, 0), (0, 1))]
    actual = k.partial_derivatives(X, Y, requests)
    reference = {}
    for (alpha, beta), block in zip(requests, actual, strict=True):
        expected = np.array(
            [[_reference(family, 1.6, x, y, alpha, beta, weighted) for y in Y] for x in X]
        )
        reference[alpha, beta] = expected
        # The largest fourth-order term here is of order 10.
        np.testing.assert_allclose(block, expected, rtol=4e-14, atol=5e-14)

    value = reference[(0, 0), (0, 0)]
    v = np.array([3.0, -2.0])
    # Here each dot product has only two terms. Include the kernel errors
    # by scaling the absolute allowance with |K| @ |v|.
    expected = value @ v
    allowance = 16 * np.finfo(float).eps * (np.abs(value) @ np.abs(v))
    assert np.all(np.abs(k.eval_prod(X, Y, v) - expected) <= allowance)
    if not weighted:
        assert np.all(np.abs(k.eval_prod(X, Y, v, chunk_size=1) - expected) <= allowance)
    np.testing.assert_allclose(k.eval(Y, X), value.T, atol=0, rtol=3e-15)
    np.testing.assert_allclose(k.diagonal(Y), value[[1, 0], [0, 1]], atol=0, rtol=3e-15)

    # Check the contraction and dedicated diagonal against the scalar references.
    a = np.array([[2.0, -0.5], [0.25, 1.0], [-1.0, 0.5]])
    b = np.array([[1.0, 1.0], [1.5, 0.25]])
    axes = [(1, 0), (0, 1)]
    mixed = sum(
        a[:, i, None] * b[:, j] * reference[left, right]
        for i, left in enumerate(axes)
        for j, right in enumerate(axes)
    )
    np.testing.assert_allclose(
        k.directional_second_derivative(X, Y, a, b), mixed, rtol=4e-14, atol=5e-14
    )
    np.testing.assert_allclose(
        k.diagonal_directional_second(Y, a[[1, 0]], b),
        mixed[[1, 0], [0, 1]],
        rtol=4e-14,
        atol=5e-14,
    )
    if family is not Matern32Kernel:
        hessian = [(2, 0), (0, 2)]
        bilap = sum(reference[i, j] for i, j in product(hessian, repeat=2))
        np.testing.assert_allclose(k.bilaplacian(X, Y), bilap, rtol=5e-14, atol=1e-13)
        np.testing.assert_allclose(
            k.diagonal_bilaplacian(Y),
            bilap[[1, 0], [0, 1]],
            rtol=5e-14,
            atol=1e-13,
        )


@pytest.mark.parametrize(
    "family,divisor", [(Matern52Kernel, 3), (Matern72Kernel, 15), (Matern92Kernel, 35)]
)
def test_matern_fourth_order_coincidence_limit(family, divisor):
    k = family(gamma=1.6)
    X = np.array([[0.2, 0.6], [0.0, 0.0]])
    expected = 8 * 1.6**4 / divisor
    block = k.bilaplacian(X, X[::-1])
    assert math.isclose(block[0, 1], expected, rel_tol=2e-15)
    near = [[np.nextafter(0.2, 1.0), 0.6]]
    assert math.isclose(k.bilaplacian(X, near)[0, 0], expected, rel_tol=2e-15)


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


def test_gaussian_high_order_hermite_terms_at_coincidence():
    k = GaussianKernel(gamma=1.5)
    x = np.array([[0.5, -0.5]])
    # [t^6]exp(-gamma*t²) = -gamma³/3!, then differentiate six times.
    for i in range(7):
        result = k.partial_derivative(x, x, (6 - i, 0), (i, 0))[0, 0]
        assert math.isclose(result, (-1) ** (1 + i) * 120 * 1.5**3, rel_tol=3e-15)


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


def test_polynomial_kernel_finite_rank_on_distinct_points():
    x = np.arange(-2, 3, dtype=float).reshape(-1, 1)
    kernel = PolynomialKernel(degree=2, offset=1)
    gram = kernel.eval(x, x)
    # (1+xy)² has the three features 1, x, x² with scales 1, 2, 1.
    features = np.column_stack((np.ones(len(x)), x, x**2))
    np.testing.assert_array_equal(gram, (features * [1, 2, 1]) @ features.T)
    np.testing.assert_array_equal(kernel.diagonal(x), np.diag(gram))
    np.testing.assert_array_equal(kernel.eval_prod(x, x, [1, -4, 6, -4, 1]), np.zeros(len(x)))
    assert not kernel.is_spd_on(x)


def test_subnormal_geometry_rounds_after_accumulation():
    m = np.nextafter(0.0, 1.0)
    zeros = np.zeros((1, 100))
    X = np.full_like(zeros, m)
    np.testing.assert_array_equal(pairwise_euclidean_distance(X, zeros), [[10 * m]])
    # 100 * (2**-538)**2 is exactly 25 units of the subnormal grid.
    X.fill(2.0**-538)
    np.testing.assert_array_equal(pairwise_squared_euclidean_distance(X, zeros), [[25 * m]])
