"""D and E. Independent mixed derivatives and radial limits at coincidence and extreme scales."""

import math
from decimal import Decimal, localcontext
from itertools import product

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
        weight = AnalyticWeight(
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
        k = WeightedKernel(base_kernel=k, weight=weight)
    orders = [(0, 0), (1, 0), (0, 1)]
    if family is not Matern32Kernel:
        orders += [(1, 1), (2, 0), (0, 2)]
    requests = list(product(orders, repeat=2)) + [((1, 0), (0, 1))]
    actual = k.partial_derivatives(X, Y, requests)
    reference = {}
    for (alpha, beta), block in zip(requests, actual, strict=True):
        expected = np.array(
            [
                [_reference(family, 1.6, x, y, alpha, beta, weighted) for y in Y]
                for x in X
            ]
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
        assert np.all(
            np.abs(k.eval_prod(X, Y, v, chunk_size=1) - expected) <= allowance
        )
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
        k.op_eval(X, Y, Operator(gradient=a), Operator(gradient=b)),
        mixed,
        rtol=4e-14,
        atol=5e-14,
    )
    np.testing.assert_allclose(
        k.op_cross_diagonal(Y, Y, Operator(gradient=a[[1, 0]]), Operator(gradient=b)),
        mixed[[1, 0], [0, 1]],
        rtol=4e-14,
        atol=5e-14,
    )
    if family is not Matern32Kernel:
        hessian = [(2, 0), (0, 2)]
        bilap = sum(reference[i, j] for i, j in product(hessian, repeat=2))
        np.testing.assert_allclose(
            k.op_eval(X, Y, Operator(laplacian=1), Operator(laplacian=1)),
            bilap,
            rtol=5e-14,
            atol=1e-13,
        )
        np.testing.assert_allclose(
            k.op_cross_diagonal(Y, Y, Operator(laplacian=1), Operator(laplacian=1)),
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
    block = k.op_eval(X, X[::-1], Operator(laplacian=1), Operator(laplacian=1))
    assert math.isclose(block[0, 1], expected, rel_tol=2e-15)
    near = [[np.nextafter(0.2, 1.0), 0.6]]
    assert math.isclose(
        k.op_eval(X, near, Operator(laplacian=1), Operator(laplacian=1))[0, 0],
        expected,
        rel_tol=2e-15,
    )


def test_gaussian_high_order_hermite_terms_at_coincidence():
    k = GaussianKernel(gamma=1.5)
    x = np.array([[0.5, -0.5]])
    # [t^6]exp(-gamma*t²) = -gamma³/3!, then differentiate six times.
    for i in range(7):
        result = k.partial_derivative(x, x, (6 - i, 0), (i, 0))[0, 0]
        assert math.isclose(result, (-1) ** (1 + i) * 120 * 1.5**3, rel_tol=3e-15)


@pytest.mark.parametrize("p", [0, 250, 265, 270, 300, 415])
def test_fixed_gaussian_radius_preserves_hessian_sign(p):
    h, g = 2.0**p, 2.0 ** (-2 * p)
    k = GaussianKernel(gamma=g)
    x, y = np.array([[0.0]]), np.array([[h]])
    # g*h²=1. The mixed derivative has the opposite sign by translation invariance.
    for actual in (
        k.evaluate_distances_laplacian(y) / g,
        k.op_eval(x, y, Operator(laplacian=1), Operator(value=1)) / g,
        k.partial_derivative(x, y, (2,), (0,)) / g,
        -k.op_eval(x, y, Operator(gradient=y), Operator(gradient=y)),
    ):
        np.testing.assert_allclose(actual, 2 / math.e, rtol=2e-14, atol=0)


def test_gaussian_tail_has_representable_first_derivative():
    g = 1e-250
    h = math.sqrt(200 / g)
    k = GaussianKernel(gamma=g)
    x, y = np.array([[0.0]]), np.array([[h]])
    ref = 2 * g * h * math.exp(-200)
    for actual in (
        -k.evaluate_distances_gradient(y),
        np.stack(
            [
                k.op_eval(x, y, Operator(gradient=e), Operator(value=1))
                for e in np.eye(np.shape(x)[1])
            ],
            axis=-1,
        ),
        k.partial_derivative(x, y, (1,), (0,)),
    ):
        np.testing.assert_allclose(actual / ref, 1, rtol=1e-13, atol=0)


@pytest.mark.parametrize("n", [4, 5, 6])
def test_gaussian_even_derivative_at_coincidence(n):
    # The sign of the series coefficient cancels the y derivative sign.
    x = np.zeros((1, 1))
    result = GaussianKernel().partial_derivative(x, x, (n,), (n,))
    np.testing.assert_allclose(
        result, math.factorial(2 * n) / math.factorial(n), atol=0, rtol=1e-14
    )


@pytest.mark.parametrize("p", [509, 510, 511])
def test_gaussian_large_separation_keeps_unit_directional_gram(p):
    # 2 gamma v² = 1. The off-diagonal exponential dominates every
    # polynomial factor here, even when forming 2*gamma*h would overflow.
    x = np.array([[0.0], [2.0**p]])
    v = np.full_like(x, 2.0**-257)
    k = GaussianKernel(gamma=2.0**513)
    d = Operator(gradient=v)
    with np.errstate(invalid="raise", over="raise"):
        np.testing.assert_array_equal(k.op_eval(x, x, d, d), np.eye(2))
        np.testing.assert_array_equal(
            k.partial_derivative(x[:1], x[1:], (2,), (0,)), [[0.0]]
        )
        model = GreKCollocator(
            k,
            BetaGreedyPointSelectionRule(0.5),
            2,
            model_selection_rule=KeepLastModelSelectionRule(),
            retain_fit_state=True,
        ).fit(x, d, [1.0, 2.0])
        np.testing.assert_array_equal(model.evaluate(d, x).ravel(), [1.0, 2.0])


def test_scaled_radius_is_independent_of_other_queries():
    a, gamma = 1.4e308, 2.5e-308
    center = np.array([[a, a]])
    queries = np.array([[0.0, 0.0], [-a, 0.0]])
    kernel = Matern32Kernel(gamma=gamma)
    s = np.array([math.sqrt(2), math.sqrt(5)]) * (a * gamma)
    expected = (1 + s) * np.exp(-s)
    model = GreKInterpolator(kernel, BetaGreedyPointSelectionRule(0), 1).fit(
        center, [1.0]
    )
    for q in (queries[:1], queries, queries[::-1]):
        truth = expected[: len(q)] if q[0, 0] == 0 else expected[::-1]
        np.testing.assert_allclose(model.predict(q).ravel(), truth, rtol=1e-14)
        for size in (1, 2):
            np.testing.assert_allclose(
                kernel.eval_prod(q, center, [1.0], size).ravel(), truth, rtol=1e-14
            )


def test_gaussian_exp_minus_800_has_normal_derivatives():
    h, g = 2.0**-200, 800.0 * 2.0**400
    x, y = np.array([[0.0]]), np.array([[h]])
    k = GaussianKernel(gamma=g)
    assert k.eval(x, y).item() == 0
    with localcontext() as ctx:
        ctx.prec = 80
        k_exact = Decimal(-800).exp()
        for order, scale, op in [
            (1, 2 * g * h, Operator(gradient=[1])),
            (2, 3198 * g, Operator(laplacian=1)),
        ]:
            ref = float(Decimal(scale) * k_exact)
            for actual in [
                k.op_eval(x, y, op, Operator(value=1)),
                k.partial_derivative(x, y, (order,), (0,)),
            ]:
                # log(gamma) and the subtraction are both rounded near 2**9.
                np.testing.assert_allclose(actual, ref, rtol=2e-13, atol=0.0)


def test_matern_zero_order_and_mixed_rows_share_scaled_geometry():
    k = Matern32Kernel(gamma=2.0**-1022)
    x = np.array([[2.0**1023], [-(2.0**1023)]])
    ref = np.eye(2) + 5 * math.exp(-4) * np.fliplr(np.eye(2))
    value, zero = Operator(value=1), Operator(partials={(0,): 1})
    for left, right in ((value, value), (zero, zero), (value, zero)):
        np.testing.assert_allclose(
            k.op_eval(x, x, left, right), ref, atol=0, rtol=3e-15
        )
        np.testing.assert_allclose(
            k.op_cross_diagonal(x, x[::-1], left, right), ref[0, 1], atol=0, rtol=3e-15
        )
    target = np.array([1.0, 2.0])
    model = GreKCollocator(k, BetaGreedyPointSelectionRule(1), 2).fit(
        x, zero, target, preselected_indices=[0, 1]
    )
    np.testing.assert_allclose(
        ref @ model.selected_kernel_coefficients_, target, atol=0, rtol=3e-15
    )

    k = Matern32Kernel(gamma=2.5e-308)
    x = np.array([[1.4e308, 1.4e308], [0.0, 0.0]])
    z = x[1:]
    op = Operator(value=1, partials={(1, 0): [0, 1]})
    r = math.sqrt(2) * (1.4e308 * k.gamma)
    expected = np.array([(1 + r) * math.exp(-r), 1])
    expansion = KernelExpansion(k, z, [1.0], value)
    for result in (
        k.op_eval_prod(x, z, np.ones(1), op, value),
        expansion.evaluate(x, op),
        np.concatenate(
            [
                expansion.evaluate(x[i : i + 1], op.restrict(slice(i, i + 1)))
                for i in range(2)
            ]
        ),
        k.op_eval(x, z, op, value)[:, 0],
        k.op_cross_diagonal(x, np.zeros_like(x), op, value),
    ):
        np.testing.assert_allclose(result, expected, rtol=3e-15, atol=0)
