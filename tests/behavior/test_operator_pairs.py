"""D. Ordered pairs, signed derivatives, binding and custom operators."""

import numpy as np
import pytest
from numpy.polynomial import Polynomial

from grekic import BetaGreedyPointSelectionRule, GreKCollocator
from grekic.kernel import (
    GaussianKernel,
    Kernel,
    Matern32Kernel,
    Matern52Kernel,
    Matern72Kernel,
    Matern92Kernel,
    Operator,
    WeightedKernel,
)

from ..kernels import AnalyticWeight


def _assert_close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-13)


def _gaussian_2d_derivative(z, alpha, beta):
    # Derivatives of exp(-z**2) in each dimension, through fourth order.
    h = [
        np.ones_like(z),
        -2 * z,
        4 * z**2 - 2,
        12 * z - 8 * z**3,
        16 * z**4 - 48 * z**2 + 12,
    ]
    i, j = np.add(alpha, beta)
    return (-1) ** sum(beta) * h[i][0] * h[j][1] * np.exp(-z @ z)


def _primitive_examples(directions):
    return [
        (Operator(value=1), lambda i: [((0, 0), 1.0)]),
        (Operator(partials={(1, 1): 1}), lambda i: [((1, 1), 1.0)]),
        (Operator(laplacian=1), lambda i: [((2, 0), 1.0), ((0, 2), 1.0)]),
        (
            Operator(gradient=directions),
            lambda i: [((1, 0), directions[i, 0]), ((0, 1), directions[i, 1])],
        ),
    ]


def test_all_directed_pairs_include_signed_mixed_derivatives_and_aligned_cross_terms():
    X = np.array([[0.0, 0.0], [1.0, -1.0], [0.125, 0.5]])
    Y = X[[1, 2]]
    directions = np.array([[1.0, -2.0], [0.0, 0.5], [2.0, 1.0]])
    G = GaussianKernel(gamma=1.0)
    for f, left in _primitive_examples(directions):
        for g, right in _primitive_examples(-directions):
            ref = np.array(
                [
                    [
                        sum(
                            a * b * _gaussian_2d_derivative(x - y, alpha, beta)
                            for alpha, a in left(i)
                            for beta, b in right(j)
                        )
                        for j, y in enumerate(X)
                    ]
                    for i, x in enumerate(X)
                ]
            )
            g_sub = g.restrict([1, 2])
            _assert_close(G.op_eval(X, Y, f, g_sub), ref[:, 1:])
            _assert_close(G.op_eval(Y, X, g_sub, f), ref[:, 1:].T)
            _assert_close(G.op_cross_diagonal(X, X, f, g), np.diag(ref))


_PROFILES = {
    GaussianKernel: [1],
    Matern52Kernel: [1, 1, 1 / 3],
    Matern72Kernel: [1, 1, 2 / 5, 1 / 15],
    Matern92Kernel: [1, 1, 3 / 7, 2 / 21, 1 / 105],
}


def _reference_gram(family, gamma, weighted):
    """Apply 1D operators directly to derivatives of polynomial times exponential."""
    x = np.array([0.0, 0.25, 0.5, 1.0, 0.5, 0.0, 0.75])
    a = np.repeat([1.5, -0.5], [4, 3])
    b = np.array([2.0, -1.0, 0.5, 3.0, -1.0, 2.0, 1.5])
    c = np.repeat([-0.5, 0.0], [4, 3])
    if weighted:
        w, dw = x * (1 - x), 1 - 2 * x
        a, b, c = a * w + b * dw - 2 * c, b * w + 2 * c * dw, c * w
    diff = x[:, None] - x
    scale = np.sqrt(gamma) if family is GaussianKernel else gamma
    t = scale * np.abs(diff)
    p = Polynomial(_PROFILES[family])
    exponent = Polynomial([0, 0, -1] if family is GaussianKernel else [0, -1])
    q = []
    for order in range(5):
        parity = np.sign(diff) if order % 2 else 1
        q.append(scale**order * parity * p(t) * np.exp(exponent(t)))
        p = p.deriv() + p * exponent.deriv()
    return sum(
        (-1) ** j * u[:, None] * v * q[i + j]
        for i, u in enumerate((a, b, c))
        for j, v in enumerate((a, b, c))
    )


@pytest.mark.parametrize("family", _PROFILES)
@pytest.mark.parametrize("gamma", [0.0, 1.5])
@pytest.mark.parametrize("weighted", [False, True])
def test_ordered_operators_against_product_rule(family, gamma, weighted):
    kernel = family(gamma=gamma)
    if weighted:
        w = AnalyticWeight(
            dimension=1,
            derivatives={
                (0,): lambda X: X[:, 0] * (1 - X[:, 0]),
                (1,): lambda X: 1 - 2 * X[:, 0],
                (2,): lambda X: np.full(len(X), -2.0),
            },
        )
        kernel = WeightedKernel(base_kernel=kernel, weight=w)
    x = np.array([0.0, 0.25, 0.5, 1.0, 0.5, 0.0, 0.75])[:, None]
    op = Operator(
        value=np.repeat([1.5, -0.5], [4, 3]),
        gradient=np.array([2.0, -1.0, 0.5, 3.0, -1.0, 2.0, 1.5])[:, None],
        laplacian=np.repeat([-0.5, 0.0], [4, 3]),
    )
    ref = _reference_gram(family, gamma, weighted)
    _assert_close(kernel.op_eval(x, x, op, op), ref)
    _assert_close(kernel.op_diagonal(x, op), np.diag(ref))
    for i in range(len(ref)):
        _assert_close(kernel.op_eval(x, x[[i]], op, op.restrict([i]))[:, 0], ref[:, i])
    perm, cols = [0, 4, 1, 5, 2, 6, 3], [6, 5, 1, 2]
    rows = op.restrict(perm)
    v = np.array([0.5, -2.0, 0.25, 1.0])
    _assert_close(kernel.op_eval(x[perm], x[perm], rows, rows), ref[np.ix_(perm, perm)])
    _assert_close(
        kernel.op_cross_diagonal(x[perm], x, rows, op), ref[perm, np.arange(len(x))]
    )
    _assert_close(kernel.op_diagonal(x[perm], rows), np.diag(ref)[perm])
    _assert_close(
        kernel.op_eval_prod(x[perm], x[cols], v, rows, op.restrict(cols)),
        ref[np.ix_(perm, cols)] @ v,
    )


def test_variable_coefficients_scale_each_axis_without_differentiating_coefficients():
    X = np.array([[-1.0], [0.5], [2.0]])
    x = X[:, 0]
    f = Operator(value=1 + x, partials={(1,): x})
    # For L = (1+x)I + xD, L_x L_y exp(-(x-y)^2) has four signed terms.
    a, b, z = (1 + x)[:, None], x[:, None], x[:, None] - x
    ref = (a * a.T + 2 * z * (a * b.T - b * a.T) + (2 - 4 * z * z) * b * b.T) * np.exp(
        -z * z
    )
    G = GaussianKernel(gamma=1.0)

    _assert_close(G.op_eval(X, X, f, f), ref)
    _assert_close(G.op_diagonal(X, f), ref.diagonal())
    _assert_close(G.op_eval_prod(X, X, x, f, f), ref @ x)


def test_matern32_collocation_and_group_admissibility(monkeypatch):
    x = np.array([[-1.0], [0.0], [0.5]])
    t = x[:, 0]
    k = Matern32Kernel(gamma=2)
    rule = BetaGreedyPointSelectionRule(1)
    for op in (Operator(partials={(1,): 1}), Operator(gradient=[[1.0]])):
        solver = GreKCollocator(k, rule, 1).fit([[0.0]], op, [3.0])
        expected = 3 * t * np.exp(-2 * np.abs(t))
        _assert_close(solver.predict(x), expected)
        _assert_close(solver.evaluate(Operator(partials={(0,): 1}), x), expected)
        _assert_close(
            solver.evaluate(Operator(partials={(1,): 1}), x),
            3 * (1 - 2 * np.abs(t)) * np.exp(-2 * np.abs(t)),
        )

    def forbidden(*args):
        pytest.fail("assembly started before checking all groups")

    monkeypatch.setattr(Matern32Kernel, "op_diagonal", forbidden)
    monkeypatch.setattr(Matern32Kernel, "op_eval", forbidden)
    with pytest.raises(ValueError, match="order"):
        GreKCollocator(k, rule, 1).fit(
            [x[:1], x[1:2]], [Operator(value=1), Operator(laplacian=1)], [[1.0], [2.0]]
        )


def test_same_row_pairings_need_less_regularity_than_full_block():
    k = Matern32Kernel()
    x = np.zeros((2, 1))
    first = Operator(laplacian=[1, 0], value=[0, 1])
    second = first.restrict([1, 0])
    _assert_close(k.op_cross_diagonal(x, x, first, second), [-1.0, -1.0])
    with pytest.raises(ValueError, match="order"):
        k.op_eval(x, x, first, second)


def test_fit_without_point_prediction_formula_preserves_model():
    class DerivativesOnly(Kernel):
        def eval(self, x, y):
            return np.exp(-((x - y.T) ** 2))

        def partial_derivative(self, x, y, alpha, beta):
            if alpha == beta == (1,):
                return (2 - 4 * (x - y.T) ** 2) * self.eval(x, y)
            return super().partial_derivative(x, y, alpha, beta)

    x = np.array([[-0.75], [0.25], [1.0]])
    op = Operator(gradient=[1])
    y = [3.0, 1.0, -2.0]
    s = GreKCollocator(DerivativesOnly(), BetaGreedyPointSelectionRule(1), 3).fit(
        x, op, y
    )
    _assert_close(s.evaluate(op, x), y)
    with pytest.raises(NotImplementedError):
        s.predict(x)
    _assert_close(s.evaluate(op, x), y)


@pytest.mark.parametrize("tile_size", [1, 2])
def test_direct_product_overflow_fails_before_returning_to_the_solver(
    monkeypatch, tile_size
):
    from grekic.kernel import generalized_kernels

    monkeypatch.setattr(generalized_kernels, "_PRODUCT_ELEMENTS", tile_size)

    class Ones(Kernel):
        def eval(self, x, y):
            return np.ones((len(x), len(y)))

    x, y = np.zeros((1, 1)), np.zeros((2, 1))
    v, big = Operator(value=1), Operator(value=1e200)
    c = np.array([1e308, 1e308])
    with np.errstate(all="ignore"):
        for k in (Ones(), GaussianKernel()):
            with pytest.raises(FloatingPointError):
                k.op_eval(x, y, big, big)
            with pytest.raises(FloatingPointError):
                k.eval_prod(x, y, c)
            with pytest.raises(FloatingPointError):
                k.op_eval_prod(x, y, c, v, v)
