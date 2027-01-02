"""D. Ordered direct formulas, coordinate expansion, and failure boundaries."""

import numpy as np
import pytest

from grekic.kernel import (
    DerivativeUnavailableError,
    GaussianKernel,
    Kernel,
    Matern32Kernel,
    Matern52Kernel,
    Matern72Kernel,
    Matern92Kernel,
    Operator,
    WeightedKernel,
)


class Linear(Kernel):
    def eval(self, x, y):
        return x @ y.T


def test_only_current_hook_or_mixed_partial_supplies_direction_pair():
    class Direct(Linear):
        def op_eval_direct(self, x, y, L, M):
            return (
                np.broadcast_to(L.gradient, x.shape)
                @ np.broadcast_to(M.gradient, y.shape).T
            )

    class Partial(Linear):
        def partial_derivative(self, x, y, alpha, beta):
            assert alpha == beta == (1,)
            return np.ones((len(x), len(y)))

    class Legacy(Linear):
        def directional_second_derivative(self, *args):
            pytest.fail("A retired method was implicitly invoked.")

    x = np.ones((1, 1))
    a, b = Operator(gradient=[2]), Operator(gradient=[3])
    for kernel in (Direct(), Partial()):
        np.testing.assert_array_equal(kernel.op_eval(x, x, a, b), [[6.0]])
    with pytest.raises(NotImplementedError):
        Legacy().op_eval(x, x, a, b)


def test_all_nine_signed_direct_contributions_include_both_coefficients():
    calls = []

    class Quadratic(Kernel):
        def eval(self, x, y):
            return x**2 @ (y**2).T

        def op_eval_direct(self, x, y, L, M):
            def action(op, x):
                assert not op.partials
                assert (
                    sum(a is not None for a in (op.value, op.gradient, op.laplacian))
                    == 1
                )
                if op.gradient is not None:
                    return 1, 2 * x * op.gradient
                if op.laplacian is not None:
                    return 2, np.broadcast_to(2 * op.laplacian, (len(x),))[:, None]
                return 0, x**2 * np.broadcast_to(op.value, (len(x),))[:, None]

            i, u = action(L, x)
            j, v = action(M, y)
            calls.append((i, j))
            return u @ v.T

    x = np.array([[-1.0], [2.0], [3.0]])
    y = x[::-1][:2]
    L = Operator(value=3, gradient=[-4], laplacian=[1, -2, 3])
    M = Operator(value=[5, -2], gradient=[[4], [-3]], laplacian=-2)
    u = 3 * x**2 - 8 * x + np.array([[2], [-4], [6]])
    v = np.array([[5], [-2]]) * y**2 + np.array([[8], [-6]]) * y - 4
    np.testing.assert_array_equal(Quadratic().op_eval(x, y, L, M), u @ v.T)
    assert sorted(calls) == list(np.ndindex(3, 3))


def test_unimplemented_pair_expands_both_sides_without_reversing():
    seen = []

    class Hybrid(Linear):
        def op_eval_direct(self, x, y, L, M):
            assert M.gradient is not None
            if L.value is not None:
                return L.value * x @ np.broadcast_to(M.gradient, y.shape).T
            raise NotImplementedError

        def partial_derivative(self, x, y, a, b):
            seen.append((a, b))
            assert sum(a) == 2 and sum(b) == 1
            return np.zeros((len(x), len(y)))

    x = np.ones((1, 2))
    g = Operator(gradient=[2, 3])
    h = Hybrid()
    result = h.op_eval(x, x, Operator(value=-2, laplacian=3), g)
    assert result.item() == -10
    assert len(seen) == 4
    assert set(seen) == {(a, b) for a in [(2, 0), (0, 2)] for b in [(1, 0), (0, 1)]}
    seen.clear()
    h.op_eval(x, x, Operator(partials={(2, 0): 1, (0, 2): 1}), g)
    assert len(seen) == 4


def test_custom_cancellation_does_not_invent_a_missing_formula():
    calls = []

    class Direct(Linear):
        def op_eval_direct(self, x, y, L, M):
            calls.append(L)
            return np.zeros((len(x), len(y)))

    x = np.ones((1, 1))
    with pytest.raises(NotImplementedError):
        Direct().op_eval(
            x, x, Operator(laplacian=1, partials={(2,): -1}), Operator(value=1)
        )
    assert len(calls) == 1 and calls[0].laplacian == 1


@pytest.mark.parametrize("missing", [None, (1, 0), (0, 1)])
@pytest.mark.parametrize("ordinary", [False, True])
def test_missing_partial_never_returns_a_partial_sum(missing, ordinary):
    seen = []

    class Sparse(Linear):
        def partial_derivative(self, x, y, a, b):
            seen.append(a)
            if a == missing:
                raise NotImplementedError("missing")
            if ordinary and missing:
                raise ArithmeticError("visited")
            return np.ones((len(x), len(y)))

    x = np.ones((1, 2))

    def request():
        return Sparse().op_eval(x, x, Operator(gradient=[1, 1]), Operator(value=1))

    if not missing:
        assert request().item() == 2
    else:
        with pytest.raises((ArithmeticError, NotImplementedError)) as caught:
            request()
        assert isinstance(caught.value, NotImplementedError) == (seen[-1] == missing)


@pytest.mark.parametrize(
    "bad",
    [
        np.ones(1),
        [[True]],
        [[np.inf]],
        [[1j]],
        ArithmeticError("bad"),
        DerivativeUnavailableError("missing weight"),
    ],
)
def test_only_ordinary_not_implemented_allows_fallback(bad):
    class Broken(Linear):
        def op_eval_direct(self, x, y, L, M):
            if isinstance(bad, Exception):
                raise bad
            return bad

    x = np.ones((1, 1))
    v = Operator(value=1)
    with pytest.raises(type(bad) if isinstance(bad, Exception) else ValueError):
        Broken().op_eval(x, x, v, v)


@pytest.mark.parametrize("order", [2**62, 2**63, 2**70])
def test_mixed_orders_cannot_wrap(order):
    x = np.ones((1, 1))
    op = Operator(partials={(order,): 1})
    k = Matern32Kernel()
    for call in (lambda: k.op_eval(x, x, op, op), lambda: k.op_diagonal(x, op)):
        with pytest.raises(ValueError, match=str(order * 2)):
            call()


@pytest.mark.parametrize(
    "family,k",
    [
        (Matern32Kernel, 1),
        (Matern52Kernel, 2),
        (Matern72Kernel, 3),
        (Matern92Kernel, 4),
    ],
)
def test_symmetric_training_and_mixed_partial_limits(family, k):
    x = np.ones((1, 1))
    kernel = family()
    assert kernel.max_collocation_order == k
    assert (
        family(gamma=0).max_collocation_order
        == GaussianKernel().max_collocation_order
        == np.inf
    )
    assert Linear().max_collocation_order is None
    f = Operator(partials={(k,): 1})
    kernel.check_collocation_order(x, f)
    with pytest.raises(ValueError):
        kernel.check_collocation_order(x, Operator(partials={(k + 1,): 1}))
    if k > 2:
        with pytest.raises(NotImplementedError):
            kernel.op_diagonal(x, f)
    else:
        assert kernel.op_diagonal(x, f)[0] > 0
    with pytest.raises(ValueError):
        kernel.partial_derivative(x, x, (k + 1,), (k,))
    np.testing.assert_array_equal(
        family(gamma=0).partial_derivative(x, x, (8,), (8,)), [[0.0]]
    )


def test_directional_order_and_weight_zero():
    x = np.zeros((1, 1))
    k = Matern32Kernel()
    lap = Operator(laplacian=1)
    value = Operator(value=1)
    np.testing.assert_array_equal(k.op_eval(x, x, lap, value), [[-1]])
    with pytest.raises(ValueError):
        k.op_eval(x, x, lap, lap)

    def weight(x, a):
        return np.full(len(x), float(a == (1,)))

    w = WeightedKernel(base_kernel=k, weight=weight)
    assert w.max_collocation_order == 1
    with pytest.raises(ValueError):
        w.check_collocation_order(x, lap)
    np.testing.assert_array_equal(w.op_diagonal(x, lap), [4.0])


def test_matern_batch_preserves_order_and_repeats():
    x = np.zeros((1, 1))
    y = np.ones((1, 1))
    requests = [((a,), (b,)) for a, b in [(1, 0), (0, 0), (1, 0), (0, 1)]]
    result = list(Matern32Kernel().partial_derivatives(x, y, requests))
    np.testing.assert_allclose(
        np.ravel(result), np.array([1, 2, 1, -1]) / np.e, rtol=2e-15, atol=0
    )
