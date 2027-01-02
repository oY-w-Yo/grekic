"""Numerical operator inputs, row restrictions and default kernel paths."""

import pickle

import numpy as np
import pytest

from grekic.kernel import GaussianKernel, Kernel, Operator


@pytest.mark.parametrize(
    "bad", [True, np.bool_(False), [True, 1], "2", 1j, np.nan, np.inf, lambda x: x]
)
@pytest.mark.parametrize("field", ["value", "gradient", "laplacian", "partials"])
def test_operator_requires_finite_real_coefficients(field, bad):
    with pytest.raises(ValueError):
        Operator(**{field: {(1,): bad} if field == "partials" else bad})


@pytest.mark.parametrize(
    "index", [(), -1, (-1,), (1.0,), (True,), (np.uint32(0), False)]
)
def test_operator_checks_indices_at_construction(index):
    with pytest.raises(ValueError):
        Operator(partials={index: 0})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"value": [0]},
        {"gradient": [0]},
        {"gradient": [[0, 0]]},
        {"laplacian": [0]},
        {"partials": {(2,): 0}},
        {"partials": {(2, 0): [0]}},
    ],
)
def test_even_inactive_terms_must_align_with_points(kwargs):
    x = np.zeros((3, 2))
    op = Operator(**kwargs)
    with pytest.raises(ValueError):
        GaussianKernel().op_eval(x, x, op, Operator())


def test_restriction_snapshot_and_pickle_preserve_scalars_constants_and_row_order():
    w = np.arange(4.0)
    op = Operator(
        value=-3,
        gradient=[1, -4],
        laplacian=w,
        partials={(np.uint64(0), 1): -w, (0, 0): 4},
    )
    frozen = pickle.loads(pickle.dumps(op.copy()))
    w[:] = 0
    for indices in ([2, 1, 2], slice(3, 0, -1), np.array([True, False, True, False])):
        f = frozen.restrict(indices)
        assert f.value == -3 and np.isscalar(f.value)
        assert f.partials[(0, 0)] == 4 and np.isscalar(f.partials[(0, 0)])
        np.testing.assert_array_equal(f.gradient, [1, -4])
        np.testing.assert_array_equal(f.laplacian, np.arange(4.0)[indices])
        np.testing.assert_array_equal(f.partials[(0, 1)], -np.arange(4.0)[indices])


class Linear(Kernel):
    def eval(self, x, y):
        return x @ y.T


def test_default_diagonal_requests_only_the_corresponding_pairs():
    calls = []

    class Check(Linear):
        def eval(self, x, y):
            assert len(x) == len(y) == 1
            calls.append((x.item(), y.item()))
            return super().eval(x, y)

    k = Check()
    x = np.arange(1.0, 4.0)[:, None]
    a = Operator(value=[-2, 3, 4])
    b = Operator(value=[5, 6, 7])
    np.testing.assert_array_equal(k.diagonal(x), [1, 4, 9])
    np.testing.assert_array_equal(k.op_cross_diagonal(x, x[::-1], a, b), [-30, 72, 84])
    assert calls == [(1, 1), (2, 2), (3, 3), (1, 3), (2, 2), (3, 1)]


@pytest.mark.parametrize("bad", [np.ones(1), [[True]], [[np.inf]], [[1j]]])
def test_default_accessors_reject_malformed_results_before_slicing(bad):
    class Bad(Linear):
        def eval(self, x, y):
            return bad

        def op_eval(self, x, y, L, M):
            return bad

    k = Bad()
    x = np.ones((1, 1))
    v = Operator(value=1)
    for call in (
        lambda: k.diagonal(x),
        lambda: k.eval_prod(x, x, [1]),
        lambda: k.op_diagonal(x, v),
        lambda: k.op_eval_prod(x, x, [1], v, v),
    ):
        with pytest.raises(ValueError):
            call()


@pytest.mark.parametrize("operators", [False, True])
def test_default_product_tiles_a_real_request(operators):
    calls = []

    class Count(Linear):
        def eval(self, x, y):
            calls.append((len(x), len(y)))
            return super().eval(x, y)

        def op_eval(self, x, y, L, M):
            return L.value[:, None] * self.eval(x, y) * M.value

    x = np.linspace(-1, 1, 1200)[:, None]
    y = x[:1000]
    c = np.arange(len(y), dtype=float)
    k = Count()
    ref = x @ y.T
    if operators:
        f = Operator(value=x[:, 0])
        g = Operator(value=y[:, 0])
        ref = f.value[:, None] * ref * g.value
        result = k.op_eval_prod(x, y, c, f, g)
    else:
        result = k.eval_prod(x, y, c)
    assert len(calls) > 1 and sum(n * m for n, m in calls) == ref.size
    np.testing.assert_allclose(result, ref @ c, rtol=3e-13, atol=1e-10)


def test_restriction_rejects_non_indices_and_preserves_mixed_integer_order():
    f = Operator(value=[2, 3, 4])
    np.testing.assert_array_equal(f.restrict([np.uint64(2), 0]).value, [4, 2])
    for bad in ([1.0, 0.0], [True, 1], [1, "2"]):
        with pytest.raises(ValueError):
            f.restrict(bad)
    for bad in ([-1], [3]):
        with pytest.raises(IndexError):
            f.restrict(bad)


def test_single_validation_of_fallback_block(monkeypatch):
    from grekic import Kernel, Operator
    from grekic.kernel import RBFKernel

    points = np.eye(3)
    block = points @ points.T

    class Linear(Kernel):
        def eval(self, x, y):
            return block

    class Radial(RBFKernel):
        def evaluate_distances(self, r):
            return block

    finite = np.isfinite
    scans = []

    def count(value, *args, **kwargs):
        if value is block:
            scans.append(1)
        return finite(value, *args, **kwargs)

    monkeypatch.setattr(np, "isfinite", count)
    v = Operator(value=1)
    for k in (Linear(), Radial()):
        scans.clear()
        np.testing.assert_array_equal(k.op_eval(points, points, v, v), block)
        assert len(scans) == 1
