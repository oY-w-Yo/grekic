"""Compare public operations against case-specific references."""

import numpy as np

from grekic.kernel import Operator

from .references import directional_difference, laplacian_difference


class PathMismatch(AssertionError):
    """The operation returned a value inconsistent with its analytic reference."""


def check_paths(cases):
    """Report every inconsistent operation even when two wrong paths agree."""
    bad = {}
    for name, (value, expected) in cases.items():
        a, b = np.asarray(value), np.asarray(expected)
        if a.shape != b.shape or not np.allclose(a, b, rtol=1e-12, atol=1e-13):
            bad[name] = (a, b)
    if bad:
        raise PathMismatch(
            "\n".join(
                f"{key}: obtained {x}, expected {y}" for key, (x, y) in bad.items()
            )
        )


def _gram_paths(kernel, L, x, gram):
    yield "matrix", kernel.op_eval(x, x, L, L), gram
    yield "diagonal", kernel.op_diagonal(x, L), gram.diagonal()
    yield "cross", kernel.op_cross_diagonal(x, x, L, L), gram.diagonal()
    for j, unit in enumerate(np.eye(len(gram))):
        row = slice(j, j + 1)
        yield f"column {j}", kernel.op_eval(x, x[row], L, L.restrict(row)), gram[:, row]
        yield f"product {j}", kernel.op_eval_prod(x, x, unit, L, L), gram[:, j]


def check_gram_paths(kernel, L, x, expected):
    for name, value, ref in _gram_paths(kernel, L, x, expected):
        np.testing.assert_allclose(value, ref, rtol=2e-14, atol=0.0, err_msg=name)


def check_operator_paths(kernel, L, x, gram):
    indices = np.arange(len(x))
    for order in (indices, indices[::-1]):
        paths = _gram_paths(
            kernel, L.restrict(order), x[order], gram[np.ix_(order, order)]
        )
        check_paths({name: (v, t) for name, v, t in paths})


def check_directional_derivatives(kernel, X, Y, A, B):
    """Compare derivatives to differences of lower-order operations at the supplied sites."""

    def first(function):
        return directional_difference(lambda x: function(x, Y), X, A)

    def second(function):
        return directional_difference(lambda y: function(X, y).T, Y, B).T

    value = Operator(value=1)
    lap = Operator(laplacian=1)
    a, b = Operator(gradient=A), Operator(gradient=B)
    for left, right, ref, rtol, atol in (
        (a, value, first(kernel.eval), 1e-7, 1e-8),
        (value, b, second(kernel.eval), 1e-7, 1e-8),
        (a, b, first(lambda x, y: kernel.op_eval(x, y, value, b)), 1e-6, 1e-7),
        (lap, b, second(lambda x, y: kernel.op_eval(x, y, lap, value)), 1e-6, 1e-7),
        (a, lap, first(lambda x, y: kernel.op_eval(x, y, value, lap)), 1e-6, 1e-7),
        (
            lap,
            lap,
            laplacian_difference(lambda x: kernel.op_eval(x, Y, value, lap), X),
            2e-4,
            1e-4,
        ),
    ):
        np.testing.assert_allclose(
            kernel.op_eval(X, Y, left, right), ref, rtol=rtol, atol=atol
        )
