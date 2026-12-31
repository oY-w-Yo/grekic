"""Compare public operations against case-specific references."""

import numpy as np

from grekic.kernel import GeneralizedKernelEvaluator, ObservationGroup, Observations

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
            "\n".join(f"{key}: observed {x}, expected {y}" for key, (x, y) in bad.items())
        )


def _gram_paths(ev, data, gram, chunk_sizes):
    """Each product uses a coordinate vector to isolate the requested column."""
    yield "matrix", ev.assemble_matrix(data, data), gram
    yield "diagonal", ev.assemble_diagonal(data), gram.diagonal()
    for j, unit in enumerate(np.eye(len(gram))):
        yield f"column {j}", ev.assemble_column(data, j), gram[:, j]
        for rows, cols in chunk_sizes:
            value = ev.eval_prod(data, data, unit, row_chunk_size=rows, column_chunk_size=cols)
            yield f"product {j} {rows}x{cols}", value, gram[:, j]


def check_gram_paths(ev, f, x, expected):
    group = ObservationGroup(f, x)
    for name, value, ref in _gram_paths(ev, group, expected, ((1, 1), (2, 2))):
        np.testing.assert_allclose(value, ref, rtol=2e-14, atol=0.0, err_msg=name)


def check_observation_paths(kernel, f, x, gram):
    evaluator = GeneralizedKernelEvaluator(kernel)
    indices = np.arange(len(x))
    for order in (indices, indices[::-1]):
        points, obs = x[order], f.restrict(order)
        data = Observations((ObservationGroup(obs, points),))
        ref = gram[np.ix_(order, order)]
        sizes = ((1, 1), (1, 2), (2, 1), (2, 2))
        cases = {name: (v, t) for name, v, t in _gram_paths(evaluator, data, ref, sizes)}
        cases["cross"] = (evaluator.cross_diagonal(obs, obs, points), ref.diagonal())
        check_paths(cases)


def check_directional_derivatives(kernel, X, Y, A, B):
    """Compare derivatives to differences of lower-order operations at the supplied sites."""

    def first(function):
        return directional_difference(lambda x: function(x, Y), X, A)

    def second(function):
        return directional_difference(lambda y: function(X, y).T, Y, B).T

    np.testing.assert_allclose(
        kernel.directional_derivative_wrt_first(X, Y, A), first(kernel.eval), rtol=1e-7, atol=1e-8
    )
    np.testing.assert_allclose(
        kernel.directional_derivative_wrt_second(X, Y, B), second(kernel.eval), rtol=1e-7, atol=1e-8
    )
    mixed = directional_difference(
        lambda x: kernel.directional_derivative_wrt_second(x, Y, B), X, A
    )
    np.testing.assert_allclose(
        kernel.directional_second_derivative(X, Y, A, B), mixed, rtol=1e-6, atol=1e-7
    )
    np.testing.assert_allclose(
        kernel.laplacian_directional_derivative(X, Y, B),
        second(kernel.laplacian_wrt_first),
        rtol=1e-6,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        kernel.directional_derivative_laplacian(X, Y, A),
        first(kernel.laplacian_wrt_second),
        rtol=1e-6,
        atol=1e-7,
    )
    bilap = laplacian_difference(lambda x: kernel.laplacian_wrt_second(x, Y), X)
    np.testing.assert_allclose(kernel.bilaplacian(X, Y), bilap, rtol=2e-4, atol=1e-4)
