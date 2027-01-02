import math
from fractions import Fraction

import numpy as np
import pytest

from grekic.kernel import (
    GaussianKernel,
    Matern32Kernel,
    Matern92Kernel,
    Operator,
)
from grekic.utils import pairwise_euclidean_distance
from grekic.utils.distances import (
    _direction_projection,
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
        assert (
            (1 - eta(d + 3)) ** 2 * ref
            <= f(distance[i, j]) ** 2
            <= (1 + eta(d + 3)) ** 2 * ref
        )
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
    actual = GaussianKernel().op_eval(x, y, Operator(gradient=a), Operator(value=1))
    assert math.isclose(actual[0, 1], 2.0**-26 * math.exp(-2.0), rel_tol=1e-15)


@pytest.mark.parametrize("scale", [2.0**-540, 2.0**540])
def test_representable_distance_and_matern_value_despite_squared_range(scale):
    x, y = [[0.0]], [[scale]]
    assert pairwise_euclidean_distance(x, y)[0, 0] == scale
    assert pairwise_squared_euclidean_distance(x, y)[0, 0] == (
        0.0 if scale < 1 else math.inf
    )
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
    mixed = k.op_eval(x, y, Operator(value=2), Operator(value=1))
    assert math.isclose(mixed[0, 0], 2 * expected, rel_tol=8e-16)
    assert math.isclose(
        k.partial_derivative(x, y, (0,), (0,))[0, 0], expected, rel_tol=8e-16
    )


def test_norm_and_direct_squares_near_the_range_boundary():
    m = np.nextafter(0.0, 1.0)
    zeros = np.zeros((1, 100))
    X = np.full_like(zeros, m)
    np.testing.assert_array_equal(pairwise_euclidean_distance(X, zeros), [[10 * m]])
    # Each individual square is one unit of the subnormal grid.
    X.fill(2.0**-537)
    np.testing.assert_array_equal(
        pairwise_squared_euclidean_distance(X, zeros), [[100 * m]]
    )
    # The norm is still representable when individual squares round to zero.
    X.fill(2.0**-538)
    np.testing.assert_array_equal(
        pairwise_euclidean_distance(X, zeros), [[10 * 2.0**-538]]
    )


def test_self_distances_are_exactly_zero_only_for_aligned_points():
    X = np.array([[-0.6, 0.2], [0.1, -0.4], [0.7, 0.5]])
    for Y in (X, X.copy(), X[::-1]):
        actual = pairwise_squared_euclidean_distance(X, Y)
        expected = np.sum((X[:, None, :] - Y[None, :, :]) ** 2, axis=-1)
        np.testing.assert_allclose(actual, expected, atol=1e-15, rtol=1e-14)
        np.testing.assert_array_equal(actual[expected == 0], 0.0)
        assert np.all(actual[expected > 0] > 0.0)


def test_pairwise_euclidean_distance_shape_and_values():
    X = np.array([[0.0, 0.0], [3.0, 4.0]])
    Y = np.array([[0.0, 0.0], [1.0, 0.0], [3.0, 0.0]])

    D = pairwise_euclidean_distance(X, Y)

    expected = np.array(
        [
            [0.0, 1.0, 3.0],
            [5.0, np.sqrt(20.0), 4.0],
        ]
    )
    assert D.shape == (2, 3)
    np.testing.assert_allclose(D, expected)


def test_planar_distances_across_tiles_with_strided_points():
    # The last tile is shorter. A 3-4-5 triangle gives exact distances
    # independently of the ordering and strides of both point arrays.
    i = np.arange(523.0)[::-1]
    j = np.arange(514.0)[::2]
    x = np.column_stack((4 * i, 3 * i))[:, ::-1]
    y = np.asfortranarray(np.column_stack((3 * j, 4 * j)))
    distances = pairwise_euclidean_distance(x, y)
    np.testing.assert_array_equal(distances, 5 * np.abs(i[:, None] - j))
