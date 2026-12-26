import numpy as np

from grekic.utils.distances import pairwise_squared_euclidean_distance


def test_self_distances_are_exactly_zero_only_for_aligned_points():
    X = np.array([[-0.6, 0.2], [0.1, -0.4], [0.7, 0.5]])
    for Y in (X, X.copy(), X[::-1]):
        actual = pairwise_squared_euclidean_distance(X, Y)
        expected = np.sum((X[:, None, :] - Y[None, :, :]) ** 2, axis=-1)
        np.testing.assert_allclose(actual, expected, atol=1e-15, rtol=1e-14)
        if np.array_equal(X, Y):
            np.testing.assert_array_equal(actual.diagonal(), np.zeros(len(X)))
