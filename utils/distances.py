"""Distance helpers used by kernel evaluations."""

from __future__ import annotations

import numpy as np

from .validation import as_valid_point_matrix


def pairwise_squared_euclidean_distance(X, Y) -> np.ndarray:
    """Compute pairwise squared Euclidean distances between rows of ``X`` and ``Y``.

    Parameters
    ----------
    X, Y:
        Two-dimensional arrays with shapes ``(n, d)`` and ``(m, d)``.

    Returns
    -------
    numpy.ndarray
        Squared distance matrix with shape ``(n, m)``.
    """
    X_arr = as_valid_point_matrix(X, name="X")
    Y_arr = as_valid_point_matrix(Y, name="Y")
    if X_arr.shape[1] != Y_arr.shape[1]:
        raise ValueError(
            "X and Y must have the same feature dimension; "
            f"got X.shape={X_arr.shape} and Y.shape={Y_arr.shape}."
        )
    n, m = X_arr.shape[0], Y_arr.shape[0]
    if n == 0 or m == 0:
        return np.empty((n, m), dtype=float)
    if m == 1:
        diff = X_arr - Y_arr
        return np.einsum("ij,ij->i", diff, diff)[:, None]
    if n == 1:
        diff = Y_arr - X_arr
        return np.einsum("ij,ij->i", diff, diff)[None, :]
    # Compute squared distances by the Gram identity
    #
    #   ||x_i - y_j||^2 = ||x_i||^2 + ||y_j||^2 - 2 x_i . y_j.
    #
    # This keeps the main work in the BLAS-backed matrix product X @ Y.T and
    # avoids materializing the naive broadcast tensor X[:, None, :] - Y[None, :, :],
    # which would have shape (n, m, d).
    x_sq = np.sum(X_arr * X_arr, axis=1, keepdims=True)   # (n, 1)
    y_sq = np.sum(Y_arr * Y_arr, axis=1)                   # (m,)
    # Build squared-distance matrix with one alloc then in-place ops.
    # The naive expression `x_sq + y_sq[None, :] - 2.0 * (X @ Y.T)` creates up to
    # three (n, m) temporaries.  Chaining in-place keeps the peak at one.
    dist_sq = X_arr @ Y_arr.T                                # (n, m) — single large alloc
    dist_sq *= -2.0                                          # in-place
    dist_sq += x_sq                                          # in-place broadcast
    dist_sq += y_sq                                          # in-place broadcast
    # Gram cancellation can leave positive residuals even for self-distances.
    if X_arr is Y_arr or np.array_equal(X_arr, Y_arr):
        np.fill_diagonal(dist_sq, 0.0)
    # Roundoff can make theoretically zero squared distances slightly negative.
    return np.maximum(dist_sq, 0.0, out=dist_sq)


def pairwise_euclidean_distance(X, Y) -> np.ndarray:
    """Compute pairwise Euclidean distances between rows of ``X`` and ``Y``."""
    dist_sq = pairwise_squared_euclidean_distance(X, Y)
    return np.sqrt(dist_sq, out=dist_sq)


def pairwise_distance(X, Y, metric: str = "euclidean") -> np.ndarray:
    """Compute a pairwise distance matrix.

    The first rebuilt layer intentionally supports only Euclidean distance.
    Additional metrics should be added explicitly when they are needed.
    """
    metric_key = str(metric).strip().lower()
    if metric_key == "euclidean":
        return pairwise_euclidean_distance(X, Y)
    raise ValueError(
        f"Unsupported distance metric '{metric}'. "
        "Currently supported metrics: euclidean."
    )
