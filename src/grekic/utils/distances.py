"""Translation-stable geometry of ordered pairs of points."""

from __future__ import annotations

import numpy as np

from .validation import as_valid_point_matrix


def _point_pair(X, Y):
    x = as_valid_point_matrix(X, name="X")
    y = as_valid_point_matrix(Y, name="Y")
    if x.shape[1] != y.shape[1]:
        raise ValueError(
            "X and Y must have the same feature dimension; "
            f"got X.shape={x.shape} and Y.shape={y.shape}."
        )
    return x, y


def _check_metric(metric):
    if not isinstance(metric, str) or metric.strip().lower() != "euclidean":
        raise ValueError(
            f"Unsupported distance metric '{metric}'. Currently supported metrics: euclidean."
        )


def _squared_distance(x, y):
    """Use direct differences, also for off-diagonal overlaps.

    Single-column evaluations are the greedy training hot path. For matrix
    queries, stream coordinates in row tiles rather than allocating n*m*d.
    """
    n, m = len(x), len(y)
    with np.errstate(over="ignore", under="ignore"):
        if m == 1 or n == 1:
            diff = x - y
            return np.einsum("ij,ij->i", diff, diff).reshape(n, m)
        result = np.empty((n, m))
        if not result.size:
            return result
        # Contiguous columns help strided high-dimensional inputs. Limit
        # this optional copy to the same budget as the scratch array.
        tile = 1 << 17
        if y.size <= tile:
            y = np.asfortranarray(y)
        rows = max(1, tile // m)
        scratch = np.empty((min(n, rows), m)) if x.shape[1] > 1 else None
        for start in range(0, n, rows):
            block = result[start : start + rows]
            coords = x[start : start + rows]
            np.subtract(coords[:, 0, None], y[:, 0], out=block)
            np.square(block, out=block)
            for i in range(1, x.shape[1]):
                delta = scratch[: len(block)]
                np.subtract(coords[:, i, None], y[:, i], out=delta)
                np.square(delta, out=delta)
                block += delta
        return result


def _distance(x, y, *, scale=1.0):
    """Euclidean distances in scaled units, independent of squared range."""
    result = np.empty((len(x), len(y)))
    if not result.size:
        return result
    if scale == 0:
        result.fill(0.0)
        return result
    # Bound the workspace for coordinate differences. Scaling by the largest
    # component makes the norm homogeneous even when its square is out of range.
    rows = max(1, (1 << 17) // y.size)
    with np.errstate(over="ignore", under="ignore"):
        for start in range(0, len(x), rows):
            points = x[start : start + rows, None, :]
            delta = points - y
            multiplier = scale
            if scale < 1:
                # Shrink before taking the norm, even when each difference
                # fits but the length does not. Keep close coordinates paired.
                overflow = np.isinf(delta)
                delta *= scale
                if overflow.any():
                    np.copyto(delta, points * scale - y * scale, where=overflow)
                multiplier = 1.0
            if x.shape[1] == 1:
                norm = np.abs(delta[..., 0])
            elif x.shape[1] == 2:
                norm = np.hypot(delta[..., 0], delta[..., 1])
            else:
                largest = np.max(np.abs(delta), axis=-1)
                divisor = np.where((largest > 0) & np.isfinite(largest), largest, 1.0)
                delta /= divisor[..., None]
                norm = np.sqrt(np.einsum("...i,...i->...", delta, delta))
                multiplier = multiplier * divisor
            result[start : start + rows] = norm * multiplier
    return result


def _direction_projection(x, y, directions, *, second=False):
    """Project x-y onto row (or column) directions without subtracting dot products."""
    out = np.zeros((len(x), len(y)))
    for i in range(x.shape[1]):
        delta = x[:, i, None] - y[:, i]
        delta *= directions[:, i] if second else directions[:, i, None]
        out += delta
    return out


def pairwise_squared_euclidean_distance(X, Y) -> np.ndarray:
    """Squared distances between rows of X and Y in binary64."""
    x, y = _point_pair(X, Y)
    return _squared_distance(x, y)


def pairwise_euclidean_distance(X, Y) -> np.ndarray:
    """Euclidean distances between rows of X and Y."""
    return _distance(*_point_pair(X, Y))


def pairwise_distance(X, Y, metric: str = "euclidean") -> np.ndarray:
    """Evaluate the supported Euclidean distance metric."""
    _check_metric(metric)
    return pairwise_euclidean_distance(X, Y)
