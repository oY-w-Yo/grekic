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


def _pair_tiles(mask):
    """Bound coordinate and index temporaries even for dense coincidences."""
    if not mask.any():
        return
    row_count = max(1, (1 << 17) // mask.shape[1])
    for start in range(0, len(mask), row_count):
        rows, cols = np.nonzero(mask[start : start + row_count])
        if rows.size:
            yield rows + start, cols


def _tiny_squared(x, y, rows, cols):
    # Even (2**-1074 * 2**600)**2 is normal. Round to the requested
    # scale only after accumulating all coordinates of each tiny pair.
    squared = np.zeros(len(rows))
    for i in range(x.shape[1]):
        diff = np.ldexp(x[rows, i] - y[cols, i], 600)
        squared += diff * diff
    return squared


def _distance(x, y, *, scale=1.0):
    """Compute scale * norm(x-y), even when the squared norm exceeds range."""
    if scale == 0:
        return np.zeros((len(x), len(y)))
    result = _squared_distance(x, y)
    small = result < np.finfo(float).tiny * x.shape[1]
    large = np.isinf(result)
    with np.errstate(over="ignore", under="ignore"):
        np.sqrt(result, out=result)
        if scale != 1:
            result *= scale
        for rows, cols in _pair_tiles(small):
            norm = np.sqrt(_tiny_squared(x, y, rows, cols))
            mantissa, exponent = np.frexp(scale)
            result[rows, cols] = np.ldexp(norm * mantissa, exponent - 600)
        for rows, cols in _pair_tiles(large):
            norm = np.zeros(len(rows))
            for i in range(x.shape[1]):
                a, b = x[rows, i], y[cols, i]
                diff = a - b
                overflow = np.isinf(diff)
                diff *= scale
                if scale < 1 and overflow.any():
                    diff[overflow] = a[overflow] * scale - b[overflow] * scale
                np.hypot(norm, diff, out=norm)
            result[rows, cols] = norm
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
    result = _squared_distance(x, y)
    with np.errstate(under="ignore"):
        for rows, cols in _pair_tiles(result < np.finfo(float).tiny * x.shape[1]):
            result[rows, cols] = np.ldexp(_tiny_squared(x, y, rows, cols), -1200)
    return result


def pairwise_euclidean_distance(X, Y) -> np.ndarray:
    """Euclidean distances between rows of X and Y."""
    return _distance(*_point_pair(X, Y))


def pairwise_distance(X, Y, metric: str = "euclidean") -> np.ndarray:
    """Evaluate the supported Euclidean distance metric."""
    _check_metric(metric)
    return pairwise_euclidean_distance(X, Y)
