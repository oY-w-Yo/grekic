"""Translation-stable geometry of ordered pairs of points."""

from __future__ import annotations

import numpy as np

from .validation import as_valid_point_matrix

_DISTANCE_TILE_ELEMENTS = 1 << 17


def _distance_tile_rows(width):
    """Keep at least one full row, even when it exceeds the tile budget."""
    return max(1, _DISTANCE_TILE_ELEMENTS // max(1, width))


def _point_pair(X, Y):
    x = as_valid_point_matrix(X, name="X")
    y = as_valid_point_matrix(Y, name="Y")
    if x.shape[1] != y.shape[1]:
        raise ValueError(
            "X and Y must have the same feature dimension; "
            f"got X.shape={x.shape} and Y.shape={y.shape}."
        )
    return x, y


def _by_coordinate(points):
    return (
        len(points) >= 1024
        and points.shape[1] in (2, 3)
        and points.flags.c_contiguous
    )


def _squared_distance_to_point(points, point, scratch):
    """Keep the same summation order for training and single-column eval."""
    values = np.subtract(points[:, 0], point[0])
    np.square(values, out=values)
    for i in range(1, points.shape[1]):
        np.subtract(points[:, i], point[i], out=scratch)
        np.square(scratch, out=scratch)
        values += scratch
    return values


def _squared_distance(x, y):
    """Use direct differences, also for off-diagonal overlaps.

    Single-column evaluations are the greedy training hot path. For matrix
    queries, stream coordinates in row tiles rather than allocating n*m*d.
    """
    n, m = len(x), len(y)
    if m == 1 or n == 1:
        points, point = (x, y[0]) if m == 1 else (y, x[0])
        if _by_coordinate(points):
            return _squared_distance_to_point(
                points, point, np.empty(len(points))
            ).reshape(n, m)
        diff = x - y
        return np.einsum("ij,ij->i", diff, diff).reshape(n, m)
    result = np.empty((n, m))
    if not result.size:
        return result
    # Contiguous columns help strided high-dimensional inputs. Limit
    # this optional copy to the same budget as the scratch array.
    if y.size <= _DISTANCE_TILE_ELEMENTS:
        y = np.asfortranarray(y)
    rows = _distance_tile_rows(m)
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


def _scaled_difference(x, y, scale):
    """Keep close coordinates paired and allow a representable scaled difference."""
    with np.errstate(over="ignore", under="ignore"):
        delta = np.subtract(x, y)
        if scale != 1:
            overflow = np.isinf(delta)
            delta *= scale
            if overflow.any():
                np.copyto(delta, x * scale - y * scale, where=overflow)
    return delta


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
    rows = _distance_tile_rows(y.size)
    with np.errstate(over="ignore", under="ignore"):
        # Keep the two coordinates contiguous for hypot. Reuse the output
        # tile for the first difference and one scratch tile for the second.
        planar = x.shape[1] == 2 and scale == 1
        scratch = np.empty((min(len(x), rows), len(y))) if planar else None
        for start in range(0, len(x), rows):
            if planar:
                block = result[start : start + rows]
                points = x[start : start + rows]
                dy = scratch[: len(block)]
                np.subtract(points[:, 0, None], y[:, 0], out=block)
                np.subtract(points[:, 1, None], y[:, 1], out=dy)
                np.hypot(block, dy, out=block)
                continue
            points = x[start : start + rows, None, :]
            delta = _scaled_difference(points, y, scale) if scale < 1 else points - y
            multiplier = 1.0 if scale < 1 else scale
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
    with np.errstate(over="ignore", under="ignore"):
        return _squared_distance(x, y)


def pairwise_euclidean_distance(X, Y) -> np.ndarray:
    """Euclidean distances between rows of X and Y."""
    return _distance(*_point_pair(X, Y))
