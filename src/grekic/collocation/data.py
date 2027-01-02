"""Ordered point blocks and the associated scalar target values."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..kernel.generalized_kernels import Operator
from ..utils.validation import (
    _as_finite_float_array,
    as_valid_point_matrix,
    check_dimension,
    check_shape,
)


@dataclass(frozen=True)
class Group:
    X: np.ndarray
    L: Operator


def _sequence(items, name):
    if (
        isinstance(items, (str, bytes))
        or not isinstance(items, (Sequence, np.ndarray))
        or (isinstance(items, np.ndarray) and items.ndim == 0)
    ):
        raise ValueError(f"{name} must be a sequence.")
    return items


def grouped_arrays(X, L, values, name):
    """Validate aligned blocks. Only L determines whether there are multiple groups."""
    if isinstance(L, Operator):
        X, L, values = (X,), (L,), (values,)
    else:
        for items, label in ((X, "X"), (L, "L"), (values, name)):
            _sequence(items, label)
    if not len(L) or len(X) != len(L) or len(values) != len(L):
        raise ValueError(
            f"X, L and {name} must have the same positive number of groups."
        )
    groups, vectors = [], []
    for i, (x, op, v) in enumerate(zip(X, L, values)):
        if not isinstance(op, Operator):
            raise TypeError(f"L[{i}] must be an Operator.")
        points = as_valid_point_matrix(x, name=f"X[{i}]")
        if not len(points):
            raise ValueError(f"Group {i} must be nonempty.")
        if groups:
            check_dimension(points, groups[0].X.shape[1], name=f"X[{i}]")
        vector = _as_finite_float_array(v, name=f"{name}[{i}]")
        check_shape(vector, (len(points),), name=f"{name}[{i}]")
        groups.append(Group(points, op._bind(*points.shape)))
        vectors.append(vector)
    return tuple(groups), tuple(vectors)


class CollocationData:
    """One flat index space, in group order and then input row order."""

    def __init__(self, X, L, y, names=None):
        self.groups, vectors = grouped_arrays(X, L, y, "y")
        self.targets = np.concatenate(vectors) if len(vectors) > 1 else vectors[0]
        self.offsets = np.cumsum([0, *map(len, vectors)])
        n = len(vectors)
        if names is None:
            self.names = tuple(range(n))
        else:
            _sequence(names, "names")
            if len(names) != n or not all(
                isinstance(s, str) and s.strip() for s in names
            ):
                raise ValueError("Supply one nonempty name per group.")
            self.names = tuple(s.strip() for s in names)
            if len(set(self.names)) != n:
                raise ValueError("Group names must be unique.")
