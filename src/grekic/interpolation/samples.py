"""Training data for greedy kernel interpolation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import numpy as np

from ..utils.duplicates import DuplicateGroup, _report, _row_maps
from ..utils.validation import (
    _ArrayView,
    _as_1d_finite_array,
    _as_valid_finite_point_matrix,
    _immutable_copy,
    validate_positive_int,
)


@dataclass(frozen=True)
class TrainingData:
    """Validated training data for a greedy kernel solve.

    ``X_candidates`` stores the training points from which centers may be
    selected. ``y_candidates`` stores the corresponding target values.
    """

    X_candidates: np.ndarray = _ArrayView()
    y_candidates: np.ndarray = _ArrayView()
    n_training_points: int

    def __post_init__(self):
        # A retained sample must never alias the caller's mutable training arrays.
        x = _as_valid_finite_point_matrix(self.X_candidates, name="X")
        y = _as_1d_finite_array(self.y_candidates, name="y")
        if not len(x):
            raise ValueError("X must contain at least one data point.")
        if len(y) != len(x):
            raise ValueError(f"len(y) must match len(X); got len(y)={len(y)} and len(X)={len(x)}.")
        count = validate_positive_int(self.n_training_points, name="n_training_points")
        if count != len(x):
            raise ValueError(f"Expected n_training_points={len(x)}, got {count}.")
        object.__setattr__(self, "n_training_points", count)
        for key, arr in (("X_candidates", x), ("y_candidates", y)):
            owned = _immutable_copy(arr)
            object.__setattr__(self, key, owned)

    def duplicate_groups(self) -> tuple[DuplicateGroup, ...]:
        """Find identical coordinates, keeping original zero-based indices."""
        _, ids, counts = np.unique(
            self.X_candidates, axis=0, return_inverse=True, return_counts=True
        )
        ids = ids.reshape(-1)
        repeated = np.flatnonzero(counts[ids] > 1)
        rows = {}
        for i in repeated.tolist():
            rows.setdefault(ids[i], []).append(i)
        return _report(rows.values(), self.y_candidates)

    def deduplicate(self):
        """Return (data, kept indices, original-to-clean indices). Reject conflicts."""
        keep, inverse = _row_maps(self.n_training_points, self.duplicate_groups())
        data = self
        if len(keep) < self.n_training_points:
            data = TrainingData(self.X_candidates[keep], self.y_candidates[keep], len(keep))
        return data, keep, inverse

    def __reduce__(self):
        return type(self), (self.X_candidates, self.y_candidates, self.n_training_points)

    @property
    def dim(self) -> int:
        return int(self.X_candidates.shape[1])

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_training_points": self.n_training_points,
            "dim": self.dim,
        }


def build_training_data(X, y) -> TrainingData:
    """Validate and package greedy training data.

    ``X`` contains training points and ``y`` contains the corresponding target
    values. Greedy centers are selected from rows of ``X``.
    """
    try:
        n = len(X)
    except TypeError:
        # Array providers may implement __array__ without __len__.
        X = _as_valid_finite_point_matrix(X, name="X")
        n = len(X)
    return TrainingData(X, y, n)
