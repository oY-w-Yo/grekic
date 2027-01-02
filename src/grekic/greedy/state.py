"""Incremental Newton basis construction and prefix operations."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..utils.validation import (
    _as_1d_finite_array,
    _checked_result,
    _is_integer,
    validate_index_range,
    validate_positive_int,
)


def _prefix_index(value, upper, *, name):
    if not _is_integer(value) or not 0 <= int(value) <= upper:
        raise ValueError(f"{name} must be an integer in [0, {upper}]; got {value!r}.")
    return int(value)


@dataclass
class GreedyState:
    """Workspace for one fixed problem. Only the first n_selected columns are active.

    For standalone use, call from_initial_data and optionally update once per
    preselected index. run_greedy_process can then extend the same state.
    """

    initial_power_candidates_sq: np.ndarray
    power_candidates_sq: np.ndarray
    initial_residual: np.ndarray
    residual: np.ndarray
    basis_values: np.ndarray
    selected_candidate_indices: np.ndarray
    newton_coefficients: np.ndarray
    newton_normalizers: np.ndarray
    selected_mask: np.ndarray
    n_selected: int = 0

    @classmethod
    def from_initial_data(
        cls, *, targets, initial_power_candidates_sq, max_centers: int
    ):
        """Create an independent mutable state for a given diagonal and targets."""
        y = _as_1d_finite_array(targets, name="targets")
        diagonal = _as_1d_finite_array(
            initial_power_candidates_sq, name="initial_power_candidates_sq"
        )
        capacity = validate_positive_int(max_centers, name="max_centers")
        if not y.size or y.shape != diagonal.shape:
            raise ValueError(
                "targets and initial_power_candidates_sq must match and be nonempty."
            )
        if np.any(diagonal < 0):
            raise ValueError("initial_power_candidates_sq must be nonnegative.")
        return cls._workspace(y.copy(), diagonal.copy(), capacity)

    @classmethod
    def _workspace(cls, targets, diagonal, capacity):
        """Borrow initial data already validated by the caller."""
        n = len(targets)
        return cls(
            initial_power_candidates_sq=diagonal,
            power_candidates_sq=diagonal.copy(),
            initial_residual=targets,
            residual=targets.copy(),
            basis_values=np.empty((n, capacity), order="F"),
            selected_candidate_indices=np.empty(capacity, dtype=int),
            newton_coefficients=np.empty(capacity),
            newton_normalizers=np.empty(capacity),
            selected_mask=np.zeros(n, dtype=bool),
        )

    _readonly_state = False
    _n_initial = 0

    def __setattr__(self, name, value):
        if self._readonly_state:
            raise AttributeError("Retained states are read-only.")
        object.__setattr__(self, name, value)

    def __delattr__(self, name):
        if self._readonly_state:
            raise AttributeError("Retained states are read-only.")
        object.__delattr__(self, name)

    def __setstate__(self, values):
        self.__dict__.update(values)
        if self._readonly_state:
            self._freeze(self._n_initial)

    def _freeze(self, n_initial):
        for name, value in vars(self).items():
            if isinstance(value, np.ndarray):
                value.flags.writeable = False
                object.__setattr__(self, name, value.view())
        object.__setattr__(self, "_n_initial", n_initial)
        object.__setattr__(self, "_readonly_state", True)
        return self

    def update(self, idx: int, raw_column) -> float:
        """Append a prescribed candidate from its original Gram column."""
        if self._readonly_state:
            raise TypeError("Retained states are read-only.")
        if self.n_selected == self.basis_values.shape[1]:
            raise ValueError("Cannot update state because it is already full.")
        idx = validate_index_range(idx, lo=0, hi=len(self.residual), name="idx")
        p = math.sqrt(self.power_candidates_sq[idx])
        if not p:
            raise ValueError(f"Nonpositive power at index {idx}.")
        raw = _checked_result(raw_column, self.residual.shape, "column")
        coeff = self._extend(idx, p, raw)
        if coeff is None:
            raise ValueError(f"Nonpositive Newton diagonal at index {idx}.")
        return coeff

    def _extend(self, idx, normalizer, raw):
        """Orthogonalize in the next free column, returning None for a bad diagonal."""
        k = self.n_selected
        B = self.basis_values
        b = B[:, k]
        with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
            if k:
                np.matmul(B[:, :k], B[idx, :k], out=b)
                np.subtract(raw, b, out=b)
            else:
                b[:] = raw
            b /= normalizer
            if not np.isfinite(b).all():
                raise ValueError(f"Non-finite Newton column at index {idx}.")
            if b[idx] <= 0:
                return None

            # A nonzero residual can legitimately round to zero in this division.
            coeff = float(self.residual[idx] / normalizer)
            self.residual -= coeff * b
            q = self.power_candidates_sq
            q -= b * b
            np.maximum(q, 0.0, out=q)
            q[idx] = 0.0

        self.selected_candidate_indices[k] = idx
        self.selected_mask[idx] = True
        self.newton_coefficients[k] = coeff
        self.newton_normalizers[k] = normalizer
        self.n_selected += 1
        return coeff

    def _reconstruct(self, k):
        # Replay the subtractions. A full dot product can overflow despite
        # finite intermediate residuals along the original path.
        residual = self.initial_residual.copy()
        q = self.initial_power_candidates_sq.copy()
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            for i in range(k):
                b = self.basis_values[:, i]
                residual -= self.newton_coefficients[i] * b
                q -= b * b
                np.maximum(q, 0.0, out=q)
        q[self.selected_candidate_indices[:k]] = 0.0
        return residual, q

    def at_iteration(self, t: int) -> GreedyState:
        """Return a read-only prefix after t extensions of the initial model."""
        step = _prefix_index(t, self.n_selected - self._n_initial, name="iteration")
        return self.slice_prefix(self._n_initial + step)

    def slice_prefix(self, n_selected: int) -> GreedyState:
        """Return a read-only snapshot indexed by cumulative expansion size."""
        k = _prefix_index(n_selected, self.n_selected, name="n_selected")
        return self._prefix(k, min(k, self._n_initial))

    def _prefix(self, k, n_initial, *, consume=False):
        """Snapshot a prefix. A private fit may hand over its whole basis."""
        idx = self.selected_candidate_indices[:k].copy()
        mask = np.zeros_like(self.selected_mask)
        mask[idx] = True
        basis = self.basis_values[:, :k]
        if consume and self.basis_values.shape[1] == k:
            basis = self.basis_values
        elif not self._readonly_state:
            basis = basis.copy(order="F")
        if k == self.n_selected:
            residual, q = self.residual.copy(), self.power_candidates_sq.copy()
        else:
            residual, q = self._reconstruct(k)
        return GreedyState(
            initial_power_candidates_sq=self.initial_power_candidates_sq.copy(),
            power_candidates_sq=q,
            initial_residual=self.initial_residual.copy(),
            residual=residual,
            basis_values=basis,
            selected_candidate_indices=idx,
            newton_coefficients=self.newton_coefficients[:k].copy(),
            newton_normalizers=self.newton_normalizers[:k].copy(),
            selected_mask=mask,
            n_selected=k,
        )._freeze(n_initial)

    def kernel_coefficients(self, n_selected: int | None = None) -> np.ndarray:
        """Solve L.T @ c = a with the actual triangular diagonal of the prefix."""
        k = (
            self.n_selected
            if n_selected is None
            else _prefix_index(n_selected, self.n_selected, name="n_selected")
        )
        indices = self.selected_candidate_indices[:k]
        lower = self.basis_values[indices, :k]
        c = np.empty(k, dtype=float)
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            for i in range(k - 1, -1, -1):
                diag = float(lower[i, i])
                if not math.isfinite(diag) or diag <= 0:
                    raise ValueError(
                        f"Invalid triangular diagonal at index {indices[i]}: {diag!r}."
                    )
                rhs = float(self.newton_coefficients[i])
                if i + 1 < k:
                    rhs -= float(lower[i + 1 :, i] @ c[i + 1 :])
                value = rhs / diag
                if not math.isfinite(value) or (value == 0 and rhs != 0):
                    raise FloatingPointError(
                        f"Back substitution at index {indices[i]} produced a non-finite "
                        "coefficient or underflow to zero."
                    )
                c[i] = value
        return c
