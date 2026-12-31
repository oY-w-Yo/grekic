"""Shared input validation helpers.

Naming convention:

- ``as_*`` — convert input to a validated array of a specific type/shape.
  These accept raw (possibly list) data and return a typed ``np.ndarray``.
- ``validate_*`` — check that a scalar value satisfies its constraints.
  These accept a (possibly raw) value and return a validated Python scalar.

Internal helpers (``_``-prefixed) are used within this package only.
"""

from __future__ import annotations

from collections.abc import Sequence
from math import isfinite

import numpy as np


def _immutable_copy(array):
    """Use a bytes owner so writeability cannot be restored through ndarray.base."""
    order = "F" if array.flags.f_contiguous else "C"
    owner = array
    # Protocol 4 can restore a writable ndarray even with a bytes owner.
    # Share a buffer only if every reachable array header is read-only.
    while isinstance(owner, np.ndarray) and not owner.flags.writeable:
        owner = owner.base
    if isinstance(owner, bytes):
        return array.view()
    return np.frombuffer(array.tobytes(order=order), dtype=array.dtype).reshape(
        array.shape, order=order
    )


class _ArrayView:
    """Dataclass field returning a fresh header over immutable storage.

    The WRITEABLE flag protects elements, not the shape and dtype of the
    ndarray object. Keep those headers local to each caller. Scalars and
    callable coefficients pass through unchanged.
    """

    def __set_name__(self, owner, name):
        self.name = name

    def __get__(self, obj, owner=None):
        if obj is None:
            # Required dataclass field without a class-level default.
            raise AttributeError(self.name)
        value = vars(obj)[self.name]
        return value.view() if isinstance(value, np.ndarray) else value

    def __set__(self, obj, value):
        vars(obj)[self.name] = value


# =============================================================================
# Array converters (as_*)
# =============================================================================


def _contains_boolean(values):
    """Catch booleans before a heterogeneous Python sequence promotes to float."""
    if isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
        return any(_contains_boolean(v) for v in values)
    return isinstance(values, (bool, np.bool_)) or (
        isinstance(values, np.ndarray) and values.dtype.kind == "b"
    )


def _as_finite_float_array(values, *, name: str) -> np.ndarray:
    """Check the input type before casting so imaginary parts are never lost."""
    if type(values) is np.ndarray and values.dtype == np.float64:
        arr = values
    else:
        raw = np.asarray(values)
        if raw.dtype.kind not in "iuf" or (
            type(values) is not np.ndarray and _contains_boolean(values)
        ):
            raise ValueError(f"{name} must contain real numeric values, got {raw.dtype}.")
        arr = raw.astype(float, copy=False)
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite values.")
    return arr


def as_valid_point_matrix(X, *, name: str) -> np.ndarray:
    """Accept an empty query set but require positive ambient dimension."""
    arr = _as_finite_float_array(X, name=name)
    if arr.ndim != 2 or not arr.shape[1]:
        raise ValueError(
            f"{name} must have shape (n, d) with d >= 1; got array with shape {arr.shape}."
        )
    return arr


_as_valid_finite_point_matrix = as_valid_point_matrix


def _as_1d_finite_array(values, *, name: str) -> np.ndarray:
    """Return a one-dimensional finite real array."""
    arr = _as_finite_float_array(values, name=name)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array; got shape {arr.shape}.")
    return arr


def _as_1d_bool_array(values, *, name: str) -> np.ndarray:
    """Return ``values`` as a one-dimensional bool array."""
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array; got shape {arr.shape}.")
    if arr.dtype != np.bool_:
        raise ValueError(f"{name} must be a bool array.")
    return arr


def _as_1d_integer_array(values, *, name: str) -> np.ndarray:
    """Return ``values`` as a one-dimensional integer array."""
    # A mix of uint64 and Python integers can promote to float64. Validate
    # before coercion, while both the types and exact indices are available.
    if isinstance(values, Sequence) and not isinstance(values, (str, bytes)) and len(values):
        if not all(_is_integer(v) for v in values):
            raise ValueError(f"{name} must be a one-dimensional integer array.")
        try:
            return np.asarray(values, dtype=int)
        except OverflowError as exc:
            raise IndexError(f"{name} must fit in a signed index.") from exc
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array; got shape {arr.shape}.")
    if arr.dtype.kind not in "iu" or _contains_boolean(values):
        raise ValueError(f"{name} must be an integer array.")
    if arr.dtype.kind == "u" and arr.size and int(arr.max()) > np.iinfo(int).max:
        raise IndexError(f"{name} must fit in a signed index.")
    return arr.astype(int, copy=False)


# =============================================================================
# Scalar validators (validate_*)
# =============================================================================


def _is_integer(value):
    """NumPy treats timedelta64 as an integer, but it is a duration."""
    return type(value) is int or (
        isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.timedelta64))
    )


def _is_real_scalar(value):
    return isinstance(value, (float, np.floating)) or _is_integer(value)


def validate_nonnegative_float(value: float, *, name: str) -> float:
    """Return ``value`` as a finite float greater than or equal to zero."""
    if not _is_real_scalar(value):
        raise ValueError(f"{name} must be a real number; got {value!r}.")
    value = float(value)
    if not isfinite(value):
        raise ValueError(f"{name} must be finite; got {value!r}.")
    if value < 0.0:
        raise ValueError(f"{name} must be non-negative; got {value!r}.")
    return value


def _divide_by_scales(values, scales, *, name):
    """Divide by validated positive scales. Small nonzero subnormals are valid."""
    with np.errstate(over="ignore", under="ignore"):
        result = values / scales
    if not np.isfinite(result).all() or np.any((result == 0) & (values != 0)):
        raise FloatingPointError(f"{name} outside the nonzero float64 range during scaling.")
    return result


def validate_index_range(index: int, *, lo: int, hi: int, name: str) -> int:
    """Validate and return an integer index in ``[lo, hi)``."""
    if type(index) is not int or type(lo) is not int or type(hi) is not int:
        if not _is_integer(index):
            raise ValueError(f"{name} must be an integer; got {index!r}.")
        if not (_is_integer(lo) and _is_integer(hi)):
            raise ValueError(f"{name} requires integer bounds.")
        index = int(index)
    if index < lo or index >= hi:
        raise IndexError(f"{name} must be in [{lo}, {hi}); got {index}.")
    return index


def validate_positive_int(value: int, *, name: str) -> int:
    """Return ``value`` as an integer greater than or equal to one."""
    if not _is_integer(value):
        raise ValueError(f"{name} must be a positive integer; got {value!r}.")
    value = int(value)
    if value < 1:
        raise ValueError(f"{name} must be >= 1; got {value!r}.")
    return value


def _checked_result(value, shape, name="Kernel"):
    """Check a numerical result before slicing or broadcasting can hide invalid axes."""
    result = np.asarray(value)
    if result.shape != shape:
        raise ValueError(f"{name} returned shape {result.shape}, expected {shape}.")
    if result.dtype.kind not in "iuf" or (
        type(value) is not np.ndarray and _contains_boolean(value)
    ):
        raise ValueError(f"{name} must return real numbers.")
    result = result.astype(float, copy=False)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} returned non-finite values.")
    return result
