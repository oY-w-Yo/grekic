"""Multi-index arithmetic for differential operators and the Leibniz rule."""

from __future__ import annotations

from itertools import product
from math import comb

import numpy as np

from ..utils.validation import _is_integer, validate_positive_int

MultiIndex = tuple[int, ...]


def _axis(d, i, order=1):
    return (0,) * i + (order,) + (0,) * (d - i - 1)


class DerivativeUnavailableError(NotImplementedError):
    """Raised when a leaf function does not provide a requested derivative."""


def validate_multi_index(
    multi_index,
    *,
    dimension: int | None = None,
    name: str = "multi_index",
) -> MultiIndex:
    """Return a validated tuple of nonnegative derivative orders."""
    try:
        values = tuple(multi_index)
    except TypeError as exc:
        raise ValueError(
            f"{name} must be an iterable of nonnegative integers."
        ) from exc
    if dimension is not None:
        dimension = validate_positive_int(dimension, name="dimension")
    if dimension is not None and len(values) != dimension:
        raise ValueError(f"{name} must have length {dimension}; got {len(values)}.")
    if not values:
        raise ValueError(f"{name} must contain at least one derivative order.")
    result = []
    for value in values:
        if not _is_integer(value):
            if isinstance(value, (bool, np.bool_)):
                raise ValueError(f"{name} must contain integers, not booleans.")
            raise ValueError(f"{name} must contain only integers.")
        if value < 0:
            raise ValueError(f"{name} must contain only nonnegative orders.")
        result.append(int(value))
    return tuple(result)


def sub_multi_indices(multi_index: MultiIndex):
    """Iterate over all componentwise sub-multi-indices."""
    alpha = validate_multi_index(multi_index)
    yield from _sub_indices(alpha)


def _sub_indices(alpha):
    return product(*(range(order + 1) for order in alpha))


def multi_binomial(alpha: MultiIndex, beta: MultiIndex) -> int:
    """Return the multi-index binomial coefficient ``alpha choose beta``."""
    alpha = validate_multi_index(alpha, name="alpha")
    beta = validate_multi_index(beta, dimension=len(alpha), name="beta")
    if any(right > left for left, right in zip(alpha, beta)):
        return 0
    return _binomial(alpha, beta)


def _binomial(alpha, beta):
    """Here beta is a sub-index of validated alpha."""
    result = 1
    for left, right in zip(alpha, beta):
        result *= comb(left, right)
    return result
