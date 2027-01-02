"""Shared distance, validation and JSON utilities."""

from .conditioning import estimate_cond
from .distances import pairwise_euclidean_distance, pairwise_squared_euclidean_distance
from .validation import (
    as_float_array,
    as_valid_point_matrix,
    check_dimension,
    check_finite,
    check_shape,
    validate_index_range,
    validate_nonnegative_float,
    validate_positive_int,
)

__all__ = [
    "as_float_array",
    "as_valid_point_matrix",
    "check_dimension",
    "check_finite",
    "check_shape",
    "estimate_cond",
    "pairwise_euclidean_distance",
    "pairwise_squared_euclidean_distance",
    "validate_index_range",
    "validate_nonnegative_float",
    "validate_positive_int",
]
