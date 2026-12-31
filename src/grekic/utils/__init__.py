"""Shared distance, validation and JSON utilities."""

from .distances import pairwise_distance, pairwise_euclidean_distance
from .validation import (
    as_valid_point_matrix,
    validate_index_range,
    validate_nonnegative_float,
    validate_positive_int,
)

__all__ = [
    "as_valid_point_matrix",
    "pairwise_distance",
    "pairwise_euclidean_distance",
    "validate_index_range",
    "validate_nonnegative_float",
    "validate_positive_int",
]
