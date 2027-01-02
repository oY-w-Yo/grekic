"""Numbers, indices, geometry and array validation across public interfaces."""

from collections import UserList, deque

import numpy as np
import pytest

import grekic as g
from grekic.kernel import GaussianKernel, Matern32Kernel
from grekic.kernel.differentiation import validate_multi_index
from grekic.utils import (
    as_valid_point_matrix,
    pairwise_euclidean_distance,
)
from grekic.utils.distances import pairwise_squared_euclidean_distance
from grekic.utils.validation import validate_index_range


@pytest.mark.parametrize("sequence", [deque, UserList])
def test_restriction_checks_integer_types_before_array_promotion(sequence):
    from grekic.utils.validation import _as_1d_integer_array

    with pytest.raises(ValueError):
        _as_1d_integer_array(sequence([True, 0]), name="indices")
    np.testing.assert_array_equal(
        _as_1d_integer_array(sequence([np.uint64(1), 0]), name="indices"), [1, 0]
    )


@pytest.mark.parametrize(
    "value", [True, np.bool_(False), "1", 1j, np.array(1.0), np.timedelta64(1, "s")]
)
def test_numeric_parameters_do_not_cast_other_types(value):
    with pytest.raises(ValueError, match="gamma"):
        GaussianKernel(gamma=value)
    with pytest.raises(ValueError, match="index"):
        validate_index_range(value, name="index", lo=0, hi=2)


@pytest.mark.parametrize("value", [-0.5, 1.0, np.float32(0.0), False, "0"])
def test_indices_are_validated_before_conversion(value):
    with pytest.raises(ValueError, match="index"):
        validate_index_range(value, lo=0, hi=2, name="index")
    with pytest.raises(ValueError, match="dimension"):
        validate_multi_index((0,), dimension=value)


def test_numpy_integer_types_and_bounds():
    assert validate_index_range(np.uint32(1), lo=0, hi=2, name="index") == 1
    with pytest.raises(IndexError):
        validate_index_range(np.int64(2), lo=0, hi=2, name="index")
    assert GaussianKernel(gamma=np.int32(2)).gamma == 2.0
    assert Matern32Kernel(gamma=np.float32(0.5)).gamma == 0.5


@pytest.mark.parametrize(
    "points", [np.empty((1, 0)), [[1j]], [[np.inf]], [[np.nan]], [["2"]], [[0.0, True]]]
)
def test_invalid_coordinates_rejected_across_entry_points(points):
    with pytest.raises(ValueError):
        g.KernelExpansion(GaussianKernel(), points, [1])
    with pytest.raises(ValueError):
        pairwise_squared_euclidean_distance(points, points)


def test_pairwise_distance_rejects_shape_mismatch():
    X = np.zeros((2, 2))
    Y = np.zeros((3, 3))
    with pytest.raises(ValueError, match="same feature dimension"):
        pairwise_euclidean_distance(X, Y)


def test_pairwise_distance_rejects_non_matrix_input():
    with pytest.raises(ValueError, match=r"shape \(n, d\)"):
        pairwise_euclidean_distance(np.array([0.0, 1.0]), np.zeros((2, 2)))


def test_public_validation_helper_accepts_point_matrix():
    X = np.array([[1.0, 2.0]])
    out = as_valid_point_matrix(X, name="X")
    np.testing.assert_allclose(out, X)


def test_durations_cannot_stand_in_for_numbers():
    dt = np.timedelta64(3, "ns")
    with pytest.raises(ValueError):
        g.Operator(value=dt)
    with pytest.raises(ValueError):
        g.Operator(partials={(dt,): 1})
