"""Numbers, indices, geometry and array validation across public interfaces."""

from collections import UserList, deque

import numpy as np
import pytest

import grekic as g
from grekic.kernel import GaussianKernel, Matern32Kernel, validate_multi_index
from grekic.utils import (
    as_valid_point_matrix,
    pairwise_distance,
    pairwise_euclidean_distance,
)
from grekic.utils.distances import pairwise_squared_euclidean_distance
from grekic.utils.validation import validate_index_range


@pytest.mark.parametrize("sequence", [deque, UserList])
def test_restriction_checks_integer_types_before_array_promotion(sequence):
    f = g.DirectionalDerivativeFunctional([[1.0], [2.0]])
    with pytest.raises(ValueError):
        f.restrict(sequence([True, 0]))
    selected = f.restrict(sequence([np.uint64(1), 0]))
    np.testing.assert_array_equal(selected.directions, [[2.0], [1.0]])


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
    with pytest.raises(ValueError, match="chunk_size"):
        GaussianKernel().eval_prod([[0]], [[0]], [1.0], chunk_size=value)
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
    for k in (GaussianKernel(), Matern32Kernel()):
        for evaluate in (k.diagonal, k.is_spd_on):
            with pytest.raises(ValueError):
                evaluate(points)
        with pytest.raises(ValueError):
            k.eval(points, points)
    with pytest.raises(ValueError):
        pairwise_squared_euclidean_distance(points, points)


def test_repeated_signed_zeros_are_detected_explicitly():
    from grekic import build_training_data

    rows = build_training_data([[0.0, 1.0], [-0.0, 1.0]], [1.0, 1.0]).duplicate_groups()
    assert rows[0].indices == (0, 1)


def test_pairwise_distance_rejects_unknown_metric():
    X = np.zeros((1, 2))
    with pytest.raises(ValueError, match="Unsupported distance metric"):
        pairwise_distance(X, X, metric="manhattan")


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
        g.CollocationCondition(dt, "x", 0, [1.0], 0.0, g.ValueFunctional())
    with pytest.raises(ValueError):
        g.FunctionalTerm(dt, g.ValueFunctional())
