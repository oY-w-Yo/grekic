import json
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

import grekic as g
from grekic.interpolation import TrainingData, build_training_data


def test_point_cleaning_is_stable_and_explicit():
    data = g.build_training_data([[2.0], [0.0], [2.0], [-0.0], [1e-16]], [3.0, 2.0, 3.0, 2.0, 1.0])
    groups = data.duplicate_groups()
    assert [g.indices for g in groups] == [(0, 2), (1, 3)]
    assert not any(g.conflicting_targets for g in groups)
    cleaned, keep, inverse = data.deduplicate()
    np.testing.assert_array_equal(keep, [0, 1, 4])
    np.testing.assert_array_equal(inverse, [0, 1, 0, 1, 2])
    np.testing.assert_array_equal(cleaned.X_candidates[inverse], data.X_candidates)
    np.testing.assert_array_equal(cleaned.y_candidates[inverse], data.y_candidates)
    assert not cleaned.duplicate_groups()
    conflict = g.build_training_data([[0.0], [0.0]], [0.0, 1.0])
    assert conflict.duplicate_groups()[0].conflicting_targets
    with pytest.raises(ValueError, match="onflict"):
        conflict.deduplicate()


def test_array_provider_without_len():
    class Points:
        def __array__(self, dtype=None, copy=None):
            return np.array([[1.0], [2.0]], dtype=dtype)

    np.testing.assert_array_equal(
        g.build_training_data(Points(), [1.0, 2.0]).X_candidates, [[1.0], [2.0]]
    )


def test_build_training_data_default_case():
    X = np.array([[0.0, 1.0], [2.0, 3.0]])
    y = np.array([1.0, -1.0])

    data = build_training_data(X, y)

    assert isinstance(data, TrainingData)
    np.testing.assert_allclose(data.X_candidates, X)
    np.testing.assert_allclose(data.y_candidates, y)
    assert data.n_training_points == 2
    assert data.dim == 2


def test_greedy_candidates_data_to_dict_default_is_json_safe():
    data = build_training_data(np.array([[0.0], [1.0]]), np.array([0.0, 1.0]))

    summary = data.to_dict()

    json.dumps(summary)
    assert summary == {
        "n_training_points": 2,
        "dim": 1,
    }


def test_greedy_candidates_data_is_frozen():
    data = build_training_data(np.array([[0.0], [1.0]]), np.array([0.0, 1.0]))

    with pytest.raises(FrozenInstanceError):
        data.n_training_points = 10


@pytest.mark.parametrize(
    "x,y,message",
    [
        ([0.0, 1.0], [0.0, 1.0], r"shape \(n, d\)"),
        ([[0.0], [np.inf]], [0.0, 1.0], "finite"),
        ([[0.0], [1.0]], [[0.0, 1.0]], "one-dimensional array"),
        ([[0.0], [1.0]], [0.0, np.nan], "finite"),
        ([[0.0], [1.0]], [0.0], r"len\(y\) must match len\(X\)"),
        (np.empty((0, 2)), np.empty((0,)), "at least one data point"),
    ],
    ids=["point-shape", "infinite-point", "target-shape", "nan-target", "length", "empty"],
)
def test_invalid_sample_arrays(x, y, message):
    with pytest.raises(ValueError, match=message):
        build_training_data(np.asarray(x), np.asarray(y))


@pytest.mark.parametrize("x,y,n", [([[1.0]], [2j], 1), ([[np.nan]], [2.0], 1), ([[1.0]], [2.0], 2)])
def test_training_data_cannot_bypass_validation(x, y, n):
    with pytest.raises((ValueError, TypeError)):
        g.TrainingData(x, y, n)


def test_training_data_uses_single_candidate_residual_domain():
    data = build_training_data(np.array([[0.0], [1.0], [2.0]]), np.array([1.0, -2.0, 3.0]))
    np.testing.assert_array_equal(data.X_candidates, [[0.0], [1.0], [2.0]])
    np.testing.assert_array_equal(data.y_candidates, [1.0, -2.0, 3.0])
    assert data.n_training_points == 3
