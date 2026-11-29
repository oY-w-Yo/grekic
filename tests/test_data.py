import json

import numpy as np
import pytest

from grekic.interpolation import (
    TrainingData,
    build_training_data,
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

    with pytest.raises(Exception):
        data.n_training_points = 10


def test_invalid_X_rejected():
    with pytest.raises(ValueError, match=r"shape \(n, d\)"):
        build_training_data(np.array([0.0, 1.0]), np.array([0.0, 1.0]))


def test_nonfinite_X_rejected():
    with pytest.raises(ValueError, match="finite"):
        build_training_data(np.array([[0.0], [np.inf]]), np.array([0.0, 1.0]))


def test_invalid_y_rejected():
    with pytest.raises(ValueError, match=r"one-dimensional array"):
        build_training_data(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]]))


def test_nonfinite_y_rejected():
    with pytest.raises(ValueError, match="finite"):
        build_training_data(np.array([[0.0], [1.0]]), np.array([0.0, np.nan]))


def test_y_length_mismatch_rejected():
    with pytest.raises(ValueError, match="len\\(y\\) must match len\\(X\\)"):
        build_training_data(np.array([[0.0], [1.0]]), np.array([0.0]))


def test_empty_original_data_rejected():
    with pytest.raises(ValueError, match="at least one data point"):
        build_training_data(np.empty((0, 2)), np.empty((0,)))
