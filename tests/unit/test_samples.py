import numpy as np
import pytest

from grekic.interpolation import TrainingData


def test_array_provider_without_len():
    class Points:
        def __array__(self, dtype=None, copy=None):
            return np.array([[1.0], [2.0]], dtype=dtype)

    np.testing.assert_array_equal(TrainingData(Points(), [1.0, 2.0]).X, [[1.0], [2.0]])


def test_build_training_data_default_case():
    X = np.array([[0.0, 1.0], [2.0, 3.0]])
    y = np.array([1.0, -1.0])

    data = TrainingData(X, y)

    assert isinstance(data, TrainingData)
    np.testing.assert_allclose(data.X, X)
    np.testing.assert_allclose(data.y, y)


@pytest.mark.parametrize(
    "x,y,message",
    [
        ([0.0, 1.0], [0.0, 1.0], r"shape \(n, d\)"),
        ([[0.0], [np.inf]], [0.0, 1.0], "finite"),
        ([[0.0], [1.0]], [[0.0, 1.0]], "shape"),
        ([[0.0], [1.0]], [0.0, np.nan], "finite"),
        ([[0.0], [1.0]], [0.0], r"len\(y\)"),
        (np.empty((0, 2)), np.empty((0,)), "at least one sample"),
    ],
    ids=[
        "point-shape",
        "infinite-point",
        "target-shape",
        "nan-target",
        "length",
        "empty",
    ],
)
def test_invalid_sample_arrays(x, y, message):
    with pytest.raises(ValueError, match=message):
        TrainingData(np.asarray(x), np.asarray(y))
