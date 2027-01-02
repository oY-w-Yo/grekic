"""Group alignment, names and the single global index space."""

from dataclasses import fields

import numpy as np
import pytest

from grekic import Operator
from grekic.collocation import CollocationData, Group


def test_group_order():
    v = Operator(value=1)
    d = Operator(gradient=[1])
    points = ([[2.0], [1.0]], [[1.0]])
    values = ([5, 3], [7])
    assert [f.name for f in fields(Group)] == ["X", "L"]
    data = CollocationData(points, (v, d), values, names=[" samples ", "dx"])
    assert data.names == ("samples", "dx")
    np.testing.assert_array_equal(data.offsets, [0, 2, 3])
    np.testing.assert_array_equal(data.targets, [5, 3, 7])
    for group, x, L in zip(data.groups, points, (v, d)):
        np.testing.assert_array_equal(group.X, x)
        assert group.L is L
    assert CollocationData(points, (v, d), values).names == (0, 1)
    assert CollocationData(points[0], v, values[0]).names == (0,)


@pytest.mark.parametrize("names", [["a", " a "], ["a", " "], ["a"], [3, 4], "ab"])
def test_group_names(names):
    with pytest.raises(ValueError):
        CollocationData([[[0]], [[1]]], [Operator(value=1)] * 2, [[1], [2]], names)


@pytest.mark.parametrize(
    "X,L,y",
    [
        ([], [], []),
        ([[1]], [Operator(value=1)], [1]),
        (([[1]], [[2, 3]]), [Operator(value=1)] * 2, ([1], [2])),
        (([[1]], [[2]]), [Operator(value=1)], ([1], [2])),
        ([[1]], Operator(gradient=[1, 2]), [1]),
        ([[1]], Operator(value=[1, 2]), [1]),
        (np.empty((0, 2)), Operator(value=1), []),
        ([[1]], Operator(value=1), [[1]]),
        ([[1]], Operator(value=1), [True]),
        ([[1]], Operator(value=1), [np.nan]),
        ([[1j]], Operator(value=1), [0]),
        ([[1]], object(), [1]),
    ],
)
def test_alignment(X, L, y):
    with pytest.raises((TypeError, ValueError)):
        CollocationData(X, L, y)
