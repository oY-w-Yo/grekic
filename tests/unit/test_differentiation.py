"""Componentwise combinatorics in the product rule."""

import pytest

from grekic.kernel.differentiation import (
    multi_binomial,
    sub_multi_indices,
    validate_multi_index,
)


def test_multi_index_utilities_generate_componentwise_leibniz_terms():
    assert validate_multi_index([2, 1], dimension=2) == (2, 1)
    assert list(sub_multi_indices((2, 1))) == [
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
        (2, 0),
        (2, 1),
    ]
    assert multi_binomial((3, 2), (1, 1)) == 6
    assert multi_binomial((1, 2), (2, 0)) == 0


@pytest.mark.parametrize(
    "multi_index,exception",
    [
        ((1,), ValueError),
        ((1, -1), ValueError),
        ((1.0, 0), ValueError),
        ((True, 0), ValueError),
    ],
)
def test_multi_index_validation_rejects_invalid_requests(multi_index, exception):
    with pytest.raises(exception):
        validate_multi_index(multi_index, dimension=2)
