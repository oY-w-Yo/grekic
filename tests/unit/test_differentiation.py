import numpy as np
import pytest

from grekic.kernel import (
    AnalyticDifferentiableFunction,
    DerivativeUnavailableError,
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


def test_known_zero_derivative_is_distinct_from_unavailable_derivative():
    provided_zero = AnalyticDifferentiableFunction(
        dimension=1,
        name="constant",
        derivatives={
            (0,): lambda x: np.ones_like(x),
            (1,): lambda x: np.zeros_like(x),
        },
    )
    missing = AnalyticDifferentiableFunction(
        dimension=1,
        name="value_only",
        derivatives={(0,): lambda x: np.ones_like(x)},
    )
    x = np.array([0.0, 0.5])

    np.testing.assert_array_equal(
        provided_zero.derivative(x, (1,)),
        np.zeros_like(x),
    )
    with pytest.raises(DerivativeUnavailableError, match=r"derivative \(1,\)"):
        missing.derivative(x, (1,))


def test_recursive_evaluation_caches_each_leaf_derivative_per_request():
    calls = {0: 0, 1: 0, 2: 0}

    def derivative(order):
        def evaluate(x):
            calls[order] += 1
            if order == 0:
                return x**2
            if order == 1:
                return 2.0 * x
            return 2.0 * np.ones_like(x)

        return evaluate

    f = AnalyticDifferentiableFunction(
        dimension=1,
        name="shared_factor",
        derivatives={(order,): derivative(order) for order in range(3)},
    )
    x = np.array([-0.3, 0.4])

    (f * f).derivative(x, (2,))

    assert calls == {0: 1, 1: 1, 2: 1}


@pytest.mark.parametrize(
    "multi_index,exception",
    [
        ((1,), ValueError),
        ((1, -1), ValueError),
        ((1.0, 0), TypeError),
        ((True, 0), TypeError),
    ],
)
def test_multi_index_validation_rejects_invalid_requests(multi_index, exception):
    with pytest.raises(exception):
        validate_multi_index(multi_index, dimension=2)
