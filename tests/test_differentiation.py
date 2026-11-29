import numpy as np
import pytest

from grekic.kernel import (
    AnalyticDifferentiableFunction,
    DerivativeUnavailableError,
    ProductDifferentiableFunction,
    multi_binomial,
    product_function,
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


def test_second_derivative_of_product_uses_supplied_derivatives():
    f = AnalyticDifferentiableFunction(
        dimension=1,
        name="x_squared",
        derivatives={
            (0,): lambda x: x**2,
            (1,): lambda x: 2.0 * x,
            (2,): lambda x: 2.0 * np.ones_like(x),
        },
    )
    g = AnalyticDifferentiableFunction(
        dimension=1,
        name="sine",
        derivatives={
            (0,): np.sin,
            (1,): np.cos,
            (2,): lambda x: -np.sin(x),
        },
    )
    x = np.linspace(-0.8, 0.9, 11)

    actual = product_function(f, g).derivative(x, (2,))
    expected = 2.0 * np.sin(x) + 4.0 * x * np.cos(x) - x**2 * np.sin(x)

    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-14)


def test_nested_products_are_differentiable_through_the_same_interface():
    def monomial(power):
        derivatives = {}
        for order in range(4):
            if order > power:
                derivatives[(order,)] = lambda x: np.zeros_like(x)
                continue
            coefficient = 1
            for factor in range(order):
                coefficient *= power - factor
            remaining_power = power - order
            derivatives[(order,)] = (
                lambda x, coefficient=coefficient, remaining_power=remaining_power:
                coefficient * x**remaining_power
            )
        return AnalyticDifferentiableFunction(
            dimension=1,
            derivatives=derivatives,
            name=f"x_to_{power}",
        )

    nested = (monomial(1) * monomial(2)) * monomial(3)
    x = np.linspace(-0.7, 0.8, 9)

    assert isinstance(nested, ProductDifferentiableFunction)
    np.testing.assert_allclose(
        nested.derivative(x, (3,)),
        120.0 * x**3,
        rtol=0.0,
        atol=2e-14,
    )


def test_multivariate_mixed_derivative_uses_multi_index_product_rule():
    f = AnalyticDifferentiableFunction(
        dimension=2,
        name="x_squared_y",
        derivatives={
            (0, 0): lambda points: points[:, 0] ** 2 * points[:, 1],
            (1, 0): lambda points: 2.0 * points[:, 0] * points[:, 1],
            (0, 1): lambda points: points[:, 0] ** 2,
            (1, 1): lambda points: 2.0 * points[:, 0],
        },
    )
    g = AnalyticDifferentiableFunction(
        dimension=2,
        name="exp_x_plus_y",
        derivatives={
            index: lambda points: np.exp(points[:, 0] + points[:, 1])
            for index in [(0, 0), (1, 0), (0, 1), (1, 1)]
        },
    )
    points = np.array([[-0.4, 0.2], [0.3, -0.1], [0.8, 0.6]])
    x = points[:, 0]
    y = points[:, 1]

    actual = (f * g).derivative(points, (1, 1))
    expected = np.exp(x + y) * (2.0 * x * y + x**2 * y + 2.0 * x + x**2)

    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=2e-14)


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
