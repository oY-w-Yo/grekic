import numpy as np
import pytest

import grekic
from grekic.kernel import (
    AnalyticDifferentiableFunction,
    DerivativeUnavailableError,
    DifferentiableFunction,
    DirectionalDerivativeFunctional,
    GaussianKernel,
    KernelDifferentiableFunction,
    LaplacianFunctional,
    MultiplicativelyWeightedKernel,
    PartialDerivativeFunctional,
    ValueFunctional,
    multi_binomial,
    sub_multi_indices,
    validate_multi_index,
)
from grekic.kernel.differentiation import _DifferentialOperator
from grekic.kernel.weighted_kernel import _WeightJet

from ..kernels import FeatureKernel


@pytest.mark.parametrize("keep", [[], [1], [0, 2], [0, 1, 2]])
def test_restricted_operator_shape_tracks_selected_rows(keep):
    op = _DifferentialOperator((3, 2))
    for index in [(0, 0), (1, 0), (0, 2), (1, 1)]:
        op.add_partial(index, np.array([1.0, 2.0, 3.0]))
    subset = op.restrict(np.isin(np.arange(3), keep))
    assert subset.shape == (len(keep), 2)
    np.testing.assert_array_equal(subset.orders(), np.full(len(keep), 2))
    for _, coefficients in subset.partials():
        np.testing.assert_array_equal(coefficients, np.array([1.0, 2.0, 3.0])[keep])


def test_nested_weights_keep_the_right_rows_on_laplacian_diagonal():
    unit = AnalyticDifferentiableFunction(
        dimension=1,
        derivatives={
            (0,): lambda x: np.ones(len(x)),
            (1,): lambda x: np.zeros(len(x)),
            (2,): lambda x: np.zeros(len(x)),
        },
    )
    cubic = AnalyticDifferentiableFunction(
        dimension=1,
        derivatives={
            (0,): lambda x: x[:, 0] ** 3,
            (1,): lambda x: 3 * x[:, 0] ** 2,
            (2,): lambda x: 6 * x[:, 0],
        },
    )
    kernel = GaussianKernel()
    for weight in (unit, unit, cubic):
        kernel = MultiplicativelyWeightedKernel(base_kernel=kernel, weight=weight)
    points = np.arange(3.0)[:, None]
    # w(x) (w''(x) - 2w(x)) for w(x) = x³.
    np.testing.assert_allclose(kernel.diagonal_laplacian_wrt_first(points), [0, 4, -32])


def test_weight_terms_distinguish_explicit_zero_order_from_lowering():
    weight = AnalyticDifferentiableFunction(
        dimension=1, derivatives={(0,): lambda x: x[:, 0], (1,): lambda x: np.ones(len(x))}
    )
    jet = _WeightJet(weight, np.array([[3.0], [0.0], [-1.0]]))
    zero = PartialDerivativeFunctional((0,))
    ((coefficient, term),) = jet.terms(zero)
    assert term == zero
    np.testing.assert_array_equal(coefficient, [3, 0, -1])

    first = PartialDerivativeFunctional((1,))
    terms = {term: c for c, term in jet.terms(first)}
    assert set(terms) == {ValueFunctional(), first}
    np.testing.assert_array_equal(terms[ValueFunctional()], [1, 1, 1])
    np.testing.assert_array_equal(terms[first], [3, 0, -1])


def test_laplacian_and_pure_partial_keep_distinct_first_order_terms_at_weight_zero():
    weight = AnalyticDifferentiableFunction(
        dimension=2,
        derivatives={
            (0, 0): lambda x: x[:, 0],
            (1, 0): lambda x: np.ones(len(x)),
            (0, 1): lambda x: np.zeros(len(x)),
            (2, 0): lambda x: np.zeros(len(x)),
            (0, 2): lambda x: np.zeros(len(x)),
        },
    )
    jet = _WeightJet(weight, np.zeros((1, 2)))
    ((a, direction),) = jet.terms(LaplacianFunctional())
    ((b, partial),) = jet.terms(PartialDerivativeFunctional((2, 0)))
    assert type(direction) is DirectionalDerivativeFunctional
    np.testing.assert_array_equal(direction.directions, [[1, 0]])
    assert partial == PartialDerivativeFunctional((1, 0))
    np.testing.assert_array_equal(a, [2])
    np.testing.assert_array_equal(b, [2])


def test_weight_zero_does_not_remove_required_partial():
    weight = AnalyticDifferentiableFunction(dimension=1, derivatives={(0,): lambda x: x[:, 0]})
    jet = _WeightJet(weight, np.zeros((1, 1)))
    with pytest.raises(DerivativeUnavailableError, match=r"derivative \(1,\)"):
        tuple(jet.terms(PartialDerivativeFunctional((1,))))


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


def test_kernel_adapter_is_a_flat_differentiable_function():
    kernel = GaussianKernel(gamma=0.8)
    adapter = KernelDifferentiableFunction(kernel, spatial_dimension=2)

    assert isinstance(adapter, DifferentiableFunction)
    assert adapter.kernel is kernel
    assert adapter.spatial_dimension == 2
    assert adapter.dimension == 4
    assert grekic.KernelDifferentiableFunction is KernelDifferentiableFunction


def test_kernel_adapter_splits_flat_multi_index_into_two_arguments():
    kernel = GaussianKernel(gamma=0.7)
    adapter = KernelDifferentiableFunction(kernel, spatial_dimension=2)
    X = np.array([[-0.7, 0.2], [0.4, -0.1]])
    Y = np.array([[-0.5, 0.6], [0.3, -0.8], [0.9, 0.1]])
    alpha = (2, 0)
    beta = (0, 1)

    actual = adapter.derivative((X, Y), alpha + beta)
    expected = kernel.partial_derivative(X, Y, alpha, beta)

    np.testing.assert_array_equal(actual, expected)


def test_zero_flat_multi_index_equals_kernel_evaluation():
    kernel = GaussianKernel(gamma=1.1)
    adapter = KernelDifferentiableFunction(kernel, spatial_dimension=1)
    X = np.array([[-0.6], [0.2]])
    Y = np.array([[-0.1], [0.8]])

    np.testing.assert_array_equal(
        adapter.derivative((X, Y), (0, 0)),
        kernel.eval(X, Y),
    )


def test_kernel_adapter_participates_in_recursive_product_rule():
    kernel = GaussianKernel(gamma=0.9)
    adapter = KernelDifferentiableFunction(kernel, spatial_dimension=1)
    squared_kernel = adapter * adapter
    X = np.array([[-0.4], [0.5]])
    Y = np.array([[-0.2], [0.7], [1.0]])

    actual = squared_kernel.derivative((X, Y), (1, 0))
    expected = 2.0 * kernel.eval(X, Y) * kernel.partial_derivative(X, Y, alpha=(1,), beta=(0,))

    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-14)


@pytest.mark.parametrize(
    "argument,exception,match",
    [
        (np.array([[0.0]]), TypeError, r"pair \(X, Y\)"),
        ((np.array([[0.0]]),), TypeError, r"pair \(X, Y\)"),
        (
            (np.array([[0.0]]), np.array([[0.0, 1.0]])),
            ValueError,
            "Y dimension",
        ),
    ],
)
def test_kernel_adapter_validates_pairwise_argument(argument, exception, match):
    adapter = KernelDifferentiableFunction(
        GaussianKernel(gamma=1.0),
        spatial_dimension=1,
    )

    with pytest.raises(exception, match=match):
        adapter.derivative(argument, (0, 0))


def test_kernel_adapter_propagates_unavailable_partial_derivative():
    adapter = KernelDifferentiableFunction(
        FeatureKernel(),
        spatial_dimension=1,
    )

    with pytest.raises(NotImplementedError, match="partial_derivative"):
        adapter.derivative(
            (np.array([[0.0]]), np.array([[0.5]])),
            (1, 0),
        )
