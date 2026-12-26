import numpy as np
import pytest

from grekic import (
    CollocationData,
    DirectionalDerivativeFunctional,
    FunctionalConditions,
    FunctionalPairRegistry,
    FunctionalTerm,
    GeneralizedKernelEvaluator,
    GaussianKernel,
    GreKInterpolator,
    LaplacianFunctional,
    LinearCombinationFunctional,
    LinearFunctional,
    Matern52Kernel,
    Matern72Kernel,
    Matern92Kernel,
    ValueFunctional,
    point_selection_rule_from_config,
    robin_functional,
    second_order_elliptic_functional,
)


class UnsupportedFunctional(LinearFunctional):
    @property
    def name(self):
        return "unsupported"

    def validate_collocation_points(self, collocation_points):
        pass

    def restrict(self, indices):
        return self

    def to_dict(self):
        return {"type": self.name}


def test_value_value_evaluation_equals_base_kernel_matrix():
    kernel = GaussianKernel(gamma=0.8)
    generalized_kernel_evaluator = GeneralizedKernelEvaluator(kernel)
    X = np.array([[-1.0], [-0.2], [0.7]])
    Y = np.array([[-0.8], [0.1], [1.0], [1.4]])

    actual = generalized_kernel_evaluator.evaluate(
        ValueFunctional(),
        X,
        ValueFunctional(),
        Y,
    )

    np.testing.assert_array_equal(actual, kernel.eval(X, Y))


def test_value_diagonal_equals_base_kernel_diagonal():
    kernel = GaussianKernel(gamma=1.3)
    generalized_kernel_evaluator = GeneralizedKernelEvaluator(kernel)
    X = np.array([[-1.0, 0.0], [0.2, 0.5], [1.0, -0.3]])

    actual = generalized_kernel_evaluator.diagonal(ValueFunctional(), X)

    np.testing.assert_array_equal(actual, kernel.diagonal(X))


def test_value_value_prediction_equals_grek_interpolator_prediction():
    X = np.linspace(-1.0, 1.0, 9)[:, None]
    y = np.sin(np.pi * X[:, 0])
    X_query = np.linspace(-0.9, 0.9, 17)[:, None]
    kernel = GaussianKernel(gamma=0.9)
    model = GreKInterpolator(
        kernel=kernel,
        point_selection_rule=point_selection_rule_from_config("f_greedy"),
        max_centers=6,
    ).fit(X, y)
    generalized_kernel_evaluator = GeneralizedKernelEvaluator(kernel)

    value_matrix = generalized_kernel_evaluator.evaluate(
        ValueFunctional(),
        X_query,
        ValueFunctional(),
        model.selected_centers_,
    )
    functional_prediction = value_matrix @ model.selected_kernel_coefficients_

    np.testing.assert_allclose(
        functional_prediction,
        model.predict(X_query),
        rtol=0.0,
        atol=1e-14,
    )


def test_value_value_evaluation_preserves_kernel_symmetry():
    kernel = GaussianKernel(gamma=0.6)
    generalized_kernel_evaluator = GeneralizedKernelEvaluator(kernel)
    X = np.array([[-0.7], [0.0], [0.4], [1.0]])
    value = ValueFunctional()

    matrix = generalized_kernel_evaluator.evaluate(value, X, value, X)

    np.testing.assert_array_equal(matrix, matrix.T)


def test_unsupported_functional_pair_has_explicit_error():
    generalized_kernel_evaluator = GeneralizedKernelEvaluator(GaussianKernel(gamma=1.0))

    with pytest.raises(
        NotImplementedError,
        match=r"unsupported \(UnsupportedFunctional\) x value",
    ):
        generalized_kernel_evaluator.evaluate(
            UnsupportedFunctional(),
            np.array([[0.0]]),
            ValueFunctional(),
            np.array([[0.0]]),
        )


def _split_value_data(X, y):
    return CollocationData((
        FunctionalConditions("left", X[:2], y[:2], ValueFunctional()),
        FunctionalConditions("right", X[2:], y[2:], ValueFunctional()),
    ))


def test_value_assemble_diagonal_equals_base_kernel_diagonal():
    X = np.array([[-1.0], [-0.4], [0.2], [0.8], [1.0]])
    y = np.linspace(1.0, 2.0, len(X))
    kernel = GaussianKernel(gamma=0.75)
    generalized_kernel_evaluator = GeneralizedKernelEvaluator(kernel)
    data = _split_value_data(X, y)

    actual = generalized_kernel_evaluator.assemble_diagonal(data)

    np.testing.assert_array_equal(actual, kernel.diagonal(X))


def test_value_assemble_columns_equal_base_kernel_columns():
    X = np.array([[-1.0], [-0.4], [0.2], [0.8], [1.0]])
    y = np.linspace(1.0, 2.0, len(X))
    kernel = GaussianKernel(gamma=0.75)
    generalized_kernel_evaluator = GeneralizedKernelEvaluator(kernel)
    data = _split_value_data(X, y)

    for index in range(len(X)):
        actual = generalized_kernel_evaluator.assemble_column(data, index)
        expected = kernel.eval(X, X[index:index + 1])[:, 0]
        np.testing.assert_array_equal(actual, expected)


def test_full_matrix_diagonal_and_columns_use_the_same_condition_order():
    X = np.array([[-1.0], [-0.4], [0.2], [0.8], [1.0]])
    y = np.linspace(1.0, 2.0, len(X))
    evaluator = GeneralizedKernelEvaluator(GaussianKernel(gamma=0.75))
    data = _split_value_data(X, y)

    matrix = evaluator.assemble_matrix(data, data)

    np.testing.assert_array_equal(
        evaluator.assemble_diagonal(data),
        np.diag(matrix),
    )
    for index in range(data.n_conditions):
        np.testing.assert_allclose(
            evaluator.assemble_column(data, index),
            matrix[:, index],
            rtol=1e-15,
            atol=1e-15,
        )


@pytest.mark.parametrize(
    ("returned_value", "message"),
    [
        (np.zeros((2, 2)), "returned shape"),
        (np.array([[np.nan], [0.0], [1.0]]), "non-finite"),
    ],
)
def test_primitive_pair_output_is_validated(returned_value, message):
    registry = FunctionalPairRegistry()
    registry.register(
        UnsupportedFunctional,
        ValueFunctional,
        lambda kernel, row_functional, X, column_functional, Y: returned_value,
    )
    evaluator = GeneralizedKernelEvaluator(
        GaussianKernel(gamma=0.8),
        pair_registry=registry,
    )

    with pytest.raises(ValueError, match=message):
        evaluator.evaluate(
            UnsupportedFunctional(),
            np.array([[-0.5], [0.0], [0.5]]),
            ValueFunctional(),
            np.array([[0.2]]),
        )


def test_laplacian_functional_matches_named_and_partial_derivatives():
    kernel = GaussianKernel(gamma=0.7)
    generalized_kernel_evaluator = GeneralizedKernelEvaluator(kernel)
    X = np.array([[-0.8, 0.1], [0.2, -0.3], [0.9, 0.4]])
    Y = np.array([[-0.5, -0.2], [0.6, 0.7]])
    value = ValueFunctional()
    laplacian = LaplacianFunctional()
    dimension = X.shape[1]
    zero = (0,) * dimension
    second_orders = [
        tuple(2 if coordinate == i else 0 for coordinate in range(dimension))
        for i in range(dimension)
    ]

    laplacian_first_from_partials = sum(
        kernel.partial_derivative(X, Y, order, zero)
        for order in second_orders
    )
    laplacian_second_from_partials = sum(
        kernel.partial_derivative(X, Y, zero, order)
        for order in second_orders
    )
    bilaplacian_from_partials = sum(
        kernel.partial_derivative(X, Y, left_order, right_order)
        for left_order in second_orders
        for right_order in second_orders
    )

    laplacian_first = generalized_kernel_evaluator.evaluate(laplacian, X, value, Y)
    laplacian_second = generalized_kernel_evaluator.evaluate(value, X, laplacian, Y)
    bilaplacian = generalized_kernel_evaluator.evaluate(laplacian, X, laplacian, Y)

    np.testing.assert_array_equal(
        laplacian_first,
        kernel.laplacian_wrt_first(X, Y),
    )
    np.testing.assert_array_equal(
        laplacian_second,
        kernel.laplacian_wrt_second(X, Y),
    )
    np.testing.assert_array_equal(
        bilaplacian,
        kernel.bilaplacian(X, Y),
    )
    np.testing.assert_allclose(
        laplacian_first,
        laplacian_first_from_partials,
        rtol=0.0,
        atol=2e-14,
    )
    np.testing.assert_allclose(
        laplacian_second,
        laplacian_second_from_partials,
        rtol=0.0,
        atol=2e-14,
    )
    np.testing.assert_allclose(
        bilaplacian,
        bilaplacian_from_partials,
        rtol=1e-14,
        atol=5e-14,
    )


def test_laplacian_diagonal_equals_bilaplacian_matrix_diagonal():
    kernel = GaussianKernel(gamma=1.1)
    generalized_kernel_evaluator = GeneralizedKernelEvaluator(kernel)
    X = np.array([[-0.6], [-0.1], [0.5], [0.9]])

    np.testing.assert_array_equal(
        generalized_kernel_evaluator.diagonal(LaplacianFunctional(), X),
        np.diag(kernel.bilaplacian(X, X)),
    )


def test_constant_elliptic_functional_expands_on_both_kernel_arguments():
    kernel = GaussianKernel(gamma=0.9)
    generalized_kernel_evaluator = GeneralizedKernelEvaluator(kernel)
    X = np.array([[-0.7, 0.2], [0.1, -0.3], [0.8, 0.5]])
    Y = np.array([[-0.4, -0.1], [0.6, 0.9]])
    diffusion = 1.7
    reaction = 0.4
    elliptic = second_order_elliptic_functional(diffusion, reaction)
    value = ValueFunctional()

    expected_left = (
        -diffusion * kernel.laplacian_wrt_first(X, Y)
        + reaction * kernel.eval(X, Y)
    )
    expected_right = (
        -diffusion * kernel.laplacian_wrt_second(X, Y)
        + reaction * kernel.eval(X, Y)
    )
    expected_double = (
        diffusion**2 * kernel.bilaplacian(X, Y)
        - diffusion * reaction * kernel.laplacian_wrt_first(X, Y)
        - diffusion * reaction * kernel.laplacian_wrt_second(X, Y)
        + reaction**2 * kernel.eval(X, Y)
    )

    np.testing.assert_allclose(
        generalized_kernel_evaluator.evaluate(elliptic, X, value, Y),
        expected_left,
        rtol=0.0,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        generalized_kernel_evaluator.evaluate(value, X, elliptic, Y),
        expected_right,
        rtol=0.0,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        generalized_kernel_evaluator.evaluate(elliptic, X, elliptic, Y),
        expected_double,
        rtol=1e-14,
        atol=5e-14,
    )


def test_linear_combination_functional_is_recursive():
    kernel = GaussianKernel(gamma=0.8)
    generalized_kernel_evaluator = GeneralizedKernelEvaluator(kernel)
    X = np.array([[-0.5], [0.2], [0.9]])
    Y = np.array([[-0.1], [0.6]])
    inner = second_order_elliptic_functional(1.2, 0.3)
    outer = LinearCombinationFunctional((
        FunctionalTerm(2.0, inner),
        FunctionalTerm(-0.5, ValueFunctional()),
    ))

    expected = (
        -2.4 * kernel.laplacian_wrt_first(X, Y)
        + 0.1 * kernel.eval(X, Y)
    )
    np.testing.assert_allclose(
        generalized_kernel_evaluator.evaluate(outer, X, ValueFunctional(), Y),
        expected,
        rtol=0.0,
        atol=1e-14,
    )


def test_constant_elliptic_diagonal_uses_full_functional_pairing():
    kernel = GaussianKernel(gamma=1.1)
    generalized_kernel_evaluator = GeneralizedKernelEvaluator(kernel)
    X = np.array([[-0.6], [-0.1], [0.5], [0.9]])
    elliptic = second_order_elliptic_functional(1.5, 0.25)

    np.testing.assert_allclose(
        generalized_kernel_evaluator.diagonal(elliptic, X),
        np.diag(generalized_kernel_evaluator.evaluate(elliptic, X, elliptic, X)),
        rtol=1e-15,
        atol=1e-14,
    )


@pytest.mark.parametrize(
    "kernel",
    [
        GaussianKernel(gamma=1.2),
        Matern52Kernel(gamma=1.6),
        Matern72Kernel(gamma=1.6),
        Matern92Kernel(gamma=1.6),
    ],
)
def test_vectorized_diagonals_and_shared_combinations_match_reference(kernel):
    evaluator = GeneralizedKernelEvaluator(kernel)
    X = np.array([[-0.6, 0.2], [0.1, -0.4], [0.7, 0.5]])
    Y = np.array([[-0.3, -0.2], [0.5, 0.8]])
    A = np.array([[1.0, 0.0], [0.6, -0.8], [0.0, 2.0]])
    B = np.array([[0.0, 1.0], [-1.0, 1.0]])

    val = ValueFunctional()
    lap = LaplacianFunctional()
    d_x = DirectionalDerivativeFunctional(A)
    elliptic = second_order_elliptic_functional(1.3, 0.7)
    rob_x = robin_functional(A, alpha=2.0, beta=0.5)
    rob_y = robin_functional(B, alpha=1.2, beta=-0.8)

    for func in (val, lap, d_x, elliptic, rob_x):
        pts = X
        diag = evaluator.diagonal(func, pts)
        mat_diag = np.diag(evaluator.evaluate(func, pts, func, pts))
        np.testing.assert_allclose(diag, mat_diag, rtol=1e-13, atol=1e-13)

    # Verify shared RBF combination against explicit term-by-term expansion
    expected_rob_ell = (
        2.0 * evaluator.evaluate(val, X, elliptic, Y)
        + 0.5 * evaluator.evaluate(d_x, X, elliptic, Y)
    )
    np.testing.assert_allclose(
        evaluator.evaluate(rob_x, X, elliptic, Y),
        expected_rob_ell,
        rtol=1e-13,
        atol=1e-13,
    )
    expected_rob_rob = (
        2.0 * 1.2 * evaluator.evaluate(val, X, val, Y)
        + 2.0 * (-0.8) * evaluator.evaluate(val, X, DirectionalDerivativeFunctional(B), Y)
        + 0.5 * 1.2 * evaluator.evaluate(d_x, X, val, Y)
        + 0.5 * (-0.8) * evaluator.evaluate(d_x, X, DirectionalDerivativeFunctional(B), Y)
    )
    np.testing.assert_allclose(
        evaluator.evaluate(rob_x, X, rob_y, Y),
        expected_rob_rob,
        rtol=1e-13,
        atol=1e-13,
    )
