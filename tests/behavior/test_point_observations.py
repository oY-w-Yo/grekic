import numpy as np

from grekic import (
    GaussianKernel,
    GeneralizedKernelEvaluator,
    GreKInterpolator,
    ValueFunctional,
    point_selection_rule_from_config,
)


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
