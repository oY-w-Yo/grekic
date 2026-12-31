import numpy as np
import pytest

from grekic import (
    GaussianKernel,
    GeneralizedKernelEvaluator,
    GreKInterpolator,
    ValueFunctional,
    point_selection_rule_from_config,
)
from grekic.collocation import CollocationData, FunctionalConditions, GreKCollocator


def _make_value_collocation_data(X, y):
    split = 4
    value = ValueFunctional()
    return CollocationData(
        (
            FunctionalConditions("left_values", X[:split], y[:split], value),
            FunctionalConditions("right_values", X[split:], y[split:], value),
        )
    )


@pytest.mark.parametrize(
    "rule_name",
    ["p_greedy", "f_times_p_greedy", "f_greedy", "f_over_p_greedy"],
)
def test_value_collocation_process_equals_grek_interpolator(rule_name):
    X = np.array([[-1.0], [-0.72], [-0.31], [0.05], [0.39], [0.77], [1.0]])
    y = np.cos(1.3 * X[:, 0]) + 0.2 * X[:, 0] ** 3 - 0.1 * X[:, 0]
    X_query = np.linspace(-0.95, 0.95, 19)[:, None]
    max_centers = 5
    power_tol = 1e-14
    kernel = GaussianKernel(gamma=0.85)
    data = _make_value_collocation_data(X, y)
    generalized_kernel_evaluator = GeneralizedKernelEvaluator(kernel)

    model = GreKInterpolator(
        kernel=kernel,
        point_selection_rule=point_selection_rule_from_config(rule_name),
        max_centers=max_centers,
        power_tol=power_tol,
        retain_fit_state=True,
    ).fit(X, y)
    collocator = GreKCollocator(
        generalized_kernel_evaluator=generalized_kernel_evaluator,
        point_selection_rule=point_selection_rule_from_config(rule_name),
        model_selection_rule=model.model_selection_rule,
        max_terms=max_centers,
        power_tol=power_tol,
        retain_fit_state=True,
    ).fit(data)
    retained_state = collocator.retained_state_

    assert collocator.stop_reason_ == model.stop_reason_
    assert collocator.n_selected_full_ == model.n_selected_full_
    assert collocator.history_.records_to_dicts() == model.history_.records_to_dicts()
    assert retained_state.n_selected == model.n_selected_
    for field in (
        "selected_candidate_indices",
        "basis_values",
        "newton_coefficients",
        "newton_normalizers",
        "residual",
        "power_candidates_sq",
    ):
        np.testing.assert_array_equal(
            getattr(retained_state, field), getattr(model.retained_state_, field), err_msg=field
        )

    np.testing.assert_array_equal(
        collocator.selected_representer_coefficients_,
        model.selected_kernel_coefficients_,
    )
    np.testing.assert_array_equal(
        collocator.selected_condition_indices_,
        model.retained_state_.selected_candidate_indices,
    )
    np.testing.assert_allclose(
        collocator.evaluate(ValueFunctional(), X_query),
        model.predict(X_query),
        rtol=1e-14,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        collocator.predict(X_query),
        model.predict(X_query),
        rtol=1e-14,
        atol=1e-14,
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
