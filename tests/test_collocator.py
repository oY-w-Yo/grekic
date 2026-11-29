import json

import numpy as np
import pytest

import grekic
from grekic.collocation import (
    CollocationData,
    FunctionalConditions,
    LaplacianFunctional,
    ValueFunctional,
)
from grekic.collocation import GeneralizedKernelEvaluator, GreKCollocator
from grekic import GaussianKernel, point_selection_rule_from_config
from grekic.greedy import KeepLastModelSelectionRule


def _data():
    X = np.array([[-1.0], [-0.25], [0.4], [1.0]])
    y = np.array([0.2, 1.1, -0.3, 0.7])
    return CollocationData(
        conditions=(
            FunctionalConditions(
                name="values",
                collocation_points=X,
                targets=y,
                functional=ValueFunctional(),
            ),
        )
    )


def _collocator(**kwargs):
    options = {
        "generalized_kernel_evaluator": GeneralizedKernelEvaluator(GaussianKernel(gamma=0.9)),
        "point_selection_rule": point_selection_rule_from_config("f_greedy"),
        "max_terms": 3,
    }
    options.update(kwargs)
    return GreKCollocator(**options)


def test_collocator_is_exported_from_package_root():
    assert grekic.GreKCollocator is GreKCollocator


def test_fit_returns_self_and_exposes_canonical_selected_model():
    data = _data()
    collocator = _collocator()

    returned = collocator.fit(data)

    assert returned is collocator
    assert collocator.collocation_data_ is data
    assert collocator.is_fitted_ is True
    assert collocator.n_selected_ == len(collocator.selected_condition_indices_)
    assert collocator.n_selected_ == len(
        collocator.selected_representer_coefficients_
    )
    assert not hasattr(collocator, "selected_conditions_")


def test_selected_result_arrays_are_returned_as_copies():
    collocator = _collocator().fit(_data())

    indices = collocator.selected_condition_indices_
    coefficients = collocator.selected_representer_coefficients_
    indices[:] = -1
    coefficients[:] = 0.0

    assert np.all(collocator.selected_condition_indices_ >= 0)
    assert np.any(collocator.selected_representer_coefficients_ != 0.0)


@pytest.mark.parametrize(
    "operation",
    [
        lambda solver: solver.selected_condition_indices_,
        lambda solver: solver.selected_representer_coefficients_,
        lambda solver: solver.condition_scales_,
        lambda solver: solver.selected_condition_scales_,
        lambda solver: solver.fit_time_sec,
        lambda solver: solver.result_summary(),
        lambda solver: solver.predict(np.array([[0.0]])),
        lambda solver: solver.evaluate(ValueFunctional(), np.array([[0.0]])),
    ],
)
def test_fitted_result_access_is_rejected_before_fit(operation):
    with pytest.raises(RuntimeError, match="before fit"):
        operation(_collocator())


def test_max_terms_larger_than_condition_count_selects_each_condition_once():
    data = _data()
    collocator = _collocator(max_terms=20).fit(data)

    assert collocator.n_selected_full_ == data.n_conditions
    assert len(np.unique(collocator.history_.get_field_values(
        "selected_candidate_index"
    ))) == data.n_conditions


def test_mixed_value_laplacian_conditions_run_through_collocator():
    X_laplacian = np.array([[-0.6], [0.0], [0.55]])
    X_value = np.array([[-1.0], [1.0]])

    def exact(X):
        x = X[:, 0]
        return np.sin(1.2 * x) + 0.2 * x

    def exact_laplacian(X):
        x = X[:, 0]
        return -(1.2**2) * np.sin(1.2 * x)

    data = CollocationData((
        FunctionalConditions(
            "interior_laplacian",
            X_laplacian,
            exact_laplacian(X_laplacian),
            LaplacianFunctional(),
        ),
        FunctionalConditions(
            "boundary_values",
            X_value,
            exact(X_value),
            ValueFunctional(),
        ),
    ))
    collocator = GreKCollocator(
        generalized_kernel_evaluator=GeneralizedKernelEvaluator(GaussianKernel(gamma=0.8)),
        point_selection_rule=point_selection_rule_from_config("f_greedy"),
        max_terms=data.n_conditions,
        model_selection_rule=KeepLastModelSelectionRule(),
    ).fit(data)

    assert collocator.n_selected_ == data.n_conditions
    np.testing.assert_allclose(
        collocator.evaluate(LaplacianFunctional(), X_laplacian),
        exact_laplacian(X_laplacian),
        rtol=0.0,
        atol=1e-11,
    )
    np.testing.assert_allclose(
        collocator.predict(X_value),
        exact(X_value),
        rtol=0.0,
        atol=1e-11,
    )


def test_condition_normalization_gives_unit_initial_power_and_same_solution():
    X_laplacian = np.array([[-0.6], [0.0], [0.55]])
    X_value = np.array([[-1.0], [1.0]])

    def exact(X):
        x = X[:, 0]
        return np.sin(1.2 * x) + 0.2 * x

    data = CollocationData((
        FunctionalConditions(
            "interior_laplacian",
            X_laplacian,
            -(1.2**2) * np.sin(1.2 * X_laplacian[:, 0]),
            LaplacianFunctional(),
        ),
        FunctionalConditions(
            "boundary_values",
            X_value,
            exact(X_value),
            ValueFunctional(),
        ),
    ))
    kernel = GaussianKernel(gamma=0.8)
    options = dict(
        generalized_kernel_evaluator=GeneralizedKernelEvaluator(kernel),
        point_selection_rule=point_selection_rule_from_config("p_greedy"),
        max_terms=data.n_conditions,
        model_selection_rule=KeepLastModelSelectionRule(),
    )
    unnormalized = GreKCollocator(**options).fit(data)
    normalized = GreKCollocator(
        **options,
        normalize_conditions=True,
    ).fit(data)

    expected_scales = np.sqrt(
        GeneralizedKernelEvaluator(kernel).assemble_diagonal(data)
    )
    np.testing.assert_allclose(
        normalized.condition_scales_,
        expected_scales,
        rtol=0.0,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        normalized.retained_state_.initial_power_candidates_sq,
        1.0,
        rtol=0.0,
        atol=2e-16,
    )
    np.testing.assert_allclose(
        normalized.selected_condition_scales_,
        expected_scales[normalized.selected_condition_indices_],
        rtol=0.0,
        atol=0.0,
    )

    X_query = np.linspace(-0.9, 0.9, 21)[:, None]
    np.testing.assert_allclose(
        normalized.predict(X_query),
        unnormalized.predict(X_query),
        rtol=1e-11,
        atol=1e-11,
    )
    np.testing.assert_allclose(
        normalized.evaluate(LaplacianFunctional(), X_query),
        unnormalized.evaluate(LaplacianFunctional(), X_query),
        rtol=1e-11,
        atol=1e-11,
    )


def test_condition_normalization_flag_must_be_bool():
    with pytest.raises(TypeError, match="normalize_conditions must be a bool"):
        _collocator(normalize_conditions=1)


def test_result_summary_reports_group_selection_and_normalization():
    X_laplacian = np.array([[-0.6], [0.0], [0.55]])
    X_value = np.array([[-1.0], [1.0]])
    data = CollocationData((
        FunctionalConditions(
            "interior",
            X_laplacian,
            np.array([0.4, -0.2, 0.7]),
            LaplacianFunctional(),
        ),
        FunctionalConditions(
            "dirichlet",
            X_value,
            np.array([0.1, -0.3]),
            ValueFunctional(),
        ),
    ))
    collocator = GreKCollocator(
        generalized_kernel_evaluator=GeneralizedKernelEvaluator(GaussianKernel(gamma=0.8)),
        point_selection_rule=point_selection_rule_from_config("f_greedy"),
        max_terms=data.n_conditions,
        model_selection_rule=KeepLastModelSelectionRule(),
        normalize_conditions=True,
    ).fit(data)

    summary = collocator.result_summary()

    json.dumps(summary, allow_nan=False)
    assert collocator.fit_time_sec >= 0.0
    assert summary["solver_type"] == "GreKCollocator"
    assert summary["config"]["normalize_conditions"] is True
    assert summary["model"]["n_selected_conditions"] == data.n_conditions
    assert summary["model"]["condition_group_counts"] == {
        "available": {"interior": 3, "dirichlet": 2},
        "selected": {"interior": 3, "dirichlet": 2},
    }
    assert len(summary["model"]["selected_condition_names"]) == data.n_conditions
    assert summary["model"]["condition_scales"]["count"] == data.n_conditions
    assert len(summary["training_history"]) == collocator.n_selected_full_
