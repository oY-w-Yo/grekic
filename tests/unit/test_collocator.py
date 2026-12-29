import json

import numpy as np
import pytest

import grekic
from grekic import GaussianKernel, point_selection_rule_from_config
from grekic.collocation import (
    CollocationData,
    FunctionalConditions,
    GeneralizedKernelEvaluator,
    GreKCollocator,
    LaplacianFunctional,
    ValueFunctional,
)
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
    assert collocator.is_fitted_ is True
    assert collocator.n_selected_ == len(collocator.selected_condition_indices_)
    assert collocator.n_selected_ == len(collocator.selected_representer_coefficients_)
    assert not hasattr(collocator, "selected_conditions_")


def test_unretained_collocation_state_is_unavailable():
    collocator = _collocator().fit(_data())
    for attr in ("collocation_data_", "retained_state_", "condition_scales_"):
        with pytest.raises(RuntimeError, match="requires retain_fit_state=True"):
            getattr(collocator, attr)


def test_selected_result_arrays_are_returned_as_copies():
    collocator = _collocator().fit(_data())

    indices = collocator.selected_condition_indices_
    coefficients = collocator.selected_representer_coefficients_
    saved_indices, saved_coefficients = indices.copy(), coefficients.copy()
    X = np.array([[-0.2], [0.2]])
    prediction = collocator.predict(X)
    indices[:] = -1
    coefficients[:] = 0.0

    assert np.all(collocator.selected_condition_indices_ >= 0)
    assert np.any(collocator.selected_representer_coefficients_ != 0.0)
    np.testing.assert_array_equal(collocator.selected_condition_indices_, saved_indices)
    np.testing.assert_array_equal(collocator.selected_representer_coefficients_, saved_coefficients)
    np.testing.assert_array_equal(collocator.predict(X), prediction)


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


def test_condition_normalization_flag_must_be_bool():
    with pytest.raises(TypeError, match="normalize_conditions must be a bool"):
        _collocator(normalize_conditions=1)


def test_result_summary_reports_group_selection_and_normalization():
    X_laplacian = np.array([[-0.6], [0.0], [0.55]])
    X_value = np.array([[-1.0], [1.0]])
    data = CollocationData(
        (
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
        )
    )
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
    assert "values" not in summary["model"]["condition_scales"]
    assert "values" in summary["model"]["selected_condition_scales"]
    assert summary["config"]["retain_fit_state"] is False
    assert len(summary["training_history"]) == collocator.n_selected_full_
