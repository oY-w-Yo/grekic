import json

import numpy as np
import pytest

import grekic as g
from grekic import GaussianKernel, point_selection_rule_from_config
from grekic.collocation import (
    CollocationData,
    FunctionalConditions,
    GeneralizedKernelEvaluator,
    GreKCollocator,
    LaplacianFunctional,
    ValueFunctional,
    robin_functional,
    second_order_elliptic_functional,
)
from grekic.greedy import KeepLastModelSelectionRule

from ..factories import value_collocator, value_conditions


def _fitted_elliptic():

    X_int = np.array([[0.25, 0.25], [0.5, 0.5], [0.75, 0.75]])
    X_bc = np.array([[0.0, 0.5], [1.0, 0.5]])
    normals = np.array([[-1.0, 0.0], [1.0, 0.0]])
    data = CollocationData(
        (
            FunctionalConditions(
                "interior",
                X_int,
                np.array([1.0, 2.0, 1.5]),
                second_order_elliptic_functional(1.0, 0.5),
            ),
            FunctionalConditions(
                "robin",
                X_bc,
                np.array([0.2, -0.3]),
                robin_functional(normals, alpha=1.0, beta=0.5),
            ),
        )
    )
    solver = GreKCollocator(
        generalized_kernel_evaluator=GeneralizedKernelEvaluator(GaussianKernel(gamma=1.0)),
        point_selection_rule=point_selection_rule_from_config("f_greedy"),
        max_terms=data.n_conditions,
        model_selection_rule=KeepLastModelSelectionRule(),
        normalize_conditions=True,
        retain_fit_state=True,
    ).fit(data)

    X_query = np.array([[0.3, 0.4], [0.6, 0.7]])
    pred_ref = solver.predict(X_query)
    return data, solver, X_query, pred_ref


def test_collocation_prediction_summary():
    _, solver, _, _ = _fitted_elliptic()
    p_sum = solver.predict_summary()
    assert p_sum["n_points"] == 2
    assert p_sum["n_selected_conditions"] == solver.n_selected_
    assert p_sum["predict_wall_time_sec"] >= 0.0
    json.dumps(p_sum, allow_nan=False)


def test_collocator_pickle_modes(tmp_path):
    import pickle

    data, solver, X_query, pred_ref = _fitted_elliptic()
    op = second_order_elliptic_functional(1.0, 0.5)
    op_ref = solver.evaluate(op, X_query)

    # Default pickle: compact evaluation-only state
    restored_default = pickle.loads(pickle.dumps(solver))
    assert not hasattr(restored_default, "_retained_state")
    assert not hasattr(restored_default, "_collocation_data")
    assert not hasattr(restored_default, "history_")
    np.testing.assert_allclose(restored_default.predict(X_query), pred_ref, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(
        restored_default.evaluate(op, X_query), op_ref, rtol=1e-14, atol=1e-14
    )

    # Full pickle: preserves retained_state_, collocation_data_, history_
    path = tmp_path / "model.pkl"
    with pytest.warns(RuntimeWarning, match="slow"):
        solver.save(path, mode="full")
    restored_full = type(solver).load(path)
    assert not hasattr(pickle.loads(pickle.dumps(solver)), "history_")

    assert restored_full.collocation_data_.n_conditions == data.n_conditions
    assert restored_full.retained_state_.basis_values.shape[1] == restored_full.n_selected_
    json.dumps(restored_full.result_summary(), allow_nan=False)
    np.testing.assert_allclose(restored_full.predict(X_query), pred_ref, rtol=1e-14, atol=1e-14)


def test_changed_normalization_modes_fail_before_publication():
    data = g.CollocationData((g.FunctionalConditions("v", [[0.0]], [3.0], g.ValueFunctional()),))
    model = g.GreKCollocator(
        g.GeneralizedKernelEvaluator(g.GaussianKernel()),
        g.BetaGreedyPointSelectionRule(1.0),
        1,
        normalize_conditions=True,
    )
    model.normalize_selection_only = True
    with pytest.raises(ValueError, match="mutually exclusive"):
        model.fit(data)
    assert not model.is_fitted_
    model.normalize_conditions = False
    model.fit(data)
    np.testing.assert_allclose(model.predict([[0.0]]), [3.0])


def test_fit_returns_self_and_exposes_canonical_selected_model():
    data = value_conditions()
    collocator = value_collocator()

    returned = collocator.fit(data)

    assert returned is collocator
    assert collocator.is_fitted_ is True
    assert collocator.n_selected_ == len(collocator.selected_condition_indices_)
    assert collocator.n_selected_ == len(collocator.selected_representer_coefficients_)
    assert not hasattr(collocator, "selected_conditions_")


def test_unretained_collocation_state_is_unavailable():
    collocator = value_collocator().fit(value_conditions())
    for attr in ("collocation_data_", "retained_state_", "condition_scales_"):
        with pytest.raises(RuntimeError, match="requires retain_fit_state=True"):
            getattr(collocator, attr)


def test_selected_result_arrays_are_returned_as_copies():
    collocator = value_collocator().fit(value_conditions())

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
        operation(value_collocator())


def test_condition_normalization_flag_must_be_bool():
    with pytest.raises(TypeError, match="normalize_conditions must be a bool"):
        value_collocator(normalize_conditions=1)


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
