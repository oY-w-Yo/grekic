"""A and B. Point interpolation, direct solutions, retained models and prediction."""

import json
import pickle

import numpy as np
import pytest

from grekic import (
    GaussianKernel,
    GreKInterpolator,
    Matern32Kernel,
    build_training_data,
    point_selection_rule_from_config,
)
from grekic.greedy import BestScoreModelSelectionRule
from grekic.greedy.process import STOP_MAX_CENTERS
from grekic.interpolation import GreedySolverState

from ..factories import interpolator


def _solver(kernel, max_centers, rule="f_greedy"):
    return GreKInterpolator(
        kernel=kernel,
        point_selection_rule=point_selection_rule_from_config(rule),
        max_centers=max_centers,
        power_tol=0.0,
    )


def test_1d_full_center_interpolation_sanity():
    X = np.linspace(-1.0, 1.0, 7)[:, None]
    y = np.sin(np.pi * X[:, 0])
    solver = _solver(Matern32Kernel(gamma=2.0), max_centers=len(X))

    solver.fit(X, y)
    pred = solver.predict(X)

    np.testing.assert_allclose(pred, y, rtol=0.0, atol=1e-10)


def test_2d_circle_sdf_toy_full_center_interpolation_sanity():
    X = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [-1.0, 0.0],
            [0.0, 1.0],
            [0.0, -1.0],
            [0.5, 0.5],
        ]
    )
    radius = 0.75
    y = np.linalg.norm(X, axis=1) - radius
    solver = _solver(GaussianKernel(gamma=1.5), max_centers=len(X))

    solver.fit(X, y)
    pred = solver.predict(X)

    np.testing.assert_allclose(pred, y, rtol=0.0, atol=1e-10)
    assert solver.n_selected_ == len(X)


def test_full_center_grekic_matches_direct_kernel_solve_on_candidates():
    X = np.array([[-1.0], [-0.25], [0.5], [1.25]])
    y = np.array([0.5, -1.0, 2.0, -0.25])
    kernel = GaussianKernel(gamma=0.7)
    solver = _solver(kernel, max_centers=len(X))

    solver.fit(X, y)
    direct_coefficients = np.linalg.solve(kernel.eval(X, X), y)
    direct_pred = kernel.eval(X, X) @ direct_coefficients

    np.testing.assert_allclose(solver.predict(X), direct_pred, rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(direct_pred, y, rtol=0.0, atol=1e-10)


def test_selected_centers_unique_and_selected_residuals_decay_in_manual_loop():
    X = np.linspace(-1.0, 1.0, 6)[:, None]
    y = np.cos(np.pi * X[:, 0])
    data = build_training_data(X, y)
    kernel = GaussianKernel(gamma=1.2)
    selection_rule = point_selection_rule_from_config("f_greedy")
    state = GreedySolverState.create(data, kernel, max_centers=data.n_training_points)
    solver = GreKInterpolator(
        kernel=kernel,
        point_selection_rule=selection_rule,
        max_centers=data.n_training_points,
    )
    selected_residual_after_update = []

    for _ in range(data.n_training_points):
        selected_mask = np.zeros(data.n_training_points, dtype=bool)
        selected_mask[state.selected_candidate_indices[: state.n_selected]] = True
        selection = selection_rule.select(
            np.abs(state.residual),
            np.sqrt(np.maximum(state.power_candidates_sq, 0.0)),
            selected_mask,
        )
        _idx, _norm, _bv = solver._compute_new_basis_values(data, state, selection.candidate_index)
        state.update(_idx, _norm, _bv)
        selected_residual_after_update.append(abs(float(state.residual[selection.candidate_index])))

    assert len(np.unique(state.selected_candidate_indices[: state.n_selected])) == state.n_selected
    assert max(selected_residual_after_update) < 1e-10
    assert np.linalg.norm(state.residual) < 1e-10


def test_basic_fit_with_one_center_predicts_query_shape():
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([1.0, -2.0, 3.0])
    solver = interpolator(max_centers=1, retain_fit_state=True)

    solver.fit(X, y)
    pred = solver.predict(np.array([[0.0], [0.5], [2.0], [3.0]]))

    assert solver.is_fitted_ is True
    assert solver.n_selected_ == 1
    assert solver.n_selected_full_ == 1
    assert solver.stop_reason_ == STOP_MAX_CENTERS
    assert not hasattr(solver, "full_state_")
    assert solver.retained_state_ is not None
    assert solver.retained_iteration_ == solver.n_selected_
    assert solver.history_ is not None
    assert len(solver.history_) == solver.n_selected_
    first_record = solver.history_.records[0]
    assert first_record.n_selected == 1
    assert first_record.selected_candidate_index == int(
        solver.retained_state_.selected_candidate_indices[0]
    )
    assert pred.shape == (4,)


def test_full_interpolation_on_candidates():
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([1.0, -2.0, 3.0])
    solver = interpolator(max_centers=len(X), gamma=0.8)

    solver.fit(X, y)
    pred = solver.predict(X)

    np.testing.assert_allclose(pred, y, rtol=0.0, atol=1e-10)
    assert solver.n_selected_ == len(X)
    assert solver.stop_reason_ == STOP_MAX_CENTERS
    assert solver.retained_iteration_ == solver.n_selected_full_
    assert len(solver.history_) == solver.n_selected_
    residual_rmse = solver.history_.get_field_values("residual_rmse")
    assert residual_rmse.shape == (solver.n_selected_,)
    assert np.all(np.isfinite(residual_rmse))


def test_kernel_coefficient_prediction_matches_newton_basis_prediction():
    X = np.linspace(-1.0, 1.0, 9)[:, None]
    y = np.sin(np.pi * X[:, 0])
    X_query = np.linspace(-0.9, 0.9, 13)[:, None]
    solver = interpolator(max_centers=6, gamma=0.8, retain_fit_state=True)

    solver.fit(X, y)

    idx = solver.retained_state_.selected_candidate_indices
    centers = X[idx]
    gram = np.exp(-0.8 * (centers - centers.T) ** 2)
    alpha = np.linalg.solve(gram, y[idx])
    kernel_pred = np.exp(-0.8 * (X_query - centers.T) ** 2) @ alpha

    # Compare in coefficient norm. A direct and a triangular solve can each
    # amplify roundoff by the condition number of the selected Gram matrix.
    condition = np.linalg.cond(gram)
    assert condition < 2e4
    tolerance = 8 * np.finfo(float).eps * condition * np.linalg.norm(alpha)
    assert np.linalg.norm(solver.selected_kernel_coefficients_ - alpha) <= tolerance
    np.testing.assert_array_equal(solver.selected_centers_, centers)
    np.testing.assert_allclose(solver.predict(X_query), kernel_pred, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(
        solver.get_newton_expansion().eval(X_query), kernel_pred, rtol=1e-11, atol=1e-12
    )


def test_pickled_solver_default_mode_keeps_only_prediction_fields():
    X = np.linspace(-1.0, 1.0, 10)[:, None]
    y = np.sin(np.pi * X[:, 0])
    solver = interpolator(max_centers=6, gamma=0.9, retain_fit_state=True)
    solver.fit(X, y)

    restored = pickle.loads(pickle.dumps(solver))
    X_query = np.linspace(-0.8, 0.8, 7)[:, None]

    assert restored.is_fitted_ is True
    assert not hasattr(restored, "_retained_state") or restored._retained_state is None
    assert not hasattr(restored, "_training_data") or restored._training_data is None
    assert not hasattr(restored, "history_")
    assert hasattr(restored, "_selected_centers")
    assert hasattr(restored, "_selected_kernel_coefficients")
    assert restored.selected_centers_.shape == (restored.n_selected_, X.shape[1])
    assert restored._selected_kernel_coefficients.shape == (restored.n_selected_,)
    np.testing.assert_allclose(
        restored.predict(X_query), solver.predict(X_query), rtol=0.0, atol=1e-12
    )


def test_pickled_solver_full_mode_preserves_all_state(tmp_path):
    X = np.linspace(-1.0, 1.0, 10)[:, None]
    y = np.sin(np.pi * X[:, 0])
    solver = interpolator(max_centers=6, gamma=0.9, retain_fit_state=True)
    solver.fit(X, y)

    path = tmp_path / "model.pkl"
    with pytest.warns(RuntimeWarning, match="slow"):
        solver.save(path, mode="full")
    restored = type(solver).load(path)
    assert not hasattr(pickle.loads(pickle.dumps(solver)), "history_")

    X_query = np.linspace(-0.8, 0.8, 7)[:, None]

    assert restored.is_fitted_ is True
    assert hasattr(restored, "retained_state_")
    assert hasattr(restored, "training_data_")
    assert hasattr(restored, "history_")
    assert restored.retained_state_.basis_values.shape[1] == restored.n_selected_
    np.testing.assert_allclose(
        restored.predict(X_query), solver.predict(X_query), rtol=0.0, atol=1e-12
    )
    json.dumps(restored.result_summary(), allow_nan=False)


def test_best_score_model_selection_builds_retained_prefix_state():
    X = np.linspace(-1.0, 1.0, 6)[:, None]
    y = np.cos(np.pi * X[:, 0])
    solver = interpolator(
        max_centers=4,
        gamma=1.2,
        model_selection_rule=BestScoreModelSelectionRule(score_name="residual_rmse"),
        retain_fit_state=True,
    )

    solver.fit(X, y)

    rmse = solver.history_.get_field_values("residual_rmse")
    expected_iteration = int(np.argmin(rmse) + 1)
    assert solver.retained_iteration_ == expected_iteration
    assert solver.retained_state_.selected_candidate_indices.shape[0] == solver.retained_iteration_
    assert solver.n_selected_ == solver.retained_iteration_
    assert solver.model_selection_rule.score_name == "residual_rmse"


def test_prediction_uses_retained_prefix_not_full_state():
    X = np.linspace(-1.0, 1.0, 6)[:, None]
    y = np.cos(np.pi * X[:, 0])
    solver = interpolator(
        max_centers=4,
        gamma=1.2,
        model_selection_rule=BestScoreModelSelectionRule(score_name="residual_rmse"),
    )

    solver.fit(X, y)
    assert solver.retained_iteration_ < solver.n_selected_full_

    X_query = np.array([[-0.5], [0.0], [0.5]])
    retained_pred = (
        solver.kernel.eval(X_query, solver.selected_centers_) @ solver._selected_kernel_coefficients
    )

    np.testing.assert_allclose(solver.predict(X_query), retained_pred)
    assert solver.selected_centers_.shape[0] == solver.retained_iteration_
    assert solver._selected_kernel_coefficients.shape[0] == solver.retained_iteration_


def test_default_retain_fit_state_false_releases_large_state_and_supports_summary():
    X = np.linspace(-1.0, 1.0, 10)[:, None]
    y = np.sin(np.pi * X[:, 0])
    solver = interpolator(max_centers=5, gamma=0.9).fit(X, y)

    assert solver.retain_fit_state is False
    for attr in ("retained_state_", "training_data_"):
        with pytest.raises(RuntimeError, match="requires retain_fit_state=True"):
            getattr(solver, attr)

    summary = solver.result_summary()
    json.dumps(summary, allow_nan=False)
    assert summary["config"]["retain_fit_state"] is False
    assert np.all(np.isfinite(solver.predict(np.array([[-0.5], [0.5]]))))


def test_fit_prediction_shape_and_summary_omit_workspace():
    rng = np.random.default_rng(4321)
    X = rng.uniform(-1.0, 1.0, size=(36, 2))
    y = np.sin(2.0 * X[:, 0]) - 0.25 * np.cos(4.0 * X[:, 1])
    X_test = rng.uniform(-1.0, 1.0, size=(20, 2))

    model = interpolator(max_centers=12, gamma=1.1)
    model.fit(X, y)

    assert model.predict(X_test).shape == (20,)
    assert "workspace" not in model.result_summary()


def test_fit_with_default_order_produces_consistent_results():
    rng = np.random.default_rng(9876)
    X = rng.uniform(-1.0, 1.0, size=(28, 2))
    y = np.cos(3.0 * X[:, 0]) + np.sin(2.0 * X[:, 1])
    X_test = rng.uniform(-1.0, 1.0, size=(12, 2))

    model = interpolator(max_centers=9, gamma=0.9)
    model.fit(X, y)

    assert model.predict(X_test).shape == (12,)
    assert np.all(np.isfinite(model.predict(X_test)))
