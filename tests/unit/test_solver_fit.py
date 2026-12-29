import json

import numpy as np
import pytest

from grekic import GaussianKernel, GreKInterpolator, point_selection_rule_from_config


def _make_solver(max_centers, *, gamma=1.0, model_selection_rule=None, **extra_kwargs):
    kwargs = {}
    if model_selection_rule is not None:
        kwargs["model_selection_rule"] = model_selection_rule
    kwargs.update(extra_kwargs)
    return GreKInterpolator(
        kernel=GaussianKernel(gamma=gamma),
        point_selection_rule=point_selection_rule_from_config("f_greedy"),
        max_centers=max_centers,
        **kwargs,
    )


def test_default_verbose_false_produces_no_stdout(capsys):
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([1.0, -2.0, 3.0])
    solver = _make_solver(max_centers=2)

    solver.fit(X, y)

    captured = capsys.readouterr()
    assert captured.out == ""


def test_verbose_true_reports_started_progress_and_finished(capsys):
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([1.0, -2.0, 3.0])
    solver = _make_solver(max_centers=2, verbose=True, report_every=1)

    solver.fit(X, y)

    out = capsys.readouterr().out
    assert "[GreKInterpolator] started" in out
    assert "n_training_points=3" in out
    assert "max_centers=2" in out
    assert "point_selection=f_greedy" in out
    assert "model_selection=keep_best_rmax" in out
    assert "[GreKInterpolator] progress iteration=1/2" in out
    assert "[GreKInterpolator] progress iteration=2/2" in out
    assert "selected_candidate_index=" in out
    assert "residual_rmse=" in out
    assert "residual_max=" in out
    assert "power_max=" in out
    assert "[GreKInterpolator] finished" in out
    assert "stop_reason=max_centers" in out
    assert "n_selected_full=2" in out
    assert "retained_iteration=2" in out
    assert "retained_centers=2" in out
    assert "retained_residual_rmse=" in out


@pytest.mark.parametrize("report_every", [0, -1, 1.5, True])
def test_report_every_must_be_positive_integer(report_every):
    with pytest.raises(ValueError, match="report_every"):
        _make_solver(max_centers=1, report_every=report_every)


@pytest.mark.parametrize("residual_tol", [-1.0, float("nan")])
def test_residual_tol_must_be_finite_and_nonnegative(residual_tol):
    with pytest.raises(ValueError, match="residual_tol"):
        _make_solver(max_centers=1, residual_tol=residual_tol)


def test_predict_before_fit_raises_clear_error():
    solver = _make_solver(max_centers=1)

    with pytest.raises(RuntimeError, match="before fit"):
        solver.predict(np.array([[0.0]]))

    with pytest.raises(RuntimeError, match="before fit"):
        solver.result_summary()


def test_state_normalizers_and_evaluate_basis_at_points_match_state_candidates():
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([1.0, -2.0, 3.0])
    solver = _make_solver(max_centers=2, gamma=0.8, retain_fit_state=True)

    solver.fit(X, y)

    state = solver.retained_state_
    idx = state.selected_candidate_indices
    gram = np.exp(-0.8 * (X - X.T) ** 2)
    lower = np.linalg.cholesky(gram[np.ix_(idx, idx)])
    expected = np.linalg.solve(lower, gram[idx]).T
    assert state.newton_normalizers.shape == (solver.n_selected_,)
    assert state.basis_values.shape == (len(X), solver.n_selected_)
    np.testing.assert_allclose(state.newton_normalizers, np.diag(lower), rtol=0, atol=2e-15)
    np.testing.assert_allclose(state.basis_values, expected, rtol=0, atol=2e-15)
    basis = solver.get_newton_expansion().basis
    np.testing.assert_allclose(basis.eval(X), expected, rtol=0, atol=2e-15)


def test_result_summary_is_json_safe_and_deduplicated():
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([1.0, -2.0, 3.0])
    solver = _make_solver(max_centers=2, gamma=0.8, store_cond=True, retain_fit_state=True)

    solver.fit(X, y)
    summary = solver.result_summary()

    json.dumps(summary, allow_nan=False)
    assert list(summary.keys()) == [
        "data",
        "solver_type",
        "config",
        "stop_reason",
        "fit_time_sec",
        "initial_model",
        "terminal_model",
        "model",
        "training_history",
    ]
    assert summary["data"] == {"n_training_points": 3, "dim": 1}
    assert summary["solver_type"] == "GreKInterpolator"
    assert summary["config"]["max_centers"] == 2
    assert summary["config"]["kernel"]["kernel_type"] == "gaussian"
    assert summary["config"]["point_selection"]["rule_name"] == "f_greedy"
    assert summary["stop_reason"] == solver.stop_reason_
    assert summary["fit_time_sec"] == solver._fit_time_sec

    model = summary["model"]
    assert list(model.keys()) == [
        "n_selected_centers",
        "selected_candidate_indices",
        "kernel_coefficients",
        "quality",
    ]
    assert model["n_selected_centers"] == solver.n_selected_
    assert model["selected_candidate_indices"] == [
        int(index) for index in solver.retained_state_.selected_candidate_indices
    ]
    assert model["kernel_coefficients"]["count"] == solver.n_selected_
    assert "kernel" not in model
    record = solver.history_.records[solver.retained_iteration_ - 1]
    expected_quality = {
        "residual_rmse": record.residual_rmse,
        "residual_max": record.residual_max,
        "power_max": record.power_max,
        "condition_number": record.condition_number,
    }
    assert model["quality"] == expected_quality
    assert summary["training_history"] == solver.history_.records_to_dicts()
    assert "history" not in summary
    assert "n_selected_full_path" not in summary
