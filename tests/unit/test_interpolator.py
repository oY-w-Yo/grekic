import json
from contextlib import redirect_stdout
from io import StringIO

import numpy as np
import pytest

import grekic as g

from ..factories import interpolator
from ..kernels import FeatureKernel, quadratic_features


def point(kernel=None, rule=None, **options):
    return g.GreKInterpolator(
        kernel or g.GaussianKernel(), rule or g.BetaGreedyPointSelectionRule(1.0), 1, **options
    )


def test_reject_extra_columns_before_slicing():
    class Extra(g.GaussianKernel):
        def eval(self, x, y):
            return np.repeat(super().eval(x, y), 2, axis=1)

    with pytest.raises(ValueError):
        point(Extra()).fit([[0.0], [1.0]], [2.0, 1.0])


@pytest.mark.parametrize("bad", [np.array([np.nan]), np.array([1j]), np.zeros((1, 1, 1))])
def test_bad_prediction_does_not_replace_success(bad):
    class Bad(g.GaussianKernel):
        def eval_prod(self, x, y, v):
            if len(x) == 1:
                return bad
            return super().eval_prod(x, y, v)

    model = point(Bad()).fit([[0.0]], [1.0])
    model.predict([[1.0], [2.0]])
    previous = model.predict_summary()
    with pytest.raises((ValueError, FloatingPointError)):
        model.predict([[3.0]])
    assert model.predict_summary() == previous


def test_overflow_is_never_a_successful_infinite_prediction():
    m = point(FeatureKernel(quadratic_features)).fit([[1.0]], [1e-200])
    m.predict([[0.0], [1.0]])
    previous = m.predict_summary()
    with np.errstate(over="ignore"):
        try:
            values = m.predict([[1e200]])
        except (ValueError, FloatingPointError):
            assert m.predict_summary() == previous
        else:
            assert values[0] == pytest.approx(2.5e199)


def test_final_message_failure_is_retryable():
    class Pipe(StringIO):
        def write(self, s):
            if "finished" in s:
                raise BrokenPipeError()
            return super().write(s)

    m = point(verbose=True)
    with redirect_stdout(Pipe()), pytest.raises(BrokenPipeError):
        m.fit([[0.0]], [1.0])
    assert not m.is_fitted_
    m.fit([[0.0]], [1.0])


def test_failed_full_save_leaves_no_partial_file(tmp_path):
    class Local(g.BetaGreedyPointSelectionRule):
        pass

    m = point(rule=Local(1.0)).fit([[0.0]], [1.0])
    dest = tmp_path / "saved"
    point().fit([[0.0]], [2.0]).save(dest)
    old = dest.read_bytes()
    for path in [dest, tmp_path / "other"]:
        with pytest.warns(RuntimeWarning), pytest.raises((TypeError, AttributeError)):
            m.save(path, mode="full")
        assert list(tmp_path.iterdir()) == [dest]
        assert dest.read_bytes() == old
    np.testing.assert_allclose(g.GreKInterpolator.load(dest).predict([[0.0]]), [2.0])


def test_mutable_options_are_checked_at_fit():
    m = point()
    m.retain_fit_state = "False"
    with pytest.raises(TypeError):
        m.fit([[0.0]], [1.0])
    m.retain_fit_state = False
    m.fit([[0.0]], [1.0])


@pytest.mark.parametrize("bad", [np.array([4.0, 1.0]), np.array([1.0 + 2.0j]), np.array([])])
def test_ambiguous_or_complex_radial_diagonal_cannot_set_the_pivot(bad):
    class BadProfile(g.GaussianKernel):
        def evaluate_distances(self, r):
            return bad

    solver = point(BadProfile())
    with pytest.raises(ValueError):
        solver.fit([[0.0], [1.0]], [1.0, 1.0])
    assert not solver.is_fitted_


def test_default_verbose_false_produces_no_stdout(capsys):
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([1.0, -2.0, 3.0])
    solver = interpolator(max_centers=2)

    solver.fit(X, y)

    captured = capsys.readouterr()
    assert captured.out == ""


def test_verbose_true_reports_started_progress_and_finished(capsys):
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([1.0, -2.0, 3.0])
    solver = interpolator(max_centers=2, verbose=True, report_every=1)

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
        interpolator(max_centers=1, report_every=report_every)


@pytest.mark.parametrize("residual_tol", [-1.0, float("nan")])
def test_residual_tol_must_be_finite_and_nonnegative(residual_tol):
    with pytest.raises(ValueError, match="residual_tol"):
        interpolator(max_centers=1, residual_tol=residual_tol)


def test_predict_before_fit_raises_clear_error():
    solver = interpolator(max_centers=1)

    with pytest.raises(RuntimeError, match="before fit"):
        solver.predict(np.array([[0.0]]))

    with pytest.raises(RuntimeError, match="before fit"):
        solver.result_summary()


def test_state_normalizers_and_evaluate_basis_at_points_match_state_candidates():
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([1.0, -2.0, 3.0])
    solver = interpolator(max_centers=2, gamma=0.8, retain_fit_state=True)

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
    solver = interpolator(max_centers=2, gamma=0.8, store_cond=True, retain_fit_state=True)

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
