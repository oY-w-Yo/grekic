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
        kernel or g.GaussianKernel(),
        rule or g.BetaGreedyPointSelectionRule(1.0),
        1,
        **options,
    )


def test_reject_extra_columns_before_slicing():
    class Extra(g.GaussianKernel):
        def eval(self, x, y):
            return np.repeat(super().eval(x, y), 2, axis=1)

    with pytest.raises(ValueError):
        point(Extra()).fit([[0.0], [1.0]], [2.0, 1.0])


@pytest.mark.parametrize("custom", [False, True])
def test_prediction_and_expansion_respect_fitted_kernel(custom):
    calls = []

    class ColumnKernel(g.GaussianKernel):
        def eval_prod(self, x, y, v):
            calls.append(len(x))
            return super().eval_prod(x, y, v)

    kernel = ColumnKernel(gamma=2.0) if custom else g.GaussianKernel(gamma=2.0)
    model = point(kernel).fit([[0.0]], [3.0])
    query = np.array([[0.5], [0.0], [0.5]])
    expected = 3.0 * np.exp(-2.0 * query[:, 0] ** 2)
    with pytest.raises(AttributeError):
        model.kernel = g.GaussianKernel(gamma=9.0)
    np.testing.assert_allclose(model.get_kernel_expansion().eval(query), expected)
    calls.clear()
    np.testing.assert_allclose(model.predict(query), expected)
    if custom:
        assert calls


@pytest.mark.parametrize(
    "bad", [np.array([np.nan]), np.array([1j]), np.zeros((1, 1)), np.zeros((1, 1, 1))]
)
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
    with pytest.raises((ValueError, TypeError)):
        m.fit([[0.0]], [1.0])
    m.retain_fit_state = False
    m.fit([[0.0]], [1.0])


@pytest.mark.parametrize(
    "bad", [np.array([4.0, 1.0]), np.array([1.0 + 2.0j]), np.array([])]
)
def test_ambiguous_or_complex_radial_diagonal_cannot_set_the_diagonal(bad):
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
    for message in (
        "started",
        "progress iteration=1",
        "progress iteration=2",
        "residual_max=",
        "power_max=",
        "finished",
        "max_centers",
    ):
        assert message in out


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

    with pytest.raises(RuntimeError, match="fit"):
        solver.predict(np.array([[0.0]]))

    with pytest.raises(RuntimeError, match="fit"):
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
    np.testing.assert_allclose(
        state.newton_normalizers, np.diag(lower), rtol=0, atol=2e-15
    )
    np.testing.assert_allclose(state.basis_values, expected, rtol=0, atol=2e-15)


def test_result_summary_is_json_safe_and_deduplicated():
    solver = interpolator(2, gamma=0.8).fit([[0.0], [1.0], [2.0]], [1.0, -2.0, 3.0])
    summary = json.loads(json.dumps(solver.result_summary(), allow_nan=False))
    assert set(summary) == {
        "solver_type",
        "config",
        "data",
        "fit_time_sec",
        "stop_reason",
        "initial_model",
        "terminal_model",
        "retained_model",
        "history",
    }
    assert summary["config"] == solver.fit_config_
    assert summary["fit_time_sec"] == solver.fit_time_sec
    assert summary["solver_type"] == type(solver).__name__
    assert summary["data"] == {"n_samples": 3, "dimension": 1}
    assert summary["stop_reason"] == solver.stop_reason_
    assert summary["history"] == solver.history_.records_to_dicts()
    assert summary["retained_model"] == {
        "n_selected": solver.n_selected_,
        "iteration": solver.retained_iteration_,
        "selected_indices": solver.selected_indices_.tolist(),
        "kernel_coefficients": solver.selected_kernel_coefficients_.tolist(),
        "quality": solver.history_.records[solver.retained_iteration_ - 1].quality(),
    }


def test_external_point_kernel_uses_only_public_methods():
    class External:
        def eval(self, x, y):
            return 1 + x @ y.T

        def diagonal(self, x):
            return 1 + np.sum(x**2, axis=1)

        def eval_prod(self, x, y, c):
            return self.eval(x, y) @ c

        def to_dict(self):
            return {"name": "affine"}

    kernel = External()
    model = g.GreKInterpolator(kernel, g.BetaGreedyPointSelectionRule(1.0), 2).fit(
        [[0.0], [1.0]], [1.0, 3.0]
    )
    for evaluate in (model.predict, model.get_kernel_expansion().eval):
        np.testing.assert_allclose(evaluate([[0.5]]), [2.0], atol=0, rtol=2e-15)
    kernel.eval = lambda x, y: np.zeros((len(x), 2))
    with pytest.raises(ValueError, match="shape"):
        point(kernel).fit([[0.0]], [1.0])
