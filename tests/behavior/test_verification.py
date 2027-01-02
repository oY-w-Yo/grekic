"""B. Verify retained prefixes against independently reconstructed solutions."""

import math

import numpy as np
import pytest

import grekic as g
from grekic.analysis import verify_iteration

from ..factories import solver_for_values
from ..kernels import FeatureKernel


def test_earlier_prefix_division_underflow_does_not_invalidate_delivered_model():
    x = np.array([[2.0**500, 0.0], [1.0, 1.0]])
    y = np.array([2.0**-100, 2.0**-599])
    solver = g.GreKInterpolator(
        FeatureKernel(),
        g.BetaGreedyPointSelectionRule(1.0),
        2,
        model_selection_rule=g.KeepLastModelSelectionRule(),
        retain_fit_state=True,
    ).fit(x, y, preselected_indices=[0])
    np.testing.assert_array_equal(solver.predict(x), y)
    before = solver.result_summary(), solver.predict_summary()
    assert solver.retained_state_.at_iteration(0).n_selected == 1
    with pytest.raises(
        FloatingPointError, match="Iteration 0 back substitution.*underflow"
    ):
        verify_iteration(solver, 0)
    assert (solver.result_summary(), solver.predict_summary()) == before
    np.testing.assert_array_equal(
        verify_iteration(solver, 1)["representer_residual"], [0, 0]
    )


def test_prefix_loses_coefficient_only_during_original_scale_restoration():
    x = np.array([[2.0**500, 0.0], [1.0, 1.0]])
    y = np.array([2.0**-100, 2.0**-200])
    model, args = solver_for_values(
        "normalize_conditions",
        x,
        y,
        kernel=FeatureKernel(),
        model_selection_rule=g.KeepLastModelSelectionRule(),
        retain_fit_state=True,
    )
    model.fit(*args, preselected_indices=[0])
    state = model.retained_state_.at_iteration(0)
    np.testing.assert_array_equal(state.kernel_coefficients(), [2.0**-600])
    predicted = model.predict(x)
    previous = model.result_summary(), model.predict_summary()
    with pytest.raises(FloatingPointError, match="Iteration 0.*scale"):
        verify_iteration(model, 0)
    assert (model.result_summary(), model.predict_summary()) == previous
    np.testing.assert_array_equal(model.predict(x), predicted)
    assert np.isfinite(verify_iteration(model, 1)["representer_residual"]).all()


def test_verification_reuses_bound_parameters_at_every_prefix(tmp_path):
    x = np.array([[0.0], [1.0]])
    weights = np.array([2.0, 3.0])
    model = g.GreKCollocator(
        g.GaussianKernel(),
        g.BetaGreedyPointSelectionRule(1),
        2,
        model_selection_rule=g.KeepLastModelSelectionRule(),
        retain_fit_state=True,
    ).fit(x, g.Operator(value=weights), [2.0, 6.0], preselected_indices=[0])
    weights[:] = 0
    model.save(tmp_path / "compact")
    with pytest.warns(RuntimeWarning):
        model.save(tmp_path / "full", mode="full")
    compact = model.load(tmp_path / "compact")
    full = model.load(tmp_path / "full")
    for solver in (model, compact, full):
        np.testing.assert_allclose(solver.predict(x), [1, 2], rtol=2e-15)
        np.testing.assert_allclose(
            solver.evaluate(g.Operator(value=1), x), [1, 2], rtol=2e-15
        )
    with pytest.raises(RuntimeError, match="full"):
        verify_iteration(compact, 0)
    for solver in (model, full):
        # The preselected site gives exp(-x²). The second row requires 3u(1).
        for step, expected in enumerate(([0.0, 6 - 3 / math.e], [0.0, 0.0])):
            report = verify_iteration(solver, step)
            for name in ("newton_residual", "representer_residual"):
                np.testing.assert_allclose(report[name], expected, atol=3e-15, rtol=0)


@pytest.mark.parametrize("kind", ["point", "raw"])
@pytest.mark.parametrize("pre", [False, True])
@pytest.mark.parametrize("rollback", [False, True])
def test_reconstruction_does_not_replace_recorded_quality(kind, pre, rollback):
    d = 1.0 if pre else 2.0
    x = np.array([[d, 0.0, 0.0], [0.0, d, 0.0], [1.0, 1.0, 1.0]])
    y = [d * 2.0**54, -d * 2.0**54, 1.0]
    model, data = solver_for_values(
        kind,
        x,
        y,
        beta=0,
        kernel=FeatureKernel(),
        retain_fit_state=True,
        residual_max_tol=0.0 if rollback else 0.5,
    )
    model.fit(*data, preselected_indices=[0, 1] if pre else None)
    step = 0 if pre else 2
    assert model.retained_iteration_ == step
    report = verify_iteration(model, step)
    assert report["raw"]["recorded"]["residual_max"] == 0
    for key in ("newton", "representer"):
        assert report["raw"][key]["residual_max"] == 1
        np.testing.assert_array_equal(report[key + "_residual"], [0.0, 0.0, 1.0])
    if rollback:
        assert model.n_selected_terminal_ == 3
        with pytest.raises(ValueError):
            verify_iteration(model, step + 1)
    else:
        assert model.stop_reason_ == "accuracy_reached"


@pytest.mark.parametrize("kind", ["point", "raw", "normalize_conditions"])
def test_report_preserves_the_original_record_when_the_recurrence_loses_one(kind):
    m = 2.0**80
    model, args = solver_for_values(
        kind,
        [[-4.0], [4.0], [0.0]],
        [m, -m, 1.0],
        retain_fit_state=True,
        residual_max_tol=0.75,
        model_selection_rule=g.KeepLastModelSelectionRule(),
    )
    model.fit(*args)
    before = model.result_summary()
    assert model.retained_iteration_ == 2 and model.stop_reason_ == "accuracy_reached"
    report = verify_iteration(model, 2)
    raw = report.get("normalized", report["raw"])
    assert raw["recorded"]["residual_max"] == 0
    # Symmetric centers and antisymmetric targets give zero at the midpoint.
    # BLAS may round the two large contributions differently. Compare the
    # report to the actual query paths and separately check the analytic risk.
    state = model.retained_state_
    for name, values in [
        ("representer", model.predict([[-4.0], [4.0], [0.0]])),
        ("newton", state.basis_values @ state.newton_coefficients),
    ]:
        residual = np.array([m, -m, 1.0]) - values
        np.testing.assert_array_equal(report[name + "_residual"], residual)
        assert raw[name]["residual_max"] == max(abs(residual)) > 0.75
    assert model.result_summary() == before


@pytest.mark.parametrize("mode", ["normalize_conditions"])
def test_bound_derivatives_and_both_scales_at_every_prefix(mode):
    # Gaussian K(0,0)=1, and its derivative representer is orthogonal to the
    # value representer, with norm sqrt(2). Include a duplicate query row.
    data = (
        ([[0.0]], [[0.0], [0.0]]),
        (g.Operator(gradient=[1]), g.Operator(value=1)),
        ([4.0], [1.0, 1.0]),
    )
    model = g.GreKCollocator(
        g.GaussianKernel(),
        g.BetaGreedyPointSelectionRule(1),
        2,
        model_selection_rule=g.KeepLastModelSelectionRule(),
        retain_fit_state=True,
        **{mode: True},
    ).fit(*data)
    for t, r in enumerate(([4.0, 1.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 0.0])):
        rep = verify_iteration(model, t)
        for key in ("newton_residual", "representer_residual"):
            np.testing.assert_allclose(rep[key], r, atol=2e-15, rtol=0)
        for scale, divisors in [
            ("raw", np.ones(3)),
            ("normalized", np.sqrt([2, 1, 1])),
        ]:
            expected = r / divisors
            names = ["newton", "representer"]
            if t and scale == "normalized":
                names.append("recorded")
            for name in names:
                stats = rep[scale][name]
                assert stats["residual_max"] == pytest.approx(
                    max(abs(expected)), abs=2e-15
                )
                assert stats["residual_rmse"] == pytest.approx(
                    math.sqrt(expected @ expected / 3), abs=2e-15
                )
            assert rep[scale]["discrepancy_max"] < 2e-15
            assert rep[scale]["discrepancy_rmse"] < 2e-15
            assert rep[scale]["discrepancy_argmax"] in range(3)


@pytest.mark.parametrize("kind", ["point", "raw"])
def test_verify_requires_retained_state_and_uses_preselected_step_zero(kind, tmp_path):
    x, y = [[0.0], [1.0], [2.0]], [1.0, 3.0, 1.0]
    model, data = solver_for_values(kind, x, y)
    with pytest.raises(RuntimeError):
        verify_iteration(model, 0)
    model.fit(*data)
    with pytest.raises(RuntimeError, match="retain_fit_state"):
        verify_iteration(model, 0)
    model, data = solver_for_values(
        kind, x, y, retain_fit_state=True, residual_max_tol=10.0
    )
    model.fit(*data, preselected_indices=[0])
    assert model.retained_iteration_ == 0
    with pytest.raises(ValueError):
        verify_iteration(model, 1)
    for mode in ("full", "default"):
        path = tmp_path / mode
        if mode == "default":
            model.save(path)
            with pytest.raises(RuntimeError, match="full"):
                verify_iteration(model.load(path), 0)
        else:
            with pytest.warns(RuntimeWarning):
                model.save(path, mode=mode)
            report = verify_iteration(model.load(path), 0)
            np.testing.assert_allclose(
                report["representer_residual"],
                y - np.exp(-(np.arange(3.0) ** 2)),
                atol=1e-15,
                rtol=0,
            )


@pytest.mark.parametrize("kind", ["point", "raw", "normalize_conditions"])
def test_verify_recomputes_nonorthogonal_prefix_coefficients(kind):
    x = np.arange(3.0)[:, None]
    y = np.array([2.0, -1.0, 1.5])
    model, data = solver_for_values(
        kind,
        x,
        y,
        retain_fit_state=True,
        model_selection_rule=g.KeepLastModelSelectionRule(),
    )
    model.fit(*data)
    assert model.n_selected_ == 3
    # The first center is zero, so its one-term interpolant is 2 exp(-x²).
    expected = y - 2 * np.exp(-(x[:, 0] ** 2))
    report = verify_iteration(model, 1)
    for basis in ("newton", "representer"):
        np.testing.assert_allclose(report[basis + "_residual"], expected, atol=2e-15)
        assert report["raw"][basis]["residual_max"] == pytest.approx(max(abs(expected)))


@pytest.mark.parametrize("kind", ["point", "raw"])
@pytest.mark.parametrize("target", [0.0, 2.0**50])
def test_verification_compares_predictions_before_residual_rounding(kind, target):
    # The first Gram column is (25,15), and its Newton column is (5,3).
    # Simulate each rounded operation independently of the two evaluators.
    from fractions import Fraction

    x = [[5.0, 0.0], [3.0, 4.0]]
    model, data = solver_for_values(
        kind,
        x,
        [1.0, target],
        kernel=FeatureKernel(),
        retain_fit_state=True,
        residual_max_tol=2.0**51,
    )
    model.fit(*data, preselected_indices=[0])
    result = verify_iteration(model, 0)
    a = Fraction.from_float(float(Fraction(1, 5)))
    c = Fraction.from_float(float(a / 5))
    zn, zr = float(3 * a), float(15 * c)
    delta = abs(zn - zr)
    assert delta == 2.0**-53
    if target:
        assert target - zn == target - zr
    np.testing.assert_array_equal(result["newton_residual"], [0.0, target - zn])
    np.testing.assert_array_equal(result["representer_residual"], [0.0, target - zr])
    assert result["raw"]["discrepancy_argmax"] == 1
    assert result["raw"]["discrepancy_max"] == delta
    assert result["raw"]["discrepancy_rmse"] == pytest.approx(
        delta / math.sqrt(2), rel=1e-15, abs=0.0
    )


def test_verify_reconstructs_a_mixed_prefix_with_unequal_scales():
    # K(0,0)=1 and D_x D_y K(1,1)=2. The retained two-term solution
    # changes the coefficient of the preselected value representer.
    data = (
        ([[0.0]], [[1.0]]),
        (g.Operator(value=1), g.Operator(gradient=[1])),
        ([2.0], [1.0]),
    )
    model = g.GreKCollocator(
        g.GaussianKernel(),
        g.BetaGreedyPointSelectionRule(1.0),
        2,
        model_selection_rule=g.KeepLastModelSelectionRule(),
        normalize_conditions=True,
        retain_fit_state=True,
    ).fit(*data, preselected_indices=[0])
    assert model.n_selected_ == 2
    report = verify_iteration(model, 0)
    # The initial interpolant 2 exp(-x²) has derivative -4/e at x=1.
    error = 1 + 4 / math.e
    for basis in ("newton", "representer"):
        np.testing.assert_allclose(
            report[basis + "_residual"], [0.0, error], atol=2e-15
        )
        assert report["raw"][basis]["residual_max"] == pytest.approx(error)
        assert report["normalized"][basis]["residual_max"] == pytest.approx(
            error / math.sqrt(2)
        )


@pytest.mark.parametrize("mode", ["normalize_conditions"])
def test_discrepancy_scale_in_same_fit(mode):
    # Independent seventh review, probes/recheck.py. Recompute the gap on this platform.
    x = np.array(
        [
            [0.0, 0.0],
            [0.25, -0.625],
            [0.625, 0.5],
            [-0.875, 0.25],
            [0.5, -0.5],
            [-0.625, -0.875],
            [1.125, -0.125],
        ]
    )
    y = np.array([1.5, -0.25, 0.2, -0.75, 2.0, -0.3, 1.1])
    s = np.array([0.125, 32.0, 4.0, 0.25, 0.25, 64.0, 4.0])
    f = g.Operator(value=s)
    data = (x, f, y)
    m = g.GreKCollocator(
        g.GaussianKernel(),
        g.BetaGreedyPointSelectionRule(0.5),
        5,
        model_selection_rule=g.KeepLastModelSelectionRule(),
        retain_fit_state=True,
        **{mode: True},
    ).fit(*data)
    result = verify_iteration(m, 5)
    state = m.retained_state_
    delta = abs(s * (state.basis_values @ state.newton_coefficients) - m.evaluate(f, x))
    for label, metric in [("raw", delta), ("normalized", delta / s)]:
        assert result[label]["discrepancy_max"] == metric.max()
        assert result[label]["discrepancy_argmax"] == metric.argmax()
        assert result[label]["discrepancy_rmse"] == pytest.approx(
            np.linalg.norm(metric) / np.sqrt(len(x)), rel=1e-14, abs=0
        )


def test_reduced_second_derivative_prefix_uses_selected_scales_in_order():
    # On the first coordinate axis, D22_x D22_y K = 12 K for this Gaussian.
    # A two-term prefix of a longer fit exercises both unequal divisors.
    x = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    scale = np.array([1.0, 2.0, 3.0])
    y = np.array([3.0, 4.0, 5.0])
    op = g.Operator(laplacian=scale, partials={(2, 0): -scale})
    data = (x, op, y)
    model = g.GreKCollocator(
        g.GaussianKernel(),
        g.BetaGreedyPointSelectionRule(0),
        3,
        model_selection_rule=g.KeepLastModelSelectionRule(),
        normalize_conditions=True,
        retain_fit_state=True,
    ).fit(*data)
    assert model.n_selected_ == 3
    j = model.selected_indices_[:2]
    gram = 12 * np.outer(scale, scale) * np.exp(-((x[:, :1] - x[:, 0]) ** 2))
    residual = y - gram[:, j] @ np.linalg.solve(gram[np.ix_(j, j)], y[j])
    report = verify_iteration(model, 2)
    for basis in ("newton", "representer"):
        np.testing.assert_allclose(
            report[basis + "_residual"], residual, atol=4e-15, rtol=2e-14
        )


def test_actual_newton_diagonal_and_nonzero_discrepancy():
    h = 2.0**-27
    w = 0.5 + h
    x = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, w, h]])
    y = np.array([0.0, 0.0, h])

    class Linear(FeatureKernel):
        def eval(self, X, Y):
            return np.array(
                [[math.fsum(a * b for a, b in zip(u, v)) for v in Y] for u in X]
            )

        def diagonal(self, X):
            return self.eval(X, X).diagonal()

        def eval_prod(self, X, Y, c):
            return np.array([math.fsum(row * c) for row in self.eval(X, Y)])

    m = g.GreKInterpolator(
        Linear(),
        g.BetaGreedyPointSelectionRule(1),
        3,
        model_selection_rule=g.KeepLastModelSelectionRule(),
        retain_fit_state=True,
    )
    m.fit(x, y, preselected_indices=[0, 1])
    assert m.history_.records[0].normalizer == h
    assert m.retained_state_.basis_values[2, 2] == 2 * h
    np.testing.assert_array_equal(
        m.selected_kernel_coefficients_, np.array([-0.5, -w, 1]) / (2 * h)
    )
    report = verify_iteration(m, 1)
    assert report["newton_residual"][2] == -h
    assert report["representer_residual"][2] == h / 2
    assert report["raw"]["discrepancy_argmax"] == 2
    assert report["raw"]["discrepancy_max"] == 1.5 * h
