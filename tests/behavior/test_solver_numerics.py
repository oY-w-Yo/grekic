"""B and E. Normalization, representability and conditioning of solver results."""

import numpy as np
import pytest

import grekic as g
from grekic.utils import estimate_cond

from ..factories import solver_for_values
from ..kernels import FeatureKernel


@pytest.mark.parametrize("kind", ["point", "raw"])
@pytest.mark.parametrize("signs", [[1, 1], [1, -1, 1]])
def test_prefix_replays_finite_residual_updates(kind, signs, tmp_path):
    # The first m Riesz representers are orthonormal. Summing their contributions
    # before subtracting can overflow even for a representable residual.
    m = len(signs)
    x = np.eye(m + 2)
    x[-1, :m] = signs
    a = 1.5 * 2.0**1023
    y = [a] * m + [0.0, a]
    expected = np.zeros(len(x))
    expected[-1] = (1 - sum(signs)) * a
    solver, args = solver_for_values(
        kind, x, y, kernel=FeatureKernel(), beta=0, budget=m + 1, retain_fit_state=True
    )
    solver.fit(*args, preselected_indices=list(range(m)))
    assert solver.retained_iteration_ == 0 and len(solver.history_) > 0
    np.testing.assert_array_equal(solver.retained_state_.residual, expected)
    path = tmp_path / "prefix.pkl"
    with pytest.warns(RuntimeWarning, match="Full save"):
        solver.save(path, mode="full")
    restored = type(solver).load(path)
    np.testing.assert_array_equal(restored.retained_state_.residual, expected)


@pytest.mark.parametrize("dtype, small", [(np.float16, 0.125), (np.float32, 1e-40)])
def test_condition_uses_represented_gram_entries_in_double_precision(dtype, small):
    # The second eigenvalue is the value as represented, including rounding.
    gram = np.diag(np.array([1.0, small], dtype=dtype))
    expected = 1.0 / float(dtype(small))
    assert estimate_cond(gram) == pytest.approx(expected, rel=1e-14)


@pytest.mark.parametrize(
    "bad",
    [
        np.ones((1, 2)),
        np.eye(2, dtype=complex),
        np.diag([1.0, np.nan]),
        np.diag([1.0, np.inf]),
    ],
)
def test_invalid_condition_gram_is_rejected(bad):
    with pytest.raises(ValueError):
        estimate_cond(bad)


@pytest.mark.parametrize(
    "values,median,mean",
    [
        ([1e200, 1e-200, 1e-200], 1e-200, 1e200 / 3),
        ([1e200, -1e200, 3e-200], 3e-200, 1e-200),
        ([1e200, 1e-200, 3e-200, -1e200], 2e-200, 1e-200),
        ([1e308, 1e308], 1e308, 1e308),
        ([np.finfo(float).max] * 3, np.finfo(float).max, np.finfo(float).max),
    ],
)
def test_summary_preserves_small_values_and_avoids_overflow(values, median, mean):
    # Off-diagonal Gaussian values underflow to zero, so alpha = y exactly.
    x = np.arange(len(values), dtype=float)[:, None]
    solver = g.GreKInterpolator(
        g.GaussianKernel(gamma=1000.0),
        g.BetaGreedyPointSelectionRule(0.0),
        len(x),
        model_selection_rule=g.KeepLastModelSelectionRule(),
    ).fit(x, values)
    with np.errstate(over="raise", invalid="raise"):
        exported = solver.result_summary()["retained_model"]["kernel_coefficients"]
    np.testing.assert_array_equal(exported, values)
    # Statistics now belong to the caller. Check that the exported numbers
    # suffice for both cancellation-sensitive and very large averages.
    import statistics
    from fractions import Fraction

    exact = [Fraction(x) for x in exported]
    assert float(statistics.median(exact)) == pytest.approx(median, rel=1e-15, abs=0)
    assert float(statistics.mean(exact)) == pytest.approx(mean, rel=1e-15, abs=0)


def test_lost_signal_is_not_eligible_as_mathematical_zero():
    kind = "normalize_conditions"
    x = 2.0**500 * np.eye(2)
    model, data = solver_for_values(
        kind, x, [0, 2.0**-600], kernel=FeatureKernel(), beta=0.5
    )
    with pytest.raises(FloatingPointError, match="targets"):
        model.fit(*data)
    assert not model.is_fitted_


@pytest.mark.parametrize("kind", ["point", "raw", "normalize_conditions"])
def test_unrepresentable_coefficient_fails_before_publication(kind):
    x = [[2.0**500]]
    model, data = solver_for_values(kind, x, [2.0**-100], kernel=FeatureKernel())
    with pytest.raises(FloatingPointError, match="coefficient"):
        model.fit(*data)
    assert not model.is_fitted_
    with pytest.raises(RuntimeError):
        _ = model.history_
    with pytest.raises(RuntimeError):
        model.result_summary()
    # Retry with the smallest positive representable coefficient.
    _, valid = solver_for_values(kind, x, [2.0**-74], kernel=FeatureKernel())
    model.fit(*valid)
    assert model.selected_kernel_coefficients_.item() == 2.0**-1074
    assert model.predict(x).item() == 2.0**-74


@pytest.mark.parametrize("x", [1.75, 2.0])
def test_initial_diagnostics_do_not_roundtrip_the_target(x):
    y = np.finfo(float).max
    model, data = solver_for_values(
        "normalize_conditions", [[x]], [y], kernel=FeatureKernel()
    )
    model.fit(*data)
    assert model.result_summary()["initial_model"] == {"n_selected": 0}
    assert model.history_.records[0].selected_abs_residual == y / x
    assert model.predict([[x]]).item() == y


def test_large_gram_condition_number_has_representable_ratio():
    X = np.sqrt(1.4e308) * np.array([[1.0, 0.0], [0.5, np.sqrt(0.75)]])
    with np.errstate(over="raise"):
        # G = scale * [[1,.5],[.5,1]], so kappa = 1.5/.5
        assert estimate_cond(X @ X.T) == pytest.approx(3.0, abs=0.0, rel=5e-15)


def test_condition_diagnostic_is_optional_and_cannot_change_path(monkeypatch):
    x = np.arange(3.0)[:, None]
    y = np.array([1.0, -2.0, 0.5])

    def fit():
        return g.GreKInterpolator(
            g.GaussianKernel(gamma=1.0),
            g.BetaGreedyPointSelectionRule(1.0),
            3,
            model_selection_rule=g.KeepLastModelSelectionRule(),
        ).fit(x, y)

    s = fit()
    grams = []
    for i in range(1, 4):
        rows = x[s.selected_indices_[:i]]
        G = np.exp(-((rows - rows.T) ** 2))
        np.testing.assert_allclose(estimate_cond(G), np.linalg.cond(G), rtol=5e-15)
        grams.append(G)
    monkeypatch.setattr(np.linalg, "eigvalsh", lambda M: np.arange(len(M), dtype=float))
    missing = fit()
    for G in grams:
        with pytest.warns(RuntimeWarning, match="eigenvalue") as warnings:
            condition = estimate_cond(G)
        assert np.isnan(condition) and len(warnings) == 1
    assert missing.history_ == s.history_
    assert all(not hasattr(r, "condition_number") for r in missing.history_.records)
    assert missing.stop_reason_ == s.stop_reason_
    np.testing.assert_array_equal(missing.selected_centers_, s.selected_centers_)
    np.testing.assert_array_equal(
        missing.selected_kernel_coefficients_, s.selected_kernel_coefficients_
    )


@pytest.mark.parametrize("kind", ["point", "raw"])
def test_accuracy_can_stop_after_the_best_prefix(kind):
    # K(i,j) = 2^(-(i-j)^2). The preselected section gives 1/16 at 2.
    # After adding 1 the two coefficients are (1/3, 4/3), giving 11/16.
    model, data = solver_for_values(
        kind,
        [[0.0], [1.0], [2.0]],
        [1.0, 1.5, -7 / 8],
        kernel=g.GaussianKernel(gamma=np.log(2)),
        power_max_tol=0.9,
        residual_max_tol=0.5,
        stopping_mode="any",
    )
    model.fit(*data, preselected_indices=[0])
    summary = model.result_summary()
    assert summary["stop_reason"] == "accuracy_reached"
    assert len(model.history_) == 1 and model.retained_iteration_ == 0
    quality = [
        model.retained_quality_,
        summary["terminal_model"]["quality"],
        summary["retained_model"]["quality"],
    ]
    assert [q["power_max"] <= 0.9 or q["residual_max"] <= 0.5 for q in quality] == [
        False,
        True,
        False,
    ]
    np.testing.assert_allclose(
        [q["residual_max"] for q in quality], [1, 25 / 16, 1], rtol=2e-15, atol=0
    )
    np.testing.assert_allclose(model.predict([[2.0]]), [1 / 16], rtol=2e-15, atol=0)


@pytest.mark.parametrize("enabled", [False, True])
def test_external_rule_uses_prefix_condition_numbers(enabled):
    class ByCondition:
        rule_name = "by_condition"

        def to_dict(self):
            return {"name": self.rule_name}

        def select(self, records):
            assert all("condition_number" not in row for row in records)
            self.seen = []
            indices = []
            for row in records:
                indices.append(row["selected_candidate_index"])
                X = np.asarray(indices)[:, None]
                gram = 2.0 ** (-((X - X.T) ** 2))
                self.seen.append(estimate_cond(gram) if enabled else None)
            ok = [r for r, c in zip(records, self.seen) if c is not None and c <= 2]
            row = (ok or records)[-1]
            return g.ModelSelectionResult(
                row["iteration"],
                row["n_selected"],
                "size",
                row["n_selected"],
                self.rule_name,
            )

    # The 2x2 Gram with off-diagonal 1/2 has eigenvalues 1/2 and 3/2.
    rule = ByCondition()
    model, data = solver_for_values(
        "point",
        [[0.0], [1.0]],
        [1.0, -1.0],
        kernel=g.GaussianKernel(gamma=np.log(2)),
        model_selection_rule=rule,
    )
    model.fit(*data)
    assert len(rule.seen) == len(model.history_)
    if enabled:
        np.testing.assert_allclose(rule.seen, [1.0, 3.0], rtol=2e-15, atol=0)
    else:
        assert rule.seen == [None, None]
    assert model.retained_iteration_ == (1 if enabled else 2)
    centers = model.selected_centers_
    assert estimate_cond(model.kernel.eval(centers, centers)) == pytest.approx(
        1.0 if enabled else 3.0, rel=2e-15, abs=0
    )
