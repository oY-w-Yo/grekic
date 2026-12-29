"""C1–C8: independent checks on explicit finite-dimensional representers."""

import numpy as np
import pytest

from grekic.greedy import (
    BestScoreModelSelectionRule,
    BetaGreedyPointSelectionRule,
    KeepLastModelSelectionRule,
    ModelSelectionResult,
    PointSelectionResult,
)
from grekic.greedy.model_fitting import fit_greedy_model
from grekic.greedy.path_construction import (
    GreedyState,
    compute_newton_basis_values,
    run_greedy_process,
)

from .references import projection


def fit(G, y, *, beta=0, budget=None, model=None, **options):
    return fit_greedy_model(
        targets=y,
        diagonal=G.diagonal(),
        column=lambda i: G[:, i],
        max_terms=len(G) if budget is None else budget,
        point_selection_rule=BetaGreedyPointSelectionRule(beta),
        model_selection_rule=model or KeepLastModelSelectionRule(),
        retain_fit_state=True,
        **options,
    )


def extend(state, G, steps, rule, **options):
    return run_greedy_process(
        state=state,
        n_candidates=len(G),
        max_steps=steps,
        point_selection_rule=rule,
        residual_tol=0.0,
        basis_builder=lambda i: compute_newton_basis_values(
            state=state,
            selected_candidate_index=i,
            raw_column=G[:, i],
            power_tol=0.0,
        ),
        **options,
    )


def best_index(beta, r, p, eligible):
    a, q = np.abs(r[eligible]), p[eligible]
    if beta == np.inf:
        scores = a / q
    else:
        scores = a**beta * q ** (1.0 - beta)
    return eligible[np.argmax(scores)]


@pytest.mark.parametrize("beta", [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, np.inf])
def test_every_prefix_matches_independent_qr_and_segmented_execution(beta):
    rng = np.random.default_rng(42)
    W = rng.normal(size=(8, 8)) + 4 * np.eye(8)
    f = rng.normal(size=8)
    G, y = W @ W.T, W @ f
    result = fit(G, y, beta=beta, power_tol=0.0)
    # For this well-conditioned 8D system, use a margin proportional to the
    # number of terms and the operator/target scales, including at exact zeros.
    eps = 32 * len(W) * np.finfo(float).eps
    v, u = np.linalg.norm(W, 2), np.linalg.norm(f)
    idx = []
    r, p, error = y, np.linalg.norm(W, axis=1), u
    assert len(result.history) == len(W)
    for t, record in enumerate(result.history.records, 1):
        chosen = best_index(beta, r, p, [i for i in range(len(G)) if i not in idx])
        assert record.selected_candidate_index == chosen
        assert record.selected_power == pytest.approx(p[chosen], abs=eps * v, rel=0.0)
        assert record.selected_abs_residual == pytest.approx(
            abs(r[chosen]), abs=eps * v * u, rel=0.0
        )
        before, previous_power = error, p
        idx.append(chosen)
        B, a, r, p, error = projection(W, f, idx)
        state = result.retained_state.at_iteration(t)
        np.testing.assert_array_equal(state.selected_candidate_indices, idx)
        np.testing.assert_allclose(state.basis_values, B, rtol=0.0, atol=eps * v)
        np.testing.assert_allclose(state.newton_coefficients, a, rtol=0.0, atol=eps * u)
        np.testing.assert_allclose(state.residual, r, rtol=0.0, atol=eps * v * u)
        np.testing.assert_allclose(state.power_candidates_sq, p**2, rtol=0.0, atol=eps * v**2)
        np.testing.assert_array_equal(state.power_candidates_sq[idx], 0.0)
        assert np.all(p <= previous_power + eps * v)
        assert np.all(np.abs(r) <= error * p + eps * v * u)
        assert before**2 - error**2 == pytest.approx(record.coefficient**2, rel=0.0, abs=eps * u**2)
        assert record.residual_rmse == pytest.approx(
            np.linalg.norm(r) / np.sqrt(len(r)), abs=eps * v * u, rel=0.0
        )
        assert record.residual_max == pytest.approx(np.max(np.abs(r)), abs=eps * v * u, rel=0.0)
        assert record.power_max == pytest.approx(p.max(), abs=eps * v, rel=0.0)
        ref = np.linalg.solve(G[np.ix_(idx, idx)], y[idx])
        np.testing.assert_allclose(state.representer_coefficients(), ref, atol=eps * u, rtol=eps)

    state = GreedyState.from_initial_data(
        targets=y, initial_power_candidates_sq=G.diagonal(), max_centers=len(G)
    )
    rule = BetaGreedyPointSelectionRule(beta)
    first, second = extend(state, G, 3, rule), extend(state, G, 5, rule)
    assert len(first.history) == 3 and len(second.history) == 5
    assert [(r.iteration, r.n_selected) for r in second.history.records] == [
        (j, 3 + j) for j in range(1, 6)
    ]
    for name in (
        "selected_candidate_indices",
        "basis_values",
        "newton_coefficients",
        "residual",
        "power_candidates_sq",
    ):
        np.testing.assert_array_equal(getattr(state, name), getattr(result.retained_state, name))


@pytest.mark.parametrize("third, winner", [([0.0, 0.0, 3.0], 2), ([0.0, np.sqrt(35) / 2, 0.5], 0)])
def test_p_greedy_uses_current_power_not_initial_diagonal(third, winner):
    W = np.array([[1.0, 0.0, 0.0], [0.0, 5.0, 0.0], third])
    result = fit(W @ W.T, [10.0, 1.0, 2.0], budget=2)
    assert list(result.selected_indices) == [1, winner]
    assert result.history.records[0].power_max == pytest.approx(
        max(1.0, third[2]), abs=3e-15, rel=0.0
    )


@pytest.mark.parametrize("pre", [{0, 1}, [0, 1, 1], np.array([1, 0])])
def test_preselection_pivots_by_solve_scale_and_ignores_enumeration(pre):
    G = np.diag([1.0, 4.0, 9.0])
    raw = fit(G, [0.0, 0.0, 4.0], preselected_indices=pre, scales=np.array([1.0, 2.0, 3.0]))
    assert list(raw.selected_indices) == [1, 0, 2]
    first = raw.history.records[0]
    assert (first.iteration, first.n_selected) == (1, 3)
    assert (first.selected_power, first.normalizer) == (1.0, 3.0)
    assert raw.initial_quality["normalized_residual_max"] == 4.0 / 3
    assert raw.initial_quality["raw_residual_max"] == raw.initial_quality["residual_max"] == 4.0
    assert raw.initial_quality["normalized_power_max"] == 1.0
    initial = raw.retained_state.at_iteration(0)
    assert initial.n_selected == 2
    np.testing.assert_array_equal(initial.initial_power_candidates_sq, [1.0, 4.0, 9.0])
    np.testing.assert_array_equal(initial.power_candidates_sq, [0.0, 0.0, 9.0])
    normalized = fit(
        np.eye(3),
        [0.0, 0.0, 4.0 / 3],
        preselected_indices=pre,
        scales=np.array([1.0, 2.0, 3.0]),
        normalize_conditions=True,
    )
    assert list(normalized.selected_indices) == [0, 1, 2]
    assert normalized.initial_quality["raw_power_max"] == 3.0
    assert normalized.initial_quality["residual_max"] == 4.0 / 3


def test_preselection_pivot_recomputed_after_every_choice():
    W = np.array([[0.0, 2.0, 0.0], [3.0, 0.0, 0.0], [2.0, 0.0, 0.5]])
    # 1 has greatest norm. Removing its projection leaves 0 larger than 2.
    result = fit(W @ W.T, [1.0, 3.0, 2.0], preselected_indices=[2, 0, 1])
    assert list(result.selected_indices) == [1, 0, 2]
    assert result.retained_iteration == len(result.history) == 0
    assert result.n_initial == result.n_terminal == result.n_selected == 3
    with pytest.raises(ValueError, match=r"\[0, 0\]"):
        result.retained_state.at_iteration(1)


def test_preselection_small_positive_relative_pivot_warns_once():
    G = np.eye(3)
    G[0, 1] = G[1, 0] = np.nextafter(1.0, 0.0)
    with pytest.warns(RuntimeWarning, match="machine epsilon") as captured:
        result = fit(G, [1.0, 1.0, 0.0], preselected_indices=[1, 0], power_tol=1.0, budget=2)
    assert len(captured) == 1
    assert result.n_selected == 2
    assert result.retained_state.newton_normalizers[-1] > 0


@pytest.mark.parametrize("bad", [[1.0], [1, True], [[0]], "0", np.array([[1]]), [-1], [2]])
def test_invalid_preselection(bad):
    with pytest.raises((ValueError, IndexError), match="preselected_indices"):
        fit(np.eye(2), [1.0, 2.0], preselected_indices=bad)


def test_preselection_failure_is_not_partial_initialization():
    with pytest.raises(ValueError, match="budget"):
        fit(np.eye(2), [1.0, 2.0], preselected_indices={0, 1}, budget=1)
    with pytest.raises(ValueError, match="pivot"):
        fit(np.ones((2, 2)), [1.0, 1.0], preselected_indices={0, 1})
    with pytest.raises(ValueError, match="power_too_small"):
        fit(np.eye(2), [1.0, 1.0], power_tol=1.0)


def test_preselection_stops_only_after_initialization_and_empty_start_must_extend():
    G = np.eye(3)
    init = fit(G, [0.0, 0.0, 0.0], preselected_indices=[1, 2], residual_tol=1.0)
    assert list(init.selected_indices) == [1, 2]
    assert len(init.history) == init.retained_iteration == 0
    assert init.initial_quality == init.terminal_quality == init.retained_quality
    empty = fit(G, [0.0, 0.0, 0.0], preselected_indices=[], residual_tol=1.0)
    assert empty.n_selected == 1
    assert empty.stop_reason == "residual_too_small"


def test_current_precision_checks_do_not_latch_and_all_does_not_mean_any():
    # After selecting 0, max residual=1 and power=1. After selecting 1
    # the residual grows to 1.5 while power falls below 0.9.
    G = np.array([[2.0, 0.0, 0.0], [0.0, 1.0, 0.5], [0.0, 0.5, 1.0]])
    results = [
        fit(G, [0.0, 1.0, -1.0], residual_max_tol=1.0, power_max_tol=0.9, stopping_mode=m)
        for m in ("any", "all")
    ]
    assert [r.n_selected for r in results] == [1, 3]
    assert results[1].history.records[1].residual_max == 1.5
    for mode in ("any", "all"):
        assert fit(np.eye(2), [0.0, 0.0], stopping_mode=mode).n_selected == 2


def test_original_norms_for_extreme_magnitudes_and_active_scale_for_stops():
    for scale in [1e-200, 1e200]:
        result = fit(np.eye(2), [scale, scale], residual_tol=scale / 2)
        assert result.n_selected == 2
        assert result.history.records[0].residual_rmse == pytest.approx(
            scale / np.sqrt(2.0), rel=3e-15, abs=0.0
        )
    raw = fit(
        np.diag([4.0, 9.0]),
        [1.0, 0.0],
        scales=np.array([2.0, 3.0]),
        preselected_indices=[1],
        residual_max_tol=0.75,
    )
    full = fit(
        np.eye(2),
        [0.5, 0.0],
        scales=np.array([2.0, 3.0]),
        normalize_conditions=True,
        preselected_indices=[1],
        residual_max_tol=0.75,
    )
    assert (raw.n_selected, full.n_selected) == (2, 1)


def test_rank_deficient_compatible_problem_uses_only_positive_power_in_a_tie():
    W = np.array([[1.0, 0.0], [2.0, 0.0], [0.0, 1.0]])
    f = np.array([1.0, 0.0])
    result = fit(W @ W.T, W @ f, beta=1.0, budget=3)
    assert list(result.selected_indices) == [1, 2]
    assert result.stop_reason == "power_too_small"
    basis = result.retained_state.basis_values
    np.testing.assert_array_equal(basis, W)
    np.testing.assert_array_equal(basis @ result.retained_state.newton_coefficients, W @ f)
    ratio = fit(W @ W.T, W @ f, beta=np.inf, budget=3, preselected_indices={1})
    assert list(ratio.selected_indices) == [1, 2]
    assert ratio.stop_reason == "no_eligible_candidate"


def test_initial_model_can_win_after_an_increase_in_training_error():
    G = np.array([[1.0, 0.5, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 2.0]])
    y = np.array([1.0, -1.0, 2.0])
    result = fit(
        G, y, preselected_indices={2}, budget=2, model=BestScoreModelSelectionRule("residual_rmse")
    )
    assert result.retained_iteration == 0 and result.n_terminal == 2
    assert len(result.history) == 1
    assert result.retained_quality == result.initial_quality
    assert result.terminal_quality["residual_rmse"] > result.retained_quality["residual_rmse"]
    np.testing.assert_allclose(result.coefficients, [1.0], atol=2e-15, rtol=0)
    with pytest.raises(ValueError, match="iteration"):
        result.retained_state.at_iteration(1)


@pytest.mark.parametrize("budget", [1, 2])
def test_unavailable_step_score_rejected_even_when_budget_is_full(budget):
    with pytest.raises(ValueError, match="selection_log_score.*iteration 0"):
        fit(
            np.eye(2),
            [1.0, 0.0],
            preselected_indices={0},
            budget=budget,
            model=BestScoreModelSelectionRule("selection_log_score"),
        )


def test_user_model_selection_gets_initial_quality_but_cannot_rewrite_history():
    class SelectInitial:
        def select(self, rows):
            assert rows[0]["selection_log_score"] is None
            assert rows[0]["iteration"] == 0
            assert rows[0]["residual_max"] == 2.0
            rows[1]["residual_max"] = 100.0
            return ModelSelectionResult(0, 1, "custom", 2.0, "select_initial")

    result = fit(np.eye(2), [1.0, 2.0], model=SelectInitial(), preselected_indices={0})
    assert result.terminal_quality["residual_max"] == result.history.records[0].residual_max == 0.0
    assert result.retained_quality["residual_max"] == 2.0


@pytest.mark.parametrize("beta,y", [(4.0, [2e-100, 1e-100]), (1e-16, [0.9, 0.8])])
def test_log_model_comparison_resolves_equal_rounded_scores(beta, y):
    raw = fit(np.eye(2), y, beta=beta, model=BestScoreModelSelectionRule("selection_score"))
    logs = fit(np.eye(2), y, beta=beta, model=BestScoreModelSelectionRule("selection_log_score"))
    assert raw.retained_iteration == 1
    assert logs.retained_iteration == 2
    assert raw.history == logs.history
    zero = fit(
        np.eye(3),
        [1.0, 0.0, 0.0],
        beta=1.0,
        model=BestScoreModelSelectionRule("selection_log_score"),
    )
    assert zero.retained_iteration == 2


def test_overridden_public_selection_matches_column_requests_and_observer():
    class Custom(BetaGreedyPointSelectionRule):
        def select(self, abs_residual, power, selected_mask):
            i = np.flatnonzero(~selected_mask)[-1]
            return PointSelectionResult(
                i, abs_residual=abs_residual[i], power=power[i], rule_name=self.rule_name
            )

    G = np.eye(3)
    state = GreedyState.from_initial_data(
        targets=[3.0, 2.0, 1.0], initial_power_candidates_sq=G.diagonal(), max_centers=3
    )
    seen = []
    r = extend(state, G, 2, Custom(1), step_observer=seen.append)
    assert seen == r.history.records
    assert [row.selected_candidate_index for row in seen] == [2, 1]
    assert all(row.selection_score is None for row in seen)
    np.testing.assert_array_equal(state.basis_values[:, :2], G[:, [2, 1]])


@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0, 2.0, np.inf])
def test_preselection_rebuilds_an_equivalent_span_and_continues(beta):
    rng = np.random.default_rng(2026)
    W = 3 * np.eye(8) + rng.standard_normal((8, 8))
    G, y = W @ W.T, W @ rng.standard_normal(8)
    full = fit(G, y, beta=beta, budget=7)
    m = 3
    restart = fit(G, y, beta=beta, budget=7, preselected_indices=full.selected_indices[:m][::-1])
    assert restart.n_initial == m
    assert len(restart.history) == len(full.history) - m
    assert set(restart.selected_indices[:m]) == set(full.selected_indices[:m])
    np.testing.assert_array_equal(restart.selected_indices[m:], full.selected_indices[m:])
    for t in range(m, len(full.history) + 1):
        a = full.retained_state.at_iteration(t)
        b = restart.retained_state.at_iteration(t - m)
        eps = 64 * len(G) * np.finfo(float).eps
        np.testing.assert_allclose(a.residual, b.residual, atol=eps * np.linalg.norm(y), rtol=0)
        np.testing.assert_allclose(
            a.power_candidates_sq,
            b.power_candidates_sq,
            atol=eps * np.linalg.norm(W, 2) ** 2,
            rtol=0,
        )
        v = G[:, b.selected_candidate_indices] @ b.representer_coefficients()
        np.testing.assert_allclose(v, y - a.residual, atol=eps * np.linalg.norm(y), rtol=0)


@pytest.mark.parametrize("beta", [0.5, 1.0, 2.0, np.inf])
def test_two_normalizations_share_scores_and_reproduce_same_raw_projection(beta):
    rng = np.random.default_rng(239)
    W = 4 * np.eye(6) + rng.standard_normal((6, 6))
    scales = np.linalg.norm(W, axis=1)
    f = rng.standard_normal(6)
    G, y = W @ W.T, W @ f
    raw = fit(G, y, beta=beta, scales=scales, budget=5)
    normalized = fit(
        G / np.outer(scales, scales),
        y / scales,
        scales=scales,
        beta=beta,
        normalize_conditions=True,
        budget=5,
    )
    np.testing.assert_array_equal(raw.selected_indices, normalized.selected_indices)
    idx = raw.selected_indices
    eps = 64 * len(G) * np.finfo(float).eps
    expected = G[:, idx] @ np.linalg.solve(G[np.ix_(idx, idx)], y[idx])
    np.testing.assert_allclose(
        G[:, idx] @ raw.coefficients, expected, atol=eps * np.linalg.norm(y), rtol=eps
    )
    np.testing.assert_allclose(
        G[:, idx] @ (normalized.coefficients / scales[idx]),
        expected,
        atol=eps * np.linalg.norm(y),
        rtol=eps,
    )
    for a, b in zip(raw.history.records, normalized.history.records):
        assert a.selection_score == pytest.approx(b.selection_score, rel=eps, abs=eps)
        assert a.residual_max == pytest.approx(b.raw_residual_max, rel=eps, abs=eps)
        assert a.normalized_power_max == pytest.approx(b.power_max, rel=eps, abs=eps)


@pytest.mark.parametrize("beta", [0.0, 1e-16, 0.25, 0.3, 0.5, 1.0, 1.25, 4.0, np.inf])
def test_scores_against_independent_high_precision_products(beta):
    from decimal import Decimal, localcontext

    # Competing small and large inputs. A mask removes one mathematically
    # dominant candidate. Decimal exponents operate on the original floats.
    x = np.array([1e-200, 1e-120, 1.0, 1e200, 3.0, 1.5])
    p = np.array([1e-190, 1e-180, 1e10, 1e160, 1e-140, 1.0])
    mask = [False, False, False, True, False, False]
    with localcontext() as ctx:
        ctx.prec = 100
        expected = {}
        for i in np.flatnonzero(~np.array(mask)):
            a, q, b = map(lambda z: Decimal.from_float(float(z)), (x[i], p[i], beta))
            expected[i] = a / q if beta == np.inf else a**b * q ** (1 - b)
        best = max(expected, key=expected.get)
        score = float(expected[best])
        log_score = float(expected[best].ln())
    actual = BetaGreedyPointSelectionRule(beta).select(x, p, mask)
    assert actual.candidate_index == best
    eps = 8 * np.finfo(float).eps
    assert actual.log_score == pytest.approx(log_score, rel=eps, abs=eps)
    if np.isfinite(score):
        assert actual.score == pytest.approx(score, rel=eps * 4, abs=0.0)
    else:
        assert actual.score == np.inf


@pytest.mark.parametrize("pre", [None, {0}])
def test_zero_power_duplicate_cannot_defeat_positive_divisor(pre):
    W = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    result = fit(W @ W.T, W @ [1.0, 0.5], beta=np.inf, preselected_indices=pre)
    np.testing.assert_array_equal(result.selected_indices, [0, 2])
    assert result.stop_reason == "no_eligible_candidate"
    assert result.terminal_quality["power_max"] == 0.0
    assert result.terminal_quality["residual_max"] == 0.0
    assert result.history.records[-1].selection_score == 0.5


@pytest.mark.parametrize(
    "setting, value",
    [
        ("residual_tol", 1.0),
        ("residual_max_tol", 2.0),
        ("power_max_tol", 1.0),
    ],
)
def test_precision_threshold_includes_the_equality_case(setting, value):
    for limit, count in ((value, 1), (np.nextafter(value, 0.0), 2)):
        result = fit(np.eye(4), [0.0, 2.0, 0.0, 0.0], budget=2, **{setting: limit})
        assert result.n_selected == count


@pytest.mark.parametrize("beta", [65 / 64, 65 / 128, 65.0, 1 / 128])
def test_exact_ties_with_large_rational_exponents(beta):
    m, n = beta.as_integer_ratio()
    a = [2.0**-9, 2.0 ** (m - n - 9)]
    p = [2.0**-9, 2.0 ** (m - 9)]
    rule = BetaGreedyPointSelectionRule(beta)
    for step in (1, -1):
        # Both exact scores are 2**-9, whichever order is used.
        assert rule.select(a[::step], p[::step], [False, False]).candidate_index == 0
    a[1] = np.nextafter(a[1], np.inf)
    assert rule.select(a, p, [False, False]).candidate_index == 1


def test_rmse_near_the_square_sum_limit_has_rounding_headroom():
    n = 76
    y = np.nextafter(np.sqrt(np.finfo(float).max / n), 0.0)
    with np.errstate(over="raise"):
        result = fit(np.eye(n), np.full(n, y), budget=1)
    assert result.initial_quality["residual_rmse"] == y


@pytest.mark.parametrize("factor", [0.5, 2.0])
def test_large_finite_beta_keeps_the_power_factor_for_equal_ratios(factor):
    # For equal ratios the finite score is proportional to P, even when
    # both rounded scores overflow or underflow. The limiting rule is a tie.
    power = np.array([1.0, 2.0])
    args = (factor * power, power, [False, False])
    assert BetaGreedyPointSelectionRule(1e70).select(*args).candidate_index == 1
    assert BetaGreedyPointSelectionRule(np.inf).select(*args).candidate_index == 0


def test_tiny_positive_beta_breaks_a_power_tie_with_residual():
    power = np.array([2.0, 2.0, np.nextafter(2.0, 0.0)])
    args = ([1.0, 2.0, 3.0], power, [False] * 3)
    # Losing a binary64 step in power costs more than 1e-70 * log(3).
    assert BetaGreedyPointSelectionRule(1e-70).select(*args).candidate_index == 1
    assert BetaGreedyPointSelectionRule(0.0).select(*args).candidate_index == 0


def test_retained_basis_is_isolated_from_a_live_workspace_view():
    held = []

    def remember(state, n):
        if n == 1:
            held.append(state.basis_values[:, :1])
        return 1.0

    result = fit(
        np.eye(4),
        np.arange(4.0),
        condition_number_provider=remember,
        model=BestScoreModelSelectionRule("iteration"),
    )
    retained = result.retained_state
    assert retained.n_selected == 1 and len(result.history) == 4
    expected = np.eye(4)[:, :1]
    np.testing.assert_array_equal(retained.basis_values, expected)
    assert not np.shares_memory(held[0], retained.basis_values)
    held[0][:] = -1.0
    np.testing.assert_array_equal(retained.basis_values, expected)
    with pytest.raises(ValueError):
        retained.basis_values.setflags(write=True)
