"""C. Greedy projection, preselection, extension and retention."""

import numpy as np
import pytest

from grekic.greedy import (
    BestScoreModelSelectionRule,
    BetaGreedyPointSelectionRule,
    GreedyState,
    KeepLastModelSelectionRule,
    ModelSelectionResult,
    PointSelectionResult,
    run_greedy_process,
)
from grekic.greedy.fitting import fit_greedy_model

from .references import projection


def fit(G, y, *, beta=0, budget=None, model=None, **options):
    return fit_greedy_model(
        targets=y,
        diagonal=G.diagonal(),
        column=lambda i: G[:, i],
        max_centers=len(G) if budget is None else budget,
        selection_rule=BetaGreedyPointSelectionRule(beta),
        model_selection_rule=model or KeepLastModelSelectionRule(),
        retain_fit_state=True,
        **options,
    )


def extend(state, G, steps, rule, **options):
    return run_greedy_process(
        state=state,
        max_steps=steps,
        selection_rule=rule,
        column=lambda i: G[:, i],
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
        np.testing.assert_array_equal(
            state.selected_mask, np.isin(np.arange(len(G)), idx)
        )
        lower = state.basis_values[idx]
        assert record.normalizer == record.selected_power
        assert record.coefficient == pytest.approx(a[-1], abs=eps * u, rel=0)
        np.testing.assert_allclose(
            lower @ lower.T, G[np.ix_(idx, idx)], rtol=0, atol=eps * v**2
        )
        np.testing.assert_allclose(
            lower @ state.newton_coefficients, y[idx], rtol=0, atol=eps * v * u
        )
        directions = np.linalg.solve(W, state.basis_values)
        np.testing.assert_allclose(
            directions.T @ directions, np.eye(t), rtol=0, atol=eps
        )
        np.testing.assert_allclose(state.basis_values, B, rtol=0.0, atol=eps * v)
        np.testing.assert_allclose(state.newton_coefficients, a, rtol=0.0, atol=eps * u)
        np.testing.assert_allclose(state.residual, r, rtol=0.0, atol=eps * v * u)
        np.testing.assert_allclose(
            state.power_candidates_sq, p**2, rtol=0.0, atol=eps * v**2
        )
        np.testing.assert_array_equal(state.power_candidates_sq[idx], 0.0)
        assert np.all(p <= previous_power + eps * v)
        assert np.all(np.abs(r) <= error * p + eps * v * u)
        assert before**2 - error**2 == pytest.approx(
            record.coefficient**2, rel=0.0, abs=eps * u**2
        )
        assert record.residual_rmse == pytest.approx(
            np.linalg.norm(r) / np.sqrt(len(r)), abs=eps * v * u, rel=0.0
        )
        assert record.residual_max == pytest.approx(
            np.max(np.abs(r)), abs=eps * v * u, rel=0.0
        )
        assert record.power_max == pytest.approx(p.max(), abs=eps * v, rel=0.0)
        ref = np.linalg.solve(G[np.ix_(idx, idx)], y[idx])
        np.testing.assert_allclose(
            state.kernel_coefficients(), ref, atol=eps * u, rtol=eps
        )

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
        np.testing.assert_array_equal(
            getattr(state, name), getattr(result.retained_state, name)
        )


@pytest.mark.parametrize(
    "third, winner", [([0.0, 0.0, 3.0], 2), ([0.0, np.sqrt(35) / 2, 0.5], 0)]
)
def test_p_greedy_uses_current_power_not_initial_diagonal(third, winner):
    W = np.array([[1.0, 0.0, 0.0], [0.0, 5.0, 0.0], third])
    result = fit(W @ W.T, [10.0, 1.0, 2.0], budget=2)
    assert list(result.selected_indices) == [1, winner]
    assert result.history.records[0].power_max == pytest.approx(
        max(1.0, third[2]), abs=3e-15, rel=0.0
    )


@pytest.mark.parametrize("pre", [[0, np.uint64(1), np.int32(2)], np.array([2, 0, 1])])
def test_preselection_preserves_order_and_matches_qr(pre):
    W = np.array([[2.0, 0, 0], [1.5, 0.5, 0], [0, 0, 1]])
    f = np.array([1.0, -1.0, 2.0])
    G, y = W @ W.T, W @ f
    seen = []
    result = fit(
        G, y, preselected_indices=pre, power_tol=10.0, step_observer=seen.append
    )
    assert list(result.selected_indices) == list(pre)
    assert result.retained_iteration == len(result.history) == len(seen) == 0
    assert result.n_initial == result.n_terminal == result.n_selected == 3
    assert result.initial_quality == {}
    state = result.retained_state.at_iteration(0)
    idx = np.array(pre, dtype=int)
    B, a, r, p, _ = projection(W, f, idx)
    # Row vectors and projections are dyadic and axis-aligned here.
    np.testing.assert_array_equal(state.basis_values, B)
    np.testing.assert_array_equal(state.newton_coefficients, a)
    np.testing.assert_array_equal(state.power_candidates_sq, p**2)
    np.testing.assert_array_equal(state.residual, r)
    np.testing.assert_array_equal(
        result.coefficients, np.linalg.solve(G[np.ix_(idx, idx)], y[idx])
    )
    with pytest.raises(ValueError, match=r"\[0, 0\]"):
        result.retained_state.at_iteration(1)


def test_preselection_initial_quality_and_first_extension():
    G = np.diag([1.0, 4.0, 9.0])
    result = fit(
        G,
        [0.0, 0.0, 4.0],
        preselected_indices=[0, 1],
        residual_max_tol=1,
        power_max_tol=1,
    )
    assert list(result.selected_indices) == [0, 1, 2]
    first = result.history.records[0]
    assert (first.iteration, first.n_selected) == (1, 3)
    assert (first.selected_power, first.normalizer) == (3.0, 3.0)
    assert result.initial_quality == {"residual_max": 4.0, "power_max": 3.0}
    initial = result.retained_state.at_iteration(0)
    assert initial.n_selected == 2
    np.testing.assert_array_equal(initial.initial_power_candidates_sq, [1.0, 4.0, 9.0])
    np.testing.assert_array_equal(initial.power_candidates_sq, [0.0, 0.0, 9.0])


def test_preselection_small_positive_relative_squared_power_warns_once():
    G = np.eye(3)
    G[0, 1] = G[1, 0] = np.nextafter(1.0, 0.0)
    with pytest.warns(RuntimeWarning, match="machine epsilon") as captured:
        result = fit(
            G, [1.0, 1.0, 0.0], preselected_indices=[1, 0], power_tol=1.0, budget=2
        )
    assert len(captured) == 1
    assert result.n_selected == 2
    assert result.retained_state.newton_normalizers[-1] > 0


@pytest.mark.parametrize(
    "bad",
    [
        set(),
        {0},
        frozenset([0]),
        [1.0],
        [1, True],
        [[0]],
        "0",
        np.array([[1]]),
        [-1],
        [2],
    ],
)
def test_invalid_preselection(bad):
    with pytest.raises((ValueError, IndexError), match="preselected_indices"):
        fit(np.eye(2), [1.0, 2.0], preselected_indices=bad)


def test_preselection_failure_is_not_partial_initialization():
    with pytest.raises(ValueError, match="budget"):
        fit(np.eye(2), [1.0, 2.0], preselected_indices=[0, 1], budget=1)
    with pytest.raises(ValueError, match="squared power"):
        fit(np.ones((2, 2)), [1.0, 1.0], preselected_indices=[0, 1])
    with pytest.raises(ValueError, match="power_too_small"):
        fit(np.eye(2), [1.0, 1.0], power_tol=1.0)


def test_preselection_stops_only_after_initialization_and_empty_start_must_extend():
    G = np.eye(3)
    init = fit(G, [0.0, 0.0, 0.0], preselected_indices=[1, 2], residual_tol=1.0)
    assert list(init.selected_indices) == [1, 2]
    assert len(init.history) == init.retained_iteration == 0
    assert init.initial_quality == {"residual_rmse": 0.0}
    empty = fit(G, [0.0, 0.0, 0.0], preselected_indices=[], residual_tol=1.0)
    assert empty.n_selected == 1
    assert empty.stop_reason == "residual_too_small"


def test_current_precision_checks_do_not_latch_and_all_does_not_mean_any():
    # After selecting 0, max residual=1 and power=1. After selecting 1
    # the residual grows to 1.5 while power falls below 0.9.
    G = np.array([[2.0, 0.0, 0.0], [0.0, 1.0, 0.5], [0.0, 0.5, 1.0]])
    results = [
        fit(
            G,
            [0.0, 1.0, -1.0],
            residual_max_tol=1.0,
            power_max_tol=0.9,
            stopping_mode=m,
        )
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
        preselected_indices=[1],
        residual_max_tol=0.75,
    )
    full = fit(
        np.eye(2),
        [0.5, 0.0],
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
    np.testing.assert_array_equal(
        basis @ result.retained_state.newton_coefficients, W @ f
    )
    ratio = fit(W @ W.T, W @ f, beta=np.inf, budget=3, preselected_indices=[1])
    assert list(ratio.selected_indices) == [1, 2]
    assert ratio.stop_reason == "no_eligible_candidate"


def test_initial_model_can_win_after_an_increase_in_training_error():
    G = np.array([[1.0, 0.5, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 2.0]])
    y = np.array([1.0, -1.0, 2.0])
    result = fit(
        G,
        y,
        preselected_indices=[2],
        budget=2,
        model=BestScoreModelSelectionRule("residual_rmse"),
    )
    assert result.retained_iteration == 0 and result.n_terminal == 2
    assert len(result.history) == 1
    assert set(result.initial_quality) == {"residual_rmse"}
    assert (
        result.history.records[-1].quality()["residual_rmse"]
        > result.initial_quality["residual_rmse"]
    )
    np.testing.assert_allclose(result.coefficients, [1.0], atol=2e-15, rtol=0)
    with pytest.raises(ValueError, match="iteration"):
        result.retained_state.at_iteration(1)


@pytest.mark.parametrize("budget", [1, 2])
def test_unavailable_step_score_rejected_even_when_budget_is_full(budget):
    with pytest.raises(ValueError, match="selection_log_score.*iteration 0"):
        fit(
            np.eye(2),
            [1.0, 0.0],
            preselected_indices=[0],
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

    result = fit(np.eye(2), [1.0, 2.0], model=SelectInitial(), preselected_indices=[0])
    assert (
        result.history.records[-1].quality()["residual_max"]
        == result.history.records[0].residual_max
        == 0.0
    )
    assert result.initial_quality["residual_max"] == 2.0


@pytest.mark.parametrize("beta,y", [(4.0, [2e-100, 1e-100]), (1e-16, [0.9, 0.8])])
def test_log_model_comparison_resolves_equal_rounded_scores(beta, y):
    raw = fit(
        np.eye(2), y, beta=beta, model=BestScoreModelSelectionRule("selection_score")
    )
    logs = fit(
        np.eye(2),
        y,
        beta=beta,
        model=BestScoreModelSelectionRule("selection_log_score"),
    )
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
                i,
                abs_residual=abs_residual[i],
                power=power[i],
                rule_name=self.rule_name,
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
    restart = fit(
        G, y, beta=beta, budget=7, preselected_indices=full.selected_indices[:m][::-1]
    )
    assert restart.n_initial == m
    assert len(restart.history) == len(full.history) - m
    assert set(restart.selected_indices[:m]) == set(full.selected_indices[:m])
    np.testing.assert_array_equal(
        restart.selected_indices[m:], full.selected_indices[m:]
    )
    for t in range(m, len(full.history) + 1):
        a = full.retained_state.at_iteration(t)
        b = restart.retained_state.at_iteration(t - m)
        eps = 64 * len(G) * np.finfo(float).eps
        np.testing.assert_allclose(
            a.residual, b.residual, atol=eps * np.linalg.norm(y), rtol=0
        )
        np.testing.assert_allclose(
            a.power_candidates_sq,
            b.power_candidates_sq,
            atol=eps * np.linalg.norm(W, 2) ** 2,
            rtol=0,
        )
        v = G[:, b.selected_candidate_indices] @ b.kernel_coefficients()
        np.testing.assert_allclose(
            v, y - a.residual, atol=eps * np.linalg.norm(y), rtol=0
        )


@pytest.mark.parametrize("beta", [0.5, 1.0, 2.0, np.inf])
def test_fixed_prefix_reproduces_same_projection_with_row_scaling(beta):
    rng = np.random.default_rng(239)
    W = 4 * np.eye(6) + rng.standard_normal((6, 6))
    scales = np.linalg.norm(W, axis=1)
    f = rng.standard_normal(6)
    G, y = W @ W.T, W @ f
    raw = fit(G, y, beta=beta, budget=5)
    normalized = fit(
        G / np.outer(scales, scales),
        y / scales,
        preselected_indices=raw.selected_indices,
        beta=beta,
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
    np.testing.assert_allclose(
        raw.retained_state.residual / scales,
        normalized.retained_state.residual,
        atol=eps * np.linalg.norm(y),
        rtol=eps,
    )
    np.testing.assert_allclose(
        raw.retained_state.power_candidates_sq / scales**2,
        normalized.retained_state.power_candidates_sq,
        atol=eps,
        rtol=eps,
    )


@pytest.mark.parametrize("pre", [None, [0]])
def test_zero_power_duplicate_cannot_defeat_positive_divisor(pre):
    W = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    result = fit(W @ W.T, W @ [1.0, 0.5], beta=np.inf, preselected_indices=pre)
    np.testing.assert_array_equal(result.selected_indices, [0, 2])
    assert result.stop_reason == "no_eligible_candidate"
    assert result.history.records[-1].quality()["power_max"] == 0.0
    assert result.history.records[-1].quality()["residual_max"] == 0.0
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


def test_rmse_near_the_square_sum_limit_has_rounding_headroom():
    from grekic.greedy.history import rms

    n = 76
    y = np.nextafter(np.sqrt(np.finfo(float).max / n), 0.0)
    with np.errstate(over="raise"):
        assert rms(np.full(n, y)) == y


def test_retained_basis_is_isolated_from_a_live_workspace_view():
    state = GreedyState.from_initial_data(
        targets=np.arange(4.0), initial_power_candidates_sq=np.ones(4), max_centers=4
    )
    extend(state, np.eye(4), 4, BetaGreedyPointSelectionRule(0))
    held = state.basis_values[:, :1]
    retained = state.at_iteration(1)
    expected = np.eye(4)[:, :1]
    np.testing.assert_array_equal(retained.basis_values, expected)
    assert not np.shares_memory(held, retained.basis_values)
    held[:] = -1.0
    np.testing.assert_array_equal(retained.basis_values, expected)
    with pytest.raises(ValueError):
        retained.basis_values.setflags(write=True)


@pytest.mark.parametrize("field", ["selection_score", "residual_max"])
def test_overridden_model_selection_cannot_change_history(field):
    class PickFirst(BestScoreModelSelectionRule):
        def select(self, records):
            assert [r["iteration"] for r in records] == [0, 1, 2]
            records[1]["residual_max"] = -1.0
            records[2]["n_selected"] = -1
            return ModelSelectionResult(0, 1, "initial", 0.0, "custom")

    m = fit(
        np.eye(3),
        [3.0, 2.0, 1.0],
        beta=1,
        model=PickFirst(field),
        preselected_indices=[0],
    )
    assert m.n_selected == 1
    assert m.history.records[0].residual_max >= 0
    assert m.history.records[1].n_selected == 3


def test_model_selection_step_and_size_must_identify_the_same_prefix():
    class WrongSize:
        def select(self, records):
            assert [r["n_selected"] for r in records] == [1, 2]
            return ModelSelectionResult(1, 2, "iteration", 1, "wrong_size")

    with pytest.raises(ValueError, match="size"):
        fit(np.eye(2), [1.0, -1.0], model=WrongSize())


def test_power_at_threshold_stops_before_requesting_the_column():
    gram = np.diag([4.0, 1.0])
    requested = []

    def column(i):
        requested.append(i)
        return gram[:, i]

    result = fit_greedy_model(
        targets=[-4.0, 1.0],
        diagonal=gram.diagonal(),
        column=column,
        max_centers=2,
        selection_rule=BetaGreedyPointSelectionRule(0.0),
        model_selection_rule=KeepLastModelSelectionRule(),
        power_tol=1.0,
    )
    assert result.stop_reason == "power_too_small" and len(result.history) == 1
    assert requested == [0]


def test_twenty_steps_agree_with_two_segments_at_every_prefix():
    rng = np.random.default_rng(2027)
    W = 10.0 * np.eye(24) + rng.standard_normal((24, 24))
    y, gram = W @ rng.normal(size=24), W @ W.T
    rule = BetaGreedyPointSelectionRule(0.5)

    def workspace():
        return GreedyState.from_initial_data(
            targets=y, initial_power_candidates_sq=gram.diagonal(), max_centers=20
        )

    once, split = workspace(), workspace()
    full = extend(once, gram, 20, rule)
    first, second = extend(split, gram, 8, rule), extend(split, gram, 12, rule)
    assert full.state is once and first.state is second.state is split
    assert len(full.history) == 20
    assert [(r.iteration, r.n_selected) for r in second.history.records] == [
        (j, 8 + j) for j in range(1, 13)
    ]
    rows = first.history.records_to_dicts() + second.history.records_to_dicts()
    for k, row in enumerate(rows, 1):
        assert dict(row, iteration=k) == full.history.records[k - 1].to_dict()
        a, b = once.slice_prefix(k), split.slice_prefix(k)
        for field in (
            "basis_values",
            "newton_coefficients",
            "newton_normalizers",
            "selected_candidate_indices",
            "selected_mask",
            "residual",
            "power_candidates_sq",
        ):
            np.testing.assert_array_equal(getattr(a, field), getattr(b, field))
        np.testing.assert_array_equal(a.kernel_coefficients(), b.kernel_coefficients())


def test_relinearization_rebuild_and_nonlinear_selection_with_external_workspace():
    # Linear kernel in R^4. A function is x -> x @ f; each derivative row
    # w_i evaluates w_i @ f. Linearize W f + (X f)^2 = y first at h, then 0.
    W = np.array([[1.0, 0, 0, 0], [1.0, 1, 0, 0], [1.0, 0, 1, 0], [0.0, 1, 0, 1]])
    X = np.eye(4)
    X[3, 1] = 2.0
    y = W @ [1.0, 2.0, -3.0, 1.0]
    h = np.array([1.0, 1.0, 0.0, 0.0])
    old = W + 2 * (X @ h)[:, None] * X
    inherited = [1, 0]
    previous = fit(
        old @ old.T, y + (X @ h) ** 2, budget=2, preselected_indices=inherited
    )
    gram, cross = W @ W.T, X @ W.T
    rebuilt = fit(gram, y, budget=2, preselected_indices=previous.selected_indices)
    assert not rebuilt.history
    assert not np.array_equal(previous.coefficients, rebuilt.coefficients)
    # Condition number below 50. Allow QR/direct-solve and update rounding.
    eps = 256 * np.finfo(float).eps
    state = GreedyState.from_initial_data(
        targets=y, initial_power_candidates_sq=gram.diagonal(), max_centers=4
    )
    V, w = np.empty((4, 4)), np.zeros(4)
    chosen = []

    def advance(j, p, a):
        n = len(chosen)
        V[:, n] = (cross[:, j] - V[:, :n] @ state.basis_values[j, :n]) / p
        w[:] += a * V[:, n]
        chosen.append(j)
        direct = np.linalg.solve(gram[np.ix_(chosen, chosen)], y[chosen])
        np.testing.assert_allclose(w, cross[:, chosen] @ direct, atol=eps, rtol=eps)
        Q, R = np.linalg.qr(W[chosen].T)
        np.testing.assert_allclose(
            V[:, : n + 1], X @ (Q * np.sign(R.diagonal())), atol=eps, rtol=0
        )

    for j in inherited:
        a = state.update(j, gram[:, j])
        advance(j, state.newton_normalizers[len(chosen)], a)
    np.testing.assert_array_equal(state.kernel_coefficients(), rebuilt.coefficients)

    class Nonlinear:
        def select(self, a, p, mask):
            # For the current approximation f, state.residual = y - W f.
            score = np.abs(state.residual - w**2)
            j = int(np.argmax(np.where(mask, -np.inf, score)))
            if len(chosen) == 2:
                assert np.argmax(a) == 2 and j == 3
            return PointSelectionResult(
                j, score=score[j], abs_residual=a[j], power=p[j], rule_name="nonlinear"
            )

    def observe(record):
        assert state.n_selected == record.n_selected
        advance(record.selected_candidate_index, record.normalizer, record.coefficient)

    result = extend(state, gram, 2, Nonlinear(), step_observer=observe)
    assert chosen == [1, 0, 3, 2]
    first = result.history.records[0]
    assert first.selection_score == pytest.approx(15.0, abs=eps, rel=0.0)
    assert first.coefficient == pytest.approx(1.0, abs=eps, rel=0.0)


def test_relative_squared_power_warning_uses_ratio_only_for_warning():
    W = np.array([[1.0, 0.0], [1.0, 2.0**-26]])
    with pytest.warns(RuntimeWarning, match="machine epsilon") as captured:
        result = fit(W @ W.T, W @ [1.0, 0.0], preselected_indices=[0, 1])
    assert len(captured) == 1
    assert result.retained_state.newton_normalizers[1] == 2.0**-26
    # Controlled workspace for a quotient below the binary64 range.
    from grekic.greedy.fitting import _initialize

    state = GreedyState.from_initial_data(
        targets=[0.0], initial_power_candidates_sq=[2.0**30], max_centers=1
    )
    state.power_candidates_sq[0] = 2.0**-1064
    with pytest.warns(RuntimeWarning, match="machine epsilon"):
        _initialize(state, [0], lambda i: np.array([2.0**-1064]))
    assert state.newton_normalizers[0] == 2.0**-532


def test_newton_coefficient_division_may_round_to_zero():
    y = np.array([2.0**-600])
    with np.errstate(under="raise"):
        result = fit(np.diag([2.0**1000]), y)
    assert result.history.records[0].coefficient == 0.0
    np.testing.assert_array_equal(result.retained_state.residual, y)
    assert result.history.records[0].residual_rmse == y[0]


@pytest.mark.parametrize(
    "threshold,mode,last,best",
    [
        (0.5, "any", 1, 0),
        (0.5, "all", 2, 2),
        (1.0, "any", 0, 0),
        (1.0, "all", 2, 2),
    ],
)
def test_accuracy_and_retention_are_independent(threshold, mode, last, best):
    G = np.array([[1.0, 0, 0], [0.0, 1.0, 0.5], [0.0, 0.5, 1.0]])
    opts = {
        "preselected_indices": [0],
        "residual_max_tol": threshold,
        "power_max_tol": 0.9,
        "stopping_mode": mode,
        "beta": 1,
    }
    terminal = fit(G, [2.0, 1.0, -1.0], **opts)
    retained = fit(G, [2.0, 1.0, -1.0], model=BestScoreModelSelectionRule(), **opts)
    assert terminal.history == retained.history
    assert terminal.stop_reason == retained.stop_reason == "accuracy_reached"
    assert terminal.retained_iteration == len(terminal.history) == last
    assert retained.retained_iteration == best
    assert [r.selected_candidate_index for r in terminal.history.records] == [1, 2][
        :last
    ]
    assert [r.selection_score for r in terminal.history.records] == [1.0, 1.5][:last]


def test_best_rmse_continues_past_tied_residual_maximum():
    options = {"budget": 2, "beta": 1, "preselected_indices": [0]}

    def choose(model):
        return fit(np.eye(3), [2.0, 1.0, -1.0], model=model, **options)

    maximum = choose(BestScoreModelSelectionRule())
    average = choose(BestScoreModelSelectionRule("residual_rmse"))
    last = choose(KeepLastModelSelectionRule())
    assert maximum.history == average.history == last.history
    assert maximum.retained_iteration == 0
    assert average.retained_iteration == last.retained_iteration == 1
    assert maximum.initial_quality == {"residual_max": 1.0}
    assert average.initial_quality == {"residual_rmse": np.sqrt(2.0 / 3)}
    assert last.initial_quality == {}


@pytest.mark.parametrize(
    "tol,reason", [(1.0, "power_too_small"), (0.0, "nonpositive_newton_diagonal")]
)
def test_threshold_and_faulty_second_column(tol, reason):
    from contextlib import nullcontext

    requested = []

    def bad(j):
        requested.append(j)
        return np.array([4.0, 0.0]) if j == 0 else np.zeros(2)

    opts = {
        "targets": [-4.0, 1.0],
        "diagonal": [4.0, 1.0],
        "column": bad,
        "max_centers": 2,
        "selection_rule": BetaGreedyPointSelectionRule(0),
        "model_selection_rule": KeepLastModelSelectionRule(),
        "power_tol": tol,
    }
    failure = (
        pytest.warns(RuntimeWarning, match="Nonpositive Newton")
        if tol == 0
        else nullcontext()
    )
    with failure:
        result = fit_greedy_model(**opts)
    assert requested == ([0, 1] if tol == 0 else [0])
    assert result.stop_reason == reason
    (first,) = result.history.records
    assert (first.selected_power, first.coefficient) == (2.0, -2.0)
    np.testing.assert_array_equal(result.coefficients, [-1.0])
    with pytest.raises(ValueError, match="preselected Newton"):
        fit_greedy_model(**opts, preselected_indices=[0, 1])
