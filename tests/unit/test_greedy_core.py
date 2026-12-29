"""Public greedy primitives and their failure boundaries."""

import pickle

import numpy as np
import pytest

from grekic.greedy import (
    BaseModelSelectionRule,
    BasePointSelectionRule,
    BestScoreModelSelectionRule,
    BetaGreedyPointSelectionRule,
    PointSelectionResult,
    process,
)
from grekic.greedy import path_construction as path


def test_process_compatibility_and_optional_scores():
    for name in (
        "GreedyState",
        "run_greedy_process",
        "compute_newton_basis_values",
        "PowerTooSmallError",
        "GreedyProcessResult",
    ):
        assert getattr(process, name) is getattr(path, name)
    assert issubclass(BetaGreedyPointSelectionRule, BasePointSelectionRule)
    assert issubclass(BestScoreModelSelectionRule, BaseModelSelectionRule)
    new = PointSelectionResult(2, abs_residual=1.0, power=4.0, rule_name="custom")
    assert new == PointSelectionResult(2, None, None, 1.0, 4.0, "custom", None)
    with pytest.raises(TypeError):
        PointSelectionResult(0)


@pytest.mark.parametrize("beta", [0.25, 0.5, 1, 2, np.inf])
def test_zero_and_floor_comparisons(beta):
    rule = BetaGreedyPointSelectionRule(beta)
    result = rule.select([0, 0, 0], [0, 1, 3], [False] * 3)
    assert (result.candidate_index, result.score, result.log_score) == (1, 0, -np.inf)
    assert rule.to_dict()["residual_floor"] is None
    explicit = BetaGreedyPointSelectionRule(beta, residual_floor=1e-300)
    # A numerical floor does not make zero power a valid denominator.
    capped = explicit.select([0, 0, 0], [0, 1, 3], [False] * 3)
    assert capped.candidate_index == (2 if beta < 1 else 1)
    assert explicit.to_dict()["residual_floor"] == 1e-300


@pytest.mark.parametrize("beta", [0, 1])
def test_pure_rule_reports_floor_but_compares_actual_values(beta):
    values = [1e-308, 2e-308]
    rule = BetaGreedyPointSelectionRule(beta, 1e-300, 1e-300)
    result = rule.select(values, values, [False, False])
    assert result.candidate_index == 1
    assert result.score == 1e-300
    assert result.log_score == np.log(1e-300)


@pytest.mark.parametrize("beta", [2.0, np.inf])
def test_division_requires_positive_power_even_with_floor(beta):
    rule = BetaGreedyPointSelectionRule(beta, power_floor=1e-300)
    with pytest.raises(ValueError, match="positive power"):
        rule.select([0, 1], [1, 0], [True, False])
    result = rule.select([1, 0, 1e-305], [0, 1, 2], [False] * 3)
    assert result.candidate_index == 2
    assert np.isfinite(result.log_score)


def test_mixed_score_with_extreme_intermediate_factors():
    rule = BetaGreedyPointSelectionRule(4)
    for x in (1e-120, 1e120):
        result = rule.select([x], [x], [False])
        assert result.score == x
        assert result.log_score == np.log(x)
    # Even (a/P)**beta alone overflows; P * (a/P)**beta is finite.
    result = rule.select([1e-20], [1e-120], [False])
    assert result.score == pytest.approx(1e280, rel=5e-13, abs=0)
    assert result.log_score == pytest.approx(280 * np.log(10), rel=5e-15, abs=0)


@pytest.mark.parametrize("value", [True, "1", np.bool_(False)])
def test_numeric_parameters_reject_bool_and_strings(value):
    for name in ("beta", "residual_floor", "power_floor"):
        args = {"beta": 0.5, name: value}
        with pytest.raises(ValueError, match=name):
            BetaGreedyPointSelectionRule(**args)


def test_log_zero_is_legal_only_for_log_score_and_does_not_skip_validation():
    rule = BestScoreModelSelectionRule("selection_log_score")
    rows = [
        dict(iteration=i, n_selected=i, selection_log_score=s)
        for i, s in enumerate([-920.0, -np.inf, -np.inf], 1)
    ]
    result = rule.select(rows)
    assert result.retained_iteration == result.retained_n_centers == 2
    assert result.score_value == -np.inf
    for bad in (None, np.nan, np.inf, "-inf"):
        rows[-1]["selection_log_score"] = bad
        with pytest.raises(ValueError, match="selection_log_score"):
            rule.select(rows)
    with pytest.raises(ValueError, match="residual_max"):
        BestScoreModelSelectionRule().select(
            [dict(iteration=1, n_selected=1, residual_max=-np.inf)]
        )


def make_state():
    return path.GreedyState.from_initial_data(
        targets=[1.0, 2.0], initial_power_candidates_sq=[1.0, 1.0], max_centers=2
    )


@pytest.mark.parametrize("writable", [False, True])
@pytest.mark.parametrize("validate", [False, True])
def test_borrowed_gram_columns_are_never_scratch_space(writable, validate):
    gram = np.array([[1.0, 0.5], [0.5, 1.0]])
    expected = gram.copy()
    gram.flags.writeable = writable
    state = make_state()
    for i in [0, 1]:
        step = path.compute_newton_basis_values(
            state=state,
            selected_candidate_index=i,
            raw_column=gram[:, i],
            power_tol=0.0,
            validate_column=validate,
        )
        assert not np.shares_memory(step[-1], gram)
        state.update(*step)
        np.testing.assert_array_equal(gram, expected)
        assert state.power_candidates_sq[i] == 0
    np.testing.assert_allclose(state.representer_coefficients(), [0.0, 2.0], atol=2e-15, rtol=0)


def test_newton_diagonal_failure_has_no_partial_update():
    state = make_state()
    with pytest.warns(RuntimeWarning, match="Nonpositive Newton"):
        result = path.run_greedy_process(
            state=state,
            n_candidates=2,
            max_steps=2,
            residual_tol=0.0,
            point_selection_rule=BetaGreedyPointSelectionRule(0),
            basis_builder=lambda i: (i, 1.0, np.array([1.0, 0.0])),
        )
    assert result.stop_reason == "nonpositive_newton_diagonal"
    assert state.n_selected == len(result.history) == 1
    np.testing.assert_array_equal(state.residual, [0.0, 2.0])
    np.testing.assert_array_equal(state.power_candidates_sq, [0.0, 1.0])
    # Small positive pivots do not trigger a new condition-based cutoff.
    state.update(1, 1.0, np.array([0.0, 1e-120]))
    assert state.representer_coefficients()[1] == pytest.approx(2e120, abs=0.0, rel=1e-15)


def test_greedy_process_empty_domain_and_invalid_custom_rule_are_distinct():
    state = make_state()
    state.power_candidates_sq[:] = 0.0
    options = dict(
        state=state,
        n_candidates=2,
        max_steps=2,
        residual_tol=0.0,
        basis_builder=lambda i: pytest.fail("No column should be requested"),
    )
    result = path.run_greedy_process(
        point_selection_rule=BetaGreedyPointSelectionRule(np.inf), **options
    )
    assert result.stop_reason == "no_eligible_candidate"
    assert not result.history

    class Invalid(BetaGreedyPointSelectionRule):
        def select(self, *args):
            raise ValueError("custom error")

    with pytest.raises(ValueError, match="custom error"):
        path.run_greedy_process(point_selection_rule=Invalid(np.inf), **options)


@pytest.mark.parametrize("bad_index", [False, 0.5, "1", np.bool_(True)])
def test_prefix_and_index_inputs_are_not_silently_truncated(bad_index):
    state = make_state()
    for method in (state.at_iteration, state.slice_prefix, state.representer_coefficients):
        with pytest.raises(ValueError):
            method(bad_index)
    with pytest.raises(ValueError):
        state.update(bad_index, 1.0, np.array([1.0, 0.0]))


def test_readonly_prefix_protects_mutable_workspace_across_serialization():
    state = make_state()
    state.update(0, 1.0, np.array([1.0, 0.0]))
    prefix = state.at_iteration(1)
    for snapshot in (prefix, pickle.loads(pickle.dumps(prefix))):
        with pytest.raises(AttributeError):
            snapshot.n_selected = 3
        with pytest.raises(ValueError):
            snapshot.residual[0] = 100
        with pytest.raises(ValueError):
            snapshot.basis_values.flags.writeable = True
    state.update(1, 1.0, np.array([0.0, 1.0]))
    np.testing.assert_array_equal(prefix.residual, [0.0, 2.0])


@pytest.mark.parametrize(
    "beta,x,p",
    [
        (np.inf, [1.0, 3.0], [2.0, 6.0]),  # both 1/2
        (0.5, [1.0, 10.0], [60.0, 6.0]),  # both sqrt(60)
        (0.25, [1.0, 125.0], [5.0, 1.0]),  # both 5**(3/4)
        (2.0, [1.0, 5.0], [1.0, 25.0]),  # both 1
        (4.0, [1.0, 125.0], [1.0, 625.0]),  # both 1
    ],
)
def test_algebraic_ties_and_distinct_adjacent_inputs(beta, x, p):
    rule = BetaGreedyPointSelectionRule(beta)
    mask = [False, False]
    assert rule.select(x, p, mask).candidate_index == 0
    x[1] = np.nextafter(x[1], np.inf)
    assert rule.select(x, p, mask).candidate_index == 1


def test_division_by_power_preserves_log_near_one_at_extreme_scales():
    for y in (1e-250, 1e250):
        x = np.nextafter(y, np.inf)
        result = BetaGreedyPointSelectionRule(np.inf).select([x], [y], [False])
        assert result.log_score == pytest.approx((x - y) / y, rel=5e-16, abs=0.0)


@pytest.mark.parametrize("column", [[0.0, np.inf], [np.nan, 0.0], [1.0], [1j, 1.0]])
def test_bad_column_cannot_be_a_numerical_stop_or_mutate_the_state(column):
    state = make_state()
    with pytest.raises(ValueError):
        path.run_greedy_process(
            state=state,
            n_candidates=2,
            max_steps=1,
            residual_tol=0.0,
            point_selection_rule=BetaGreedyPointSelectionRule(0),
            basis_builder=lambda i: (i, 1.0, column),
        )
    assert state.n_selected == 0
    np.testing.assert_array_equal(state.residual, state.initial_residual)


@pytest.mark.parametrize("index", [0, -1, 2, 1.2, True, np.timedelta64(1, "h")])
def test_custom_point_rule_must_return_a_valid_unselected_index(index):
    state = make_state()
    state.update(0, 1.0, np.array([1.0, 0.0]))

    class Custom:
        def select(self, abs_residual, power, selected_mask):
            selected_mask[:] = False
            return PointSelectionResult(index, abs_residual=1.0, power=1.0, rule_name="custom")

    with pytest.raises((ValueError, IndexError)):
        path.run_greedy_process(
            state=state,
            n_candidates=2,
            max_steps=1,
            residual_tol=0.0,
            point_selection_rule=Custom(),
            basis_builder=lambda i: pytest.fail("A bad index must fail before column access"),
        )
    assert state.n_selected == 1


def test_unselected_tiny_positive_power_is_preserved_in_every_prefix():
    state = make_state()
    tiny = np.spacing(1.0)
    state.update(0, 1.0, np.array([np.nextafter(1.0, 0.0), np.nextafter(1.0, 0.0)]))
    np.testing.assert_array_equal(state.power_candidates_sq, [0.0, tiny])
    state.update(1, np.sqrt(tiny), np.array([0.0, np.sqrt(tiny)]))
    np.testing.assert_array_equal(state.power_candidates_sq, [0.0, 0.0])
    np.testing.assert_array_equal(state.at_iteration(1).power_candidates_sq, [0.0, tiny])


@pytest.mark.parametrize("beta,k", [(2, 527), (3, 343), (1023, 1)])
def test_exact_largest_score_must_not_overflow(beta, k):
    maximum = np.finfo(float).max
    a = np.ldexp(maximum, -k * (beta - 1))
    p = np.ldexp(maximum, -k * beta)
    assert BetaGreedyPointSelectionRule(beta).select([a], [p], [False]).score == maximum


def test_losing_underflow_does_not_hide_representable_winner():
    winner = BetaGreedyPointSelectionRule(1e308).select([1.0, 0.1], [1.0, 1.0], [False, False])
    assert (winner.candidate_index, winner.score, winner.log_score) == (0, 1.0, 0.0)
