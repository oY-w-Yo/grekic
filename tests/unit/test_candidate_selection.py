from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from grekic.greedy import (
    BetaGreedyPointSelectionRule,
    PointSelectionResult,
    point_selection_rule_from_config,
)


def test_raw_quadratic_score_keeps_exact_ratio():
    rule = BetaGreedyPointSelectionRule(2)
    assert rule.select(np.array([2.0]), np.array([4.0]), np.array([False])).score == 1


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
def test_mixed_selection_uses_actual_log_scores(beta, x, p):
    # These factors are algebraically tied. Compare the same float scores as
    # when each point is evaluated alone, without a near-tie tolerance.
    rule = BetaGreedyPointSelectionRule(beta)
    for second in (x[1], np.nextafter(x[1], np.inf), x[1] * (1 + 1e-8)):
        values = [x[0], second]
        logs = [rule.select([a], [b], [False]).log_score for a, b in zip(values, p)]
        choice = rule.select(values, p, [False, False])
        assert choice.candidate_index == np.argmax(logs)
        assert choice.log_score == max(logs)
    # A well-separated increase wins, identical pairs retain input order.
    assert choice.candidate_index == 1
    assert rule.select([x[0]] * 2, [p[0]] * 2, [False] * 2).candidate_index == 0


def test_division_by_power_preserves_log_near_one_at_extreme_scales():
    for y in (1e-250, 1e250):
        x = np.nextafter(y, np.inf)
        result = BetaGreedyPointSelectionRule(np.inf).select([x], [y], [False])
        assert result.log_score == pytest.approx((x - y) / y, rel=5e-16, abs=0.0)


@pytest.mark.parametrize("beta,k", [(2, 527), (3, 343), (1023, 1)])
def test_exact_largest_score_must_not_overflow(beta, k):
    maximum = np.finfo(float).max
    a = np.ldexp(maximum, -k * (beta - 1))
    p = np.ldexp(maximum, -k * beta)
    assert BetaGreedyPointSelectionRule(beta).select([a], [p], [False]).score == maximum


def test_losing_underflow_does_not_hide_representable_winner():
    winner = BetaGreedyPointSelectionRule(1e308).select(
        [1.0, 0.1], [1.0, 1.0], [False, False]
    )
    assert (winner.candidate_index, winner.score, winner.log_score) == (0, 1.0, 0.0)


@pytest.mark.parametrize(
    "name,beta,residual,power,index,score",
    [
        ("p_greedy", 0.0, [10.0, 1.0, 2.0], [1.0, 5.0, 3.0], 1, 5.0),
        ("f_greedy", 1.0, [10.0, 1.0, 2.0], [1.0, 100.0, 3.0], 0, 10.0),
        ("p_greedy", 0.0, [0.0, 0.0, 0.0], [1.0, 5.0, 3.0], 1, 5.0),
        ("f_greedy", 1.0, [1.0, 5.0, 3.0], [0.0, 0.0, 0.0], 1, 5.0),
        ("f_over_p_greedy", np.inf, [4.0, 9.0, 5.0], [2.0, 10.0, 1.0], 2, 5.0),
    ],
    ids=["power", "residual", "zero-residual", "zero-power", "ratio"],
)
def test_named_rule_winner_and_exact_score(name, beta, residual, power, index, score):
    rule = point_selection_rule_from_config(name)
    result = rule.select(
        abs_residual=np.array(residual),
        power=np.array(power),
        selected_mask=np.zeros(3, dtype=bool),
    )
    assert result.candidate_index == index
    assert result.score == score
    assert result.log_score == np.log(score)
    assert result.rule_name == name
    assert rule.beta == result.beta == beta


def test_f_times_p_greedy_selects_largest_equivalent_residual_power_product():
    rule = point_selection_rule_from_config("f_times_p_greedy")
    abs_residual = np.array([4.0, 9.0, 5.0])
    power = np.array([9.0, 1.0, 4.0])
    result = rule.select(abs_residual, power, np.array([False, False, False]))

    # beta=0.5 uses sqrt(abs_residual * power), which has the same ordering
    # as abs_residual * power.
    assert result.candidate_index == 0
    assert np.isclose(result.score, np.sqrt(36.0))
    assert np.isclose(result.log_score, 0.5 * np.log(4.0) + 0.5 * np.log(9.0))
    assert result.rule_name == "f_times_p_greedy"
    assert result.beta == 0.5


def test_custom_beta_greedy_uses_formula():
    beta = 0.25
    rule = point_selection_rule_from_config("beta_greedy", beta=beta)
    abs_residual = np.array([16.0, 9.0, 1.0])
    power = np.array([1.0, 4.0, 100.0])
    selected_mask = np.array([False, False, False])

    expected_scores = abs_residual**beta * power ** (1.0 - beta)
    result = rule.select(abs_residual, power, selected_mask)

    assert result.candidate_index == int(np.argmax(expected_scores))
    assert np.isclose(result.score, expected_scores[result.candidate_index])
    assert np.isclose(
        result.log_score,
        beta * np.log(abs_residual[result.candidate_index])
        + (1.0 - beta) * np.log(power[result.candidate_index]),
    )
    assert result.rule_name == "beta_greedy"
    assert result.beta == beta


def test_selected_mask_excludes_selected_highest_score_candidate():
    rule = point_selection_rule_from_config("f_greedy")
    result = rule.select(
        abs_residual=np.array([100.0, 10.0, 1.0]),
        power=np.array([1.0, 1.0, 1.0]),
        selected_mask=np.array([True, False, False]),
    )

    assert result.candidate_index == 1


def test_tie_selects_smallest_index():
    rule = point_selection_rule_from_config("p_greedy")
    result = rule.select(
        abs_residual=np.array([1.0, 2.0, 3.0]),
        power=np.array([5.0, 5.0, 5.0]),
        selected_mask=np.array([False, False, False]),
    )

    assert result.candidate_index == 0


def test_zero_scores_are_usable_and_tie_to_smallest_available_index():
    rule = point_selection_rule_from_config("f_greedy")
    result = rule.select(
        abs_residual=np.array([0.0, 0.0, 0.0]),
        power=np.array([1.0, 2.0, 3.0]),
        selected_mask=np.array([True, False, False]),
    )

    assert result.candidate_index == 1
    assert result.score == 0.0
    assert result.log_score == -np.inf
    result = BetaGreedyPointSelectionRule(beta=1.0, residual_floor=1e-300).select(
        abs_residual=np.zeros(3),
        power=np.arange(1.0, 4.0),
        selected_mask=np.array([True, False, False]),
    )
    assert result.candidate_index == 1
    assert result.score == 1e-300
    assert result.log_score == np.log(1e-300)


def test_extreme_scale_selection_uses_log_score_for_comparison():
    rule = point_selection_rule_from_config("beta_greedy", beta=2.0)
    abs_residual = np.array([1e150, 1e200])
    power = np.array([1.0, 1.0])
    selected_mask = np.array([False, False])

    result = rule.select(abs_residual, power, selected_mask)

    assert result.candidate_index == 1
    assert np.isinf(result.score)
    assert np.isfinite(result.log_score)
    assert np.isclose(result.log_score, 2.0 * np.log(1e200) - np.log(1.0))


@pytest.mark.parametrize(
    "residual,power,mask,message",
    [
        ([1.0, 2.0], [1.0, 2.0, 3.0], [False, False], "same shape"),
        ([1.0, 2.0], [1.0, -1.0], [False, False], "power must be non-negative"),
        ([np.nan, 1.0], [1.0, 2.0], [False, False], "finite"),
        ([1.0, 2.0], [np.inf, 2.0], [False, False], "finite"),
        ([1.0, 2.0], [1.0, 2.0], [0, 1], "bool"),
        ([1.0, 2.0], [1.0, 2.0], [True, True], "all candidates are already selected"),
    ],
    ids=[
        "shape",
        "negative-power",
        "nan-residual",
        "infinite-power",
        "mask-type",
        "all-selected",
    ],
)
def test_candidate_selection_rejects_invalid_inputs(residual, power, mask, message):
    rule = point_selection_rule_from_config("p_greedy")
    with pytest.raises(ValueError, match=message):
        rule.select(
            abs_residual=np.array(residual),
            power=np.array(power),
            selected_mask=np.array(mask),
        )


@pytest.mark.parametrize("beta", [-1.0, np.nan, -np.inf])
def test_invalid_beta_raises(beta):
    with pytest.raises(ValueError, match="beta"):
        BetaGreedyPointSelectionRule(beta=beta)


def test_factory_named_rules_return_correct_beta():
    assert point_selection_rule_from_config("p_greedy").beta == 0.0
    assert point_selection_rule_from_config("f_times_p_greedy").beta == 0.5
    assert point_selection_rule_from_config("f_greedy").beta == 1.0
    assert np.isinf(point_selection_rule_from_config("f_over_p_greedy").beta)
    assert point_selection_rule_from_config("beta_greedy", beta=0.25).beta == 0.25


def test_factory_beta_greedy_requires_beta():
    with pytest.raises(ValueError, match="requires beta"):
        point_selection_rule_from_config("beta_greedy")


def test_factory_unknown_rule_raises():
    with pytest.raises(ValueError, match="Unsupported selection rule"):
        point_selection_rule_from_config("fp_greedy")


def test_rule_and_result_are_frozen_dataclasses():
    rule = point_selection_rule_from_config("p_greedy")
    with pytest.raises(FrozenInstanceError):
        rule.beta = 1.0

    result = rule.select(
        abs_residual=np.array([1.0, 2.0]),
        power=np.array([1.0, 2.0]),
        selected_mask=np.array([False, False]),
    )
    assert isinstance(result, PointSelectionResult)
    assert hasattr(result, "score")
    assert hasattr(result, "log_score")
    with pytest.raises(FrozenInstanceError):
        result.candidate_index = 0


def test_mixed_score_with_large_power_and_tiny_residual():
    result = BetaGreedyPointSelectionRule(1.25).select(
        [3.0 * 2.0**-576], [2.0**500], [False]
    )
    # 3**(5/4) times an exact binary scale.
    np.testing.assert_allclose(result.score, 3**1.25 * 2.0**-845, atol=0, rtol=4e-16)
