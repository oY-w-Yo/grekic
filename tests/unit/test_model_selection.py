import math
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from grekic.greedy import (
    BestScoreModelSelectionRule,
    KeepLastModelSelectionRule,
    ModelSelectionResult,
    model_selection_rule_from_config,
)


def test_finite_equal_log_scores_keep_the_first_record():
    rows = [
        {"iteration": i, "n_selected": i, "selection_log_score": -800.0} for i in [1, 2]
    ]
    assert (
        BestScoreModelSelectionRule("selection_log_score")
        .select(rows)
        .retained_iteration
        == 1
    )


def test_log_zero_is_legal_only_for_log_score_and_does_not_skip_validation():
    rule = BestScoreModelSelectionRule("selection_log_score")
    rows = [
        {"iteration": i, "n_selected": i, "selection_log_score": s}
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
            [{"iteration": 1, "n_selected": 1, "residual_max": -np.inf}]
        )


def _records():
    return [
        {
            "iteration": 0,
            "n_selected": 1,
            "residual_rmse": 0.3,
            "residual_max": 0.5,
        },
        {
            "iteration": 1,
            "n_selected": 2,
            "residual_rmse": 0.1,
            "residual_max": 0.4,
        },
        {
            "iteration": 2,
            "n_selected": 3,
            "residual_rmse": 0.2,
            "residual_max": 0.2,
        },
    ]


def test_keep_last_returns_last_record():
    rule = KeepLastModelSelectionRule()

    result = rule.select(_records())

    assert isinstance(result, ModelSelectionResult)
    assert result.retained_iteration == 2
    assert result.retained_n_centers == 3
    assert result.score_name == "last_record"
    assert math.isnan(result.score_value)
    assert result.rule_name == "keep_last"


def test_best_score_selects_minimum_named_score():
    rule = BestScoreModelSelectionRule(score_name="residual_rmse")

    result = rule.select(_records())

    assert result.retained_iteration == 1
    assert result.retained_n_centers == 2
    assert result.score_name == "residual_rmse"
    assert result.score_value == 0.1
    assert result.rule_name == "best_score"


def test_best_score_tie_selects_earliest_best_record():
    records = [
        {"iteration": 0, "n_selected": 1, "residual_max": 0.2},
        {"iteration": 1, "n_selected": 2, "residual_max": 0.1},
        {"iteration": 2, "n_selected": 3, "residual_max": 0.1},
    ]

    result = BestScoreModelSelectionRule().select(records)

    assert result.retained_iteration == 1
    assert result.retained_n_centers == 2


def test_unknown_score_name_raises_clear_error():
    with pytest.raises(ValueError, match="missing score"):
        BestScoreModelSelectionRule(score_name="not_present").select(_records())


def test_empty_records_raise_clear_error():
    with pytest.raises(ValueError, match="at least one"):
        KeepLastModelSelectionRule().select([])
    with pytest.raises(ValueError, match="at least one"):
        BestScoreModelSelectionRule().select([])


def test_factory_supports_keep_last_and_best_score():
    assert isinstance(
        model_selection_rule_from_config("keep_last"), KeepLastModelSelectionRule
    )
    best = model_selection_rule_from_config("best_score", score_name="custom_score")
    assert isinstance(best, BestScoreModelSelectionRule)
    assert best.score_name == "custom_score"


@pytest.mark.parametrize(
    "alias,score,step",
    [("keep_best_rmse", "residual_rmse", 1), ("keep_best_rmax", "residual_max", 2)],
)
def test_best_score_alias(alias, score, step):
    best = model_selection_rule_from_config(alias)
    assert isinstance(best, BestScoreModelSelectionRule)
    assert best.score_name == score
    assert best.rule_name == alias
    assert best.select(_records()).rule_name == alias
    assert best.select(_records()).retained_iteration == step


def test_factory_unknown_rule_raises():
    with pytest.raises(ValueError, match="Unsupported model selection rule"):
        model_selection_rule_from_config("unknown")


def test_result_and_rules_are_frozen_dataclasses():
    result = KeepLastModelSelectionRule().select(_records())
    with pytest.raises(FrozenInstanceError):
        result.retained_iteration = 99

    keep = KeepLastModelSelectionRule()
    with pytest.raises(FrozenInstanceError):
        keep.rule_name = "other"

    best = BestScoreModelSelectionRule()
    with pytest.raises(FrozenInstanceError):
        best.score_name = "other"
