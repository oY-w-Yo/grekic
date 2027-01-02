"""Model-selection rules for greedy kernel paths.

Rules operate on simple mapping records and remain independent of the full
history object.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..utils.validation import _is_integer, _is_real_scalar


class ModelSelectionRule(ABC):
    """Base class for model-selection rules.

    Subclasses must implement ``select`` and ``to_dict`` and provide a
    ``rule_name`` attribute.
    """

    @property
    @abstractmethod
    def rule_name(self) -> str: ...

    @abstractmethod
    def select(self, records: Sequence[Mapping[str, Any]]) -> ModelSelectionResult: ...

    @abstractmethod
    def to_dict(self) -> dict[str, Any]: ...


@dataclass(frozen=True)
class ModelSelectionResult:
    retained_iteration: int
    retained_n_centers: int
    score_name: str
    score_value: int | float
    rule_name: str

    def to_dict(self) -> dict[str, Any]:
        value = self.score_value
        score_value = int(value) if _is_integer(value) else float(value)
        if isinstance(score_value, float) and not math.isfinite(score_value):
            score_value = None
        return {
            "retained_iteration": int(self.retained_iteration),
            "retained_n_centers": int(self.retained_n_centers),
            "score_name": str(self.score_name),
            "score_value": score_value,
            "rule_name": str(self.rule_name),
        }


def _validate_records(
    records: Sequence[Mapping[str, Any]],
) -> Sequence[Mapping[str, Any]]:
    if len(records) == 0:
        raise ValueError("model selection requires at least one history record.")
    return records


def _record_int(record: Mapping[str, Any], key: str) -> int:
    if key not in record:
        raise ValueError(f"history record is missing required key '{key}'.")
    value = record[key]
    if not _is_integer(value):
        raise ValueError(f"{key} must be an integer.")
    return int(value)


@dataclass(frozen=True)
class KeepLastModelSelectionRule(ModelSelectionRule):
    """Retain the final greedy path record."""

    rule_name: str = "keep_last"

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_name": self.rule_name,
        }

    def select(self, records: Sequence[Mapping[str, Any]]) -> ModelSelectionResult:
        records = _validate_records(records)
        record = records[-1]
        return ModelSelectionResult(
            retained_iteration=_record_int(record, "iteration"),
            retained_n_centers=_record_int(record, "n_selected"),
            score_name="last_record",
            score_value=float("nan"),
            rule_name=self.rule_name,
        )


def _less(a, b):
    # longdouble.item() may remain a NumPy scalar. Comparing it with
    # a Python integer can silently round the integer or reject it.
    if isinstance(a, np.longdouble) and isinstance(b, int):
        return a == -np.inf or int(np.floor(a)) < b
    if isinstance(b, np.longdouble) and isinstance(a, int):
        return b != -np.inf and a < int(np.ceil(b))
    return a < b


@dataclass(frozen=True)
class BestScoreModelSelectionRule(ModelSelectionRule):
    """Retain the earliest record with the minimum named score.

    Every record must supply that score. Only selection_log_score admits
    negative infinity as the logarithm of a mathematical zero.
    """

    score_name: str = "residual_max"
    rule_name: str = "best_score"

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_name": self.rule_name,
            "score_name": self.score_name,
        }

    def select(self, records: Sequence[Mapping[str, Any]]) -> ModelSelectionResult:
        records = _validate_records(records)
        best_index = None
        best_score = None
        for i, record in enumerate(records):
            if self.score_name not in record:
                raise ValueError(
                    f"history record at index {i} is missing score '{self.score_name}'."
                )
            value = record[self.score_name]
            if not _is_real_scalar(value):
                raise ValueError(
                    f"score '{self.score_name}' at record index {i} must be a real number."
                )
            # Python compares int and float without rounding the integer first.
            score = value.item() if isinstance(value, np.generic) else value
            log_zero = self.score_name == "selection_log_score" and score == -np.inf
            if not isinstance(score, int) and not log_zero and not np.isfinite(score):
                raise ValueError(
                    f"score '{self.score_name}' at record index {i} must be finite; got {score!r}."
                )
            if best_score is None or _less(score, best_score):
                best_index = i
                best_score = score

        assert best_index is not None  # guaranteed by _validate_records
        assert best_score is not None
        record = records[best_index]
        return ModelSelectionResult(
            retained_iteration=_record_int(record, "iteration"),
            retained_n_centers=_record_int(record, "n_selected"),
            score_name=self.score_name,
            score_value=best_score,
            rule_name=self.rule_name,
        )


def model_selection_rule_from_config(rule: str, **kwargs):
    """Construct a model-selection rule from a stable config key."""
    key = str(rule).strip().lower()
    if key == "keep_last":
        return KeepLastModelSelectionRule(**kwargs)
    if key == "best_score":
        return BestScoreModelSelectionRule(**kwargs)
    if key == "keep_best_rmse":
        return BestScoreModelSelectionRule(
            score_name="residual_rmse",
            rule_name="keep_best_rmse",
        )
    if key == "keep_best_rmax":
        return BestScoreModelSelectionRule(
            score_name="residual_max",
            rule_name="keep_best_rmax",
        )
    raise ValueError(
        f"Unsupported model selection rule '{rule}'. "
        "Supported rules: keep_last, best_score, keep_best_rmse, "
        "keep_best_rmax."
    )
