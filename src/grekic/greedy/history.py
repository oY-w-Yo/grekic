"""Scalar diagnostics and records of successful greedy steps."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, fields

import numpy as np


def rms(residual: np.ndarray, maximum: float | None = None) -> float:
    """Root mean square with headroom for squaring and summing large terms."""
    if maximum is None:
        maximum = float(np.abs(residual).max())
    if not maximum:
        return 0.0
    n = residual.size
    if maximum < math.sqrt(sys.float_info.min * n) or maximum >= 0.5 * math.sqrt(
        sys.float_info.max / n
    ):
        with np.errstate(under="ignore"):
            return maximum * math.sqrt(((residual / maximum) ** 2).mean())
    return math.sqrt((residual**2).sum() / n)


@dataclass(frozen=True, slots=True)
class GreedyStepRecord:
    """Selection, signed Newton update and diagnostics after one extension."""

    iteration: int
    n_selected: int
    selected_candidate_index: int
    selection_rule_name: str
    selection_score: int | float | None
    selection_log_score: int | float | None
    selected_abs_residual: float
    selected_power: float
    normalizer: float
    coefficient: float
    residual_rmse: float
    residual_max: float
    power_max: float

    def to_dict(self) -> dict:
        return {name: getattr(self, name) for name in RECORD_FIELDS}

    def quality(self) -> dict[str, float]:
        return {
            "residual_rmse": self.residual_rmse,
            "residual_max": self.residual_max,
            "power_max": self.power_max,
        }


RECORD_FIELDS = tuple(field.name for field in fields(GreedyStepRecord))


@dataclass(frozen=True)
class GreedyHistory:
    """Records of one path segment, read-only after fitting."""

    records: list[GreedyStepRecord] | tuple[GreedyStepRecord, ...]

    def append(self, record: GreedyStepRecord) -> None:
        if isinstance(self.records, tuple):
            raise TypeError("Fitted history is read-only.")
        self.records.append(record)

    def readonly(self) -> GreedyHistory:
        return GreedyHistory(records=tuple(self.records))

    def __len__(self) -> int:
        return len(self.records)

    def records_to_dicts(self) -> list[dict]:
        return [record.to_dict() for record in self.records]

    def to_dict(self) -> dict:
        return {"n_steps": len(self), "records": self.records_to_dicts()}

    def get_field_values(self, name: str) -> np.ndarray:
        if name not in RECORD_FIELDS:
            raise ValueError(f"Unknown history field '{name}'.")
        values = [getattr(record, name) for record in self.records]
        # Mixed integer and floating scores can lose exact ordering on promotion.
        array = np.asarray(values)
        if array.dtype.kind == "f" and any(
            isinstance(v, (int, np.integer)) for v in values
        ):
            return np.asarray(values, dtype=object)
        return array
