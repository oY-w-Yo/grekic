"""Quality metrics and scalar history records for greedy kernel paths."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, fields
from typing import Any, Dict, List, Optional

import numpy as np


def _residual_metrics(residual: np.ndarray) -> dict[str, float]:
    """Retain the usual RMSE rounding in range, rescale extreme norms."""
    maximum = float(np.abs(residual).max())
    limits = sys.float_info
    if maximum == 0:
        rmse = 0.0
    # Leave headroom for positive rounding error in both squaring and summation.
    elif maximum < math.sqrt(limits.min * residual.size) or maximum >= 0.5 * math.sqrt(
        limits.max / residual.size
    ):
        rmse = maximum * np.sqrt(((residual / maximum) ** 2).mean())
    else:
        # Keep the ordinary reduction order on the training path.
        rmse = math.sqrt((residual**2).sum() / residual.size)
    return dict(residual_rmse=float(rmse), residual_max=maximum)


def _metrics(residual: np.ndarray, power: np.ndarray) -> dict[str, float]:
    result = _residual_metrics(residual)
    result["power_max"] = float(power.max())
    return result


def _quality(state, scales, normalize_conditions, *, original_targets=None):
    """Measure the solve state and, if requested, its other pointwise scale."""
    residual = state.residual
    power = np.sqrt(state.power_candidates_sq)
    solve = _metrics(residual, power)
    if scales is None:
        return solve
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        if normalize_conditions:
            if original_targets is not None and not state.n_selected:
                raw = _metrics(original_targets, scales)
            else:
                raw = _metrics(residual * scales, power * scales)
            normalized = solve
        else:
            raw = solve
            normalized = _metrics(residual / scales, power / scales)
    return {
        **solve,
        **{"raw_" + key: value for key, value in raw.items()},
        **{"normalized_" + key: value for key, value in normalized.items()},
    }


@dataclass(frozen=True)
class GreedyStepRecord:
    """Scalar summary for one successful greedy step."""

    # Step identity
    iteration: int  # 1-based greedy step index.
    n_selected: int  # Number of centers selected after this step.

    # Point selection details
    selected_candidate_index: int  # Row index in the training data selected as the new center.
    selection_rule_name: str  # Point-selection rule used at this step.
    selection_score: int | float | None  # Raw point-selection score for the selected center.
    selection_log_score: int | float | None  # Log-score used for stable score reporting.
    selected_abs_residual: float  # Absolute residual at the selected center before update.
    selected_power: float  # Power-function value at the selected center before update.

    # Model update details
    normalizer: float  # Newton basis normalizer for the selected center.
    coefficient: float  # New Newton coefficient appended at this step.

    # Model indicators after update
    residual_rmse: float  # Residual root-mean-square value after update.
    residual_max: float  # Max absolute residual over training points after update.
    power_max: float  # Max power-function value over all training points after update.

    # Condition number (optional, only when store_cond=True and SPD and n≤2000)
    condition_number: Optional[float] = None  # λ_max/λ_min of K(C, C) after update.

    # Extra diagnostics are exported only for normalized fits.
    raw_residual_rmse: float | None = None
    raw_residual_max: float | None = None
    raw_power_max: float | None = None
    normalized_residual_rmse: float | None = None
    normalized_residual_max: float | None = None
    normalized_power_max: float | None = None

    def to_dict(self) -> Dict[str, Any]:
        """Return independent numeric fields, including genuine log zero."""
        keys = _BASE_FIELDS if self.raw_residual_rmse is None else _RECORD_FIELDS
        return {name: getattr(self, name) for name in keys}


_RECORD_FIELDS = tuple(field.name for field in fields(GreedyStepRecord))
_BASE_FIELDS = tuple(
    name for name in _RECORD_FIELDS if not name.startswith(("raw_", "normalized_"))
)


@dataclass(frozen=True)
class GreedyHistory:
    """Appendable path history, or a read-only tuple once retained by a solver."""

    records: list[GreedyStepRecord] | tuple[GreedyStepRecord, ...]

    def append(self, record: GreedyStepRecord) -> None:
        if isinstance(self.records, tuple):
            raise TypeError("Fitted history is read-only.")
        self.records.append(record)

    def readonly(self) -> GreedyHistory:
        return GreedyHistory(records=tuple(self.records))

    def __len__(self) -> int:
        return len(self.records)

    def records_to_dicts(self) -> List[Dict[str, Any]]:
        return [record.to_dict() for record in self.records]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_steps": len(self),
            "records": self.records_to_dicts(),
        }

    def get_field_values(self, name: str) -> np.ndarray:
        values = []
        for i, record in enumerate(self.records):
            if not hasattr(record, name):
                raise ValueError(f"Unknown history field '{name}' at record index {i}.")
            values.append(getattr(record, name))
        return np.asarray(values, dtype=float)
