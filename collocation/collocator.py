"""Public wrapper for greedy generalized kernel collocation."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .data import (
    CollocationData,
    LinearFunctional,
    ValueFunctional,
)
from .generalized_kernel import GeneralizedKernelEvaluator
from ..greedy.process import (
    GreedyState,
    compute_newton_basis_values,
    run_greedy_process,
)
from ..greedy.model_selection import (
    BaseModelSelectionRule,
    BestScoreModelSelectionRule,
)
from ..greedy.candidate_selection import BetaGreedyPointSelectionRule
from ..utils.validation import validate_positive_int


def _json_safe_float(value) -> float | None:
    value = float(value)
    return value if np.isfinite(value) else None


def _array_statistics(values: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=float).reshape(-1)
    if values.size == 0:
        return {
            "count": 0,
            "min": None,
            "max": None,
            "mean": None,
            "median": None,
            "l2_norm": 0.0,
            "linf_norm": 0.0,
            "values": [],
        }
    return {
        "count": int(values.size),
        "min": _json_safe_float(np.min(values)),
        "max": _json_safe_float(np.max(values)),
        "mean": _json_safe_float(np.mean(values)),
        "median": _json_safe_float(np.median(values)),
        "l2_norm": _json_safe_float(np.linalg.norm(values)),
        "linf_norm": _json_safe_float(np.max(np.abs(values))),
        "values": values.tolist(),
    }


@dataclass
class GreKCollocator:
    """Greedy collocation for conditions defined by linear functionals.

    This wrapper connects validated collocation data and functional-kernel
    evaluation to the shared greedy Newton-basis process. The selected model is
    stored canonically through flattened condition indices and representer
    coefficients.
    """

    generalized_kernel_evaluator: GeneralizedKernelEvaluator
    point_selection_rule: BetaGreedyPointSelectionRule
    max_terms: int
    model_selection_rule: BaseModelSelectionRule = field(
        default_factory=lambda: BestScoreModelSelectionRule(
            score_name="residual_max",
            rule_name="keep_best_rmax",
        )
    )
    power_tol: float = 1e-14
    residual_tol: float = 0.0
    normalize_conditions: bool = False

    def __post_init__(self) -> None:
        if not isinstance(
            self.generalized_kernel_evaluator,
            GeneralizedKernelEvaluator,
        ):
            raise TypeError(
                "generalized_kernel_evaluator must be a "
                "GeneralizedKernelEvaluator."
            )
        if not isinstance(
            self.point_selection_rule,
            BetaGreedyPointSelectionRule,
        ):
            raise TypeError(
                "point_selection_rule must be a BetaGreedyPointSelectionRule."
            )
        if not isinstance(self.model_selection_rule, BaseModelSelectionRule):
            raise TypeError(
                "model_selection_rule must be a BaseModelSelectionRule."
            )
        self.max_terms = validate_positive_int(self.max_terms, name="max_terms")
        self.power_tol = float(self.power_tol)
        if not np.isfinite(self.power_tol) or self.power_tol < 0.0:
            raise ValueError("power_tol must be finite and >= 0.")
        self.residual_tol = float(self.residual_tol)
        if not np.isfinite(self.residual_tol) or self.residual_tol < 0.0:
            raise ValueError("residual_tol must be finite and >= 0.")
        if type(self.normalize_conditions) is not bool:
            raise TypeError("normalize_conditions must be a bool.")

        self.is_fitted_ = False
        self.n_selected_ = 0
        self.n_selected_full_ = 0
        self.stop_reason_ = "not_fitted"
        self._selected_condition_indices: np.ndarray | None = None
        self._selected_representer_coefficients: np.ndarray | None = None

    def _require_fitted(self, method_name: str) -> None:
        if not self.is_fitted_:
            raise RuntimeError(
                f"GreKCollocator.{method_name}() called before fit()."
            )

    def fit(self, collocation_data: CollocationData) -> "GreKCollocator":
        """Fit a greedy generalized-kernel expansion to functional conditions."""
        fit_started = time.perf_counter()
        if not isinstance(collocation_data, CollocationData):
            raise TypeError("collocation_data must be CollocationData.")

        max_steps = min(self.max_terms, collocation_data.n_conditions)
        raw_diagonal = self.generalized_kernel_evaluator.assemble_diagonal(
            collocation_data
        )
        if self.normalize_conditions:
            if not np.all(np.isfinite(raw_diagonal)) or np.any(raw_diagonal <= 0.0):
                raise ValueError(
                    "Condition normalization requires a finite positive "
                    "generalized-kernel diagonal."
                )
            condition_scales = np.sqrt(raw_diagonal)
        else:
            condition_scales = np.ones(collocation_data.n_conditions, dtype=float)
        normalized_diagonal = raw_diagonal / condition_scales**2
        normalized_targets = collocation_data.targets / condition_scales

        state = GreedyState.from_initial_data(
            targets=normalized_targets,
            initial_power_candidates_sq=normalized_diagonal,
            max_centers=max_steps,
        )
        process_result = run_greedy_process(
            state=state,
            n_candidates=collocation_data.n_conditions,
            max_steps=max_steps,
            point_selection_rule=self.point_selection_rule,
            residual_tol=self.residual_tol,
            basis_builder=lambda selected_index: compute_newton_basis_values(
                state=state,
                selected_candidate_index=selected_index,
                raw_column=self.generalized_kernel_evaluator.assemble_column(
                    collocation_data,
                    selected_index,
                ) / (
                    condition_scales
                    * condition_scales[selected_index]
                ),
                power_tol=self.power_tol,
            ),
        )
        selection = self.model_selection_rule.select(
            process_result.history.records_to_dicts()
        )
        retained_state = process_result.state.slice_prefix(
            selection.retained_iteration
        )

        self.collocation_data_ = collocation_data
        self.history_ = process_result.history
        self.retained_iteration_ = int(selection.retained_iteration)
        self.retained_state_ = retained_state
        self.stop_reason_ = process_result.stop_reason
        self.n_selected_full_ = int(process_result.state.n_selected)
        self.n_selected_ = int(retained_state.n_selected)
        self._selected_condition_indices = (
            retained_state.selected_candidate_indices.copy()
        )
        self._condition_scales = condition_scales.copy()
        self._selected_representer_coefficients = (
            retained_state.representer_coefficients()
        )
        self._fit_time_sec = time.perf_counter() - fit_started
        self.is_fitted_ = True
        return self

    @property
    def selected_condition_indices_(self) -> np.ndarray:
        """Flattened indices of the retained representer conditions."""
        self._require_fitted(method_name="selected_condition_indices_")
        return np.asarray(self._selected_condition_indices, dtype=int).copy()

    @property
    def selected_representer_coefficients_(self) -> np.ndarray:
        """Coefficients of the retained, possibly normalized representers."""
        self._require_fitted(
            method_name="selected_representer_coefficients_"
        )
        return np.asarray(
            self._selected_representer_coefficients,
            dtype=float,
        ).copy()

    @property
    def condition_scales_(self) -> np.ndarray:
        """Per-condition divisors used for functional normalization."""
        self._require_fitted(method_name="condition_scales_")
        return np.asarray(self._condition_scales, dtype=float).copy()

    @property
    def selected_condition_scales_(self) -> np.ndarray:
        """Normalization divisors for the retained representer conditions."""
        self._require_fitted(method_name="selected_condition_scales_")
        return self._condition_scales[self._selected_condition_indices].copy()

    @property
    def fit_time_sec(self) -> float:
        """Wall time of the most recent completed fit."""
        self._require_fitted(method_name="fit_time_sec")
        return float(self._fit_time_sec)

    def evaluate(
        self,
        functional: LinearFunctional,
        collocation_points,
    ) -> np.ndarray:
        """Evaluate the retained approximation under a functional family."""
        self._require_fitted(method_name="evaluate")

        columns = []
        for index in self._selected_condition_indices:
            condition = self.collocation_data_.condition(int(index))
            columns.append(
                self.generalized_kernel_evaluator.evaluate(
                    functional,
                    collocation_points,
                    condition.functional,
                    condition.point[None, :],
                )[:, 0] / self._condition_scales[index]
            )
        evaluation_matrix = np.column_stack(columns)
        return evaluation_matrix @ self._selected_representer_coefficients

    def predict(self, collocation_points) -> np.ndarray:
        """Evaluate point values of the retained approximation."""
        return self.evaluate(ValueFunctional(), collocation_points)

    def result_summary(self) -> dict[str, Any]:
        """Return a compact JSON-safe summary of the fitted collocation model."""
        self._require_fitted(method_name="result_summary")

        selected_indices = self.selected_condition_indices_
        selected_names = self.collocation_data_.condition_names[selected_indices]
        selected_counts = {
            conditions.name: int(np.sum(selected_names == conditions.name))
            for conditions in self.collocation_data_.conditions
        }
        available_counts = {
            conditions.name: int(conditions.n_conditions)
            for conditions in self.collocation_data_.conditions
        }

        quality: dict[str, Any] = {}
        if self.retained_iteration_ > 0:
            record = self.history_.records[self.retained_iteration_ - 1]
            quality = {
                "residual_rmse": _json_safe_float(record.residual_rmse),
                "residual_max": _json_safe_float(record.residual_max),
                "power_max": _json_safe_float(record.power_max),
            }
            if record.condition_number is not None:
                quality["condition_number"] = _json_safe_float(
                    record.condition_number
                )

        return {
            "solver_type": "GreKCollocator",
            "data": self.collocation_data_.to_dict(),
            "config": {
                "max_terms": int(self.max_terms),
                "power_tol": _json_safe_float(self.power_tol),
                "residual_tol": _json_safe_float(self.residual_tol),
                "normalize_conditions": bool(self.normalize_conditions),
                "kernel": self.generalized_kernel_evaluator.kernel.to_dict(),
                "point_selection": self.point_selection_rule.to_dict(),
                "model_selection": self.model_selection_rule.to_dict(),
            },
            "stop_reason": str(self.stop_reason_),
            "fit_time_sec": float(self._fit_time_sec),
            "model": {
                "n_selected_conditions": int(self.n_selected_),
                "n_selected_full": int(self.n_selected_full_),
                "retained_iteration": int(self.retained_iteration_),
                "selected_condition_indices": [
                    int(index) for index in selected_indices
                ],
                "selected_condition_names": [str(name) for name in selected_names],
                "condition_group_counts": {
                    "available": available_counts,
                    "selected": selected_counts,
                },
                "representer_coefficients": _array_statistics(
                    self._selected_representer_coefficients
                ),
                "condition_scales": _array_statistics(self._condition_scales),
                "selected_condition_scales": _array_statistics(
                    self.selected_condition_scales_
                ),
                "quality": quality,
            },
            "training_history": self.history_.records_to_dicts(),
        }
