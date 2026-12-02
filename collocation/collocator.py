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
from ..utils.validation import _as_valid_finite_point_matrix, validate_positive_int


def _json_safe_float(value) -> float | None:
    value = float(value)
    return value if np.isfinite(value) else None


def _array_statistics(
    values: np.ndarray,
    *,
    include_values: bool = True,
) -> dict[str, Any]:
    values = np.asarray(values, dtype=float).reshape(-1)
    if values.size == 0:
        stats: dict[str, Any] = {
            "count": 0,
            "min": None,
            "max": None,
            "mean": None,
            "median": None,
            "l2_norm": 0.0,
            "linf_norm": 0.0,
        }
        if include_values:
            stats["values"] = []
        return stats
    stats = {
        "count": int(values.size),
        "min": _json_safe_float(np.min(values)),
        "max": _json_safe_float(np.max(values)),
        "mean": _json_safe_float(np.mean(values)),
        "median": _json_safe_float(np.median(values)),
        "l2_norm": _json_safe_float(np.linalg.norm(values)),
        "linf_norm": _json_safe_float(np.max(np.abs(values))),
    }
    if include_values:
        stats["values"] = values.tolist()
    return stats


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
    retain_fit_state: bool = False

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
        if type(self.retain_fit_state) is not bool:
            raise TypeError("retain_fit_state must be a bool.")

        self.is_fitted_ = False
        self.n_selected_ = 0
        self.n_selected_full_ = 0
        self.stop_reason_ = "not_fitted"
        self._selected_condition_indices: np.ndarray | None = None
        self._selected_representer_coefficients: np.ndarray | None = None
        self._selected_condition_scales: np.ndarray | None = None
        self._selected_groups: tuple[tuple[np.ndarray, LinearFunctional, np.ndarray], ...] = ()
        self._data_dim: int = 0
        self._collocation_data: CollocationData | None = None
        self._retained_state: GreedyState | None = None
        self._condition_scales: np.ndarray | None = None
        self._predict_wall_time_sec: float | None = None
        self._predict_n_points: int | None = None

    def __getstate__(self) -> dict[str, Any]:
        """Pickle solver state controlled by ``_pickle_mode``.

        Modes
        -----
        ``"default"`` (default when ``_pickle_mode`` is unset)
            Evaluation-only pickle holding compact selected-condition groups
            and lightweight scalar metadata.
        ``"full"``
            Preserve all fit-time state currently held on the instance.
        """
        state = dict(self.__dict__)
        pickle_mode = state.pop("_pickle_mode", "default")
        if not state.get("is_fitted_", False) or pickle_mode == "full":
            return state

        if "point_selection_rule" in state:
            state["_point_selection_rule_name"] = state["point_selection_rule"].rule_name
        if "model_selection_rule" in state:
            state["_model_selection_rule_name"] = state["model_selection_rule"].rule_name

        eval_keys = {
            "is_fitted_",
            "n_selected_",
            "n_selected_full_",
            "retained_iteration_",
            "stop_reason_",
            "generalized_kernel_evaluator",
            "_data_dim",
            "_selected_groups",
            "_selected_condition_indices",
            "_selected_representer_coefficients",
            "_selected_condition_scales",
            "_fit_time_sec",
            "max_terms",
            "power_tol",
            "residual_tol",
            "normalize_conditions",
            "retain_fit_state",
            "_point_selection_rule_name",
            "_model_selection_rule_name",
        }
        return {k: state[k] for k in eval_keys if k in state}

    def _require_fitted(self, method_name: str) -> None:
        if not self.is_fitted_:
            raise RuntimeError(
                f"GreKCollocator.{method_name}() called before fit()."
            )

    def _require_fit_state(self, attr_name: str) -> None:
        self._require_fitted(method_name=attr_name)
        if not self.retain_fit_state:
            raise RuntimeError(
                f"GreKCollocator.{attr_name} requires retain_fit_state=True."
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
                validate_column=False,
            ),
        )
        selection = self.model_selection_rule.select(
            process_result.history.records_to_dicts()
        )
        retained_iter = int(selection.retained_iteration)
        selected_indices = (
            process_result.state.selected_candidate_indices[:retained_iter].copy()
        )
        representer_coefficients = process_result.state.representer_coefficients(
            retained_iter
        )
        selected_scales = condition_scales[selected_indices].copy()

        selected_groups: list[tuple[np.ndarray, LinearFunctional, np.ndarray]] = []
        selected_names: list[str] = [""] * len(selected_indices)
        selected_counts: dict[str, int] = {}
        available_counts: dict[str, int] = {}
        offset = 0
        for item in collocation_data.conditions:
            next_offset = offset + item.n_conditions
            available_counts[item.name] = int(item.n_conditions)
            mask = (selected_indices >= offset) & (selected_indices < next_offset)
            count = int(np.count_nonzero(mask))
            selected_counts[item.name] = count
            if count > 0:
                local_idx = selected_indices[mask] - offset
                col_points = item.collocation_points[local_idx].copy()
                col_points.setflags(write=False)
                col_functional = item.functional.restrict(local_idx)
                scaled_coeffs = (
                    representer_coefficients[mask] / selected_scales[mask]
                )
                selected_groups.append((col_points, col_functional, scaled_coeffs))
                for pos in np.nonzero(mask)[0]:
                    selected_names[int(pos)] = item.name
            offset = next_offset

        self.history_ = process_result.history
        self.retained_iteration_ = retained_iter
        self.stop_reason_ = process_result.stop_reason
        self.n_selected_full_ = int(process_result.state.n_selected)
        self.n_selected_ = int(len(selected_indices))
        self._selected_condition_indices = selected_indices
        self._selected_representer_coefficients = representer_coefficients
        self._selected_condition_scales = selected_scales
        self._selected_groups = tuple(selected_groups)
        self._data_dim = int(collocation_data.dim)
        self._data_summary = collocation_data.to_dict()
        self._condition_group_counts = {
            "available": available_counts,
            "selected": selected_counts,
        }
        self._selected_condition_names = selected_names
        self._condition_scales_stats = _array_statistics(
            condition_scales,
            include_values=False,
        )

        if self.retain_fit_state:
            self._collocation_data = collocation_data
            self._retained_state = process_result.state.slice_prefix(
                retained_iter,
                copy_basis=False,
            )
            self._condition_scales = condition_scales.copy()
        else:
            self._collocation_data = None
            self._retained_state = None
            self._condition_scales = None

        self._fit_time_sec = time.perf_counter() - fit_started
        self.is_fitted_ = True
        return self

    @property
    def collocation_data_(self) -> CollocationData:
        """Validated training condition groups (requires ``retain_fit_state=True``)."""
        self._require_fit_state(attr_name="collocation_data_")
        assert self._collocation_data is not None
        return self._collocation_data

    @property
    def retained_state_(self) -> GreedyState:
        """Retained greedy Newton-basis state (requires ``retain_fit_state=True``)."""
        self._require_fit_state(attr_name="retained_state_")
        assert self._retained_state is not None
        return self._retained_state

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
        """Per-condition divisors (requires ``retain_fit_state=True``)."""
        self._require_fit_state(attr_name="condition_scales_")
        return np.asarray(self._condition_scales, dtype=float).copy()

    @property
    def selected_condition_scales_(self) -> np.ndarray:
        """Normalization divisors for the retained representer conditions."""
        self._require_fitted(method_name="selected_condition_scales_")
        return np.asarray(self._selected_condition_scales, dtype=float).copy()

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
        if not isinstance(functional, LinearFunctional):
            raise TypeError("functional must be a LinearFunctional.")

        X_query = _as_valid_finite_point_matrix(
            collocation_points,
            name="collocation_points",
        )
        if X_query.shape[1] != self._data_dim:
            raise ValueError(
                "collocation_points dimension must match training data; "
                f"got {X_query.shape[1]} and {self._data_dim}."
            )
        functional.validate_collocation_points(X_query)

        n_query = len(X_query)
        if n_query == 0 or self.n_selected_ == 0:
            return np.zeros(n_query, dtype=float)

        # Group selected conditions by FunctionalConditions family so each
        # group is evaluated in a single vectorized block without allocating
        # an (n_query, n_selected) matrix.
        out = np.zeros(n_query, dtype=float)
        budget_bytes = 64 * 1024 * 1024
        for col_points, col_functional, group_coeffs in self._selected_groups:
            bytes_per_row = max(len(col_points) * 8, 1)
            chunk_rows = max(1, budget_bytes // bytes_per_row)
            if chunk_rows >= n_query:
                block = self.generalized_kernel_evaluator._evaluate_validated(
                    functional,
                    X_query,
                    col_functional,
                    col_points,
                )
                out += block @ group_coeffs
            else:
                for start in range(0, n_query, chunk_rows):
                    end = min(start + chunk_rows, n_query)
                    row_func = functional.restrict(
                        np.arange(start, end, dtype=int)
                    )
                    block = self.generalized_kernel_evaluator._evaluate_validated(
                        row_func,
                        X_query[start:end],
                        col_functional,
                        col_points,
                    )
                    out[start:end] += block @ group_coeffs
        return out

    def predict(self, collocation_points) -> np.ndarray:
        """Evaluate point values of the retained approximation."""
        started = time.perf_counter()
        result = self.evaluate(ValueFunctional(), collocation_points)
        self._predict_wall_time_sec = time.perf_counter() - started
        self._predict_n_points = int(len(result))
        return result

    def predict_summary(self) -> dict[str, Any]:
        """Return a JSON-safe summary of the most recent ``predict()`` call."""
        self._require_fitted(method_name="predict_summary")
        if self._predict_wall_time_sec is None:
            raise RuntimeError(
                "GreKCollocator.predict_summary() called before predict()."
            )
        return {
            "n_points": self._predict_n_points,
            "n_selected_conditions": int(self.n_selected_),
            "predict_wall_time_sec": float(self._predict_wall_time_sec),
        }

    def result_summary(self) -> dict[str, Any]:
        """Return a compact JSON-safe summary of the fitted collocation model."""
        self._require_fitted(method_name="result_summary")

        selected_indices = self.selected_condition_indices_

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
            "data": self._data_summary,
            "config": {
                "max_terms": int(self.max_terms),
                "power_tol": _json_safe_float(self.power_tol),
                "residual_tol": _json_safe_float(self.residual_tol),
                "normalize_conditions": bool(self.normalize_conditions),
                "retain_fit_state": bool(self.retain_fit_state),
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
                "selected_condition_names": list(self._selected_condition_names),
                "condition_group_counts": self._condition_group_counts,
                "representer_coefficients": _array_statistics(
                    self._selected_representer_coefficients
                ),
                "condition_scales": self._condition_scales_stats,
                "selected_condition_scales": _array_statistics(
                    self._selected_condition_scales
                ),
                "quality": quality,
            },
            "training_history": self.history_.records_to_dicts(),
        }
