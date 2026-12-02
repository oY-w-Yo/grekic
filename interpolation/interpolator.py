"""Greedy kernel interpolation in a Newton basis."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict

import numpy as np

from .data import TrainingData, build_training_data
from ..greedy.process import (
    GreedyState,
    PowerTooSmallError,
    STOP_ALL_CANDIDATES,
    STOP_MAX_CENTERS,
    STOP_POWER_TOO_SMALL,
    STOP_RESIDUAL_TOO_SMALL,
    compute_newton_basis_values,
    run_greedy_process,
)
from ..greedy.history import GreedyStepRecord
from ..kernel.kernels import Kernel
from ..greedy.model_selection import (
    BaseModelSelectionRule,
    BestScoreModelSelectionRule,
)
from ..greedy.candidate_selection import BetaGreedyPointSelectionRule
from ..utils.validation import (
    as_valid_point_matrix,
    validate_index_range,
    validate_positive_int,
)
# -- JSON-safe summary helpers -----------------------------------------------


def _json_safe_float(value):
    value = float(value)
    return value if np.isfinite(value) else None

# =============================================================================
# State object
# =============================================================================


@dataclass
class GreedySolverState(GreedyState):
    """State of a partial greedy Newton-basis expansion.

    During the fit loop, arrays are preallocated to ``max_centers`` capacity and
    ``n_selected`` tracks the active prefix.
    """

    # Power function values stored as squares (update avoids sqrt each iteration)
    initial_power_candidates_sq: np.ndarray
    power_candidates_sq: np.ndarray
    # Training-domain residual quantities
    initial_residual: np.ndarray
    residual: np.ndarray
    basis_values: np.ndarray
    # Selected-center / Newton expansion quantities S
    selected_candidate_indices: np.ndarray
    newton_coefficients: np.ndarray
    newton_normalizers: np.ndarray
    n_selected: int = 0

    # ----- Construction -----

    @classmethod
    def create(
        cls,
        data: TrainingData,
        kernel: Kernel,
        max_centers: int,
    ) -> "GreedySolverState":
        """Initialize a preallocated greedy solver state for fitting.

        Basis values use F-order (column-major) layout.  Benchmarks show it is
        consistently faster than C-order for the Newton-basis write-column /
        prefix-projection access pattern.
        """
        return cls.from_initial_data(
            targets=data.y_candidates,
            initial_power_candidates_sq=kernel.diagonal(data.X_candidates),
            max_centers=max_centers,
        )

    # ----- Fit-loop mutation -----

    def update(
        self,
        idx: int,
        normalizer: float,
        basis_values: np.ndarray,
    ) -> float:
        """Append one Newton basis column; return the Newton coefficient."""
        return super().update(idx, normalizer, basis_values)

    # ----- Post-fit construction -----

    def slice_prefix(
        self,
        n_selected: int,
        *,
        copy_basis: bool = True,
    ) -> "GreedySolverState":
        """Construct a retained prefix state from a full greedy path state."""
        return super().slice_prefix(n_selected, copy_basis=copy_basis)

    # ----- Coefficient conversion -----

    def kernel_coefficients(self) -> np.ndarray:
        """Convert retained Newton coefficients to selected-kernel coefficients.

        With selected-center Newton matrix ``V_S`` and Newton coefficients ``c``,
        predictions satisfy

            f(x) = V_x c = K(x, S) alpha,

        where ``alpha`` solves ``V_S.T alpha = c``.  ``V_S`` is lower triangular,
        so this uses explicit back substitution on the upper-triangular transpose.
        """
        return self.representer_coefficients()


# =============================================================================
# Public point-value greedy kernel interpolator
# =============================================================================

@dataclass
class GreKInterpolator:
    """Greedy kernel interpolator for point-value training data.

    The public wrapper wires together training-data validation, beta-greedy
    selection, Newton-basis updates, model selection, and prediction.
    """

    kernel: Kernel
    point_selection_rule: BetaGreedyPointSelectionRule
    max_centers: int
    model_selection_rule: BaseModelSelectionRule = field(
        default_factory=lambda: BestScoreModelSelectionRule(
            score_name="residual_max",
            rule_name="keep_best_rmax",
        )
    )
    power_tol: float = 1e-14
    residual_tol: float = 0.0
    verbose: bool = False
    report_every: int = 10
    store_cond: bool = False
    retain_fit_state: bool = False

    def __post_init__(self) -> None:
        self.max_centers = validate_positive_int(self.max_centers, name="max_centers")
        self.report_every = validate_positive_int(self.report_every, name="report_every")
        self.power_tol = float(self.power_tol)
        if not np.isfinite(self.power_tol) or self.power_tol < 0.0:
            raise ValueError("power_tol must be finite and >= 0.")
        self.residual_tol = float(self.residual_tol)
        if not np.isfinite(self.residual_tol) or self.residual_tol < 0.0:
            raise ValueError("residual_tol must be finite and >= 0.")
        if type(self.retain_fit_state) is not bool:
            raise TypeError("retain_fit_state must be a bool.")
        self.verbose = bool(self.verbose)
        self.is_fitted_ = False
        self.n_selected_ = 0
        self.n_selected_full_ = 0
        self.stop_reason_ = "not_fitted"
        self._selected_kernel_coefficients: np.ndarray | None = None
        self._selected_centers: np.ndarray | None = None
        self._selected_candidate_indices: np.ndarray | None = None
        self._retained_state: GreedySolverState | None = None
        self._training_data: TrainingData | None = None
        self._data_summary: Dict[str, Any] | None = None
        self._predict_wall_time_sec: float | None = None
        self._predict_n_points: int | None = None

    def __getstate__(self) -> dict:
        """Pickle solver state controlled by ``_pickle_mode``.

        ``_pickle_mode`` is consumed (popped) during serialisation and
        does not appear in the deserialised object.

        Modes
        -----
        ``"full"``
            Preserve all fit-time state including ``retained_state_`` with
            its Newton basis matrix.  Largest pickle, enables full diagnostics
            after deserialisation.
        ``"default"`` (default when ``_pickle_mode`` is unset)
            Prediction-only pickle.  Only the fields needed by ``predict()``
            are serialised — the smallest possible footprint.
        """
        state = dict(self.__dict__)
        pickle_mode = state.pop("_pickle_mode", "default")

        # 未进入 fit 状态时直接返回全部 __dict__
        if not state.get("is_fitted_", False):
            return state

        if pickle_mode == "full":
            return state

        # default: predict 必需字段 + 轻量诊断（fit 时间、终止原因、配置）
        # 规则对象用 rule_name 字符串代替完整对象
        if "point_selection_rule" in state:
            state["_point_selection_rule_name"] = state["point_selection_rule"].rule_name
        if "model_selection_rule" in state:
            state["_model_selection_rule_name"] = state["model_selection_rule"].rule_name

        predict_keys = {
            "is_fitted_", "n_selected_", "n_selected_full_", "retained_iteration_",
            "kernel",
            "_selected_centers", "_selected_kernel_coefficients",
            "_selected_candidate_indices",
            "_fit_time_sec", "stop_reason_",
            # config（小体积，便于反序列化后查看求解器配置）
            "max_centers", "power_tol", "residual_tol", "store_cond", "retain_fit_state",
            "_point_selection_rule_name", "_model_selection_rule_name",
        }
        return {k: state[k] for k in predict_keys if k in state}

    def _require_fitted(self, method_name: str) -> None:
        if not self.is_fitted_:
            raise RuntimeError(
                f"GreKInterpolator.{method_name}() called before fit()."
            )

    def _require_fit_state(self, attr_name: str) -> None:
        self._require_fitted(method_name=attr_name)
        if not self.retain_fit_state:
            raise RuntimeError(
                f"GreKInterpolator.{attr_name} requires retain_fit_state=True."
            )

    @property
    def training_data_(self) -> TrainingData:
        """Validated training data (requires ``retain_fit_state=True``)."""
        self._require_fit_state(attr_name="training_data_")
        assert self._training_data is not None
        return self._training_data

    @property
    def retained_state_(self) -> GreedySolverState:
        """Retained greedy Newton-basis state (requires ``retain_fit_state=True``)."""
        self._require_fit_state(attr_name="retained_state_")
        assert self._retained_state is not None
        return self._retained_state

    def _print_fit_started(self, training_data: TrainingData) -> None:
        if not self.verbose:
            return
        print(
            "[GreKInterpolator] started "
            f"n_training_points={training_data.n_training_points} "
            f"max_centers={self.max_centers} "
            f"point_selection={self.point_selection_rule.rule_name} "
            f"model_selection={self.model_selection_rule.rule_name}"
        )

    def _print_fit_progress(self, record: GreedyStepRecord) -> None:
        if not self.verbose or record.iteration % self.report_every != 0:
            return
        print(
            "[GreKInterpolator] progress "
            f"iteration={record.iteration}/{self.max_centers} "
            f"selected_candidate_index={record.selected_candidate_index} "
            f"residual_rmse={record.residual_rmse:.6e} "
            f"residual_max={record.residual_max:.6e} "
            f"power_max={record.power_max:.6e}"
        )

    def _print_fit_finished(self) -> None:
        if not self.verbose:
            return
        residual_rmse = (
            float(self.history_.records[self.retained_iteration_ - 1].residual_rmse)
            if self.retained_iteration_ > 0
            else float(np.sqrt(np.mean(self._retained_state.residual**2)))
            if self._retained_state is not None
            else 0.0
        )
        print(
            "[GreKInterpolator] finished "
            f"stop_reason={self.stop_reason_} "
            f"n_selected_full={self.n_selected_full_} "
            f"retained_iteration={self.retained_iteration_} "
            f"retained_centers={self.n_selected_} "
            f"retained_residual_rmse={residual_rmse:.6e}"
        )

    def _compute_new_basis_values(
        self,
        data: TrainingData,
        state: GreedySolverState,
        selected_candidate_index: int,
    ) -> tuple[int, float, np.ndarray]:
        """Compute one normalized Newton basis function against the active state prefix."""
        idx = validate_index_range(
            selected_candidate_index,
            lo=0,
            hi=len(state.residual),
            name="selected_candidate_index",
        )
        x_selected = data.X_candidates[idx: idx + 1]
        raw_column = self.kernel.eval(data.X_candidates, x_selected)[:, 0]
        return compute_newton_basis_values(
            state=state,
            selected_candidate_index=idx,
            raw_column=raw_column,
            power_tol=self.power_tol,
            validate_column=False,
        )

    def fit(
        self,
        X,
        y,
    ) -> "GreKInterpolator":
        """Fit a greedy Newton-basis expansion.

        ``X`` contains training points and ``y`` contains the corresponding
        target values. Greedy centers are selected from rows of ``X``.
        """
        # --- 1. Initialisation ---
        _t0 = time.perf_counter()
        training_data = build_training_data(X, y)
        state = GreedySolverState.create(
            training_data,
            self.kernel,
            max_centers=min(self.max_centers, training_data.n_training_points),
        )
        self._print_fit_started(training_data)

        def condition_number_provider(process_state, n_selected):
            if self.store_cond and n_selected <= 2000:
                centers = training_data.X_candidates[
                    process_state.selected_candidate_indices[:n_selected]
                ]
                if not self.kernel.is_spd_on(centers):
                    return None
                K = self.kernel.eval(centers, centers)
                K = 0.5 * (K + K.T)
                eigvals = np.linalg.eigvalsh(K)
                return float(eigvals[-1] / eigvals[0])
            return None

        # --- 2. Shared greedy selection process ---
        process_result = run_greedy_process(
            state=state,
            n_candidates=training_data.n_training_points,
            max_steps=self.max_centers,
            point_selection_rule=self.point_selection_rule,
            residual_tol=self.residual_tol,
            basis_builder=lambda selected_index: self._compute_new_basis_values(
                training_data,
                state,
                selected_index,
            ),
            condition_number_provider=condition_number_provider,
            step_observer=self._print_fit_progress,
        )
        state = process_result.state
        history = process_result.history
        stop_reason = process_result.stop_reason

        # --- 3. Model selection & teardown ---
        self.history_ = history
        model_selection_result = self.model_selection_rule.select(
            self.history_.records_to_dicts()
        )
        retained_iter = int(model_selection_result.retained_iteration)
        self.retained_iteration_ = retained_iter
        selected_indices = state.selected_candidate_indices[:retained_iter].copy()
        self._selected_candidate_indices = selected_indices
        self._selected_kernel_coefficients = state.representer_coefficients(
            retained_iter
        )
        self._selected_centers = training_data.X_candidates[selected_indices].copy()
        self._data_summary = training_data.to_dict()
        if self.retain_fit_state:
            self._training_data = training_data
            self._retained_state = state.slice_prefix(
                retained_iter,
                copy_basis=False,
            )
        else:
            self._training_data = None
            self._retained_state = None
        self.stop_reason_ = stop_reason
        self.is_fitted_ = True
        self.n_selected_full_ = int(state.n_selected)
        self.n_selected_ = int(selected_indices.shape[0])
        self._fit_time_sec = time.perf_counter() - _t0
        self._print_fit_finished()
        return self

    def predict(self, X) -> np.ndarray:
        """Predict values at query points using the selected Newton basis."""
        self._require_fitted(method_name="predict")
        X_query = as_valid_point_matrix(X, name="X")
        _t0 = time.perf_counter()
        if self.n_selected_ == 0:
            result = np.zeros(X_query.shape[0], dtype=float)
        else:
            result = np.asarray(
                self.kernel.eval_prod(
                    X_query, self.selected_centers_,
                    np.asarray(self._selected_kernel_coefficients, dtype=float),
                ),
                dtype=float,
            ).ravel()
        self._predict_wall_time_sec = time.perf_counter() - _t0
        self._predict_n_points = X_query.shape[0]
        return result

    @property
    def selected_centers_(self) -> np.ndarray:
        """Return retained selected centers used by the fast prediction model."""
        self._require_fitted(method_name="selected_centers_")
        return np.asarray(self._selected_centers, dtype=float).copy()

    @property
    def selected_kernel_coefficients_(self) -> np.ndarray:
        """Return retained selected-kernel coefficients."""
        self._require_fitted(method_name="selected_kernel_coefficients_")
        return np.asarray(self._selected_kernel_coefficients, dtype=float).copy()

    @property
    def fit_time_sec(self) -> float:
        """Return wall time in seconds for the fit."""
        self._require_fitted(method_name="fit_time_sec")
        return float(self._fit_time_sec)

    def predict_summary(self) -> Dict[str, Any]:
        """Return a JSON-safe summary of the most recent ``predict()`` call.

        Returns
        -------
        predict_summary structure:

        ========================= =============================================
        Key                       Description
        ========================= =============================================
        n_points                  number of predicted points
        n_centers                 number of selected centers (model complexity)
        predict_wall_time_sec     predict() wall time
        ========================= =============================================

        Raises
        ------
        RuntimeError
            If ``predict()`` has not been called yet.
        """
        self._require_fitted(method_name="predict_summary")
        if self._predict_wall_time_sec is None:
            raise RuntimeError(
                "GreKInterpolator.predict_summary() called before predict()."
            )
        return {
            "n_points": self._predict_n_points,
            "n_centers": int(self.n_selected_),
            "predict_wall_time_sec": self._predict_wall_time_sec,
        }

    def estimate_cond(self) -> float:
        """Compute the condition number of the retained kernel matrix K(C, C).

        Uses ``eigvalsh`` on the symmetrized kernel matrix of the selected
        centers.  Unrestricted — no size or SPD guard.  Use on small matrices
        only (eigvalsh is O(n³)).

        Returns
        -------
        float
            Condition number = λ_max / λ_min.
        """
        self._require_fitted(method_name="estimate_cond")
        centers = self.selected_centers_
        K = self.kernel.eval(centers, centers)
        K = 0.5 * (K + K.T)
        eigvals = np.linalg.eigvalsh(K)
        return float(eigvals[-1] / eigvals[0])

    def result_summary(self) -> dict:
        """Return a compact JSON-safe summary of the fitted solver result.

        Returns
        -------
        GreKInterpolator result_summary structure:

        ===================== =================================================
        Key                   Description
        ===================== =================================================
        data                  training data info:
                                n_training_points, dim
        solver_type           ``"GreKInterpolator"``
        config                solver configuration:
                                max_centers, power_tol, residual_tol,
                                kernel, point_selection, model_selection
        stop_reason           solver termination reason (string)
        fit_time_sec          wall time for the fit
        model                 retained model info:
                                n_selected_centers,
                                selected_candidate_indices,
                                kernel_coefficients (count, min, max,
                                mean, median, l2_norm, linf_norm, values),
                                quality
        training_history      list of per-iteration GreedyStepRecord dicts
        ===================== =================================================

        Each ``training_history`` record:

        ======================== =============================================
        Field                    Description
        ======================== =============================================
        iteration                1-based greedy step index
        n_selected               number of centers selected after this step
        selected_candidate_index training-data row index of the new center
        selection_rule_name      point-selection rule at this step
        selection_score          raw point-selection score
        selection_log_score      log-score for stable comparison
        selected_abs_residual    abs residual at the selected center
        selected_power           power function at the selected center
        normalizer               Newton basis normalizer
        coefficient              newly appended Newton coefficient
        residual_rmse            training residual RMSE after update
        residual_max             max abs training residual after update
        power_max                max power-function value after update
        condition_number         λ_max/λ_min (optional, see ``store_cond``)
        ======================== =============================================
        """
        self._require_fitted(method_name="result_summary")
        selected_indices = [
            int(index) for index in self._selected_candidate_indices
        ]
        coeffs = np.asarray(self._selected_kernel_coefficients, dtype=float)
        abs_coeffs = np.abs(coeffs)

        quality: Dict[str, Any] = {}
        if self.retained_iteration_ > 0:
            record = self.history_.records[self.retained_iteration_ - 1]
            quality["residual_rmse"] = _json_safe_float(record.residual_rmse)
            quality["residual_max"] = _json_safe_float(record.residual_max)
            quality["power_max"] = _json_safe_float(record.power_max)
            if record.condition_number is not None:
                quality["condition_number"] = _json_safe_float(
                    record.condition_number
                )

        return {
            "data": self._data_summary,
            "solver_type": "GreKInterpolator",
            "config": {
                "max_centers": int(self.max_centers),
                "power_tol": _json_safe_float(self.power_tol),
                "residual_tol": _json_safe_float(self.residual_tol),
                "retain_fit_state": bool(self.retain_fit_state),
                "kernel": self.kernel.to_dict(),
                "point_selection": self.point_selection_rule.to_dict(),
                "model_selection": self.model_selection_rule.to_dict(),
            },
            "stop_reason": str(self.stop_reason_),
            "fit_time_sec": self._fit_time_sec,
            "model": {
                "n_selected_centers": int(self.n_selected_),
                "selected_candidate_indices": selected_indices,
                "kernel_coefficients": {
                    "count": int(coeffs.size),
                    "min": _json_safe_float(np.min(coeffs)),
                    "max": _json_safe_float(np.max(coeffs)),
                    "mean": _json_safe_float(np.mean(coeffs)),
                    "median": _json_safe_float(np.median(coeffs)),
                    "l2_norm": _json_safe_float(np.linalg.norm(coeffs)),
                    "linf_norm": _json_safe_float(np.max(abs_coeffs)),
                    "values": coeffs.tolist(),
                },
                "quality": quality,
            },
            "training_history": self.history_.records_to_dicts(),
        }
