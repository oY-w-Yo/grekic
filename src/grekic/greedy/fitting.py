"""One greedy loop for standalone continuation and solver fits."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from operator import attrgetter

import numpy as np

from ..utils.validation import (
    _checked_result,
    _is_integer,
    _is_real_scalar,
    annotate_error,
    validate_index_range,
    validate_nonnegative_float,
    validate_positive_int,
)
from .history import RECORD_FIELDS, GreedyHistory, GreedyStepRecord, rms
from .model_selection import BestScoreModelSelectionRule, KeepLastModelSelectionRule
from .selection import BetaGreedyPointSelectionRule, NoEligibleCandidateError
from .state import GreedyState, _prefix_index

_BUILTIN_SELECT = BetaGreedyPointSelectionRule.select
_KEEP_LAST = KeepLastModelSelectionRule.select
_BEST_SCORE = BestScoreModelSelectionRule.select
_QUALITY = ("residual_rmse", "residual_max", "power_max")


@dataclass(frozen=True)
class GreedyProcessResult:
    """The caller's state and the records of this call only."""

    state: GreedyState
    history: GreedyHistory
    stop_reason: str


@dataclass(frozen=True)
class GreedyFitResult:
    """Retained prefix in solve units with the entire path history."""

    selected_indices: np.ndarray
    coefficients: np.ndarray
    retained_iteration: int
    retained_state: GreedyState | None
    history: GreedyHistory
    stop_reason: str
    initial_quality: dict[str, float]
    n_initial: int

    @property
    def n_terminal(self) -> int:
        return self.n_initial + len(self.history)

    @property
    def n_selected(self) -> int:
        return len(self.selected_indices)


@dataclass(frozen=True)
class _Stopping:
    power_tol: float
    thresholds: dict[str, float]
    mode: str

    def reason(self, quality):
        if not self.thresholds:
            return None
        combine = all if self.mode == "all" else any
        if combine(quality[key] <= limit for key, limit in self.thresholds.items()):
            if self.thresholds.keys() == {"residual_rmse"}:
                return "residual_too_small"
            return "accuracy_reached"
        return None


def validate_stopping(
    power_tol, residual_tol, residual_max_tol, power_max_tol, stopping_mode
):
    """Validate extension and accuracy thresholds; zero disables an accuracy check."""
    if not isinstance(stopping_mode, str) or stopping_mode not in ("any", "all"):
        raise ValueError("stopping_mode must be 'any' or 'all'.")
    thresholds = {
        "residual_rmse": validate_nonnegative_float(residual_tol, name="residual_tol"),
        "residual_max": validate_nonnegative_float(
            residual_max_tol, name="residual_max_tol"
        ),
        "power_max": validate_nonnegative_float(power_max_tol, name="power_max_tol"),
    }
    return _Stopping(
        validate_nonnegative_float(power_tol, name="power_tol"),
        {k: v for k, v in thresholds.items() if v},
        stopping_mode,
    )


def _initial_metrics(stopping, model_rule):
    required = set(stopping.thresholds)
    if model_rule is None:
        return required
    method = getattr(model_rule.select, "__func__", None)
    if method is _BEST_SCORE:
        name = model_rule.score_name
        if name in _QUALITY:
            required.add(name)
        elif name not in ("iteration", "n_selected"):
            raise ValueError(
                f"best_score field '{name}' is unavailable at iteration 0 "
                "of a nonempty preselection."
            )
    elif method is not _KEEP_LAST:
        required.update(_QUALITY)
    return required


def _optional_score(value):
    if value is not None and not _is_real_scalar(value):
        raise ValueError("Selection score must be a real number.")
    return value.item() if isinstance(value, np.generic) else value


def _run(state, column, rule, max_steps, stopping, observer, model_rule=None):
    """Extend in place. The caller supplies checked columns in candidate order."""
    n = len(state.residual)
    mask = state.selected_mask
    history = GreedyHistory(records=[])
    initial = {}
    needed = _initial_metrics(stopping, model_rule) if state.n_selected else set()
    will_select = max_steps > 0 and state.n_selected < n
    if will_select or "residual_max" in needed or "residual_rmse" in needed:
        abs_residual = np.abs(state.residual)
    if will_select or "power_max" in needed:
        power = np.sqrt(state.power_candidates_sq)
    if "residual_max" in needed or "residual_rmse" in needed:
        maximum = float(abs_residual.max())
        if "residual_max" in needed:
            initial["residual_max"] = maximum
        if "residual_rmse" in needed:
            initial["residual_rmse"] = rms(abs_residual, maximum)
    if "power_max" in needed:
        initial["power_max"] = float(power.max())
    if initial and (reason := stopping.reason(initial)):
        return GreedyProcessResult(state, history, reason), initial

    builtin = type(rule) is BetaGreedyPointSelectionRule and (
        getattr(rule.select, "__func__", None) is _BUILTIN_SELECT
    )
    reason = "max_centers"
    for iteration in range(1, max_steps + 1):
        if state.n_selected == n:
            reason = "all_candidates_selected"
            break

        idx = None
        stage = "selection"
        try:
            if builtin:
                idx, score, log_score = rule._rank(abs_residual, power, mask)
                rule_name = rule.rule_name
            else:
                choice = rule.select(abs_residual.copy(), power.copy(), mask.copy())
                idx = choice.candidate_index
                idx = validate_index_range(idx, lo=0, hi=n, name="candidate_index")
                if mask[idx]:
                    raise ValueError(f"Candidate {idx} is already selected.")
                if (
                    choice.abs_residual is None
                    or choice.power is None
                    or choice.rule_name is None
                ):
                    raise TypeError("abs_residual, power and rule_name are required.")
                rule_name = str(choice.rule_name)
                score = _optional_score(getattr(choice, "score", None))
                log_score = _optional_score(getattr(choice, "log_score", None))

            p = float(power[idx])
            selected_abs_residual = float(abs_residual[idx])
            if p <= stopping.power_tol:
                reason = "power_too_small"
                break
            stage = "column evaluation"
            raw = column(idx)
            stage = "Newton update"
            coeff = state._extend(idx, p, raw)
            if coeff is None:
                warnings.warn(
                    f"Nonpositive Newton diagonal at index {idx}. Stopping before this extension.",
                    RuntimeWarning,
                    stacklevel=3,
                )
                reason = "nonpositive_newton_diagonal"
                break

            stage = "diagnostics"
            np.abs(state.residual, out=abs_residual)
            np.sqrt(state.power_candidates_sq, out=power)
            residual_max = float(abs_residual.max())
            residual_rmse = rms(abs_residual, residual_max)
            power_max = float(power.max())
            record = GreedyStepRecord(
                iteration=iteration,
                n_selected=state.n_selected,
                selected_candidate_index=idx,
                selection_rule_name=rule_name,
                selection_score=score,
                selection_log_score=log_score,
                selected_abs_residual=selected_abs_residual,
                selected_power=p,
                normalizer=p,
                coefficient=coeff,
                residual_rmse=residual_rmse,
                residual_max=residual_max,
                power_max=power_max,
            )
            history.append(record)
            if observer is not None:
                stage = "step_observer"
                observer(record)
            if stopping.thresholds and (stop := stopping.reason(record.quality())):
                reason = stop
                break
        except Exception as exc:
            if (
                isinstance(exc, NoEligibleCandidateError)
                and stage == "selection"
                and getattr(rule.select, "__func__", None) is _BUILTIN_SELECT
            ):
                reason = "no_eligible_candidate"
                break
            detail = f"{stage}, iteration {iteration}, index {idx}, n_selected={state.n_selected}"
            if isinstance(exc, FloatingPointError):
                raise FloatingPointError(f"{detail}: {exc}") from exc
            annotate_error(exc, detail)
            raise
    return GreedyProcessResult(state, history, reason), initial


def run_greedy_process(
    *,
    state: GreedyState,
    column: Callable[[int], np.ndarray],
    selection_rule,
    max_steps: int,
    power_tol=1e-14,
    residual_tol=0.0,
    residual_max_tol=0.0,
    power_max_tol=0.0,
    stopping_mode="all",
    step_observer: Callable[[GreedyStepRecord], None] | None = None,
) -> GreedyProcessResult:
    """Append at most max_steps to an existing state. Number this segment from 1."""
    if state._readonly_state:
        raise TypeError("Retained states are read-only.")
    if not _is_integer(max_steps) or int(max_steps) < 0:
        raise ValueError("max_steps must be a nonnegative integer.")
    max_steps = int(max_steps)
    if (
        min(len(state.residual), state.n_selected + max_steps)
        > state.basis_values.shape[1]
    ):
        raise ValueError("Path exceeds the capacity of this workspace.")
    stopping = validate_stopping(
        power_tol, residual_tol, residual_max_tol, power_max_tol, stopping_mode
    )

    def checked_column(idx):
        return _checked_result(column(idx), state.residual.shape, "column")

    path, _ = _run(
        state, checked_column, selection_rule, max_steps, stopping, step_observer
    )
    return path


def _preselection(indices, n, budget):
    if indices is None:
        return []
    if isinstance(indices, np.ndarray):
        if indices.ndim != 1 or indices.dtype.kind not in "iu":
            raise ValueError(
                "preselected_indices must be a one-dimensional integer array."
            )
    elif isinstance(indices, (str, bytes)) or not isinstance(indices, Sequence):
        raise ValueError(  # noqa: TRY004
            "preselected_indices must be an ordered integer sequence or array."
        )
    if len(indices) > budget:
        raise ValueError("preselected_indices exceeds the total model budget.")
    return [
        validate_index_range(i, lo=0, hi=n, name="preselected_indices") for i in indices
    ]


def _initialize(state, indices, column):
    """Extend in the prescribed order, with no intermediate decisions."""
    small = []
    for idx in indices:
        stage = "power check"
        try:
            q = float(state.power_candidates_sq[idx])
            d = float(state.initial_power_candidates_sq[idx])
            if not (math.isfinite(d) and math.isfinite(q) and d > 0 and q > 0):
                raise ValueError(
                    f"Nonpositive or invalid preselected squared power at index {idx}."
                )
            if q / d <= np.finfo(float).eps:
                small.append(idx)
            stage = "column evaluation"
            raw = column(idx)
            stage = "Newton update"
            if state._extend(idx, math.sqrt(q), raw) is None:
                raise ValueError(
                    f"Nonpositive preselected Newton diagonal at index {idx}."
                )
        except Exception as exc:
            detail = f"Preselection {stage}, iteration 0, index {idx}, n_selected={state.n_selected}"
            if isinstance(exc, FloatingPointError):
                raise FloatingPointError(f"{detail}: {exc}") from exc
            annotate_error(exc, detail)
            raise
    if small:
        warnings.warn(
            f"Relative squared power at or below machine epsilon at preselected indices {small}.",
            RuntimeWarning,
            stacklevel=3,
        )


def _choose_prefix(rule, initial, m, history):
    method = getattr(rule.select, "__func__", None)
    if type(rule) is KeepLastModelSelectionRule and method is _KEEP_LAST:
        return len(history), m + len(history)
    if (
        type(rule) is BestScoreModelSelectionRule
        and method is _BEST_SCORE
        and rule.score_name in ("residual_max", "residual_rmse")
    ):
        score = attrgetter(rule.score_name)
        best = min(history.records, key=score, default=None)
        # A nonempty preselection is iteration zero and wins ties.
        if best is None or (m and initial[rule.score_name] <= score(best)):
            return 0, m
        return best.iteration, best.n_selected
    rows = history.records_to_dicts()
    if m:
        row = dict.fromkeys(RECORD_FIELDS)
        row.update(iteration=0, n_selected=m, **initial)
        rows.insert(0, row)
    outcome = rule.select(rows)
    step = _prefix_index(
        outcome.retained_iteration, len(history), name="retained_iteration"
    )
    k = validate_positive_int(outcome.retained_n_centers, name="retained_n_centers")
    if k != m + step:
        raise ValueError(
            f"Model selection returned inconsistent iteration {step} and size {k} "
            f"for {m} preselected terms."
        )
    return step, k


def fit_greedy_model(
    *,
    targets,
    diagonal,
    column,
    selection_rule,
    model_selection_rule,
    max_centers,
    preselected_indices=None,
    power_tol=1e-14,
    residual_tol=0.0,
    residual_max_tol=0.0,
    power_max_tol=0.0,
    stopping_mode="all",
    retain_fit_state=False,
    step_observer=None,
) -> GreedyFitResult:
    """Fit from solver-validated targets, diagonal and on-demand columns."""
    stopping = validate_stopping(
        power_tol, residual_tol, residual_max_tol, power_max_tol, stopping_mode
    )
    n = len(targets)
    indices = _preselection(preselected_indices, n, max_centers)
    m = len(indices)
    state = GreedyState._workspace(
        np.asarray(targets, dtype=float),
        np.asarray(diagonal, dtype=float),
        min(n, max_centers),
    )
    _initialize(state, indices, column)
    path, initial = _run(
        state,
        column,
        selection_rule,
        int(max_centers) - m,
        stopping,
        step_observer,
        model_selection_rule,
    )
    if not state.n_selected:
        raise ValueError(
            f"No model to retain: first greedy extension failed ({path.stop_reason})."
        )

    stage = "model selection"
    try:
        step, k = _choose_prefix(model_selection_rule, initial, m, path.history)
        stage = f"back substitution at iteration {step}"
        coefficients = state.kernel_coefficients(k)
        stage = f"prefix reconstruction at iteration {step}"
        retained = state._prefix(k, m, consume=True) if retain_fit_state else None
    except Exception as exc:
        detail = f"{stage}, n_selected={state.n_selected}"
        if isinstance(exc, FloatingPointError):
            raise FloatingPointError(f"{detail}: {exc}") from exc
        annotate_error(exc, detail)
        raise
    return GreedyFitResult(
        selected_indices=state.selected_candidate_indices[:k].copy(),
        coefficients=coefficients,
        retained_iteration=step,
        retained_state=retained,
        history=path.history.readonly(),
        stop_reason=path.stop_reason,
        initial_quality=initial,
        n_initial=m,
    )
