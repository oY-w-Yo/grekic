"""Internal fitting shared by interpolation and generalized collocation."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields

import numpy as np

from ..utils.validation import (
    validate_index_range,
    validate_nonnegative_float,
    validate_positive_int,
)
from .candidate_selection import BasePointSelectionRule
from .history import GreedyHistory, GreedyStepRecord
from .model_selection import (
    BaseModelSelectionRule,
    BestScoreModelSelectionRule,
    KeepLastModelSelectionRule,
)
from .path_construction import (
    ConditionNumberProvider,
    GreedyState,
    PowerTooSmallError,
    StepObserver,
    _extend,
    _prefix_index,
    _project,
    _quality,
    _readonly,
    _Stopping,
    _validate_scales,
)

_KEEP_LAST = KeepLastModelSelectionRule.select
_BEST_SCORE = BestScoreModelSelectionRule.select


@dataclass(frozen=True)
class GreedyFitResult:
    """Selected numerical prefix, plus scalar diagnostics of the full path."""

    selected_indices: np.ndarray
    coefficients: np.ndarray
    retained_iteration: int
    retained_state: GreedyState | None
    history: GreedyHistory
    stop_reason: str
    initial_quality: dict[str, float]
    terminal_quality: dict[str, float]
    retained_quality: dict[str, float]
    n_initial: int

    @property
    def n_terminal(self) -> int:
        return self.n_initial + len(self.history)

    @property
    def n_selected(self) -> int:
        return len(self.selected_indices)


def meets_tolerances(quality, *, residual_tol, residual_max_tol, power_max_tol, stopping_mode):
    """Apply the same precision test to a summary as to an in-flight state."""
    stopping = _Stopping(residual_tol, residual_max_tol, power_max_tol, stopping_mode)
    return stopping.reason(quality) is not None


def _preselection(indices, n, budget):
    """Canonical index order for pivot ties, independent of input enumeration."""
    if indices is None:
        return []
    if isinstance(indices, np.ndarray):
        if indices.ndim != 1 or indices.dtype.kind not in "iu":
            raise ValueError("preselected_indices must be a one-dimensional integer array.")
    elif isinstance(indices, (str, bytes)) or not isinstance(indices, (set, frozenset, Sequence)):
        raise ValueError("preselected_indices must be an integer set, sequence or array.")
    selected = {validate_index_range(i, lo=0, hi=n, name="preselected_indices") for i in indices}
    if len(selected) > budget:
        raise ValueError("preselected_indices exceeds the total model budget.")
    return sorted(selected)


def _raw_column(column, i, n):
    raw = np.asarray(column(i))
    if raw.shape != (n,) or raw.dtype.kind not in "iuf":
        raise ValueError("raw_column must be real and its length must match the candidates.")
    return raw


def _initialize(state, pending, column):
    """Construct the *entire* preselected subspace by pivoted Newton updates."""
    small = []
    eps = np.finfo(state.power_candidates_sq.dtype).eps
    while pending:
        i = pending.pop(int(np.argmax(state.power_candidates_sq[pending])))
        pivot = state.power_candidates_sq[i]
        diagonal = state.initial_power_candidates_sq[i]
        if diagonal <= 0 or pivot <= 0 or not np.isfinite(pivot):
            raise ValueError(f"Nonpositive or invalid preselected pivot at index {i}.")
        if pivot / diagonal <= eps:
            small.append(i)
        normalizer = math.sqrt(pivot)
        projected = _project(state, i, _raw_column(column, i, len(state.residual)), normalizer)
        if not np.isfinite(projected).all() or projected[i] <= 0:
            raise ValueError(f"Invalid preselected Newton diagonal or column at index {i}.")
        state._commit(i, normalizer, projected)
    if small:
        warnings.warn(
            f"Small relative power squared in preselected initialization at indices "
            f"{small}: at or below machine epsilon. The initial basis may be sensitive "
            "to rounding.",
            RuntimeWarning,
            stacklevel=3,
        )


def _prefix_quality(history, iteration, initial):
    if iteration == 0:
        return initial.copy()
    row = history.records[iteration - 1]
    result = {name: getattr(row, name) for name in initial}
    if row.condition_number is not None:
        result["condition_number"] = row.condition_number
    return result


def _choose_prefix(rule, initial, n_initial, history):
    if (
        type(rule) is KeepLastModelSelectionRule
        and getattr(rule.select, "__func__", None) is _KEEP_LAST
    ):
        return len(history), n_initial + len(history)
    # The built-in scorer only reads the mappings. Keep the same select()
    # and tie handling, without copying every field of every step.
    if (
        type(rule) is BestScoreModelSelectionRule
        and getattr(rule.select, "__func__", None) is _BEST_SCORE
        and type(rule.score_name) is str
    ):
        rows = [vars(record) for record in history.records]
    else:
        # External rules receive independent dictionaries even if they inherit
        # the built-in implementation or mutate their inputs.
        rows = history.records_to_dicts()
    if n_initial:
        first = dict.fromkeys(field.name for field in fields(GreedyStepRecord))
        first.update(iteration=0, n_selected=n_initial, **initial)
        rows.insert(0, first)
    outcome = rule.select(rows)
    step = _prefix_index(outcome.retained_iteration, len(history), name="retained_iteration")
    k = validate_positive_int(outcome.retained_n_centers, name="retained_n_centers")
    if k != n_initial + step:
        raise ValueError(
            f"Model selection returned inconsistent iteration {step} and size {k} "
            f"for {n_initial} preselected terms."
        )
    return step, k


def fit_greedy_model(
    *,
    targets,
    diagonal,
    column: Callable[[int], np.ndarray],
    max_terms: int,
    point_selection_rule: BasePointSelectionRule,
    model_selection_rule: BaseModelSelectionRule,
    power_tol: float = 1e-14,
    residual_tol: float = 0.0,
    residual_max_tol: float = 0.0,
    power_max_tol: float = 0.0,
    stopping_mode: str = "all",
    preselected_indices=None,
    retain_fit_state: bool = False,
    scales=None,
    normalize_conditions: bool = False,
    condition_number_provider: ConditionNumberProvider | None = None,
    step_observer: StepObserver | None = None,
    state_type: type[GreedyState] = GreedyState,
) -> GreedyFitResult:
    """Fit from solve-scale data, borrowing all external arrays read-only.

    If either normalization mode is active, scales supplies the *original*
    positive functional norms. Only the raw solve needs a change of scoring
    scale. Pivoting, state updates and precision stops stay in solve units.
    """
    budget = validate_positive_int(max_terms, name="max_terms")
    power_tol = validate_nonnegative_float(power_tol, name="power_tol")
    stopping = _Stopping(residual_tol, residual_max_tol, power_max_tol, stopping_mode)
    n = len(targets)
    scales = _validate_scales(scales, normalize_conditions, n)
    pending = _preselection(preselected_indices, n, budget)
    m = len(pending)
    state, storage = state_type._workspace(
        targets, diagonal, min(n, budget), retain=retain_fit_state
    )
    if m:
        if (
            isinstance(model_selection_rule, BestScoreModelSelectionRule)
            and getattr(model_selection_rule.select, "__func__", None) is _BEST_SCORE
        ):
            score = model_selection_rule.score_name
            names = ("residual_rmse", "residual_max", "power_max")
            available = (
                names
                if scales is None
                else (
                    *names,
                    *(prefix + key for prefix in ("raw_", "normalized_") for key in names),
                )
            )
            if score not in (*available, "iteration", "n_selected"):
                raise ValueError(
                    f"best_score field '{score}' is unavailable at iteration 0 "
                    "of a nonempty preselection."
                )
        _initialize(state, pending, column)

    initial = _quality(state, scales, normalize_conditions)
    reason = stopping.reason(initial) if m else None
    if reason is not None:
        history = GreedyHistory(records=[])
    else:

        def build(index, pivot):
            if pivot <= power_tol:
                raise PowerTooSmallError(f"Candidate {index} power too small.")
            return pivot, _project(state, index, _raw_column(column, index, n), pivot)

        path = _extend(
            state,
            n,
            budget - m,
            point_selection_rule,
            build,
            stopping,
            scales,
            normalize_conditions,
            condition_number_provider,
            step_observer,
        )
        history, reason = path.history, path.stop_reason
    if not state.n_selected:
        raise ValueError(f"No model to retain: first greedy extension failed ({reason}).")

    step, k = _choose_prefix(model_selection_rule, initial, m, history)
    coefficients = state.representer_coefficients(k)
    retained = None
    if storage is not None:
        retained = state._retained_prefix(k, m, storage)
    return GreedyFitResult(
        selected_indices=_readonly(state.selected_candidate_indices[:k]),
        coefficients=_readonly(coefficients),
        retained_iteration=step,
        retained_state=retained,
        history=history.readonly(),
        stop_reason=reason,
        initial_quality=initial,
        terminal_quality=_prefix_quality(history, len(history), initial),
        retained_quality=_prefix_quality(history, step, initial),
        n_initial=m,
    )
