"""Kernel-independent Newton basis construction and greedy continuation."""

from __future__ import annotations

import math
import sys
import warnings
from dataclasses import dataclass
from io import BytesIO
from typing import Callable, Optional, Protocol

import numpy as np

from ..utils.validation import (
    _as_1d_finite_array,
    _immutable_copy,
    _is_integer,
    validate_index_range,
    validate_nonnegative_float,
    validate_positive_int,
)
from .candidate_selection import (
    BasePointSelectionRule,
    BetaGreedyPointSelectionRule,
    NoEligibleCandidateError,
)
from .history import GreedyHistory, GreedyStepRecord

STOP_MAX_CENTERS = "max_centers"
STOP_ALL_CANDIDATES = "all_candidates_selected"
STOP_POWER_TOO_SMALL = "power_too_small"
STOP_RESIDUAL_TOO_SMALL = "residual_too_small"
STOP_ACCURACY_REACHED = "accuracy_reached"
STOP_NO_ELIGIBLE = "no_eligible_candidate"
STOP_NONPOSITIVE_DIAGONAL = "nonpositive_newton_diagonal"


_BUILTIN_SELECT = BetaGreedyPointSelectionRule.select


class PowerTooSmallError(ValueError):
    """Signal that the selected generalized-kernel power is unusably small."""


def _prefix_index(value, upper, *, name):
    if not _is_integer(value) or not 0 <= int(value) <= upper:
        raise ValueError(f"{name} must be an integer in [0, {upper}]; got {value!r}.")
    return int(value)


def _readonly(array):
    """Provide a read-only buffer even when the previous owner was writable."""
    return _immutable_copy(array)


@dataclass
class GreedyState:
    """Mutable state of a generalized-kernel Newton-basis path."""

    initial_power_candidates_sq: np.ndarray
    power_candidates_sq: np.ndarray
    initial_residual: np.ndarray
    residual: np.ndarray
    basis_values: np.ndarray
    selected_candidate_indices: np.ndarray
    newton_coefficients: np.ndarray
    newton_normalizers: np.ndarray
    n_selected: int = 0

    @classmethod
    def from_initial_data(
        cls,
        *,
        targets,
        initial_power_candidates_sq,
        max_centers: int,
    ) -> "GreedyState":
        """Initialize state from targets and a generalized-kernel diagonal."""
        state, _ = cls._workspace(targets, initial_power_candidates_sq, max_centers, retain=False)
        return state

    @classmethod
    def _workspace(cls, targets, initial_power_candidates_sq, max_centers, *, retain):
        """Keep the optional backing stream local to one fit, outside the state."""
        targets_arr = _as_1d_finite_array(targets, name="targets")
        power_arr = _as_1d_finite_array(
            initial_power_candidates_sq,
            name="initial_power_candidates_sq",
        )
        max_centers = validate_positive_int(max_centers, name="max_centers")
        if len(targets_arr) == 0:
            raise ValueError("targets must contain at least one value.")
        if len(power_arr) != len(targets_arr):
            raise ValueError(
                "initial_power_candidates_sq length must match targets; "
                f"got {len(power_arr)} and {len(targets_arr)}."
            )
        if np.any(power_arr < 0.0):
            raise ValueError("initial_power_candidates_sq must be nonnegative.")

        shape = (len(targets_arr), max_centers)
        storage = None
        if retain:
            # Complete columns form a contiguous byte prefix in Fortran order.
            storage = BytesIO(bytes(shape[0] * shape[1] * np.dtype(float).itemsize))
            basis = np.frombuffer(storage.getbuffer(), dtype=float).reshape(shape, order="F")
        else:
            basis = np.empty(shape, dtype=float, order="F")

        state = cls(
            initial_power_candidates_sq=power_arr.copy(),
            power_candidates_sq=power_arr.copy(),
            initial_residual=_immutable_copy(targets_arr),
            residual=targets_arr.copy(),
            basis_values=basis,
            selected_candidate_indices=np.empty(max_centers, dtype=int),
            newton_coefficients=np.empty(max_centers, dtype=float),
            newton_normalizers=np.empty(max_centers, dtype=float),
            n_selected=0,
        )
        return state, storage

    _readonly_state = False
    _n_initial = 0

    def __setattr__(self, name, value):
        if self._readonly_state:
            raise AttributeError("Retained states are read-only.")
        object.__setattr__(self, name, value)

    def __delattr__(self, name):
        if self._readonly_state:
            raise AttributeError("Retained states are read-only.")
        object.__delattr__(self, name)

    def __setstate__(self, values):
        self.__dict__.update(values)
        if self._readonly_state:
            self._freeze(self._n_initial)

    def _freeze(self, n_initial):
        # Freeze the committed prefix once. Further views share immutable bytes.
        for name, value in vars(self).items():
            if isinstance(value, np.ndarray):
                object.__setattr__(self, name, _readonly(value))
        object.__setattr__(self, "_n_initial", n_initial)
        object.__setattr__(self, "_readonly_state", True)
        return self

    def at_iteration(self, t: int) -> GreedyState:
        """Read a retained prefix, indexed by extensions after initialization."""
        step = _prefix_index(t, self.n_selected - self._n_initial, name="iteration")
        if self._readonly_state and self._n_initial + step == self.n_selected:
            return self
        prefix = self.slice_prefix(self._n_initial + step, copy_basis=False)
        return prefix if prefix._readonly_state else prefix._freeze(self._n_initial)

    def update(self, idx: int, normalizer: float, basis_values: np.ndarray) -> float:
        """Validate one update before committing its column and coefficient."""
        if self._readonly_state:
            raise TypeError("Retained states are read-only.")
        k = self.n_selected
        if k >= self.selected_candidate_indices.shape[0]:
            raise ValueError("Cannot update state because it is already full.")
        idx = validate_index_range(idx, lo=0, hi=len(self.residual), name="idx")
        normalizer = validate_nonnegative_float(normalizer, name="normalizer")
        if normalizer == 0:
            raise PowerTooSmallError("Newton normalizer must be strictly positive.")
        column = _as_1d_finite_array(basis_values, name="basis_values")
        if column.shape != self.residual.shape:
            raise ValueError("basis_values length must match the number of candidates.")
        if column[idx] <= 0:
            raise ValueError("Newton diagonal must be strictly positive.")
        if (self.selected_candidate_indices[:k] == idx).any():
            raise ValueError("Cannot update with a previously selected candidate.")

        return self._commit(idx, normalizer, column)

    def _commit(self, idx, normalizer, column):
        """Append a checked column at an unused index in a writable workspace."""
        k = self.n_selected
        with np.errstate(over="raise", invalid="raise"):
            coeff = float(self.residual[idx] / normalizer)
            residual = self.residual - coeff * column
            power_sq = self.power_candidates_sq - column**2
        np.maximum(power_sq, 0.0, out=power_sq)
        power_sq[idx] = 0.0
        self.basis_values[:, k] = column
        self.residual[:] = residual
        self.power_candidates_sq[:] = power_sq
        self.selected_candidate_indices[k] = idx
        self.newton_coefficients[k] = coeff
        self.newton_normalizers[k] = normalizer
        self.n_selected = k + 1
        return coeff

    def slice_prefix(self, n_selected: int, *, copy_basis: bool = True) -> GreedyState:
        """Construct a prefix by cumulative size, including preselected terms."""
        k = _prefix_index(n_selected, self.n_selected, name="n_selected")
        return self._prefix(k, copy_basis)

    def _reconstruct(self, basis, coefficients, indices):
        residual = self.initial_residual - basis @ coefficients
        power_sq = self.initial_power_candidates_sq - np.einsum("ij,ij->i", basis, basis)
        np.maximum(power_sq, 0.0, out=power_sq)
        power_sq[indices] = 0.0
        return residual, power_sq

    def _prefix(self, k, copy_basis):
        keep = self.basis_values[:, :k]
        if copy_basis:
            keep = keep.copy(order="F")
        coeff = self.newton_coefficients[:k].copy()
        idx = self.selected_candidate_indices[:k].copy()
        if k == self.n_selected:
            residual = self.residual.copy()
            power_sq = self.power_candidates_sq.copy()
            power_sq[idx] = 0.0
        else:
            residual, power_sq = self._reconstruct(keep, coeff, idx)

        prefix = type(self)(
            initial_power_candidates_sq=self.initial_power_candidates_sq.copy(),
            power_candidates_sq=power_sq,
            initial_residual=self.initial_residual.copy(),
            residual=residual,
            basis_values=keep,
            selected_candidate_indices=idx,
            newton_coefficients=coeff,
            newton_normalizers=self.newton_normalizers[:k].copy(),
            n_selected=k,
        )
        if self._readonly_state:
            return prefix._freeze(min(self._n_initial, k))
        return prefix

    def _retained_prefix(self, k, m, storage: BytesIO):
        """Consume the private workspace and publish just the chosen columns."""
        n = len(self.residual)
        size = n * k * self.basis_values.itemsize
        # Drop our writable export before truncating. BytesIO can now hand
        # immutable storage to NumPy without a second full matrix on CPython.
        del self.basis_values
        try:
            storage.truncate(size)
        except BufferError:
            # An outstanding view still owns the stream. Isolate the snapshot.
            data = storage.getbuffer()[:size].tobytes()
        else:
            data = storage.getvalue()
            storage.close()
        self.basis_values = np.frombuffer(data, dtype=float).reshape((n, k), order="F")
        self.selected_candidate_indices = self.selected_candidate_indices[:k]
        self.newton_coefficients = self.newton_coefficients[:k]
        self.newton_normalizers = self.newton_normalizers[:k]
        if k != self.n_selected:
            self.residual, self.power_candidates_sq = self._reconstruct(
                self.basis_values, self.newton_coefficients, self.selected_candidate_indices
            )
            self.n_selected = k
        return self._freeze(m)

    def representer_coefficients(self, n_selected: int | None = None) -> np.ndarray:
        """Solve L.T @ alpha = c by back substitution on the active prefix."""
        k = (
            self.n_selected
            if n_selected is None
            else _prefix_index(n_selected, self.n_selected, name="n_selected")
        )
        lower = self.basis_values[self.selected_candidate_indices[:k], :k]
        alpha = self.newton_coefficients[:k].copy()
        for i in range(k - 1, -1, -1):
            diag = lower[i, i]
            if not np.isfinite(diag) or diag <= 0.0:
                raise ValueError(f"Invalid triangular diagonal at index {i}: {diag!r}.")
            if i + 1 < k:
                alpha[i] -= lower[i + 1 :, i] @ alpha[i + 1 :]
            alpha[i] /= diag
        if not np.isfinite(alpha).all():
            raise ValueError("Non-finite representer coefficients.")
        return alpha


def compute_newton_basis_values(
    *,
    state: GreedyState,
    selected_candidate_index: int,
    raw_column,
    power_tol: float,
    validate_column: bool = True,
) -> tuple[int, float, np.ndarray]:
    """Orthogonalize an external column without modifying its backing data."""
    idx = validate_index_range(
        selected_candidate_index, lo=0, hi=len(state.residual), name="selected_candidate_index"
    )
    power_tol = validate_nonnegative_float(power_tol, name="power_tol")
    normalizer = math.sqrt(max(float(state.power_candidates_sq[idx]), 0.0))
    if not math.isfinite(normalizer):
        raise ValueError(f"Non-finite Newton normalizer at index {idx}.")
    if normalizer <= power_tol:
        raise PowerTooSmallError(
            "Cannot compute new basis values because selected candidate power "
            f"is too small: sqrt(power_candidates_sq[{idx}])={normalizer:.6e} "
            f"<= power_tol={power_tol:.6e}."
        )
    raw = (
        _as_1d_finite_array(raw_column, name="raw_column")
        if validate_column
        else np.asarray(raw_column)
    )
    if raw.shape != state.residual.shape or raw.dtype.kind not in "iuf":
        raise ValueError("raw_column must be real and its length must match the candidates.")
    return idx, normalizer, _project(state, idx, raw, normalizer)


def _project(state, idx, raw, normalizer):
    """Project a borrowed raw column using the checked positive solve-scale pivot."""
    k = state.n_selected
    if k:
        # Keep the projection in our own workspace, even for cached columns.
        column = state.basis_values[:, :k] @ state.basis_values[idx, :k]
        np.subtract(raw, column, out=column)
        column /= normalizer
    else:
        column = np.asarray(raw, dtype=float) / normalizer
    return column


class GreedyPathState(Protocol):
    """State operations required by the shared greedy execution process."""

    residual: np.ndarray
    power_candidates_sq: np.ndarray
    selected_candidate_indices: np.ndarray
    n_selected: int

    def update(
        self,
        idx: int,
        normalizer: float,
        basis_values: np.ndarray,
    ) -> float: ...


BasisBuilder = Callable[[int], tuple[int, float, np.ndarray]]
ConditionNumberProvider = Callable[[GreedyPathState, int], Optional[float]]
StepObserver = Callable[[GreedyStepRecord], None]


@dataclass(frozen=True)
class GreedyProcessResult:
    """Completed greedy path together with its scalar history and stop reason."""

    state: GreedyPathState
    history: GreedyHistory
    stop_reason: str


def _metrics(residual: np.ndarray, power: np.ndarray) -> dict[str, float]:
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
    elif type(residual) is np.ndarray and residual.dtype == np.float64:
        # Keep NumPy's summation order without the generic dtype logic of mean.
        rmse = math.sqrt((residual**2).sum() / residual.size)
    else:
        rmse = np.sqrt((residual**2).mean())
    return dict(residual_rmse=float(rmse), residual_max=maximum, power_max=float(power.max()))


def _quality(state, scales, normalize_conditions):
    """Measure the solve state and, if requested, its other pointwise scale."""
    residual = state.residual
    power = np.sqrt(state.power_candidates_sq)
    solve = _metrics(residual, power)
    if scales is None:
        return solve
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        if normalize_conditions:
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


def _validate_scales(scales, normalize_conditions, n):
    if not isinstance(normalize_conditions, bool):
        raise ValueError("normalize_conditions must be a bool.")
    if scales is None:
        if normalize_conditions:
            raise ValueError("Normalized problems require the original observation scales.")
        return None
    scales = _as_1d_finite_array(scales, name="scales")
    if len(scales) != n or np.any(scales <= 0):
        raise ValueError("scales must have one positive entry per candidate.")
    return scales


@dataclass(frozen=True)
class _Stopping:
    residual_tol: float
    residual_max_tol: float
    power_max_tol: float
    stopping_mode: str

    def __post_init__(self):
        for name in ("residual_tol", "residual_max_tol", "power_max_tol"):
            object.__setattr__(
                self, name, validate_nonnegative_float(getattr(self, name), name=name)
            )
        if not isinstance(self.stopping_mode, str) or self.stopping_mode not in ("any", "all"):
            raise ValueError("stopping_mode must be 'any' or 'all'.")

    def reason(self, quality):
        passed = []
        if self.residual_tol > 0:
            passed.append(quality["residual_rmse"] <= self.residual_tol)
        if self.residual_max_tol > 0:
            passed.append(quality["residual_max"] <= self.residual_max_tol)
        if self.power_max_tol > 0:
            passed.append(quality["power_max"] <= self.power_max_tol)
        combine = all if self.stopping_mode == "all" else any
        if not passed or not combine(passed):
            return None
        if not self.residual_max_tol and not self.power_max_tol:
            return STOP_RESIDUAL_TOO_SMALL
        return STOP_ACCURACY_REACHED


def _optional_float(value):
    return float(value) if value is not None else None


def run_greedy_process(
    *,
    state: GreedyPathState,
    n_candidates: int,
    max_steps: int,
    point_selection_rule: BasePointSelectionRule,
    residual_tol: float,
    basis_builder: BasisBuilder,
    condition_number_provider: ConditionNumberProvider | None = None,
    step_observer: StepObserver | None = None,
    residual_max_tol: float = 0.0,
    power_max_tol: float = 0.0,
    stopping_mode: str = "all",
    scales: np.ndarray | None = None,
    normalize_conditions: bool = False,
) -> GreedyProcessResult:
    """Extend a state by at most max_steps successful Newton updates.

    The caller supplies columns in solve units. With scales and a raw solve,
    only scoring is normalized. Iteration numbering restarts at one on each
    call, whereas n_selected counts all selected terms.
    """
    n = validate_positive_int(n_candidates, name="n_candidates")
    if state.residual.shape != (n,) or state.power_candidates_sq.shape != (n,):
        raise ValueError("n_candidates must match the path state.")
    _prefix_index(max_steps, np.iinfo(int).max, name="max_steps")
    scales = _validate_scales(scales, normalize_conditions, n)
    stopping = _Stopping(residual_tol, residual_max_tol, power_max_tol, stopping_mode)

    def build(idx, pivot):
        actual, normalizer, column = basis_builder(idx)
        if validate_index_range(actual, lo=0, hi=n, name="basis index") != idx:
            raise ValueError("Basis builder returned a different candidate index.")
        normalizer = validate_nonnegative_float(normalizer, name="normalizer")
        if not normalizer:
            raise PowerTooSmallError("Newton normalizer must be strictly positive.")
        column = np.asarray(column)
        if column.shape != (n,) or column.dtype.kind not in "iuf":
            raise ValueError("basis_values must be a real vector matching the candidates.")
        return normalizer, column.astype(float, copy=False)

    if isinstance(state, GreedyState):
        if state._readonly_state:
            raise TypeError("Retained states are read-only.")
        if min(n, state.n_selected + max_steps) > len(state.selected_candidate_indices):
            raise ValueError("Path exceeds the capacity of this workspace.")
        if not (
            np.isfinite(state.residual).all()
            and np.isfinite(state.power_candidates_sq).all()
            and np.all(state.power_candidates_sq >= 0)
        ):
            raise ValueError("Expected finite residuals and finite nonnegative squared powers.")
    return _extend(
        state,
        n,
        max_steps,
        point_selection_rule,
        build,
        stopping,
        scales,
        normalize_conditions,
        condition_number_provider,
        step_observer,
    )


def _extend(
    state,
    n,
    max_steps,
    rule,
    build,
    stopping,
    scales,
    normalize_conditions,
    condition_number_provider,
    step_observer,
):
    """Continue an aligned finite state within its budget. Build returns a positive
    normalizer and a real vector of length n. Validate the projected values here.
    """
    builtin = (
        type(rule) is BetaGreedyPointSelectionRule
        and getattr(rule.select, "__func__", None) is _BUILTIN_SELECT
    )
    if builtin:
        rank = rule._rank
        rule_name = rule.rule_name
    commit = state._commit if isinstance(state, GreedyState) else state.update
    scale_scores = scales is not None and not normalize_conditions
    history = GreedyHistory(records=[])
    stop_reason = STOP_MAX_CENTERS
    selected_mask = np.zeros(n, dtype=bool)
    selected_mask[state.selected_candidate_indices[: state.n_selected]] = True

    for iteration in range(1, int(max_steps) + 1):
        if state.n_selected == n:
            stop_reason = STOP_ALL_CANDIDATES
            break
        a = np.abs(state.residual)
        p = np.sqrt(state.power_candidates_sq)
        if scale_scores:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                a /= scales
                p /= scales

        # Exact built-ins share scoring with public select. External methods
        # can modify their inputs, never the path's eligibility mask or history.
        try:
            if builtin:
                idx, score, log_score = rank(a, p, selected_mask)
                selected_a = float(a[idx])
                selected_p = float(p[idx])
                pivot = math.sqrt(state.power_candidates_sq[idx]) if scale_scores else selected_p
            else:
                selection = rule.select(a, p, selected_mask.copy())
                idx = validate_index_range(
                    selection.candidate_index, lo=0, hi=n, name="candidate_index"
                )
                if selected_mask[idx]:
                    raise ValueError(f"Candidate {idx} is already selected.")
                if (
                    selection.abs_residual is None
                    or selection.power is None
                    or selection.rule_name is None
                ):
                    raise TypeError("abs_residual, power and rule_name are required.")
                rule_name = str(selection.rule_name)
                score = _optional_float(selection.score)
                log_score = _optional_float(selection.log_score)
                pivot = math.sqrt(state.power_candidates_sq[idx])
                scale = float(scales[idx]) if scale_scores else 1.0
                selected_p = pivot / scale
                selected_a = abs(float(state.residual[idx])) / scale
        except NoEligibleCandidateError:
            if not builtin and getattr(rule.select, "__func__", None) is not _BUILTIN_SELECT:
                raise
            stop_reason = STOP_NO_ELIGIBLE
            break
        try:
            normalizer, column = build(idx, pivot)
        except PowerTooSmallError:
            stop_reason = STOP_POWER_TOO_SMALL
            break
        if not np.isfinite(column).all():
            raise ValueError("Non-finite Newton column.")
        if column[idx] <= 0:
            warnings.warn(
                f"Nonpositive Newton diagonal at index {idx}: {column[idx]!r}; "
                "stopping before this extension.",
                RuntimeWarning,
                stacklevel=2,
            )
            stop_reason = STOP_NONPOSITIVE_DIAGONAL
            break
        coeff = commit(idx, normalizer, column)
        selected_mask[idx] = True
        n_selected = int(state.n_selected)
        quality = _quality(state, scales, normalize_conditions)
        condition_number = (
            None
            if condition_number_provider is None
            else condition_number_provider(state, n_selected)
        )
        record = GreedyStepRecord(
            iteration=iteration,
            n_selected=n_selected,
            selected_candidate_index=idx,
            selection_rule_name=rule_name,
            selection_score=score,
            selection_log_score=log_score,
            selected_abs_residual=selected_a,
            selected_power=selected_p,
            normalizer=float(normalizer),
            coefficient=float(coeff),
            condition_number=condition_number,
            **quality,
        )
        history.append(record)
        if step_observer is not None:
            step_observer(record)
        reason = stopping.reason(quality)
        if reason is not None:
            stop_reason = reason
            break
    return GreedyProcessResult(state, history, stop_reason)
