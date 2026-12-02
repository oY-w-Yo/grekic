"""Kernel-independent execution of a greedy Newton-basis path."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Protocol

import numpy as np

from .history import GreedyHistory, GreedyStepRecord
from .candidate_selection import BetaGreedyPointSelectionRule
from ..utils.validation import (
    _as_1d_finite_array,
    validate_index_range,
    validate_positive_int,
)


STOP_MAX_CENTERS = "max_centers"
STOP_ALL_CANDIDATES = "all_candidates_selected"
STOP_POWER_TOO_SMALL = "power_too_small"
STOP_RESIDUAL_TOO_SMALL = "residual_too_small"


class PowerTooSmallError(ValueError):
    """Signal that the selected generalized-kernel power is unusably small."""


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

        return cls(
            initial_power_candidates_sq=power_arr.copy(),
            power_candidates_sq=power_arr.copy(),
            initial_residual=targets_arr.copy(),
            residual=targets_arr.copy(),
            basis_values=np.empty(
                (len(targets_arr), max_centers),
                dtype=float,
                order="F",
            ),
            selected_candidate_indices=np.empty(max_centers, dtype=int),
            newton_coefficients=np.empty(max_centers, dtype=float),
            newton_normalizers=np.empty(max_centers, dtype=float),
            n_selected=0,
        )

    def update(
        self,
        idx: int,
        normalizer: float,
        basis_values: np.ndarray,
    ) -> float:
        """Append one Newton basis column and return its coefficient."""
        k = int(self.n_selected)
        if k >= self.selected_candidate_indices.shape[0]:
            raise ValueError("Cannot update state because it is already full.")

        coeff_new = float(self.residual[idx] / normalizer)
        self.residual -= coeff_new * basis_values
        self.power_candidates_sq -= basis_values**2
        np.maximum(self.power_candidates_sq, 0.0, out=self.power_candidates_sq)

        self.basis_values[:, k] = basis_values
        self.selected_candidate_indices[k] = idx
        self.newton_coefficients[k] = coeff_new
        self.newton_normalizers[k] = normalizer
        self.n_selected = k + 1
        return coeff_new

    def slice_prefix(
        self,
        n_selected: int,
        *,
        copy_basis: bool = True,
    ) -> "GreedyState":
        """Construct a retained prefix state from a completed path."""
        n_selected = int(n_selected)
        k_full = int(self.n_selected)
        if n_selected < 0 or n_selected > k_full:
            raise ValueError(
                f"n_selected must be in [0, {k_full}] for this state; "
                f"got {n_selected}."
            )

        if not copy_basis and n_selected == self.basis_values.shape[1]:
            basis_values = self.basis_values
        else:
            basis_values = self.basis_values[:, :n_selected].copy()

        newton_coefficients = self.newton_coefficients[:n_selected].copy()
        if n_selected == k_full:
            residual = self.residual if not copy_basis else self.residual.copy()
            power_candidates_sq = (
                self.power_candidates_sq
                if not copy_basis
                else self.power_candidates_sq.copy()
            )
        else:
            residual = self.initial_residual - basis_values @ newton_coefficients
            power_candidates_sq = np.maximum(
                self.initial_power_candidates_sq
                - np.einsum("ij,ij->i", basis_values, basis_values),
                0.0,
            )

        return type(self)(
            initial_power_candidates_sq=self.initial_power_candidates_sq,
            power_candidates_sq=power_candidates_sq,
            initial_residual=self.initial_residual,
            residual=residual,
            basis_values=basis_values,
            selected_candidate_indices=(
                self.selected_candidate_indices[:n_selected].copy()
            ),
            newton_coefficients=newton_coefficients,
            newton_normalizers=self.newton_normalizers[:n_selected].copy(),
            n_selected=n_selected,
        )

    def representer_coefficients(self, n_selected: int | None = None) -> np.ndarray:
        """Convert Newton coefficients to selected-representer coefficients."""
        k = int(self.n_selected) if n_selected is None else int(n_selected)
        if k < 0 or k > int(self.n_selected):
            raise ValueError(
                f"n_selected must be in [0, {int(self.n_selected)}]; got {k}."
            )
        if k == 0:
            return np.empty(0, dtype=float)

        selected_indices = self.selected_candidate_indices[:k]
        selected_basis = np.asarray(
            self.basis_values[selected_indices, :k],
            dtype=float,
        )
        coefficients = np.asarray(
            self.newton_coefficients[:k],
            dtype=float,
        )
        upper = selected_basis.T
        alpha = np.empty(k, dtype=float)
        diag_tol = np.finfo(float).tiny
        for i in range(k - 1, -1, -1):
            diag = float(upper[i, i])
            if not np.isfinite(diag) or abs(diag) <= diag_tol:
                raise ValueError(
                    "Cannot convert Newton coefficients to representer coefficients: "
                    f"near-zero triangular diagonal at index {i}: {diag!r}."
                )
            rhs = float(coefficients[i])
            if i + 1 < k:
                rhs -= float(upper[i, i + 1:] @ alpha[i + 1:])
            alpha[i] = rhs / diag
        return alpha


def compute_newton_basis_values(
    *,
    state: GreedyState,
    selected_candidate_index: int,
    raw_column,
    power_tol: float,
    validate_column: bool = True,
) -> tuple[int, float, np.ndarray]:
    """Orthogonalize and normalize one generalized-kernel column."""
    idx = validate_index_range(
        selected_candidate_index,
        lo=0,
        hi=len(state.residual),
        name="selected_candidate_index",
    )
    normalizer = float(
        np.sqrt(max(float(state.power_candidates_sq[idx]), 0.0))
    )
    if normalizer <= float(power_tol):
        raise PowerTooSmallError(
            "Cannot compute new basis values because selected candidate power "
            f"is too small: sqrt(power_candidates_sq[{idx}])={normalizer:.6e} "
            f"<= power_tol={float(power_tol):.6e}."
        )

    if validate_column:
        basis_values = _as_1d_finite_array(raw_column, name="raw_column").copy()
        if len(basis_values) != len(state.residual):
            raise ValueError(
                "raw_column length must match the number of candidates; "
                f"got {len(basis_values)} and {len(state.residual)}."
            )
    else:
        basis_values = np.asarray(raw_column, dtype=float)
    k = int(state.n_selected)
    if k > 0:
        old_values_at_selected = state.basis_values[idx, :k]
        basis_values -= state.basis_values[:, :k] @ old_values_at_selected
    basis_values /= normalizer
    return idx, normalizer, basis_values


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
    ) -> float:
        ...


BasisBuilder = Callable[[int], tuple[int, float, np.ndarray]]
ConditionNumberProvider = Callable[[GreedyPathState, int], Optional[float]]
StepObserver = Callable[[GreedyStepRecord], None]


@dataclass(frozen=True)
class GreedyProcessResult:
    """Completed greedy path together with its scalar history and stop reason."""

    state: GreedyPathState
    history: GreedyHistory
    stop_reason: str


def run_greedy_process(
    *,
    state: GreedyPathState,
    n_candidates: int,
    max_steps: int,
    point_selection_rule: BetaGreedyPointSelectionRule,
    residual_tol: float,
    basis_builder: BasisBuilder,
    condition_number_provider: ConditionNumberProvider | None = None,
    step_observer: StepObserver | None = None,
) -> GreedyProcessResult:
    """Execute a complete greedy path using caller-provided basis columns.

    The process owns candidate selection, Newton-state updates, stopping, and
    history construction. The caller supplies generalized-kernel columns via
    ``basis_builder`` and may attach optional diagnostics.
    """
    history = GreedyHistory(records=[])
    stop_reason = STOP_MAX_CENTERS
    selected_mask = np.zeros(n_candidates, dtype=bool)
    if state.n_selected > 0:
        selected_mask[
            state.selected_candidate_indices[: state.n_selected]
        ] = True

    select_fn = getattr(point_selection_rule, "_select_validated", point_selection_rule.select)

    for _iteration in range(max_steps):
        if state.n_selected == n_candidates:
            stop_reason = STOP_ALL_CANDIDATES
            break

        abs_residual = np.abs(state.residual)
        power_candidates = np.sqrt(np.maximum(state.power_candidates_sq, 0.0))

        selection = select_fn(
            abs_residual,
            power_candidates,
            selected_mask,
        )
        try:
            idx, normalizer, basis_values = basis_builder(selection.candidate_index)
        except PowerTooSmallError:
            stop_reason = STOP_POWER_TOO_SMALL
            break

        coeff_new = state.update(idx, normalizer, basis_values)
        selected_mask[idx] = True
        n_selected = int(state.n_selected)
        residual_rmse = float(np.sqrt(np.mean(state.residual**2)))
        residual_max = float(np.max(np.abs(state.residual)))
        power_max = float(
            np.max(np.sqrt(np.maximum(state.power_candidates_sq, 0.0)))
        )
        condition_number = (
            None
            if condition_number_provider is None
            else condition_number_provider(state, n_selected)
        )

        record = GreedyStepRecord(
            iteration=n_selected,
            n_selected=n_selected,
            selected_candidate_index=int(selection.candidate_index),
            selection_rule_name=str(selection.rule_name),
            selection_score=float(selection.score),
            selection_log_score=float(selection.log_score),
            selected_abs_residual=float(selection.abs_residual),
            selected_power=float(selection.power),
            normalizer=float(normalizer),
            coefficient=float(coeff_new),
            residual_rmse=residual_rmse,
            residual_max=residual_max,
            power_max=power_max,
            condition_number=condition_number,
        )
        history.append(record)
        if step_observer is not None:
            step_observer(record)
        if residual_tol > 0.0 and residual_rmse <= residual_tol:
            stop_reason = STOP_RESIDUAL_TOO_SMALL
            break

    return GreedyProcessResult(
        state=state,
        history=history,
        stop_reason=stop_reason,
    )
