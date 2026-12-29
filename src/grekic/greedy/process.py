"""Compatibility imports for the original greedy process API."""

from .candidate_selection import BetaGreedyPointSelectionRule
from .history import GreedyHistory, GreedyStepRecord
from .path_construction import (
    STOP_ACCURACY_REACHED,
    STOP_ALL_CANDIDATES,
    STOP_MAX_CENTERS,
    STOP_NO_ELIGIBLE,
    STOP_NONPOSITIVE_DIAGONAL,
    STOP_POWER_TOO_SMALL,
    STOP_RESIDUAL_TOO_SMALL,
    BasisBuilder,
    ConditionNumberProvider,
    GreedyPathState,
    GreedyProcessResult,
    GreedyState,
    PowerTooSmallError,
    StepObserver,
    compute_newton_basis_values,
    run_greedy_process,
)

__all__ = [
    "BasisBuilder",
    "BetaGreedyPointSelectionRule",
    "ConditionNumberProvider",
    "GreedyHistory",
    "GreedyPathState",
    "GreedyProcessResult",
    "GreedyState",
    "GreedyStepRecord",
    "PowerTooSmallError",
    "STOP_ACCURACY_REACHED",
    "STOP_ALL_CANDIDATES",
    "STOP_MAX_CENTERS",
    "STOP_NONPOSITIVE_DIAGONAL",
    "STOP_NO_ELIGIBLE",
    "STOP_POWER_TOO_SMALL",
    "STOP_RESIDUAL_TOO_SMALL",
    "StepObserver",
    "compute_newton_basis_values",
    "run_greedy_process",
]
