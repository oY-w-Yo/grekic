"""Greedy approximation with point-value observations."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

from .._solver import _Solver, _stats
from ..expansion import KernelExpansion
from ..greedy.candidate_selection import BasePointSelectionRule
from ..greedy.history import GreedyStepRecord
from ..greedy.model_fitting import fit_greedy_model
from ..greedy.model_selection import BaseModelSelectionRule, BestScoreModelSelectionRule
from ..greedy.path_construction import GreedyState, compute_newton_basis_values
from ..kernel.kernels import Kernel, _training_columns
from ..utils.validation import _checked_result, validate_index_range, validate_positive_int
from .samples import TrainingData, build_training_data


class GreedySolverState(GreedyState):
    """Point-value specialization of a numerical Newton state."""

    @classmethod
    def create(cls, data: TrainingData, kernel: Kernel, max_centers: int):
        return cls.from_initial_data(
            targets=data.y_candidates,
            initial_power_candidates_sq=kernel.diagonal(data.X_candidates),
            max_centers=max_centers,
        )

    def kernel_coefficients(self):
        return self.representer_coefficients()


def _display_budget(max_centers: int) -> str:
    try:
        return str(max_centers)
    except ValueError:
        # A valid budget can exceed Python's decimal conversion limit.
        return "<too large to display>"


def _condition(kernel, centers):
    n = len(centers)
    gram = _checked_result(kernel.eval(centers, centers), (n, n), "Condition Gram matrix")
    # A finite Gram matrix need not have representable eigenvalues.
    # The condition number is invariant under positive scalar multiplication.
    magnitude = max(float(gram.max()), -float(gram.min()))
    limits = np.finfo(float)
    if magnitude >= limits.max / len(gram) or 0 < magnitude < limits.tiny:
        gram = gram / magnitude
    # In the usual symmetric case, avoid both overflow and subnormal rounding.
    if not np.array_equal(gram, gram.T):
        average = gram * 0.5 + gram.T * 0.5
        np.fill_diagonal(average, gram.diagonal())
        gram = average
    eig = np.linalg.eigvalsh(gram)
    if eig[0] <= 0.0:
        warnings.warn(
            "Nonpositive smallest eigenvalue. Cannot reliably estimate "
            "the condition number at this precision.",
            RuntimeWarning,
            stacklevel=3,
        )
        return np.nan
    with np.errstate(over="ignore"):
        estimate = float(eig[-1] / eig[0])
    if not np.isfinite(estimate):
        warnings.warn(
            "Condition estimate exceeds floating-point range.", RuntimeWarning, stacklevel=3
        )
        return np.nan
    return estimate


@dataclass(repr=False)
class GreKInterpolator(_Solver):
    """Fit one scalar point-value problem. Create a fresh instance for each fit."""

    kernel: Kernel
    point_selection_rule: BasePointSelectionRule
    max_centers: int
    model_selection_rule: BaseModelSelectionRule = field(
        default_factory=lambda: BestScoreModelSelectionRule(
            score_name="residual_max", rule_name="keep_best_rmax"
        )
    )
    power_tol: float = 1e-14
    residual_tol: float = 0.0
    verbose: bool = False
    report_every: int = 10
    store_cond: bool = False
    retain_fit_state: bool = False
    residual_max_tol: float = field(default=0.0, kw_only=True)
    power_max_tol: float = field(default=0.0, kw_only=True)
    stopping_mode: str = field(default="all", kw_only=True)

    _size_key = "n_centers"
    _config_names = ("max_centers", "store_cond", "verbose", "report_every")
    _compact_fields = (
        "kernel",
        "_selected_candidate_indices",
        "_selected_centers",
        "_selected_kernel_coefficients",
    )

    _switches = ("store_cond", "verbose")

    def __post_init__(self):
        self._initialize()

    def _check_options(self):
        super()._check_options()
        self.report_every = validate_positive_int(self.report_every, name="report_every")

    @property
    def training_data_(self):
        """Training samples, available when retain_fit_state=True."""
        self._require_fit_state("training_data_")
        return self._training_data

    def _print_fit_started(self, training_data: TrainingData) -> None:
        if not self.verbose:
            return
        print(
            "[GreKInterpolator] started "
            f"n_training_points={training_data.n_training_points} "
            f"max_centers={_display_budget(self.max_centers)} "
            f"point_selection={self.point_selection_rule.rule_name} "
            f"model_selection={self.model_selection_rule.rule_name}"
        )

    def _print_fit_progress(self, record: GreedyStepRecord, config) -> None:
        if record.iteration % config["report_every"] != 0:
            return
        print(
            "[GreKInterpolator] progress "
            f"iteration={record.iteration}/{_display_budget(config['max_centers'])} "
            f"selected_candidate_index={record.selected_candidate_index} "
            f"residual_rmse={record.residual_rmse:.6e} "
            f"residual_max={record.residual_max:.6e} "
            f"power_max={record.power_max:.6e}"
        )

    @staticmethod
    def _print_fit_finished(result) -> None:
        residual_rmse = result.retained_quality["residual_rmse"]
        print(
            "[GreKInterpolator] finished "
            f"stop_reason={result.stop_reason} "
            f"n_selected_full={result.n_terminal} "
            f"retained_iteration={result.retained_iteration} "
            f"retained_centers={result.n_selected} "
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
        raw_column = _training_columns(self.kernel, data.X_candidates)(idx)
        return compute_newton_basis_values(
            state=state,
            selected_candidate_index=idx,
            raw_column=raw_column,
            power_tol=self.power_tol,
            validate_column=False,
        )

    def fit(self, X, y, *, preselected_indices=None) -> GreKInterpolator:
        """Fit the supplied rows in their original order. Preselected indices count toward max_centers."""
        started = self._start()
        data = build_training_data(X, y)
        points = data.X_candidates
        kernel = self.kernel
        config, options = self._prepare_fit(kernel, preselected_indices)
        self._print_fit_started(data)

        def condition(state, n):
            if n > 2000:
                return None
            centers = points[state.selected_candidate_indices[:n]]
            if not kernel.is_spd_on(centers):
                return None
            value = _condition(kernel, centers)
            return value if np.isfinite(value) else None

        result = fit_greedy_model(
            targets=data.y_candidates,
            diagonal=kernel.diagonal(points),
            column=_training_columns(kernel, points),
            state_type=GreedySolverState,
            condition_number_provider=condition if config["store_cond"] else None,
            step_observer=(lambda row: self._print_fit_progress(row, config))
            if config["verbose"]
            else None,
            **options,
        )
        expansion = KernelExpansion.from_kernel(
            kernel, points[result.selected_indices], result.coefficients
        )
        if config["verbose"]:
            self._print_fit_finished(result)
        self._publish(
            started,
            config,
            result,
            expansion,
            data,
            _selected_candidate_indices=result.selected_indices,
            _selected_centers=expansion._terms.centers,
            _selected_kernel_coefficients=expansion.coefficients,
            _training_data=data if config["retain_fit_state"] else None,
        )
        return self

    def __setstate__(self, state):
        self.__dict__.update(state)
        if "_expansion" in state:
            # Reuse the restored expansion's immutable storage for legacy fields.
            self._selected_centers = self._expansion._terms.centers
            self._selected_kernel_coefficients = self._expansion.coefficients

    def _legacy_expansion(self):
        return KernelExpansion.from_kernel(
            self.kernel, self._selected_centers, self._selected_kernel_coefficients
        )

    def predict(self, X):
        """Evaluate the retained approximation at X."""
        return self._predict(X)

    @staticmethod
    def _basis_scales(k):
        return np.ones(k)

    @staticmethod
    def _prefix_expansion(terms, k, coeff):
        return KernelExpansion.from_kernel(terms.backend, terms.centers[:k], coeff)

    def _verification_inputs(self):
        data = self._training_data
        return data.y_candidates, lambda expansion: expansion.eval(data.X_candidates), None

    @property
    def selected_centers_(self):
        self._require_fitted("selected_centers_")
        return self._selected_centers.copy()

    @property
    def selected_kernel_coefficients_(self):
        self._require_fitted("selected_kernel_coefficients_")
        return self._selected_kernel_coefficients.copy()

    def estimate_cond(self):
        """Estimate the retained Gram condition number by eigendecomposition, O(k³)."""
        self._require_fitted("estimate_cond")
        return _condition(self.kernel_expansion_._terms.backend, self._selected_centers)

    def _model_fields(self):
        return dict(
            n_selected_centers=self.n_selected_,
            selected_candidate_indices=self._selected_candidate_indices.tolist(),
            kernel_coefficients=_stats(self._selected_kernel_coefficients),
        )
