"""Greedy interpolation of scalar values at sample points."""

from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .._solver import _fit_once, _Solver
from ..expansion import KernelExpansion
from ..greedy.fitting import fit_greedy_model
from ..kernel.kernels import _checked_point_product, _training_columns
from ..utils.validation import (
    _as_finite_float_array,
    _checked_result,
    annotate_error,
    as_valid_point_matrix,
    check_shape,
)


@dataclass
class TrainingData:
    X: np.ndarray
    y: np.ndarray

    def __post_init__(self):
        self.X = as_valid_point_matrix(self.X, name="X")
        if not len(self.X):
            raise ValueError("Training requires at least one sample point.")
        self.y = _as_finite_float_array(self.y, name="y")
        check_shape(self.y, (len(self.X),), name="y (len(y) == n_samples)")


@dataclass(eq=False, repr=False)
class GreKInterpolator(_Solver):
    """Fit once, then evaluate the retained kernel translates directly."""

    max_centers: int
    _budget = "max_centers"

    @_fit_once
    def fit(self, X, y, *, preselected_indices=None, step_observer=None):
        started, config, options = self._prepare_fit(preselected_indices, step_observer)
        try:
            data = TrainingData(X, y)
            n, d = data.X.shape
            diagonal = _checked_result(
                self.kernel.diagonal(data.X), (n,), "Kernel diagonal"
            )
            if np.any(diagonal < 0):
                raise ValueError("Kernel diagonal must be nonnegative.")
            column = _training_columns(self.kernel, data.X)
        except Exception as exc:
            annotate_error(exc, "Interpolation input and diagonal, n_selected=0")
            raise
        result = fit_greedy_model(
            targets=data.y, diagonal=diagonal, column=column, **options
        )
        return self._publish(
            started,
            config,
            result,
            data,
            {"n_samples": n, "dimension": d},
            _dimension=d,
            _selected_centers=data.X[result.selected_indices],
            _selected_kernel_coefficients=result.coefficients,
        )

    @property
    def training_data_(self):
        self._require_state()
        return deepcopy(self._data)

    @property
    def selected_centers_(self):
        self._require_fitted("selected_centers_")
        return self._selected_centers.copy()

    def predict(self, X):
        started = perf_counter()
        points = self._points(X)
        values = (
            _checked_point_product(
                self.kernel,
                points,
                self._selected_centers,
                self._selected_kernel_coefficients,
            )
            if len(points)
            else np.empty(0)
        )
        return self._record_prediction(started, values)

    def get_kernel_expansion(self):
        self._require_fitted("get_kernel_expansion")
        return KernelExpansion._from_points(
            self.kernel, self._selected_centers, self._selected_kernel_coefficients
        )

    def __setstate__(self, state):
        # Published PU-GK files store the retained arrays directly.
        if "_dimension" not in state and "_selected_centers" in state:
            state["_dimension"] = state["_selected_centers"].shape[1]
            for old, new in (
                ("_selected_candidate_indices", "_selected_indices"),
                ("n_selected_full_", "_n_terminal"),
                ("retained_iteration_", "_retained_iteration"),
                ("stop_reason_", "_stop_reason"),
            ):
                if old in state:
                    state[new] = state.pop(old)
        vars(self).update(state)
