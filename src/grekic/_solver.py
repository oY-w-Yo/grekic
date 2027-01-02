"""Shared solver configuration, publication and persistence."""

from __future__ import annotations

import pickle
import warnings
from copy import deepcopy
from dataclasses import KW_ONLY, dataclass, field, fields
from functools import wraps
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

from .greedy.fitting import validate_stopping
from .greedy.model_selection import BestScoreModelSelectionRule
from .utils._json import json_summary
from .utils.validation import (
    annotate_error,
    as_valid_point_matrix,
    check_dimension,
    validate_positive_int,
)


def _fit_once(fit):
    """Keep callbacks and custom rules from publishing a second fit."""

    @wraps(fit)
    def guarded(self, *args, **kwargs):
        if self.is_fitted_:
            raise RuntimeError("Already fitted. Use a new solver for another fit.")
        if getattr(self, "_fitting", False):
            raise RuntimeError("A fit is already in progress on this solver.")
        self._fitting = True
        try:
            return fit(self, *args, **kwargs)
        finally:
            del self._fitting

    return guarded


@dataclass(eq=False, repr=False)
class _Solver:
    kernel: object
    selection_rule: object
    _: KW_ONLY
    model_selection_rule: object = field(
        default_factory=lambda: BestScoreModelSelectionRule(rule_name="keep_best_rmax")
    )
    power_tol: float = 1e-14
    residual_tol: float = 0.0
    residual_max_tol: float = 0.0
    power_max_tol: float = 0.0
    stopping_mode: str = "all"
    retain_fit_state: bool = False
    verbose: bool = False
    report_every: int = 10

    def __post_init__(self):
        self._check_options()

    @property
    def is_fitted_(self):
        return "_selected_kernel_coefficients" in vars(self)

    def __repr__(self):
        status = f"n_selected={self.n_selected_}" if self.is_fitted_ else "not fitted"
        return f"{type(self).__name__}({status})"

    def __setattr__(self, name, value):
        if name == "kernel" and (self.is_fitted_ or getattr(self, "_fitting", False)):
            raise AttributeError("Cannot replace the fitted kernel.")
        super().__setattr__(name, value)

    def _check_options(self):
        validate_positive_int(getattr(self, self._budget), name=self._budget)
        validate_positive_int(self.report_every, name="report_every")
        validate_stopping(
            self.power_tol,
            self.residual_tol,
            self.residual_max_tol,
            self.power_max_tol,
            self.stopping_mode,
        )
        for key in ("retain_fit_state", "verbose", "normalize_conditions"):
            if type(getattr(self, key, False)) is not bool:
                raise ValueError(f"{key} must be a bool.")
        required = (
            ("diagonal", "eval")
            if self._budget == "max_centers"
            else ("op_diagonal", "op_eval", "check_collocation_order")
        )
        for method in ("to_dict", *required):
            if not callable(getattr(self.kernel, method, None)):
                raise TypeError(f"kernel must provide {method}.")
        for key in ("selection_rule", "model_selection_rule"):
            rule = getattr(self, key)
            if not (
                isinstance(getattr(rule, "rule_name", None), str)
                and callable(getattr(rule, "select", None))
                and callable(getattr(rule, "to_dict", None))
            ):
                raise TypeError(f"{key} must provide rule_name, select and to_dict.")

    def _prepare_fit(self, preselected_indices, observer):
        started = perf_counter()
        self._check_options()
        if observer is not None and not callable(observer):
            raise TypeError("step_observer must be callable.")
        config = {f.name: getattr(self, f.name) for f in fields(self)}
        options = {
            k: v
            for k, v in config.items()
            if k
            not in (
                "kernel",
                self._budget,
                "normalize_conditions",
                "verbose",
                "report_every",
            )
        }
        for key in ("kernel", "selection_rule", "model_selection_rule"):
            config[key] = config[key].to_dict()
        config = deepcopy(config)
        if config["verbose"]:
            print(f"{type(self).__name__}: fit started")

            def report(row):
                if row.iteration == 1 or row.iteration % config["report_every"] == 0:
                    print(
                        f"progress iteration={row.iteration} n_selected={row.n_selected} "
                        f"residual_max={row.residual_max:.6g} power_max={row.power_max:.6g}"
                    )
                if observer is not None:
                    observer(row)
        else:
            report = observer
        options.update(
            max_centers=config[self._budget],
            step_observer=report,
            preselected_indices=preselected_indices,
        )
        return started, config, options

    def _publish(self, started, config, result, data, overview, **model):
        try:
            snapshot = deepcopy(data) if config["retain_fit_state"] else None
            if config["verbose"]:
                print(
                    f"fit finished: {result.stop_reason}, n_selected={result.n_selected}"
                )
        except Exception as exc:
            annotate_error(exc, f"fit publication, n_selected={result.n_terminal}")
            raise
        vars(self).update(
            _fit_config=config,
            _data=snapshot,
            _overview=overview,
            _state=result.retained_state,
            _history=result.history,
            _selected_indices=result.selected_indices,
            _stop_reason=result.stop_reason,
            _retained_iteration=result.retained_iteration,
            _n_terminal=result.n_terminal,
            _initial_quality=result.initial_quality
            if result.retained_iteration == 0
            else None,
            _fit_time_sec=perf_counter() - started,
            **model,
        )
        return self

    def _require_fitted(self, name):
        if not self.is_fitted_:
            raise RuntimeError(f"Call fit before accessing {name}.")

    def _require_state(self):
        self._require_fitted("fit state")
        if "_history" not in vars(self) and self._fit_config["retain_fit_state"]:
            raise RuntimeError("The compact save omitted fit state. Use a full save.")
        if getattr(self, "_state", None) is None:
            raise RuntimeError("Fit state released. Fit with retain_fit_state=True.")

    @property
    def retained_state_(self):
        self._require_state()
        return self._state.slice_prefix(self._state.n_selected)

    @property
    def history_(self):
        self._require_fitted("history")
        if "_history" not in vars(self):
            raise RuntimeError("The compact save omitted History. Use a full save.")
        return self._history

    @property
    def selected_indices_(self):
        self._require_fitted("selected_indices_")
        return self._selected_indices.copy()

    @property
    def selected_kernel_coefficients_(self):
        self._require_fitted("coefficients")
        return self._selected_kernel_coefficients.copy()

    @property
    def n_selected_(self):
        self._require_fitted("n_selected_")
        return len(self._selected_kernel_coefficients)

    @property
    def stop_reason_(self):
        self._require_fitted("stop_reason_")
        return self._stop_reason

    @property
    def retained_iteration_(self):
        self._require_fitted("retained_iteration_")
        return self._retained_iteration

    @property
    def n_selected_terminal_(self):
        self._require_fitted("n_selected_terminal_")
        return self._n_terminal

    @property
    def fit_time_sec(self):
        self._require_fitted("fit_time_sec")
        return self._fit_time_sec

    @property
    def fit_config_(self):
        self._require_fitted("fit_config_")
        return deepcopy(self._fit_config)

    @property
    def retained_quality_(self):
        self._require_fitted("retained_quality_")
        if "_quality" in vars(self):
            return self._quality.copy()
        if not self.retained_iteration_:
            return self._initial_quality.copy()
        return self.history_.records[self.retained_iteration_ - 1].quality()

    def _points(self, X):
        self._require_fitted("evaluation")
        points = as_valid_point_matrix(X, name="X")
        check_dimension(points, self._dimension, name="X")
        return points

    def _record_prediction(self, started, values):
        self._prediction = {
            "n_points": len(values),
            "n_selected": self.n_selected_,
            "predict_time_sec": perf_counter() - started,
        }
        return values

    def predict_summary(self):
        if "_prediction" not in vars(self):
            raise RuntimeError("Call predict before requesting prediction information.")
        return self._prediction.copy()

    @property
    def predict_time_sec(self):
        return self.predict_summary()["predict_time_sec"]

    def result_summary(self):
        """Export recorded values without repeating numerical work."""
        history = self.history_
        retained = self.retained_quality_
        terminal = history.records[-1].quality() if len(history) else retained
        return json_summary(
            {
                "solver_type": type(self).__name__,
                "data": self._overview,
                "config": self._fit_config,
                "fit_time_sec": self.fit_time_sec,
                "stop_reason": self.stop_reason_,
                "initial_model": {
                    "n_selected": self.n_selected_terminal_ - len(history)
                },
                "terminal_model": {
                    "n_selected": self.n_selected_terminal_,
                    "quality": terminal,
                },
                "retained_model": {
                    "iteration": self.retained_iteration_,
                    "n_selected": self.n_selected_,
                    "selected_indices": self._selected_indices,
                    "kernel_coefficients": self._selected_kernel_coefficients,
                    "quality": retained,
                },
                "history": history.records_to_dicts(),
            }
        )

    def __getstate__(self):
        state = vars(self).copy()
        if state.pop("_pickle_mode", "compact") == "full" or not self.is_fitted_:
            return state
        if "_history" in state:
            state["_quality"] = self.retained_quality_
        for name in (
            "_history",
            "_data",
            "_overview",
            "_state",
            "_prediction",
            "_initial_quality",
            "_scales",
            "selection_rule",
            "model_selection_rule",
        ):
            state.pop(name, None)
        return state

    def save(self, path, mode="compact"):
        """Save a fitted solver. Full files can be very large and very slow to write and load."""
        self._require_fitted("save")
        if mode not in ("compact", "full"):
            raise ValueError("mode must be 'compact' or 'full'.")
        if mode == "full":
            if "_history" not in vars(self):
                raise RuntimeError(
                    "A compact file cannot restore the original full fit."
                )
            warnings.warn(
                "Full save and reload may be very slow and consume substantial "
                "memory and disk space.",
                RuntimeWarning,
                stacklevel=2,
            )
        # A shallow view avoids both mutating the source and duplicating its basis.
        view = object.__new__(type(self))
        view.__dict__.update(vars(self), _pickle_mode=mode)
        target = Path(path)
        # A failed pickle must not truncate an existing, usable model.
        temporary = None
        try:
            with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
                temporary = Path(stream.name)
                pickle.dump(view, stream, protocol=pickle.HIGHEST_PROTOCOL)
            temporary.replace(target)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        """Read a trusted pickle. Never load a file from an untrusted source."""
        with Path(path).open("rb") as stream:
            solver = pickle.load(stream)
        if not isinstance(solver, cls):
            raise TypeError(f"Expected a saved {cls.__name__}.")
        return solver
