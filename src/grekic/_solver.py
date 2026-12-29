"""Common lifecycle and reporting for the two public solver front ends."""

from __future__ import annotations

import math
import pickle
import time
import warnings
from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .expansion import NewtonBasis, NewtonExpansion
from .utils.validation import validate_nonnegative_float, validate_positive_int


def _json_value(x):
    """Build an independent JSON tree, without changing numeric model records."""
    if type(x) is float and math.isfinite(x):
        return x
    if type(x) is int or type(x) is str or type(x) is bool or x is None:
        return x
    if isinstance(x, dict):
        return {key: _json_value(value) for key, value in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_value(v) for v in x]
    if isinstance(x, np.ndarray):
        return _json_value(x.tolist())
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None if math.isnan(x) else ("inf" if x > 0 else "-inf")
    return x


def _stats(values, *, include_values=True):
    values = np.asarray(values, dtype=float)
    # Scaling the sample before sorting loses small central values. Only
    # scale the norm, and halve first only if the central sum overflows.
    lo, hi = (values.size - 1) // 2, values.size // 2
    ordered = np.partition(values, (lo, hi))
    a, b = float(ordered[lo]), float(ordered[hi])
    pair = a + b
    median = pair / 2 if math.isfinite(pair) else a / 2 + b / 2
    try:
        mean = math.fsum(values) / values.size
    except OverflowError:
        from statistics import mean as exact_mean

        mean = exact_mean(map(float, values))
    scale = np.max(np.abs(values))
    with np.errstate(under="ignore", over="ignore"):
        norm = np.linalg.norm(values / scale) * scale if scale else 0.0
    stats = dict(
        count=values.size,
        min=values.min(),
        max=values.max(),
        mean=mean,
        median=median,
        l2_norm=norm,
        linf_norm=scale,
    )
    if include_values:
        stats["values"] = values.tolist()
    return stats


class _Solver:
    """Shared public operations; each subclass owns its data and query backend."""

    _compact_fields = ()
    _config_names = ()
    _size_key = ""
    _limits = ("residual_tol", "residual_max_tol", "power_max_tol")
    _result_fields = frozenset(
        {
            "is_fitted_",
            "n_selected_",
            "n_selected_full_",
            "retained_iteration_",
            "history_",
            "stop_reason_",
        }
    )

    def __repr__(self):
        # Compact pickles omit strategy objects and the original training data.
        name = type(self).__name__
        if not self.is_fitted_:
            return f"{name}(not fitted)"
        return f"{name}(n_selected={self.n_selected_}, stop_reason={self.stop_reason_!r})"

    def __setattr__(self, name, value):
        if name in self._result_fields and self.__dict__.get("is_fitted_"):
            raise AttributeError(f"{name} is a read-only fit result.")
        super().__setattr__(name, value)

    def __delattr__(self, name):
        if name in self._result_fields and self.is_fitted_:
            raise AttributeError(f"{name} is a read-only fit result.")
        super().__delattr__(name)

    def _initialize(self):
        budget_name = self._config_names[0]
        budget = validate_positive_int(getattr(self, budget_name), name=budget_name)
        setattr(self, budget_name, budget)
        for key in ("power_tol", *self._limits):
            setattr(self, key, validate_nonnegative_float(getattr(self, key), name=key))
        self._check_options()
        self.n_selected_ = self.n_selected_full_ = 0
        self.stop_reason_ = "not_fitted"
        self.is_fitted_ = False
        self._predict_wall_time_sec = None
        self._predict_n_points = None

    def _start(self):
        if self.is_fitted_:
            raise RuntimeError("Already fitted. Create a new solver for another fit.")
        return time.perf_counter()

    def _check_options(self):
        for key in ("retain_fit_state", *self._switches):
            if type(getattr(self, key)) is not bool:
                raise TypeError(f"{key} must be a bool.")
        if not isinstance(self.stopping_mode, str) or self.stopping_mode not in ("all", "any"):
            raise ValueError("stopping_mode must be 'all' or 'any'.")
        for key in ("point_selection_rule", "model_selection_rule"):
            rule = getattr(self, key)
            if not (
                isinstance(getattr(rule, "rule_name", None), str)
                and callable(getattr(rule, "select", None))
                and callable(getattr(rule, "to_dict", None))
            ):
                raise TypeError(f"{key} must provide rule_name, select and to_dict.")

    def _prepare_fit(self, kernel, preselected_indices):
        """Snapshot mutable options before calling external code. Numerical
        bounds are checked by the fitting layer on the actual values."""
        self._check_options()
        config = {name: getattr(self, name) for name in self._config_names}
        common = {
            name: getattr(self, name)
            for name in ("retain_fit_state", "power_tol", "stopping_mode", *self._limits)
        }
        point, model = self.point_selection_rule, self.model_selection_rule
        options = dict(
            **common,
            point_selection_rule=point,
            model_selection_rule=model,
            preselected_indices=preselected_indices,
            max_terms=config[self._config_names[0]],
        )
        config.update(
            common,
            kernel=kernel.to_dict(),
            point_selection=point.to_dict(),
            model_selection=model.to_dict(),
        )
        return _json_value(config), options

    def _publish(self, started, config, result, expansion, data, **attributes):
        # Nothing reaches the instance until assembly and metadata validation succeed.
        self.__dict__.update(
            **attributes,
            _fit_config=config,
            _data_summary=_json_value(data.to_dict()),
            _expansion=expansion,
            _retained_state=result.retained_state,
            history_=result.history,
            stop_reason_=result.stop_reason,
            retained_iteration_=result.retained_iteration,
            n_selected_=result.n_selected,
            n_selected_full_=result.n_terminal,
            _n_initial=result.n_initial,
            _initial_quality=result.initial_quality,
            _terminal_quality=result.terminal_quality,
            _retained_quality=result.retained_quality,
            _fit_time_sec=time.perf_counter() - started,
            is_fitted_=True,
        )

    def _require_fitted(self, method_name):
        if not self.is_fitted_:
            raise RuntimeError(f"{type(self).__name__}.{method_name} called before fit().")

    def _require_fit_state(self, attr_name):
        self._require_fitted(attr_name)
        if not getattr(self, "_fit_config", vars(self)).get("retain_fit_state", False):
            raise RuntimeError(f"{attr_name} requires retain_fit_state=True before fit().")
        if getattr(self, "_retained_state", None) is None:
            raise RuntimeError(
                f'{attr_name} unavailable in a compact file. Save the original with mode="full".'
            )

    @property
    def retained_state_(self):
        """Read-only numerical state of the retained prefix."""
        self._require_fit_state("retained_state_")
        state = self._retained_state
        # A separate header per access keeps shape and dtype edits local.
        # The immutable backing storage (including the basis) is shared.
        return replace(state)._freeze(state._n_initial)

    @property
    def fit_time_sec(self):
        self._require_fitted("fit_time_sec")
        return self._fit_time_sec

    @property
    def kernel_expansion_(self):
        """The retained model in original, unnormalized representers."""
        self._require_fitted("kernel_expansion_")
        if not hasattr(self, "_expansion"):
            self._expansion = self._legacy_expansion()
        return self._expansion

    def get_newton_expansion(self):
        """Extract the retained Newton factor without recomputing the Gram matrix."""
        state = self.retained_state_
        indices = state.selected_candidate_indices
        lower = np.tril(state.basis_values[indices, :])
        scales = getattr(self, "_selected_condition_scales", None)
        if scales is None:
            scales = np.ones(len(indices))
        basis = NewtonBasis(self.kernel_expansion_._terms, lower, scales)
        return NewtonExpansion(basis, state.newton_coefficients)

    def _predict(self, points):
        start = time.perf_counter()
        values = self.kernel_expansion_.eval(points)
        self._predict_wall_time_sec = time.perf_counter() - start
        self._predict_n_points = len(values)
        return values

    def predict_summary(self):
        """Describe only the latest successful prediction."""
        self._require_fitted("predict_summary")
        if getattr(self, "_predict_wall_time_sec", None) is None:
            raise RuntimeError("No prediction recorded. Call predict() before predict_summary().")
        return {
            "n_points": self._predict_n_points,
            self._size_key: int(self.n_selected_),
            "predict_wall_time_sec": self._predict_wall_time_sec,
        }

    def _quality_block(self, quality, **fields):
        from .greedy.model_fitting import meets_tolerances

        block = dict(**fields, quality=quality)
        options = {name: self._fit_config[name] for name in self._limits}
        if any(options.values()):
            block["meets_tolerance"] = meets_tolerances(
                quality, **options, stopping_mode=self._fit_config["stopping_mode"]
            )
        return block

    def result_summary(self):
        """Return a strict JSON-ready snapshot of the fit, including all steps."""
        self._require_fitted("result_summary")
        if not hasattr(self, "history_"):
            raise RuntimeError(
                'Compact pickle has no fit diagnostics. Save the original with mode="full".'
            )
        return _json_value(
            {
                "data": self._data_summary,
                "solver_type": type(self).__name__,
                "config": self._fit_config,
                "stop_reason": self.stop_reason_,
                "fit_time_sec": self.fit_time_sec,
                "initial_model": self._quality_block(
                    self._initial_quality, n_selected=self._n_initial
                ),
                "terminal_model": self._quality_block(
                    self._terminal_quality, n_selected=self.n_selected_full_
                ),
                "model": self._quality_block(self._retained_quality, **self._model_fields()),
                "training_history": self.history_.records_to_dicts(),
            }
        )

    def __getstate__(self):
        state = vars(self).copy()
        mode = state.pop("_pickle_mode", "default")
        if not self.is_fitted_ or mode == "full":
            return state
        for field in ("point_selection_rule", "model_selection_rule"):
            if field in state:
                state["_" + field + "_name"] = state[field].rule_name
        keys = (
            *self._compact_fields,
            *self._config_names,
            *self._limits,
            "is_fitted_",
            "retained_iteration_",
            "n_selected_",
            "n_selected_full_",
            "_expansion",
            "stop_reason_",
            "_fit_time_sec",
            "power_tol",
            "retain_fit_state",
            "stopping_mode",
            "_point_selection_rule_name",
            "_model_selection_rule_name",
        )
        return {key: state[key] for key in keys if key in state}

    def save(self, path, mode="default"):
        """Save a fitted solver. Full files can be very large and very slow to write and load."""
        self._require_fitted("save")
        if mode not in ("default", "full"):
            raise ValueError("mode must be 'default' or 'full'.")
        if mode == "full":
            if not hasattr(self, "history_"):
                raise RuntimeError("A compact file cannot restore the original full fit.")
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
        pending = NamedTemporaryFile(dir=target.parent, delete=False)
        temporary = Path(pending.name)
        try:
            with pending as stream:
                pickle.dump(view, stream, protocol=pickle.HIGHEST_PROTOCOL)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        """Read a trusted pickle. Never load a file from an untrusted source."""
        with Path(path).open("rb") as stream:
            solver = pickle.load(stream)
        if not isinstance(solver, cls):
            raise TypeError(f"Expected a saved {cls.__name__}.")
        return solver
