"""Common lifecycle and reporting for the two public solver front ends."""

from __future__ import annotations

import math
import pickle
import time
import warnings
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .expansion import NewtonBasis, NewtonExpansion
from .greedy.history import _residual_metrics
from .utils._json import json_summary
from .utils.validation import validate_nonnegative_float, validate_positive_int


def _verification_metrics(record, prefix, newton, representer, delta):
    discrepancy = _residual_metrics(delta)
    return {
        "recorded": {key: record[prefix + key] for key in ("residual_rmse", "residual_max")},
        "newton": _residual_metrics(newton),
        "representer": _residual_metrics(representer),
        "discrepancy_rmse": discrepancy["residual_rmse"],
        "discrepancy_max": discrepancy["residual_max"],
        "discrepancy_argmax": int(np.argmax(np.abs(delta))),
    }


def _stats(values, *, include_values=True):
    values = np.asarray(values, dtype=float)
    # Scaling the sample before sorting loses small central values. Only
    # scale the norm, and halve first only if the central sum overflows.
    lo, hi = (values.size - 1) // 2, values.size // 2
    ordered = np.partition(values, (lo, hi))
    a, b = float(ordered[lo]), float(ordered[hi])
    pair = a + b
    median = pair / 2 if math.isfinite(pair) else a / 2 + b / 2
    scale = np.max(np.abs(values))
    try:
        mean = math.fsum(values) / values.size
    except OverflowError:
        # A finite mean need not have a representable sum.
        mean = (math.fsum(values / scale) / values.size) * scale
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

    def _numeric_options(self):
        budget_name = self._config_names[0]
        values = {budget_name: validate_positive_int(getattr(self, budget_name), name=budget_name)}
        for key in ("power_tol", *self._limits):
            values[key] = validate_nonnegative_float(getattr(self, key), name=key)
        return values

    def _initialize(self):
        for key, value in self._numeric_options().items():
            setattr(self, key, value)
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
        """Snapshot the same effective values for fitting and reporting."""
        self._check_options()
        config = {name: getattr(self, name) for name in self._config_names}
        config.update(self._numeric_options())
        config.update(retain_fit_state=self.retain_fit_state, stopping_mode=self.stopping_mode)
        point, model = self.point_selection_rule, self.model_selection_rule
        options = dict(
            **{
                name: config[name]
                for name in ("retain_fit_state", "power_tol", "stopping_mode", *self._limits)
            },
            point_selection_rule=point,
            model_selection_rule=model,
            preselected_indices=preselected_indices,
            max_terms=config[self._config_names[0]],
        )
        config.update(
            kernel=kernel.to_dict(),
            point_selection=point.to_dict(),
            model_selection=model.to_dict(),
        )
        return deepcopy(config), options

    def _publish(self, started, config, result, expansion, data, **attributes):
        data_summary = deepcopy(data.to_dict())
        self.__dict__.update(
            **attributes,
            _fit_config=config,
            _data_summary=data_summary,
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

    def _retention_requested(self):
        if hasattr(self, "_fit_config"):
            return self._fit_config["retain_fit_state"]
        # Older compact archives have only the public switch.
        return getattr(self, "_retained_at_fit", getattr(self, "retain_fit_state", False))

    def _require_fit_state(self, attr_name):
        self._require_fitted(attr_name)
        if not self._retention_requested():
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
        return self._newton_for(self.retained_state_, self.kernel_expansion_._terms)

    def _newton_for(self, state, terms):
        indices = state.selected_candidate_indices
        lower = np.tril(state.basis_values[indices, :])
        scales = self._basis_scales(len(indices))
        basis = NewtonBasis(terms, lower, scales)
        return NewtonExpansion(basis, state.newton_coefficients)

    def _representer_for(self, state, step):
        if state.n_selected == self.n_selected_:
            return self.kernel_expansion_
        # A prefix solves its own triangular system. Truncating the final
        # coefficients would generally give a different function.
        terms = self.kernel_expansion_._terms
        k = state.n_selected
        try:
            coeff = state.representer_coefficients()
        except (FloatingPointError, ValueError) as exc:
            raise type(exc)(f"Iteration {step} back substitution: {exc}") from exc
        try:
            return self._prefix_expansion(terms, k, coeff)
        except FloatingPointError as exc:
            raise FloatingPointError(f"Iteration {step} original scale restoration: {exc}") from exc

    def verify_iteration(self, t: int):
        """Re-evaluate both expansions on training observations at retained step t.

        Requires retain_fit_state=True. The result is independent of the fit
        history and prediction cache. Residuals are signed, in original units.
        """
        self._require_fit_state("verify_iteration")
        state = self._retained_state.at_iteration(t)
        step = int(t)
        record = self.history_.records[step - 1].to_dict() if step else self._initial_quality
        targets, evaluate, scales = self._verification_inputs()
        if state.n_selected:
            expansion = self._representer_for(state, step)
            zr = evaluate(expansion)
            zn = evaluate(self._newton_for(state, expansion._terms))
        else:
            zr = zn = np.zeros_like(targets)
        with np.errstate(over="raise", invalid="raise"):
            # Subtract predictions directly. Subtracting residuals can hide
            # their difference when targets are much larger than both.
            rn, rr, delta = targets - zn, targets - zr, zn - zr
            prefix = "raw_" if scales is not None else ""
            report = dict(
                iteration=step,
                n_selected=state.n_selected,
                newton_residual=rn,
                representer_residual=rr,
                raw=_verification_metrics(record, prefix, rn, rr, delta),
            )
            if scales is not None:
                report["normalized"] = _verification_metrics(
                    record, "normalized_", rn / scales, rr / scales, delta / scales
                )
        return report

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

    def result_summary(self):
        """Return a strict JSON-ready snapshot of the fit, including all steps."""
        self._require_fitted("result_summary")
        if not hasattr(self, "history_"):
            raise RuntimeError(
                'Compact pickle has no fit diagnostics. Save the original with mode="full".'
            )
        if not hasattr(self, "_fit_config"):
            raise RuntimeError("Legacy model has no fit configuration snapshot for this summary.")
        return json_summary(
            {
                "data": self._data_summary,
                "solver_type": type(self).__name__,
                "config": self._fit_config,
                "stop_reason": self.stop_reason_,
                "fit_time_sec": self.fit_time_sec,
                "initial_model": dict(n_selected=self._n_initial, quality=self._initial_quality),
                "terminal_model": dict(
                    n_selected=self.n_selected_full_, quality=self._terminal_quality
                ),
                "model": dict(**self._model_fields(), quality=self._retained_quality),
                "training_history": self.history_.records_to_dicts(),
            }
        )

    def __getstate__(self):
        state = vars(self).copy()
        mode = state.pop("_pickle_mode", "default")
        if not self.is_fitted_ or mode == "full":
            return state
        state["_retained_at_fit"] = self._retention_requested()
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
            "_retained_at_fit",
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
