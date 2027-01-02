"""Greedy collocation of grouped linear functional conditions."""

from copy import deepcopy
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

from .._solver import _fit_once, _Solver
from ..expansion import KernelExpansion
from ..greedy.fitting import fit_greedy_model
from ..kernel.generalized_kernels import Operator
from ..utils.validation import annotate_error
from .data import CollocationData, Group
from .evaluation import _divide_by_scales, diagonal, product, training_columns


def _selected_blocks(data, indices, coefficients):
    groups, vectors = [], []
    for a, b, group in zip(data.offsets, data.offsets[1:], data.groups):
        mask = (indices >= a) & (indices < b)
        if mask.any():
            rows = indices[mask] - a
            groups.append(Group(group.X[rows], group.L.restrict(rows).copy()))
            vectors.append(coefficients[mask])
    return tuple(groups), tuple(vectors)


@dataclass(eq=False, repr=False)
class GreKCollocator(_Solver):
    """Solve in the requested units and deliver coefficients in the original units."""

    max_functionals: int
    normalize_conditions: bool = field(default=False, kw_only=True)
    _budget = "max_functionals"

    @_fit_once
    def fit(self, X, L, y, *, names=None, preselected_indices=None, step_observer=None):
        started, config, options = self._prepare_fit(preselected_indices, step_observer)
        try:
            data = CollocationData(X, L, y, names)
            for group in data.groups:
                self.kernel.check_collocation_order(group.X, group.L)
            diag = diagonal(self.kernel, data.groups)
            targets = data.targets
            scales = None
            if config["normalize_conditions"]:
                if np.any(diag <= 0):
                    raise ValueError(
                        "Condition normalization requires a positive diagonal."
                    )
                scales = np.sqrt(diag)
                targets = _divide_by_scales(targets, scales, name="targets")
                diag.fill(1.0)
            elif np.any(diag < 0):
                raise ValueError("Kernel diagonal must be nonnegative.")
        except Exception as exc:
            annotate_error(exc, "Collocation input and diagonal, n_selected=0")
            raise
        column = training_columns(self.kernel, data.groups, data.offsets, scales)
        result = fit_greedy_model(
            targets=targets, diagonal=diag, column=column, **options
        )
        indices, c = result.selected_indices, result.coefficients
        if scales is not None:
            c = _divide_by_scales(
                c,
                scales[indices],
                indices=indices,
                name=(
                    f"coefficient scale restoration at iteration {result.retained_iteration}, "
                    f"n_selected={result.n_terminal}"
                ),
            )
        groups, vectors = _selected_blocks(data, indices, c)
        dim = groups[0].X.shape[1]
        overview = {
            "n_functionals": len(targets),
            "dimension": dim,
            "names": data.names,
            "offsets": data.offsets,
        }
        return self._publish(
            started,
            config,
            result,
            data,
            overview,
            _dimension=dim,
            _groups=groups,
            _offsets=data.offsets,
            _vectors=vectors,
            _selected_kernel_coefficients=c,
            _scales=scales if config["retain_fit_state"] else None,
        )

    @property
    def collocation_data_(self):
        self._require_state()
        return deepcopy(self._data)

    @property
    def selected_points_(self):
        self._require_fitted("selected_points_")
        points = np.empty((self.n_selected_, self._dimension))
        group_ids = np.searchsorted(self._offsets, self._selected_indices, side="right")
        points[np.argsort(group_ids, kind="stable")] = np.concatenate(
            [g.X for g in self._groups]
        )
        return points

    def predict(self, X):
        started = perf_counter()
        values = product(
            self.kernel, self._points(X), Operator(value=1), self._groups, self._vectors
        )
        return self._record_prediction(started, values)

    def evaluate(self, M, Z):
        points = self._points(Z)
        if not isinstance(M, Operator):
            raise TypeError("M must be an Operator.")
        return product(
            self.kernel, points, M._bind(*points.shape), self._groups, self._vectors
        )

    def get_kernel_expansion(self):
        self._require_fitted("get_kernel_expansion")
        return KernelExpansion._from_groups(self.kernel, self._groups, self._vectors)
