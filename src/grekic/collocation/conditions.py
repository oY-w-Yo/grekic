"""Training targets attached to bound linear observations."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import numpy as np

from ..kernel.functionals import (
    LinearCombinationFunctional,
    LinearFunctional,
    ObservationGroup,
    Observations,
    _bind_on_points,
)
from ..utils.duplicates import DuplicateGroup, _report, _row_maps
from ..utils.validation import (
    _ArrayView,
    _as_1d_finite_array,
    _as_finite_float_array,
    _immutable_copy,
    _is_integer,
    validate_index_range,
)


def _from_bound(cls, **fields):
    """Selection and unpickling both start with validated, bound parameters."""
    instance = object.__new__(cls)
    instance.__dict__.update(fields)
    instance._initialize(already_bound=True)
    return instance


def _comparison_terms(f: LinearCombinationFunctional):
    """Match the optional zeros omitted by each factory, independent of the other row."""
    if f._robin:
        return tuple(t for t in f.terms if np.asarray(t.coefficient).item() != 0)
    if f._elliptic and len(f.terms) == 2 and np.asarray(f.terms[1].coefficient).item() == 0:
        return f.terms[:1]
    return f.terms


def _same_bound_parameter(a: LinearFunctional, b: LinearFunctional) -> bool:
    """Compare same-point, single-row bindings conservatively, never summaries."""
    if type(a) is not type(b):
        return False
    if type(a) is LinearCombinationFunctional:
        left, right = _comparison_terms(a), _comparison_terms(b)
        return len(left) == len(right) and all(
            np.asarray(t.coefficient).item() == np.asarray(u.coefficient).item()
            and _same_bound_parameter(t.functional, u.functional)
            for t, u in zip(left, right)
        )
    # A subclass may carry additional parameters not compared by its parent.
    if a is b:
        return True
    if "__eq__" not in type(a).__dict__:
        return False
    try:
        same = a == b
    except (TypeError, ValueError, NotImplementedError):
        return False
    return isinstance(same, (bool, np.bool_)) and bool(same)


@dataclass(frozen=True)
class FunctionalConditions:
    """Conditions ``lambda_i(u) = targets[i]`` from one functional family.

    ``functional`` describes the family of linear functionals applied at
    ``collocation_points``.  Concrete functional objects validate any
    family-specific data, such as boundary normals, independently of this data
    container.
    """

    name: str
    collocation_points: np.ndarray = _ArrayView()
    targets: np.ndarray = _ArrayView()
    functional: LinearFunctional
    observation_group: ObservationGroup = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._initialize(already_bound=False)

    def _initialize(self, *, already_bound):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string.")
        construct = ObservationGroup._from_bound if already_bound else ObservationGroup
        group = construct(self.functional, self.collocation_points)
        collocation_points = group.collocation_points
        targets = _as_1d_finite_array(self.targets, name="targets")
        if len(collocation_points) == 0:
            raise ValueError("FunctionalConditions must contain at least one collocation point.")
        if len(targets) != len(collocation_points):
            raise ValueError(
                "len(targets) must match len(collocation_points); "
                f"got {len(targets)} and {len(collocation_points)}."
            )

        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "collocation_points", collocation_points)
        object.__setattr__(self, "targets", _immutable_copy(targets))
        object.__setattr__(self, "functional", group.functional)
        object.__setattr__(self, "observation_group", group)

    def __getstate__(self):
        return {k: v for k, v in vars(self).items() if k != "observation_group"}

    def __setstate__(self, state):
        # Rebuild the bound group from the four fields in legacy pickles.
        self.__dict__.update(state)
        self._initialize(already_bound=True)

    @property
    def n_conditions(self) -> int:
        return len(self.collocation_points)

    @property
    def dim(self) -> int:
        return int(self.collocation_points.shape[1])

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "n_conditions": self.n_conditions,
            "dim": self.dim,
            "functional": self.functional.to_dict(),
        }


def _is_nonnegative_index(index):
    return _is_integer(index) and index >= 0


@dataclass(frozen=True)
class CollocationCondition:
    """One fully resolved scalar condition ``functional(u) = target``."""

    global_index: int
    group_name: str
    local_index: int
    point: np.ndarray = _ArrayView()
    target: float
    functional: LinearFunctional

    def __post_init__(self) -> None:
        self._initialize(already_bound=False)

    def _initialize(self, *, already_bound):
        if not _is_nonnegative_index(self.global_index):
            raise ValueError("global_index must be a nonnegative integer.")
        if not _is_nonnegative_index(self.local_index):
            raise ValueError("local_index must be a nonnegative integer.")
        if not isinstance(self.group_name, str) or not self.group_name.strip():
            raise ValueError("group_name must be a non-empty string.")
        if not isinstance(self.functional, LinearFunctional):
            raise TypeError("functional must be a LinearFunctional.")

        point = _as_1d_finite_array(self.point, name="point")
        if point.size == 0:
            raise ValueError("point must have shape (d,) with d >= 1.")
        target = _as_finite_float_array(self.target, name="target")
        if target.ndim != 0:
            raise ValueError("target must be a real scalar.")
        object.__setattr__(self, "global_index", int(self.global_index))
        object.__setattr__(self, "local_index", int(self.local_index))

        object.__setattr__(self, "group_name", self.group_name.strip())
        object.__setattr__(self, "point", _immutable_copy(point))
        object.__setattr__(self, "target", float(target))
        functional = _bind_on_points(
            self.functional, self.point[None, :], already_bound=already_bound
        )
        object.__setattr__(self, "functional", functional)

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._initialize(already_bound=True)

    @property
    def dim(self) -> int:
        return int(self.point.shape[0])

    def to_dict(self) -> dict[str, Any]:
        return {
            "global_index": self.global_index,
            "group_name": self.group_name,
            "local_index": self.local_index,
            "dim": self.dim,
            "target": self.target,
            "functional": self.functional.to_dict(),
        }


@dataclass(frozen=True)
class CollocationData:
    """Validated collection of named functional conditions."""

    conditions: tuple[FunctionalConditions, ...]

    def __post_init__(self) -> None:
        conditions = tuple(self.conditions)
        if not conditions:
            raise ValueError("CollocationData requires at least one conditions group.")
        if not all(isinstance(item, FunctionalConditions) for item in conditions):
            raise TypeError("conditions must contain only FunctionalConditions objects.")

        names = [item.name for item in conditions]
        if len(set(names)) != len(names):
            raise ValueError("FunctionalConditions names must be unique.")

        dim = conditions[0].dim
        mismatched = [item.name for item in conditions if item.dim != dim]
        if mismatched:
            raise ValueError(
                "All FunctionalConditions must have the same spatial dimension; "
                f"groups with mismatched dimension: {mismatched}."
            )
        object.__setattr__(self, "conditions", conditions)

    def __reduce__(self):
        return type(self), (self.conditions,)

    @cached_property
    def observations(self) -> Observations:
        return Observations(tuple(g.observation_group for g in self.conditions))

    def duplicate_groups(self) -> tuple[DuplicateGroup, ...]:
        """Group reliably identical bound observations across all training groups."""
        seen = {}
        matches = []
        offset = 0
        for group in self.conditions:
            f = group.functional
            for i, point in enumerate(group.collocation_points):
                entries = seen.setdefault((tuple(point), type(f)), [])
                if entries:
                    current = f.restrict(np.array([i]))
                    for previous, j, rows in entries:
                        old = previous.restrict(np.array([j]))
                        if type(current) is type(f) and _same_bound_parameter(current, old):
                            rows.append(offset + i)
                            if len(rows) == 2:
                                matches.append(rows)
                            break
                    else:
                        entries.append((f, i, [offset + i]))
                else:
                    entries.append((f, i, [offset + i]))
            offset += group.n_conditions
        return _report(matches, self.targets)

    def validate_unique(self) -> None:
        """Explicitly reject duplicate observations, including across groups."""
        duplicates = self.duplicate_groups()
        if duplicates:
            i, j = duplicates[0].indices[:2]
            a, b = self.condition(i), self.condition(j)
            raise ValueError(
                f"Duplicate observation in {b.group_name}[{b.local_index}] "
                f"and {a.group_name}[{a.local_index}]."
            )

    def deduplicate(self):
        """Return (data, kept global indices, original-to-clean indices)."""
        keep, inverse = _row_maps(self.n_conditions, self.duplicate_groups())
        if len(keep) == self.n_conditions:
            return self, keep, inverse
        groups = []
        offset = 0
        start = 0
        for group in self.conditions:
            end = offset + group.n_conditions
            stop = np.searchsorted(keep, end)
            local = keep[start:stop] - offset
            if len(local) == group.n_conditions:
                groups.append(group)
            elif len(local):
                groups.append(
                    _from_bound(
                        FunctionalConditions,
                        name=group.name,
                        collocation_points=group.collocation_points[local],
                        targets=group.targets[local],
                        functional=group.functional.restrict(local),
                    )
                )
            offset, start = end, stop
        return CollocationData(tuple(groups)), keep, inverse

    @property
    def n_conditions(self) -> int:
        return int(sum(item.n_conditions for item in self.conditions))

    @property
    def dim(self) -> int:
        return int(self.conditions[0].dim)

    @property
    def collocation_points(self) -> np.ndarray:
        return np.vstack([item.collocation_points for item in self.conditions])

    @property
    def targets(self) -> np.ndarray:
        return np.concatenate([item.targets for item in self.conditions])

    @property
    def condition_names(self) -> np.ndarray:
        return np.concatenate(
            [np.full(item.n_conditions, item.name, dtype=object) for item in self.conditions]
        )

    def condition(self, global_index: int) -> CollocationCondition:
        """Resolve one flattened index to a complete scalar condition."""
        index = validate_index_range(
            global_index,
            lo=0,
            hi=self.n_conditions,
            name="global_index",
        )
        offset = 0
        for item in self.conditions:
            next_offset = offset + item.n_conditions
            if index < next_offset:
                local_index = index - offset
                functional = item.functional.restrict(np.array([local_index], dtype=int))
                return _from_bound(
                    CollocationCondition,
                    global_index=index,
                    group_name=item.name,
                    local_index=local_index,
                    point=item.collocation_points[local_index],
                    target=item.targets[local_index],
                    functional=functional,
                )
            offset = next_offset
        raise RuntimeError("Unreachable CollocationData index mapping state.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_conditions": self.n_conditions,
            "n_groups": len(self.conditions),
            "dim": self.dim,
            "conditions": [item.to_dict() for item in self.conditions],
        }
