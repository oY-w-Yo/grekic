"""Data structures for generalized interpolation and collocation conditions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..utils.validation import (
    _as_1d_finite_array,
    _as_1d_integer_array,
    _as_valid_finite_point_matrix,
    validate_index_range,
)


class LinearFunctional(ABC):
    """Description of one family of linear functionals at collocation points.

    Functional objects own and validate family-specific metadata. Pairwise
    application to kernels is handled by ``GeneralizedKernelEvaluator``, which
    can dispatch on both the row and representer functional types.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Stable functional-family name used in summaries and dispatch."""
        ...

    @abstractmethod
    def validate_collocation_points(self, collocation_points: np.ndarray) -> None:
        """Validate metadata against the associated collocation points."""
        ...

    @abstractmethod
    def restrict(self, indices) -> LinearFunctional:
        """Restrict point-dependent metadata to selected point indices."""
        ...

    @abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """Return JSON-safe functional metadata."""
        ...


@dataclass(frozen=True)
class ValueFunctional(LinearFunctional):
    """Point-evaluation functionals ``lambda_x(u) = u(x)``."""

    @property
    def name(self) -> str:
        return "value"

    def validate_collocation_points(self, collocation_points: np.ndarray) -> None:
        points = np.asarray(collocation_points, dtype=float)
        if points.ndim != 2:
            raise ValueError(
                "ValueFunctional collocation_points must have shape (n, d)."
            )

    def restrict(self, indices) -> ValueFunctional:
        del indices
        return self

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.name}


@dataclass(frozen=True, eq=False)
class DirectionalDerivativeFunctional(LinearFunctional):
    """Directional derivative functionals ``lambda_i(u) = d_i . grad u(x_i)``."""

    directions: np.ndarray

    def __post_init__(self) -> None:
        directions = _as_valid_finite_point_matrix(
            self.directions,
            name="directions",
        )
        if len(directions) == 0:
            raise ValueError(
                "directions must contain at least one direction vector."
            )
        object.__setattr__(self, "directions", _immutable_copy(directions))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DirectionalDerivativeFunctional):
            return NotImplemented
        return (
            self.directions.shape == other.directions.shape
            and np.array_equal(self.directions, other.directions)
        )

    @property
    def name(self) -> str:
        return "directional_derivative"

    @property
    def n_directions(self) -> int:
        return int(len(self.directions))

    @property
    def dim(self) -> int:
        return int(self.directions.shape[1])

    def validate_collocation_points(self, collocation_points: np.ndarray) -> None:
        points = np.asarray(collocation_points, dtype=float)
        if points.ndim != 2:
            raise ValueError(
                "DirectionalDerivativeFunctional collocation_points must have shape (n, d)."
            )
        if points.shape != self.directions.shape:
            raise ValueError(
                "DirectionalDerivativeFunctional collocation_points shape "
                f"{points.shape} must match directions shape {self.directions.shape}."
            )

    def restrict(self, indices) -> DirectionalDerivativeFunctional:
        idx = _as_1d_integer_array(np.asarray(indices), name="indices")
        if idx.size == 0:
            raise ValueError("indices must contain at least one index.")
        if np.any(idx < 0) or np.any(idx >= len(self.directions)):
            raise IndexError(
                f"indices must be in [0, {len(self.directions)})."
            )
        return DirectionalDerivativeFunctional(self.directions[idx])

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.name,
            "n_directions": self.n_directions,
            "dim": self.dim,
        }


@dataclass(frozen=True)
class LaplacianFunctional(LinearFunctional):
    """Laplacian evaluation functionals ``lambda_x(u) = Delta u(x)``."""

    @property
    def name(self) -> str:
        return "laplacian"

    def validate_collocation_points(self, collocation_points: np.ndarray) -> None:
        points = np.asarray(collocation_points, dtype=float)
        if points.ndim != 2:
            raise ValueError(
                "LaplacianFunctional collocation_points must have shape (n, d)."
            )

    def restrict(self, indices) -> LaplacianFunctional:
        del indices
        return self

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.name}


@dataclass(frozen=True, eq=False)
class DirectionalDerivativeFunctional(LinearFunctional):
    """Directional derivative functionals ``lambda_i(u) = d_i . grad u(x_i)``."""

    directions: np.ndarray

    def __post_init__(self) -> None:
        directions = _as_valid_finite_point_matrix(
            self.directions,
            name="directions",
        )
        if len(directions) == 0:
            raise ValueError(
                "directions must contain at least one direction vector."
            )
        object.__setattr__(self, "directions", _immutable_copy(directions))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DirectionalDerivativeFunctional):
            return NotImplemented
        return (
            self.directions.shape == other.directions.shape
            and np.array_equal(self.directions, other.directions)
        )

    @property
    def name(self) -> str:
        return "directional_derivative"

    @property
    def n_directions(self) -> int:
        return int(len(self.directions))

    @property
    def dim(self) -> int:
        return int(self.directions.shape[1])

    def validate_collocation_points(self, collocation_points: np.ndarray) -> None:
        points = np.asarray(collocation_points, dtype=float)
        if points.ndim != 2:
            raise ValueError(
                "DirectionalDerivativeFunctional collocation_points must have shape (n, d)."
            )
        if points.shape != self.directions.shape:
            raise ValueError(
                "DirectionalDerivativeFunctional collocation_points shape "
                f"{points.shape} must match directions shape {self.directions.shape}."
            )

    def restrict(self, indices) -> DirectionalDerivativeFunctional:
        idx = _as_1d_integer_array(np.asarray(indices), name="indices")
        if idx.size == 0:
            raise ValueError("indices must contain at least one index.")
        if np.any(idx < 0) or np.any(idx >= len(self.directions)):
            raise IndexError(
                f"indices must be in [0, {len(self.directions)})."
            )
        return DirectionalDerivativeFunctional(self.directions[idx])

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.name,
            "n_directions": self.n_directions,
            "dim": self.dim,
        }


@dataclass(frozen=True)
class FunctionalTerm:
    """One scalar multiple of a linear functional."""

    coefficient: float
    functional: LinearFunctional

    def __post_init__(self) -> None:
        coefficient = float(self.coefficient)
        if not np.isfinite(coefficient):
            raise ValueError("FunctionalTerm coefficient must be finite.")
        if not isinstance(self.functional, LinearFunctional):
            raise TypeError("FunctionalTerm functional must be a LinearFunctional.")
        object.__setattr__(self, "coefficient", coefficient)

    def to_dict(self) -> dict[str, Any]:
        return {
            "coefficient": self.coefficient,
            "functional": self.functional.to_dict(),
        }


@dataclass(frozen=True)
class LinearCombinationFunctional(LinearFunctional):
    """Finite constant-coefficient linear combination of functionals."""

    terms: tuple[FunctionalTerm, ...]

    def __post_init__(self) -> None:
        terms = tuple(self.terms)
        if not terms:
            raise ValueError("LinearCombinationFunctional requires at least one term.")
        if not all(isinstance(term, FunctionalTerm) for term in terms):
            raise TypeError(
                "LinearCombinationFunctional terms must contain only "
                "FunctionalTerm objects."
            )
        object.__setattr__(self, "terms", terms)

    @property
    def name(self) -> str:
        return "linear_combination"

    def validate_collocation_points(self, collocation_points: np.ndarray) -> None:
        for term in self.terms:
            term.functional.validate_collocation_points(collocation_points)

    def restrict(
        self,
        indices,
    ) -> LinearCombinationFunctional:
        return LinearCombinationFunctional(tuple(
            FunctionalTerm(
                term.coefficient,
                term.functional.restrict(indices),
            )
            for term in self.terms
        ))

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.name,
            "terms": [term.to_dict() for term in self.terms],
        }


def second_order_elliptic_functional(
    diffusion: float,
    reaction: float = 0.0,
) -> LinearCombinationFunctional:
    """Return the functional ``-diffusion * Delta + reaction * I``."""
    diffusion = float(diffusion)
    reaction = float(reaction)
    if not np.isfinite(diffusion):
        raise ValueError("diffusion must be finite.")
    if not np.isfinite(reaction):
        raise ValueError("reaction must be finite.")

    terms = [FunctionalTerm(-diffusion, LaplacianFunctional())]
    if reaction != 0.0:
        terms.append(FunctionalTerm(reaction, ValueFunctional()))
    return LinearCombinationFunctional(tuple(terms))


def _validated_normals(normals) -> np.ndarray:
    arr = _as_valid_finite_point_matrix(normals, name="normals")
    if len(arr) == 0:
        raise ValueError("normals must contain at least one vector.")
    if np.any(np.all(arr == 0.0, axis=1)):
        raise ValueError("normals must be nonzero.")
    return arr


def neumann_functional(normals) -> DirectionalDerivativeFunctional:
    """Return the Neumann functional ``d_n u(x_i) = n_i . grad u(x_i)``.

    Normal vectors are validated as finite and nonzero and are preserved as
    supplied without implicit normalization.
    """
    return DirectionalDerivativeFunctional(_validated_normals(normals))


def robin_functional(
    normals,
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> LinearCombinationFunctional:
    """Return the constant-coefficient Robin functional ``alpha * u + beta * d_n u``."""
    alpha_val = float(alpha)
    beta_val = float(beta)
    if not np.isfinite(alpha_val):
        raise ValueError("alpha must be finite.")
    if not np.isfinite(beta_val):
        raise ValueError("beta must be finite.")
    if alpha_val == 0.0 and beta_val == 0.0:
        raise ValueError("At least one of alpha and beta must be nonzero.")

    validated_normals = _validated_normals(normals)
    terms: list[FunctionalTerm] = []
    if alpha_val != 0.0:
        terms.append(FunctionalTerm(alpha_val, ValueFunctional()))
    if beta_val != 0.0:
        terms.append(
            FunctionalTerm(beta_val, DirectionalDerivativeFunctional(validated_normals))
        )
    return LinearCombinationFunctional(tuple(terms))


def _immutable_copy(values: np.ndarray) -> np.ndarray:
    result = np.array(values, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class FunctionalConditions:
    """Conditions ``lambda_i(u) = targets[i]`` from one functional family.

    ``functional`` describes the family of linear functionals applied at
    ``collocation_points``.  Concrete functional objects validate any
    family-specific data, such as boundary normals, independently of this data
    container.
    """

    name: str
    collocation_points: np.ndarray
    targets: np.ndarray
    functional: LinearFunctional

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string.")
        if not isinstance(self.functional, LinearFunctional):
            raise TypeError("functional must be a LinearFunctional.")

        collocation_points = _as_valid_finite_point_matrix(
            self.collocation_points,
            name="collocation_points",
        )
        targets = _as_1d_finite_array(self.targets, name="targets")
        if len(collocation_points) == 0:
            raise ValueError(
                "FunctionalConditions must contain at least one collocation point."
            )
        if len(targets) != len(collocation_points):
            raise ValueError(
                "len(targets) must match len(collocation_points); "
                f"got {len(targets)} and {len(collocation_points)}."
            )

        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(
            self,
            "collocation_points",
            _immutable_copy(collocation_points),
        )
        object.__setattr__(self, "targets", _immutable_copy(targets))
        self.functional.validate_collocation_points(self.collocation_points)

    @property
    def n_conditions(self) -> int:
        return int(len(self.collocation_points))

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


@dataclass(frozen=True)
class CollocationCondition:
    """One fully resolved scalar condition ``functional(u) = target``."""

    global_index: int
    group_name: str
    local_index: int
    point: np.ndarray
    target: float
    functional: LinearFunctional

    def __post_init__(self) -> None:
        if type(self.global_index) is not int or self.global_index < 0:
            raise ValueError("global_index must be a nonnegative integer.")
        if type(self.local_index) is not int or self.local_index < 0:
            raise ValueError("local_index must be a nonnegative integer.")
        if not isinstance(self.group_name, str) or not self.group_name.strip():
            raise ValueError("group_name must be a non-empty string.")
        if not isinstance(self.functional, LinearFunctional):
            raise TypeError("functional must be a LinearFunctional.")

        point = np.asarray(self.point, dtype=float)
        if point.ndim != 1 or point.size == 0:
            raise ValueError("point must have shape (d,) with d >= 1.")
        if not np.all(np.isfinite(point)):
            raise ValueError("point must contain only finite values.")
        target = float(self.target)
        if not np.isfinite(target):
            raise ValueError("target must be finite.")

        object.__setattr__(self, "group_name", self.group_name.strip())
        object.__setattr__(self, "point", _immutable_copy(point))
        object.__setattr__(self, "target", target)
        self.functional.validate_collocation_points(self.point[None, :])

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
        return np.concatenate([
            np.full(item.n_conditions, item.name, dtype=object)
            for item in self.conditions
        ])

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
                functional = item.functional.restrict(
                    np.array([local_index], dtype=int)
                )
                return CollocationCondition(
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
