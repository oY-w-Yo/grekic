"""Linear functionals and ordered, target-free observation groups."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from ..utils.validation import (
    _ArrayView,
    _as_1d_finite_array,
    _as_1d_integer_array,
    _as_valid_finite_point_matrix,
    _immutable_copy,
    _is_integer,
)
from .differentiation import _DifferentialOperator, validate_multi_index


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

    def bind(self, collocation_points: np.ndarray) -> LinearFunctional:
        """Validate this family and freeze any callable parameters on these rows."""
        self.validate_collocation_points(collocation_points)
        return self

    @abstractmethod
    def restrict(self, indices) -> LinearFunctional:
        """Return the already bound functional on the selected rows, in index order."""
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
        _as_valid_finite_point_matrix(collocation_points, name="collocation_points")

    def restrict(self, indices) -> ValueFunctional:
        _as_1d_integer_array(indices, name="indices")
        return self

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.name}


@dataclass(frozen=True, eq=False)
class DirectionalDerivativeFunctional(LinearFunctional):
    """Directional derivative functionals ``lambda_i(u) = d_i . grad u(x_i)``."""

    directions: np.ndarray = _ArrayView()

    def __post_init__(self) -> None:
        directions = _as_valid_finite_point_matrix(
            self.directions,
            name="directions",
        )
        if len(directions) == 0:
            raise ValueError("directions must contain at least one direction vector.")
        object.__setattr__(self, "directions", _immutable_copy(directions))

    def __setstate__(self, state):
        # A NumPy array restored from an old pickle may be writeable.
        self.__dict__.update(state)
        DirectionalDerivativeFunctional.__post_init__(self)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DirectionalDerivativeFunctional):
            return NotImplemented
        return self.directions.shape == other.directions.shape and np.array_equal(
            self.directions, other.directions
        )

    @property
    def name(self) -> str:
        return "directional_derivative"

    @property
    def n_directions(self) -> int:
        return len(self.directions)

    @property
    def dim(self) -> int:
        return int(self.directions.shape[1])

    def validate_collocation_points(self, collocation_points: np.ndarray) -> None:
        points = _as_valid_finite_point_matrix(collocation_points, name="collocation_points")
        self._check_shape(points)

    def _check_shape(self, points):
        if points.shape != self.directions.shape:
            raise ValueError(
                "DirectionalDerivativeFunctional collocation_points shape "
                f"{points.shape} must match directions shape {self.directions.shape}."
            )

    def restrict(self, indices) -> DirectionalDerivativeFunctional:
        idx = _as_1d_integer_array(indices, name="indices")
        if idx.size == 0:
            raise ValueError("indices must contain at least one index.")
        if np.any(idx < 0) or np.any(idx >= len(self.directions)):
            raise IndexError(f"indices must be in [0, {len(self.directions)}).")
        # Registry dispatch uses the concrete type, including in single-column slices.
        return replace(self, directions=self.directions[idx])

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
        _as_valid_finite_point_matrix(collocation_points, name="collocation_points")

    def restrict(self, indices) -> LaplacianFunctional:
        _as_1d_integer_array(indices, name="indices")
        return self

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.name}


@dataclass(frozen=True)
class PartialDerivativeFunctional(LinearFunctional):
    """The same multi-index derivative at each point in a group."""

    multi_index: tuple[int, ...]

    def __post_init__(self):
        object.__setattr__(self, "multi_index", validate_multi_index(self.multi_index))

    @property
    def name(self) -> str:
        return "partial_derivative"

    def validate_collocation_points(self, collocation_points: np.ndarray) -> None:
        X = _as_valid_finite_point_matrix(collocation_points, name="collocation_points")
        self._check_dimension(X)

    def _check_dimension(self, X):
        if len(self.multi_index) != X.shape[1]:
            raise ValueError(
                f"multi_index must have length {X.shape[1]}, got {len(self.multi_index)}."
            )

    def restrict(self, indices) -> PartialDerivativeFunctional:
        _as_1d_integer_array(indices, name="indices")
        return self

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.name, "multi_index": list(self.multi_index)}


Coefficient = float | np.ndarray | Callable[[np.ndarray], float | np.ndarray]


def _coefficient(value, name="coefficient"):
    if _is_integer(value) or isinstance(value, (float, np.floating)):
        scalar = float(value)
        if not np.isfinite(scalar):
            raise ValueError(f"{name} must be finite.")
        return scalar
    return _immutable_copy(_as_1d_finite_array(value, name=name))


@dataclass(frozen=True, eq=False)
class FunctionalTerm:
    """A pointwise coefficient multiplying a functional, without differentiating it."""

    coefficient: Coefficient = _ArrayView()
    functional: LinearFunctional

    def __post_init__(self) -> None:
        if not isinstance(self.functional, LinearFunctional):
            raise TypeError("FunctionalTerm functional must be a LinearFunctional.")
        if not callable(self.coefficient):
            object.__setattr__(self, "coefficient", _coefficient(self.coefficient))

    def __reduce__(self):
        return type(self), (self.coefficient, self.functional)

    def __eq__(self, other):
        if not isinstance(other, FunctionalTerm):
            return NotImplemented
        return (
            np.array_equal(self.coefficient, other.coefficient)
            and self.functional == other.functional
        )

    def bind(self, points: np.ndarray) -> FunctionalTerm:
        return self._bind(_as_valid_finite_point_matrix(points, name="collocation_points"))

    def _bind(self, points, *, already_bound=False):
        c = self.coefficient
        bound = _bind_on_points(self.functional, points, already_bound=already_bound)
        if callable(c):
            if already_bound:
                raise ValueError("A bound term must have a numeric coefficient.")
            c = _coefficient(c(points))
        if isinstance(c, np.ndarray) and len(c) != len(points):
            raise ValueError(f"coefficient must have shape ({len(points)},), got {c.shape}.")
        if bound is self.functional and not callable(self.coefficient):
            return self
        return FunctionalTerm(c, bound)

    def restrict(self, indices) -> FunctionalTerm:
        indices = _as_1d_integer_array(indices, name="indices")
        c = self.coefficient
        if isinstance(c, np.ndarray):
            if np.any(indices < 0) or np.any(indices >= len(c)):
                raise IndexError(f"indices must be in [0, {len(c)}).")
            c = c[indices]
        return FunctionalTerm(c, self.functional.restrict(indices))

    def to_dict(self) -> dict[str, Any]:
        c = self.coefficient
        if isinstance(c, np.ndarray):
            # A solver summary must not retain one Python float per training site.
            c = {
                "type": "pointwise",
                "count": len(c),
                "min": float(c.min()) if len(c) else None,
                "max": float(c.max()) if len(c) else None,
            }
        return {
            "coefficient": "callable" if callable(c) else c,
            "functional": self.functional.to_dict(),
        }


@dataclass(frozen=True)
class LinearCombinationFunctional(LinearFunctional):
    """A finite, possibly nested combination with scalar or pointwise coefficients."""

    terms: tuple[FunctionalTerm, ...]
    _elliptic: bool = field(default=False, kw_only=True, repr=False, compare=False)
    _robin: bool = field(default=False, kw_only=True, repr=False, compare=False)

    def __post_init__(self) -> None:
        terms = tuple(self.terms)
        if not terms:
            raise ValueError("LinearCombinationFunctional requires at least one term.")
        if not all(isinstance(t, FunctionalTerm) for t in terms):
            raise TypeError(
                "LinearCombinationFunctional terms must contain only FunctionalTerm objects."
            )
        object.__setattr__(self, "terms", terms)

    @property
    def name(self) -> str:
        return "linear_combination"

    def bind(self, collocation_points: np.ndarray) -> LinearCombinationFunctional:
        X = _as_valid_finite_point_matrix(collocation_points, name="collocation_points")
        return self._bind_terms(X)

    def _bind_terms(self, X, *, already_bound=False):
        terms = tuple(
            FunctionalTerm._bind(term, X, already_bound=already_bound)
            if type(term) is FunctionalTerm or already_bound
            else term.bind(X)
            for term in self.terms
        )
        if self._robin:
            zero = np.ones(len(X), dtype=bool)
            for term in terms:
                zero &= term.coefficient == 0
            if np.any(zero):
                row = int(np.flatnonzero(zero)[0])
                raise ValueError(f"At least one of alpha and beta must be nonzero at row {row}.")
        if all(a is b for a, b in zip(self.terms, terms)):
            return self
        return replace(self, terms=terms)

    def validate_collocation_points(self, collocation_points: np.ndarray) -> None:
        self.bind(collocation_points)

    def restrict(self, indices) -> LinearCombinationFunctional:
        idx = _as_1d_integer_array(indices, name="indices")
        return replace(self, terms=tuple(t.restrict(idx) for t in self.terms))

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.name, "terms": [term.to_dict() for term in self.terms]}


_BASIC = (
    ValueFunctional,
    DirectionalDerivativeFunctional,
    LaplacianFunctional,
    PartialDerivativeFunctional,
)


def _terms(f, scale=1.0):
    """Expand bound built-in combinations only. Preserve external concrete types."""
    if type(f) is LinearCombinationFunctional:
        for term in f.terms:
            weight = scale * term.coefficient
            if np.any(weight):
                yield from _terms(term.functional, weight)
    else:
        yield scale, f


def _decompose(functional, shape):
    """Separate known derivatives from opaque observations before dispatch."""
    return _collect_terms(_terms(functional), shape)


def _collect_terms(terms, shape):
    operator = _DifferentialOperator(shape)
    external = []
    for weight, f in terms:
        c = np.broadcast_to(weight, (shape[0],))
        if type(f) not in _BASIC:
            external.append((c, f))
            continue
        if type(f) is ValueFunctional:
            operator.add_partial((0,) * shape[1], c)
        elif type(f) is DirectionalDerivativeFunctional:
            operator.add_gradient(c[:, None] * f.directions)
        elif type(f) is LaplacianFunctional:
            operator.add_laplacian(c)
        else:
            operator.add_partial(f.multi_index, c)
    return operator.reduced(), tuple(external)


def second_order_elliptic_functional(
    diffusion: Coefficient,
    reaction: Coefficient = 0.0,
) -> LinearCombinationFunctional:
    """Return −diffusion(x) Δu(x) + reaction(x) u(x)."""
    if callable(diffusion):

        def negative(X):
            return -_coefficient(diffusion(X), "diffusion")
    else:
        negative = -_coefficient(diffusion, "diffusion")
    terms = [FunctionalTerm(negative, LaplacianFunctional())]
    c = reaction if callable(reaction) else _coefficient(reaction, "reaction")
    if not isinstance(c, float) or c != 0:
        terms.append(FunctionalTerm(c, ValueFunctional()))
    return LinearCombinationFunctional(tuple(terms), _elliptic=True)


def _validated_normals(normals) -> np.ndarray:
    arr = _as_valid_finite_point_matrix(normals, name="normals")
    if len(arr) == 0:
        raise ValueError("normals must contain at least one vector.")
    if np.any(np.all(arr == 0.0, axis=1)):
        raise ValueError("normals must be nonzero.")
    return arr


def neumann_functional(normals) -> DirectionalDerivativeFunctional:
    """Normal derivative with the given nonzero, unnormalized vectors."""
    return DirectionalDerivativeFunctional(_validated_normals(normals))


def robin_functional(
    normals,
    *,
    alpha: Coefficient = 1.0,
    beta: Coefficient = 1.0,
) -> LinearCombinationFunctional:
    """Return alpha(x) u(x) + beta(x) d_n u(x), with a nonzero pair on every row."""
    a = alpha if callable(alpha) else _coefficient(alpha, "alpha")
    b = beta if callable(beta) else _coefficient(beta, "beta")
    if isinstance(a, float) and isinstance(b, float) and a == b == 0:
        raise ValueError("At least one of alpha and beta must be nonzero.")
    derivative = neumann_functional(normals)
    # Even an inactive normal must match the sites at binding time.
    terms = (FunctionalTerm(b, derivative),)
    if not isinstance(a, float) or a != 0:
        terms = (FunctionalTerm(a, ValueFunctional()), *terms)
    return LinearCombinationFunctional(terms, _robin=True)


def _bind_on_points(functional, points, *, already_bound=False):
    """Apply just the family constraints on an already validated point matrix."""
    cls = type(functional)
    if cls is DirectionalDerivativeFunctional:
        functional._check_shape(points)
    elif cls is PartialDerivativeFunctional:
        functional._check_dimension(points)
    elif cls is LinearCombinationFunctional or (
        already_bound
        and cls.validate_collocation_points
        is LinearCombinationFunctional.validate_collocation_points
    ):
        # The inherited combination validator calls bind(), including on subclasses.
        return LinearCombinationFunctional._bind_terms(
            functional, points, already_bound=already_bound
        )
    elif cls not in (ValueFunctional, LaplacianFunctional):
        if not already_bound:
            return functional.bind(points)
        functional.validate_collocation_points(points)
    return functional


@dataclass(frozen=True, eq=False)
class ObservationGroup:
    """A family of observations bound to points, without targets."""

    functional: LinearFunctional
    collocation_points: np.ndarray = _ArrayView()

    def __post_init__(self) -> None:
        self._initialize(self.functional, self.collocation_points, already_bound=False)

    @classmethod
    def _from_bound(cls, functional, points):
        """Restore or take rows without recomputing parameters on a different batch."""
        group = object.__new__(cls)
        group._initialize(functional, points, already_bound=True)
        return group

    def _initialize(self, functional, points, *, already_bound):
        if not isinstance(functional, LinearFunctional):
            raise TypeError("functional must be a LinearFunctional.")
        points = _as_valid_finite_point_matrix(points, name="collocation_points")
        X = _immutable_copy(points)
        bound = _bind_on_points(functional, X, already_bound=already_bound)
        object.__setattr__(self, "collocation_points", X)
        object.__setattr__(self, "functional", bound)

    def __reduce__(self):
        return type(self)._from_bound, (self.functional, self.collocation_points)

    @property
    def n_conditions(self):
        return len(self.collocation_points)

    @property
    def dim(self):
        return self.collocation_points.shape[1]

    def restrict(self, indices):
        idx = _as_1d_integer_array(indices, name="indices")
        if np.any(idx < 0) or np.any(idx >= self.n_conditions):
            raise IndexError(f"indices must be in [0, {self.n_conditions}).")
        return ObservationGroup._from_bound(
            self.functional.restrict(idx), self.collocation_points[idx]
        )


class _PositionViews(_ArrayView):
    """Expose independent headers for every group in the index map."""

    def __get__(self, obj, owner=None):
        if obj is None:
            return None  # The dataclass constructor defaults to concatenation.
        positions = super().__get__(obj, owner)
        if isinstance(positions, tuple):
            return tuple(p.view() if isinstance(p, np.ndarray) else p for p in positions)
        return positions


@dataclass(frozen=True, eq=False)
class Observations:
    """Bound groups with optional local-to-global positions for interleaved rows.

    The default order concatenates groups. When given, positions must partition
    range(n_conditions) and preserve the correspondence to each group's points.
    """

    groups: tuple[ObservationGroup, ...]
    positions: tuple[np.ndarray, ...] | None = _PositionViews()

    def __post_init__(self):
        groups = tuple(self.groups)
        if not groups or not all(isinstance(g, ObservationGroup) for g in groups):
            raise ValueError("groups must be a nonempty sequence of ObservationGroup objects.")
        if any(g.dim != groups[0].dim for g in groups):
            raise ValueError("Observation groups must have the same dimension.")
        object.__setattr__(self, "groups", groups)
        if self.positions is None:
            ends = np.cumsum([g.n_conditions for g in groups])
            positions = tuple(np.arange(end - g.n_conditions, end) for end, g in zip(ends, groups))
        else:
            positions = tuple(_as_1d_integer_array(p, name="positions") for p in self.positions)
            if (
                len(positions) != len(groups)
                or any(len(p) != g.n_conditions for p, g in zip(positions, groups))
                or not np.array_equal(
                    np.sort(np.concatenate(positions)), np.arange(self.n_conditions)
                )
            ):
                raise ValueError("positions must partition the observation indices exactly once.")
        object.__setattr__(self, "positions", tuple(map(_immutable_copy, positions)))

    def __reduce__(self):
        return type(self), (self.groups, self.positions)

    @classmethod
    def from_data(cls, data) -> Observations:
        """Accept a bound group, ordered observations, or compatible training data."""
        if isinstance(data, cls):
            return data
        if isinstance(data, ObservationGroup):
            return cls((data,))
        bound = getattr(data, "observations", None)
        if isinstance(bound, cls):
            return bound
        raise TypeError("Expected Observations, ObservationGroup or CollocationData.")

    @property
    def dim(self) -> int:
        return self.groups[0].dim

    @property
    def n_conditions(self) -> int:
        return sum(g.n_conditions for g in self.groups)

    def restrict(self, indices) -> Observations:
        """Take arbitrary nonempty indices in order, preserving point-dependent metadata."""
        idx = _as_1d_integer_array(indices, name="indices")
        if not idx.size:
            raise ValueError("indices must contain at least one index.")
        if np.any(idx < 0) or np.any(idx >= self.n_conditions):
            raise IndexError(f"indices must be in [0, {self.n_conditions}).")
        groups, positions = [], []
        local = np.full(self.n_conditions, -1, dtype=int)
        for group, pos in zip(self.groups, self.positions):
            local[pos] = np.arange(len(pos))
            requested = local[idx]
            mask = requested >= 0
            if np.any(mask):
                groups.append(group.restrict(requested[mask]))
                positions.append(np.flatnonzero(mask))
            local[pos] = -1
        return Observations(tuple(groups), tuple(positions))
