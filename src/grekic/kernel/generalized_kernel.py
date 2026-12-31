"""Directed functional pairs, pointwise diagonals and ordered block assembly."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..utils.validation import (
    _as_1d_finite_array,
    _as_valid_finite_point_matrix,
    _checked_result,
    validate_index_range,
    validate_positive_int,
)
from .differentiation import DerivativeUnavailableError
from .functional_registry import (
    FunctionalPairRegistry,
    _evaluate_partial_pair,
    create_default_functional_pair_registry,
)
from .functionals import (
    _BASIC,
    DirectionalDerivativeFunctional,
    LaplacianFunctional,
    LinearFunctional,
    ObservationGroup,
    Observations,
    PartialDerivativeFunctional,
    ValueFunctional,
    _bind_on_points,
    _collect_terms,
    _decompose,
    _terms,
)
from .kernels import Kernel, _product_rows
from .radial_kernels import _BUILTIN_RADIAL
from .weighted_kernel import MultiplicativelyWeightedKernel

_EXPANDABLE = (DirectionalDerivativeFunctional, LaplacianFunctional)
_ORDER = {
    ValueFunctional: 0,
    DirectionalDerivativeFunctional: 1,
    LaplacianFunctional: 2,
}


def _base(kernel, dimension=None):
    while type(kernel) is MultiplicativelyWeightedKernel:
        if dimension is not None and dimension != kernel.dimension:
            raise ValueError(
                f"Point dimension {dimension} must match weight dimension {kernel.dimension}."
            )
        kernel = kernel.base_kernel
    return kernel


def _order(f):
    if type(f) is PartialDerivativeFunctional:
        return sum(f.multi_index)
    return _ORDER.get(type(f))


def _label(f):
    return f"{f.name}{f.multi_index}" if type(f) is PartialDerivativeFunctional else f.name


def _check_total_order(base, left, right, diagonal):
    """Check only active local derivatives. Opaque functionals have no inferred order."""
    limit = base._max_total_order
    if limit is None:
        return
    a = left.orders()
    b = a if left is right else right.orders()
    if diagonal:
        active = (a >= 0) & (b >= 0)
        total = (a[active] + b[active]).max(initial=-1)
    else:
        i, j = a.max(initial=-1), b.max(initial=-1)
        if i < 0 or j < 0:
            return
        total = i + j
    if total > limit:
        raise ValueError(
            f"{type(base).__name__} supports total order up to {limit} "
            f"for independent pairs, got total order {total}."
        )


def _original(f, points):
    return tuple((np.broadcast_to(c, (len(points),)), term) for c, term in _terms(f))


def _standard(f, points):
    if type(f) not in _EXPANDABLE:
        return ((np.ones(len(points)), f),)
    op, _ = _decompose(f, points.shape)
    return tuple((weight, PartialDerivativeFunctional(index)) for index, weight in op.partials())


def _can_peel(kernel, a, b):
    return (
        type(kernel) is MultiplicativelyWeightedKernel and type(a) in _BASIC and type(b) in _BASIC
    )


def _missing(kernel, a, b, cause):
    return NotImplementedError(
        f"{type(kernel).__name__} cannot evaluate {_label(a)} × {_label(b)} "
        f"of orders {_order(a)}, {_order(b)}: {cause}"
    )


def _active_term(f, points):
    if type(f) is DirectionalDerivativeFunctional:
        return ((np.any(f.directions, axis=1), f),)
    return ((np.ones(len(points)), f),)


def _support_groups(f, points):
    """Split only when the necessary standard partials differ between sites."""
    if type(f) is DirectionalDerivativeFunctional:
        active = f.directions != 0
        if not np.all(active == active[:1]):
            _, groups = np.unique(active, axis=0, return_inverse=True)
            groups = groups.reshape(-1)
            return tuple((groups == i, f) for i in range(groups.max() + 1))
    return ((np.ones(len(points)), f),)


def _checked(value, shape):
    return _checked_result(value, shape, "Functional-pair evaluator")


def _group(value, name):
    if not isinstance(value, ObservationGroup):
        value = getattr(value, "observation_group", None)
    if not isinstance(value, ObservationGroup):
        raise TypeError(f"{name} must be FunctionalConditions or ObservationGroup.")
    return value


def _aligned_data(row_data, column_data):
    rows = Observations.from_data(row_data)
    cols = Observations.from_data(column_data)
    if rows.dim != cols.dim:
        raise ValueError(
            f"row_data and column_data must have the same dimension; got {rows.dim} and {cols.dim}."
        )
    return rows, cols


def _chunks(data, size):
    for g, pos in zip(data.groups, data.positions):
        if not len(pos):
            continue
        if len(pos) <= size:
            yield g, pos
        else:
            for start in range(0, len(pos), size):
                stop = min(start + size, len(pos))
                yield g.restrict(np.arange(start, stop)), pos[start:stop]


@dataclass(frozen=True)
class GeneralizedKernelEvaluator:
    """Apply ordered observations to either argument of a kernel.

    Matrix rows and columns follow observation order even when groups interleave.
    An explicitly supplied registry determines the available directed pairs.
    Only native formulas on built-in kernels may combine equivalent derivatives.
    """

    kernel: Kernel
    pair_registry: FunctionalPairRegistry = field(
        default_factory=create_default_functional_pair_registry
    )

    def __post_init__(self):
        if not isinstance(self.kernel, Kernel):
            raise TypeError("kernel must be a Kernel.")
        if not isinstance(self.pair_registry, FunctionalPairRegistry):
            raise TypeError("pair_registry must be a FunctionalPairRegistry.")

    def validate_observations(self, data, *, require_gram=True) -> None:
        """Check the single-side order bound when a symmetric Gram is required."""
        observations = Observations.from_data(data)
        base = _base(self.kernel, observations.dim)
        if not require_gram:
            # A supplied sum need not admit symmetric training. Check its actual queries.
            return
        limit = self.kernel.max_observation_order
        if limit is None or limit == np.inf:
            return

        required = []
        for group in observations.groups:
            op, _ = _decompose(group.functional, group.collocation_points.shape)
            order = int(op.orders().max(initial=-1))
            if order > limit:
                name = next(
                    type(f).__name__ for _, f in _terms(group.functional) if _order(f) == order
                )
                raise ValueError(
                    f"{type(base).__name__} supports point derivatives up to order {limit} "
                    f"for symmetric collocation. {name} requires order {order}."
                )
            # The base supplies the mathematical bound. For a weighted kernel
            # only the actual Leibniz terms determine which formulas are needed.
            if order > self.kernel._gram_partial_limit:
                required.append(PartialDerivativeFunctional(max(op.remaining_partials, key=sum)))

        # An explicit pair may implement higher legal orders than the default.
        for f in required:
            if (
                self.pair_registry.supports(f, f)
                and self.pair_registry.resolve(f, f) is _evaluate_partial_pair
            ):
                raise NotImplementedError(
                    f"{type(base).__name__} admits {type(f).__name__} of order {_order(f)}, "
                    "but its symmetric derivative evaluation is not implemented."
                )

    @staticmethod
    def _bind(f, X, name):
        if not isinstance(f, LinearFunctional):
            raise TypeError(f"{name} must be a LinearFunctional.")
        return _bind_on_points(f, X)

    def evaluate(self, row_functional, row_points, column_functional, column_points):
        """Evaluate one rectangular generalized kernel block."""
        X = _as_valid_finite_point_matrix(row_points, name="row_points")
        Y = (
            X
            if row_points is column_points
            else _as_valid_finite_point_matrix(column_points, name="column_points")
        )
        if X.shape[1] != Y.shape[1]:
            raise ValueError(
                "row_points and column_points must have the same dimension; "
                f"got {X.shape} and {Y.shape}."
            )
        a = self._bind(row_functional, X, "row_functional")
        if row_functional is column_functional and row_points is column_points:
            b = a
        else:
            b = self._bind(column_functional, Y, "column_functional")
        return self._evaluate_validated(a, X, b, Y)

    def evaluate_conditions(self, row_conditions, column_conditions):
        """Evaluate two bound groups without accessing targets."""
        row = _group(row_conditions, "row_conditions")
        col = _group(column_conditions, "column_conditions")
        if row.dim != col.dim:
            raise ValueError("row_points and column_points must have the same dimension.")
        return self._evaluate_validated(
            row.functional,
            row.collocation_points,
            col.functional,
            col.collocation_points,
        )

    def diagonal(self, functional, collocation_points):
        """Return the aligned self-pairing, including cross terms in combinations."""
        return self.cross_diagonal(functional, functional, collocation_points)

    def cross_diagonal(
        self, row_functional, column_functional, collocation_points, *, column_points=None
    ):
        """Return λᵢˣ μᵢʸ K(xᵢ, yᵢ), using yᵢ = xᵢ when column points are omitted."""
        points = _as_valid_finite_point_matrix(collocation_points, name="collocation_points")
        other = points
        if column_points is not None:
            other = _as_valid_finite_point_matrix(column_points, name="column_points")
            if other.shape != points.shape:
                raise ValueError("Both point sets must have the same length and dimension.")
        a = self._bind(row_functional, points, "row_functional")
        b = (
            a
            if row_functional is column_functional and points is other
            else self._bind(column_functional, other, "column_functional")
        )
        if points is other or np.array_equal(points, other):
            return self._evaluate_validated(a, points, b, points, diagonal=True)

        # An off-site neighbour cannot disable the same-site diagonal formula.
        same = np.all(points == other, axis=1)
        out = np.empty(len(points))
        if same.any():
            idx = np.flatnonzero(same)
            sites = points[idx]
            out[idx] = self._evaluate_validated(
                a.restrict(idx), sites, b.restrict(idx), sites, diagonal=True
            )
        for i in np.flatnonzero(~same):
            ix = np.array([i])
            out[i] = self._evaluate_validated(
                a.restrict(ix), points[ix], b.restrict(ix), other[ix]
            )[0, 0]
        return out

    def _evaluate_validated(
        self,
        row_functional,
        row_points,
        column_functional,
        column_points,
        *,
        diagonal=False,
    ):
        x, y = row_points, column_points
        base = _base(self.kernel, x.shape[1])
        shape = (len(x),) if diagonal else (len(x), len(y))
        if not len(x) or not len(y):
            return np.empty(shape)
        # A single point value or Laplacian already is in reduced form.
        simple = (ValueFunctional, LaplacianFunctional)
        if (
            type(row_functional) in simple
            and type(column_functional) in simple
            and (
                base._max_total_order is None
                or _order(row_functional) + _order(column_functional) <= base._max_total_order
            )
        ):
            return self._formula(self.kernel, row_functional, x, column_functional, y, diagonal)

        rows = _original(row_functional, x)
        same = row_functional is column_functional and x is y
        cols = rows if same else _original(column_functional, y)
        # The factory installs every built-in key and keys cannot be replaced.
        # Neither copying a callable nor adding an unrelated key changes provenance.
        native = (
            type(base) in _BUILTIN_RADIAL
            and type(self.pair_registry) is FunctionalPairRegistry
            and self.pair_registry._native_defaults
        )
        if native or base._max_total_order is not None:
            a, ext_a = _collect_terms(rows, x.shape)
            b, ext_b = (a, ext_a) if same else _collect_terms(cols, y.shape)
            _check_total_order(base, a, b, diagonal)
        if not native:
            return _checked(self._sum(self.kernel, rows, x, cols, y, diagonal), shape)

        # Only the built-in × built-in quadrant may be reduced. An opaque
        # neighbour must still see every original term on the opposite side.
        result = (
            self.kernel._eval_operators(x, y, a, b, diagonal=diagonal)
            if a and b
            else np.zeros(shape)
        )
        if ext_a:
            result = result + self._sum(self.kernel, ext_a, x, cols, y, diagonal)
        if ext_b:
            basic = tuple((c, f) for c, f in rows if type(f) in _BASIC)
            result = result + self._sum(self.kernel, basic, x, ext_b, y, diagonal)
        return _checked(result, shape)

    def _sum(self, kernel, left, x, right, y, diagonal, *, evaluate=None):
        """Mask each ordered pair. Aligned requests need only the intersection."""
        if evaluate is None:
            evaluate = self._formula
        out = np.zeros(len(x) if diagonal else (len(x), len(y)))
        for c, a in left:
            for d, b in right:
                if np.all(c) and np.all(d):
                    block = evaluate(kernel, a, x, b, y, diagonal)
                    out += (c if diagonal else c[:, None]) * block * d
                    continue
                if diagonal:
                    i = j = np.flatnonzero((c != 0) & (d != 0))
                else:
                    i, j = np.flatnonzero(c), np.flatnonzero(d)
                if i.size and j.size:
                    block = evaluate(kernel, a.restrict(i), x[i], b.restrict(j), y[j], diagonal)
                    if diagonal:
                        out[i] += c[i] * block * d[j]
                    else:
                        out[np.ix_(i, j)] += c[i, None] * block * d[j]
        return out

    def _formula(self, kernel, a, x, b, y, diagonal):
        """Resolve one ordered pair. A partial expansion never recurses."""
        weighted = _can_peel(kernel, a, b)
        # Factory adapters on a weighted custom kernel are the product rule
        # itself. No separate outer formulas exist. Skip empty directions
        # before requesting either side's derivatives, also on the diagonal.
        if (
            weighted
            and type(self.pair_registry) is FunctionalPairRegistry
            and self.pair_registry._native_defaults
            and type(_base(kernel)) not in _BUILTIN_RADIAL
        ):
            if (
                type(a) is DirectionalDerivativeFunctional
                or type(b) is DirectionalDerivativeFunctional
            ):
                return self._sum(
                    kernel,
                    _active_term(a, x),
                    x,
                    _active_term(b, y),
                    y,
                    diagonal,
                    evaluate=self._peel,
                )
            return self._peel(kernel, a, x, b, y, diagonal)

        try:
            return self._primitive(kernel, a, x, b, y, diagonal)
        except DerivativeUnavailableError:
            raise
        except NotImplementedError as missing:
            if type(a) not in _EXPANDABLE and type(b) not in _EXPANDABLE:
                if not weighted:
                    raise _missing(kernel, a, b, missing) from missing
                return self._peel(kernel, a, x, b, y, diagonal)

        if weighted:
            rows, cols = _support_groups(a, x), _support_groups(b, y)
            if len(rows) > 1 or len(cols) > 1:
                return self._sum(kernel, rows, x, cols, y, diagonal, evaluate=self._expand_or_peel)
        return self._expand_or_peel(kernel, a, x, b, y, diagonal)

    def _expand_or_peel(self, kernel, a, x, b, y, diagonal):
        try:
            return self._sum(
                kernel,
                _standard(a, x),
                x,
                _standard(b, y),
                y,
                diagonal,
                evaluate=self._direct_term,
            )
        except DerivativeUnavailableError:
            raise
        except NotImplementedError as missing:
            if not _can_peel(kernel, a, b):
                raise _missing(kernel, a, b, missing) from missing
        return self._peel(kernel, a, x, b, y, diagonal)

    def _peel(self, kernel, a, x, b, y, diagonal):
        u, v = kernel._jets(x, y)
        return self._sum(kernel.base_kernel, tuple(u.terms(a)), x, tuple(v.terms(b)), y, diagonal)

    def _direct_term(self, kernel, a, x, b, y, diagonal):
        """Identify the missing multi-index, even for an empty callback exception."""
        try:
            return self._primitive(kernel, a, x, b, y, diagonal)
        except DerivativeUnavailableError:
            raise
        except NotImplementedError as exc:
            raise NotImplementedError(f"missing {_label(a)} × {_label(b)}: {exc}") from exc

    def _primitive(self, kernel, a, X, b, Y, diagonal):
        registry = self.pair_registry
        if type(registry) is FunctionalPairRegistry:
            pair, diag = registry._lookup(a, b)
            if pair is None:
                pair = registry._resolve(a, b)
        else:
            pair = registry.resolve(a, b)
            diag = registry.resolve_diagonal(a, b) if diagonal else None
        if diagonal:
            if diag is not None:
                try:
                    return _checked(diag(kernel, a, b, X), (len(X),))
                except DerivativeUnavailableError:
                    raise
                except NotImplementedError:
                    pass
            if pair is _evaluate_partial_pair and kernel._stationary_diagonal:
                result = _evaluate_partial_pair(kernel, a, X, b, X, stationary_diagonal=True)
                return _checked(result, (len(X),))
            out = np.empty(len(X))
            for i in range(len(X)):
                ix = np.array([i])
                point = X[i : i + 1]
                out[i] = self._primitive(
                    kernel, a.restrict(ix), point, b.restrict(ix), point, False
                )[0, 0]
            return out
        result = pair(kernel, a, X, b, Y)
        return _checked(result, (len(X), len(Y)))

    def _block(self, row, col):
        values = self.evaluate_conditions(row, col)
        if type(self) is GeneralizedKernelEvaluator:
            return values  # Primitive pairs have already been checked.
        return _checked(values, (row.n_conditions, col.n_conditions))

    def assemble_matrix(self, row_data, column_data):
        """Return the full matrix, with groups scattered into observation order."""
        rows, cols = _aligned_data(row_data, column_data)
        out = np.empty((rows.n_conditions, cols.n_conditions))
        for row, i in zip(rows.groups, rows.positions):
            for col, j in zip(cols.groups, cols.positions):
                out[np.ix_(i, j)] = self._block(row, col)
        return out

    def assemble_diagonal(self, data):
        """Return all self-pairings, in global row order."""
        rows = Observations.from_data(data)
        out = np.empty(rows.n_conditions)
        for g, pos in zip(rows.groups, rows.positions):
            X = g.collocation_points
            out[pos] = self._evaluate_validated(g.functional, X, g.functional, X, diagonal=True)
        return out

    def assemble_column(self, data, global_condition_index):
        """Request only the chosen column from a square block system."""
        rows = Observations.from_data(data)
        index = validate_index_range(
            global_condition_index,
            lo=0,
            hi=rows.n_conditions,
            name="global_condition_index",
        )
        return self._column(rows, index)

    def _column(self, rows, index):
        """The caller has resolved the global index on this observation set."""
        for group, positions in zip(rows.groups, rows.positions):
            local = np.flatnonzero(positions == index)
            if local.size:
                col = group.restrict(local)
                break
        out = np.empty(rows.n_conditions)
        for row, pos in zip(rows.groups, rows.positions):
            out[pos] = self._block(row, col)[:, 0]
        return out

    def eval_prod(
        self,
        row_data,
        column_data,
        vector,
        *,
        row_chunk_size=None,
        column_chunk_size=None,
    ):
        """Multiply by a vector, optionally bounding both axes of each temporary block."""
        rows, cols = _aligned_data(row_data, column_data)
        v = _as_1d_finite_array(vector, name="vector")
        if len(v) != cols.n_conditions:
            raise ValueError(f"vector must have length {cols.n_conditions}, got {len(v)}.")
        if column_chunk_size is None:
            column_chunk_size = max(1, max(map(len, cols.positions)))
        else:
            column_chunk_size = validate_positive_int(column_chunk_size, name="column_chunk_size")
        if row_chunk_size is None:
            row_chunk_size = _product_rows(column_chunk_size)
        else:
            row_chunk_size = validate_positive_int(row_chunk_size, name="row_chunk_size")
        out = np.zeros(rows.n_conditions)
        for row, i in _chunks(rows, row_chunk_size):
            for col, j in _chunks(cols, column_chunk_size):
                out[i] += self._block(row, col) @ v[j]
        return out
