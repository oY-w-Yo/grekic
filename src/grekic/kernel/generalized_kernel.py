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
    DirectionalDerivativeFunctional,
    LaplacianFunctional,
    LinearCombinationFunctional,
    LinearFunctional,
    ObservationGroup,
    Observations,
    PartialDerivativeFunctional,
    ValueFunctional,
    _bind_on_points,
)
from .kernels import (
    GaussianKernel,
    Kernel,
    Matern32Kernel,
    Matern52Kernel,
    Matern72Kernel,
    Matern92Kernel,
    PolynomialKernel,
    RBFKernel,
)
from .weighted_kernel import MultiplicativelyWeightedKernel

_DEFAULT = create_default_functional_pair_registry()
_MATERN = (Matern32Kernel, Matern52Kernel, Matern72Kernel, Matern92Kernel)
_ORDER = {
    ValueFunctional: 0,
    DirectionalDerivativeFunctional: 1,
    LaplacianFunctional: 2,
}


def _base(kernel):
    while type(kernel) is MultiplicativelyWeightedKernel:
        kernel = kernel.base_kernel
    return kernel


def _order(f):
    if type(f) is PartialDerivativeFunctional:
        return sum(f.multi_index)
    return _ORDER.get(type(f))


def _terms(f, scale=1.0):
    """Expand only the supplied combinations, keeping pointwise multipliers."""
    if isinstance(f, LinearCombinationFunctional):
        for term in f.terms:
            weight = scale * term.coefficient
            if np.any(weight):
                yield from _terms(term.functional, weight)
    else:
        yield scale, f


def _operator(terms, points):
    """Collect a I + b·grad + c Δ, leaving absent terms unspecified."""
    coeffs = [None, None, None]
    for weight, f in terms:
        order = _ORDER[type(f)]
        if order == 1:
            block = np.asarray(weight).reshape(-1, 1) * f.directions
        else:
            block = np.broadcast_to(weight, (len(points),))
        old = coeffs[order]
        coeffs[order] = block if old is None else old + block
    return tuple(coeffs)


def _checked(value, shape):
    return _checked_result(value, shape, "Functional-pair evaluator")


def _uses_implicit_differences(kernel, left, right):
    """Detect the old radial Laplacian fallback without running a trial evaluation."""
    base = _base(kernel)
    if not isinstance(base, RBFKernel) or {type(left), type(right)} != {
        LaplacianFunctional,
        ValueFunctional,
    }:
        return False
    cls = type(base)
    if cls.laplacian_wrt_first is not RBFKernel.laplacian_wrt_first:
        return False
    if (
        type(right) is LaplacianFunctional
        and cls.laplacian_wrt_second is not RBFKernel.laplacian_wrt_second
    ):
        return False
    return (
        cls.evaluate_distances_gradient is RBFKernel.evaluate_distances_gradient
        or cls.evaluate_distances_laplacian is RBFKernel.evaluate_distances_laplacian
    )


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
        """Check representer existence and, when needed, symmetric assembly."""
        base = _base(self.kernel)
        observations = Observations.from_data(data)
        maximum = base._smoothness if type(base) in _MATERN and base.gamma != 0 else None
        for group in observations.groups:
            for _, f in _terms(group.functional):
                order = _order(f)
                if maximum is not None and order is not None and order > maximum:
                    raise ValueError(
                        f"{type(base).__name__}(gamma={base.gamma}) supports point derivatives "
                        f"up to order {maximum} for symmetric collocation. "
                        f"{type(f).__name__} requires order {order}."
                    )
        if not require_gram:
            return
        # Known missing built-in implementations. Custom formulas are resolved
        # only for pairs actually requested by assembly.
        for group in observations.groups:
            for _, f in _terms(group.functional):
                order = _order(f)
                if (
                    not order
                    or not _DEFAULT.supports(f, f)
                    or not self.pair_registry.supports(f, f)
                ):
                    continue
                if self.pair_registry.resolve(f, f) is not _DEFAULT.resolve(f, f):
                    continue
                if type(base) is PolynomialKernel or (maximum is not None and order > 2):
                    raise NotImplementedError(
                        f"{type(base).__name__} admits {type(f).__name__} of order {order}, "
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

    def cross_diagonal(self, row_functional, column_functional, collocation_points):
        """Return λᵢˣ μᵢʸ K(xᵢ, xᵢ) without assembling an n-by-n block."""
        points = _as_valid_finite_point_matrix(collocation_points, name="collocation_points")
        a = self._bind(row_functional, points, "row_functional")
        b = (
            a
            if row_functional is column_functional
            else self._bind(column_functional, points, "column_functional")
        )
        return self._evaluate_validated(a, points, b, points, diagonal=True)

    def _can_fuse(self, left, right, diagonal):
        if type(self.pair_registry) is not FunctionalPairRegistry:
            return False
        if type(_base(self.kernel)) not in (*_MATERN, GaussianKernel):
            return False
        if type(self.kernel) is MultiplicativelyWeightedKernel and any(
            not np.all(c) for c, _ in (*left, *right)
        ):
            # Restrict before asking a weight for derivatives. A derivative
            # may be defined only at sites where its coefficient is nonzero.
            return False
        for _, a in left:
            for _, b in right:
                if type(a) not in _ORDER or type(b) not in _ORDER:
                    return False
                # A missing cross pair may be absent from every aligned row.
                # Let the masked path resolve only pairs with nonzero support.
                pair, diag = self.pair_registry._lookup(a, b)
                default, default_diag = _DEFAULT._lookup(a, b)
                if pair is None or pair is not default or (diagonal and diag is not default_diag):
                    return False
        return True

    def _evaluate_validated(
        self,
        row_functional,
        row_points,
        column_functional,
        column_points,
        *,
        diagonal=False,
    ):
        X, Y = row_points, column_points
        shape = (len(X),) if diagonal else (len(X), len(Y))
        if not len(X) or not len(Y):
            return np.empty(shape)
        if not isinstance(row_functional, LinearCombinationFunctional) and not isinstance(
            column_functional, LinearCombinationFunctional
        ):
            return self._primitive(row_functional, X, column_functional, Y, diagonal)
        left = tuple(_terms(row_functional))
        right = tuple(_terms(column_functional))
        if not left or not right:
            return np.zeros(shape)
        fused = getattr(self.kernel, "_eval_operators", None)
        if fused is not None and self._can_fuse(left, right, diagonal):
            try:
                result = fused(X, Y, _operator(left, X), _operator(right, Y), diagonal=diagonal)
            except DerivativeUnavailableError:
                raise
            except NotImplementedError:
                pass
            else:
                return _checked(result, shape)
        result = np.zeros(shape)
        for c, a in left:
            for d, b in right:
                if np.all(c) and np.all(d):
                    block = self._primitive(a, X, b, Y, diagonal)
                    row_factor = c if diagonal else np.asarray(c).reshape(-1, 1)
                    result += row_factor * block * d
                    continue
                # A variable coefficient can deactivate a direction on a
                # subset of rows. Restrict its parameters with the same mask,
                # just as one-row blocks do. No derivative of a zero term
                # should be requested merely because it shares a block.
                rc = np.broadcast_to(c, (len(X),))
                cc = np.broadcast_to(d, (len(Y),))
                if diagonal:
                    i = j = np.flatnonzero((rc != 0) & (cc != 0))
                else:
                    i, j = np.flatnonzero(rc), np.flatnonzero(cc)
                if i.size and j.size:
                    block = self._primitive(a.restrict(i), X[i], b.restrict(j), Y[j], diagonal)
                    if diagonal:
                        result[i] += rc[i] * block * cc[j]
                    else:
                        result[np.ix_(i, j)] += rc[i, None] * block * cc[j]
        return _checked(result, shape)

    def _primitive(self, a, X, b, Y, diagonal):
        registry = self.pair_registry
        if type(registry) is FunctionalPairRegistry:
            pair, diag = registry._lookup(a, b)
            if pair is None:
                pair = registry._resolve(a, b)  # raise the canonical missing-pair error
        else:
            pair = registry.resolve(a, b)
            diag = registry.resolve_diagonal(a, b) if diagonal else None
        builtin = pair is _DEFAULT._lookup(a, b)[0]
        if diagonal:
            if diag is not None:
                try:
                    return _checked(diag(self.kernel, a, b, X), (len(X),))
                except DerivativeUnavailableError:
                    raise
                except NotImplementedError:
                    pass
            if pair is _evaluate_partial_pair and type(self.kernel) in (
                *_MATERN,
                GaussianKernel,
            ):
                # Translation invariance makes each aligned partial constant.
                result = _evaluate_partial_pair(self.kernel, a, X, b, X, stationary_diagonal=True)
                return _checked(result, (len(X),))
            # A custom kernel need not be stationary. Restrict its row parameters
            # before applying the rectangular formula at each aligned point.
            out = np.empty(len(X))
            for i in range(len(X)):
                ix = np.array([i])
                point = X[i : i + 1]
                out[i] = self._primitive(a.restrict(ix), point, b.restrict(ix), point, False)[0, 0]
            return out
        if not builtin:
            return _checked(pair(self.kernel, a, X, b, Y), (len(X), len(Y)))
        if pair is not _evaluate_partial_pair:
            try:
                if _uses_implicit_differences(self.kernel, a, b):
                    # Some external radial kernels have analytic factors but no
                    # explicit one-sided Laplacian. Never use default differences.
                    result = self.kernel._eval_operators(
                        X, Y, _operator(((1.0, a),), X), _operator(((1.0, b),), Y)
                    )
                else:
                    result = pair(self.kernel, a, X, b, Y)
            except DerivativeUnavailableError:
                raise
            except NotImplementedError:
                pass
            else:
                return _checked(result, (len(X), len(Y)))
        try:
            result = _evaluate_partial_pair(self.kernel, a, X, b, Y)
        except DerivativeUnavailableError:
            raise
        except NotImplementedError as exc:
            raise NotImplementedError(
                f"{type(self.kernel).__name__} cannot evaluate {a.name} × {b.name} "
                f"of orders {_order(a)}, {_order(b)}: {exc}"
            ) from exc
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
            # At most 64 MiB per output block, matching the original solver.
            row_chunk_size = max(1, 64 * 1024**2 // (8 * column_chunk_size))
        else:
            row_chunk_size = validate_positive_int(row_chunk_size, name="row_chunk_size")
        out = np.zeros(rows.n_conditions)
        for row, i in _chunks(rows, row_chunk_size):
            for col, j in _chunks(cols, column_chunk_size):
                out[i] += self._block(row, col) @ v[j]
        return out
