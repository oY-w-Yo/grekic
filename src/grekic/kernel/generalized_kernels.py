"""Numerical operators and ordered evaluation of one kernel block."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np

from ..utils.validation import (
    _as_1d_bool_array,
    _as_1d_integer_array,
    _as_finite_float_array,
    _checked_result,
)
from .differentiation import DerivativeUnavailableError, _axis, validate_multi_index


def _coefficient(value, name):
    a = _as_finite_float_array(value, name=name)
    if name == "gradient":
        if a.ndim not in (1, 2) or not a.shape[-1]:
            raise ValueError("gradient must have shape (d,) or (n, d).")
    elif a.ndim > 1:
        raise ValueError(f"{name} must be a scalar or have shape (n,).")
    return float(a) if not a.ndim else a


@dataclass(frozen=True, kw_only=True, eq=False)
class Operator:
    """Apply a linear combination of derivatives at the rows of X, shape (n,d).

    value and laplacian are scalars or (n,) coefficients. gradient is a
    direction (d,) or one unnormalized direction per row (n,d). partials
    maps length-d multi-indices to scalars or (n,) coefficients. Omitted
    components contribute zero. Supply numerical coefficients, evaluated
    beforehand, as derivatives act only on the unknown function.

    Use Operator(laplacian=1) for the specialized Laplacian formula.
    Explicit partials={(2,0): 1, (0,2): 1} request coordinate derivatives.
    """

    value: float | np.ndarray | None = None
    gradient: np.ndarray | None = None
    laplacian: float | np.ndarray | None = None
    partials: Mapping = field(default_factory=dict)

    def __post_init__(self):
        for name in ("value", "gradient", "laplacian"):
            data = getattr(self, name)
            if data is not None:
                object.__setattr__(self, name, _coefficient(data, name))
        if not isinstance(self.partials, Mapping):
            raise ValueError("partials must map multi-indices to coefficients.")  # noqa: TRY004
        terms = {
            validate_multi_index(a, name="partials"): _coefficient(w, "partials")
            for a, w in self.partials.items()
        }
        object.__setattr__(self, "partials", terms)

    def _bind(self, n, d):
        for name, a in (("value", self.value), ("laplacian", self.laplacian)):
            if isinstance(a, np.ndarray) and a.shape != (n,):
                raise ValueError(f"{name} must have shape ({n},), got {a.shape}.")
        if self.gradient is not None and self.gradient.shape not in ((d,), (n, d)):
            raise ValueError(f"gradient must have shape ({d},) or ({n}, {d}).")
        for alpha, a in self.partials.items():
            if len(alpha) != d:
                raise ValueError(f"partials index {alpha} must have length {d}.")
            if isinstance(a, np.ndarray) and a.shape != (n,):
                raise ValueError(f"partials[{alpha}] must have shape ({n},).")
        return self

    def copy(self):
        """Return a snapshot independent of the supplied coefficient arrays."""
        return deepcopy(self)

    @classmethod
    def _from_rows(cls, value=None, gradient=None, laplacian=None, partials=None):
        """Preserve already validated coefficients through indexing and dispatch."""
        result = object.__new__(cls)
        object.__setattr__(result, "value", value)
        object.__setattr__(result, "gradient", gradient)
        object.__setattr__(result, "laplacian", laplacian)
        object.__setattr__(result, "partials", {} if partials is None else partials)
        return result

    def restrict(self, indices):
        """Select rows with a slice, integer vector or mask, preserving constants."""

        if not isinstance(indices, slice):
            if np.asarray(indices).dtype == np.bool_:
                indices = _as_1d_bool_array(indices, name="indices")
            else:
                indices = _as_1d_integer_array(indices, name="indices")
                if np.any(indices < 0):
                    raise IndexError("indices must be non-negative.")

        def take(a, ndim=1):
            return a[indices] if isinstance(a, np.ndarray) and a.ndim == ndim else a

        return self._from_rows(
            take(self.value),
            take(self.gradient, 2),
            take(self.laplacian),
            {a: take(w) for a, w in self.partials.items()},
        )

    def _expanded(self, d):
        """Yield unmerged coordinate terms in the order of the expression."""
        if self.value is not None:
            yield (0,) * d, self.value
        if self.gradient is not None:
            for i in range(d):
                yield _axis(d, i), self.gradient[..., i]
        if self.laplacian is not None:
            for i in range(d):
                yield _axis(d, i, 2), self.laplacian
        yield from self.partials.items()

    def _merged(self, d):
        terms = {}
        for alpha, a in self._expanded(d):
            terms[alpha] = terms[alpha] + a if alpha in terms else a
        return {a: w for a, w in terms.items() if np.any(w)}

    def _orders(self, n, d):
        orders = np.full(n, -1, dtype=int)
        if not self.partials:
            if self.value is not None:
                orders[np.asarray(self.value) != 0] = 0
            if self.gradient is not None:
                orders[np.any(self.gradient, axis=-1)] = 1
            if self.laplacian is not None:
                orders[np.asarray(self.laplacian) != 0] = 2
            return orders
        for alpha, w in self._merged(d).items():
            order = sum(alpha)
            if order > np.iinfo(int).max // 2 and orders.dtype != object:
                orders = orders.astype(object)
            np.maximum(orders, order, out=orders, where=np.asarray(w) != 0)
        return orders

    def _components(self):
        for name in ("value", "gradient", "laplacian"):
            a = getattr(self, name)
            if a is not None and np.any(a):
                yield self._from_rows(**{name: a})
        if self.partials:
            yield self._from_rows(partials=self.partials)


def check_collocation_order(kernel, X, L):
    n, d = np.shape(X)
    L._bind(n, d)
    limit = kernel.max_collocation_order
    if limit is not None and np.isfinite(limit):
        orders = L._orders(n, d)
        failing = np.flatnonzero(orders > limit)
        if failing.size:
            i = failing[0]
            raise ValueError(
                f"{kernel.name} allows collocation order at most {limit}, "
                f"row {i} requests order {orders[i]}."
            )


def _active(w, n):
    if np.ndim(w) == 2:
        return np.flatnonzero(np.any(w, axis=1))
    return np.flatnonzero(w) if np.ndim(w) else np.arange(n) if w else np.array([], int)


def _component_rows(op, n):
    if op.gradient is not None:
        if op.gradient.ndim == 1:
            return np.arange(n)
        return _active(op.gradient, n)
    return _active(op.value if op.value is not None else op.laplacian, n)


def _direct(kernel, X, Y, left, right, out):
    i = _component_rows(left, len(X))
    j = _component_rows(right, len(Y))
    full = len(i) == len(X) and len(j) == len(Y)
    args = (
        (X, Y, left, right)
        if full
        else (X[i], Y[j], left.restrict(i), right.restrict(j))
    )
    try:
        raw = kernel.op_eval_direct(*args)
    except DerivativeUnavailableError:
        raise
    except NotImplementedError:
        return False
    block = _checked_result(raw, (len(i), len(j)), "op_eval_direct")
    with np.errstate(over="raise", invalid="raise"):
        if full:
            out += block
        else:
            out[np.ix_(i, j)] += block
    return True


def _expanded_pair(kernel, x, y, left, right, out):
    d = x.shape[1]
    for alpha, a in left._expanded(d):
        i = _active(a, len(x))
        if not len(i):
            continue
        for beta, b in right._expanded(d):
            j = _active(b, len(y))
            if not len(j):
                continue
            full = len(i) == len(x) and len(j) == len(y)
            X, Y = (x, y) if full else (x[i], y[j])
            (value,) = kernel._checked_partials(X, Y, [(alpha, beta)])
            with np.errstate(over="raise", invalid="raise"):
                term = (
                    np.broadcast_to(a, (len(x),))[i, None]
                    * value
                    * np.broadcast_to(b, (len(y),))[j]
                )
                if full:
                    out += term
                else:
                    out[np.ix_(i, j)] += term


def op_eval(kernel, X, Y, L, M):
    x, y = np.asarray(X, float), np.asarray(Y, float)
    left = L._bind(*x.shape)
    right = M._bind(*y.shape)
    out = np.zeros((len(x), len(y)))
    if out.size:
        for a in left._components():
            for b in right._components():
                if (
                    not a.partials
                    and not b.partials
                    and _direct(kernel, x, y, a, b, out)
                ):
                    continue
                _expanded_pair(kernel, x, y, a, b, out)
    return out


def op_cross_diagonal(kernel, X, Y, L, M):
    L._bind(*np.shape(X))
    M._bind(*np.shape(Y))
    result = np.empty(len(X))
    for i in range(len(X)):
        row = slice(i, i + 1)
        raw = kernel.op_eval(X[row], Y[row], L.restrict(row), M.restrict(row))
        result[i] = _checked_result(raw, (1, 1), "op_eval")[0, 0]
    return result


# Bound per-array memory even for formulas needing several temporary matrices.
_PRODUCT_ELEMENTS = 1024**2


def block_product(X, Y, c, evaluate):
    """Multiply in two-dimensional tiles, accumulating across column blocks."""
    n, m = len(X), len(Y)
    out = np.zeros(n)
    cols = min(_PRODUCT_ELEMENTS, max(1, m))
    rows = max(1, _PRODUCT_ELEMENTS // cols)
    for start in range(0, n, rows):
        i = slice(start, start + rows)
        for offset in range(0, m, cols):
            j = slice(offset, offset + cols)
            matrix = _checked_result(evaluate(i, j), (len(X[i]), len(Y[j])))
            with np.errstate(over="raise", invalid="raise"):
                out[i] += matrix @ c[j]
    return out
