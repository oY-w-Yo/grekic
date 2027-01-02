"""Weighted kernels via the product rule on each argument separately."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from ..utils.validation import _checked_result
from .differentiation import _axis, _binomial, _sub_indices
from .generalized_kernels import Operator
from .kernels import Kernel, _BatchedPartials, _indices


class _WeightJet:
    """One weight on one set of points, local to the current evaluation."""

    def __init__(self, weight, points):
        self.weight = weight
        self.x = points
        self.n, self.d = points.shape
        self.cache = {}

    def derivative(self, alpha, active=True):
        """Fill only previously unrequested active rows of a derivative."""
        if alpha not in self.cache:
            self.cache[alpha] = np.zeros(self.n), np.zeros(self.n, bool)
        values, seen = self.cache[alpha]
        needed = active & ~seen
        if needed.any():
            points = self.x if needed.all() else self.x[needed]
            raw = self.weight(points, alpha)
            values[needed] = _checked_result(raw, (len(points),), f"weight {alpha}")
            seen[needed] = True
        return values

    def transform(self, op, active):
        """Compute T_w(L) without differentiating any supplied coefficient."""
        zero = (0,) * self.d
        value = np.zeros(self.n)
        gradient = np.zeros_like(self.x)
        laplacian = None
        partials = {}
        w = self.derivative(zero, active)
        if op.value is not None:
            value += op.value * w
        if op.gradient is not None:
            gradient += op.gradient * w[:, None]
        if op.laplacian is not None:
            laplacian = op.laplacian * w
        if op.gradient is not None or op.laplacian is not None:
            for i in range(self.d):
                b = 0.0 if op.gradient is None else op.gradient[..., i]
                c = 0.0 if op.laplacian is None else op.laplacian
                dw = self.derivative(_axis(self.d, i), active & ((b != 0) | (c != 0)))
                value += b * dw
                if laplacian is not None:
                    gradient[:, i] += 2 * c * dw
                    value += c * self.derivative(_axis(self.d, i, 2), active & (c != 0))

        for alpha, coefficient in op.partials.items():
            rows = active & (coefficient != 0)
            if not rows.any():
                continue
            for beta in _sub_indices(alpha):
                orders = tuple(a - b for a, b in zip(alpha, beta))
                term = (
                    coefficient * _binomial(alpha, beta) * self.derivative(orders, rows)
                )
                if beta == zero:
                    value += term
                elif sum(beta) == 1 and beta != alpha and beta not in op.partials:
                    gradient[:, beta.index(1)] += term
                else:
                    partials[beta] = partials.get(beta, 0.0) + term

        return Operator(
            value=value if value.any() else None,
            gradient=gradient if gradient.any() else None,
            laplacian=laplacian if laplacian is not None and laplacian.any() else None,
            partials={a: w for a, w in partials.items() if w.any()},
        )


def _active(op, shape):
    active = np.zeros(shape[0], bool)
    for _, coeff in op._expanded(shape[1]):
        active |= coeff != 0
    return active


@dataclass(frozen=True, kw_only=True)
class WeightedKernel(_BatchedPartials, Kernel):
    """K_w(x,y) = w(x) K(x,y) w(y).

    weight(X, alpha) returns a real vector (n,) with derivative alpha at
    each row of X. The all-zero multi-index requests the weight itself.
    Supply zeros for known zero derivatives and raise DerivativeUnavailableError
    with the missing order for unavailable derivatives.
    """

    base_kernel: Kernel
    weight: Callable
    is_spd: bool = field(default=False, init=False)

    def __post_init__(self):
        if not isinstance(self.base_kernel, Kernel):
            raise ValueError("base_kernel must be a Kernel.")  # noqa: TRY004
        if not callable(self.weight):
            raise ValueError("weight must be callable as weight(X, alpha).")  # noqa: TRY004

    @property
    def name(self):
        return "weighted"

    @property
    def max_collocation_order(self):
        if type(self) is WeightedKernel:
            return self.base_kernel.max_collocation_order
        return None

    def _value(self, x):
        return _checked_result(self.weight(x, (0,) * x.shape[1]), (len(x),), "weight")

    def is_spd_on(self, points):
        if type(self) is not WeightedKernel:
            return super().is_spd_on(points)
        return bool(
            self.base_kernel.is_spd_on(points)
            and np.all(self._value(np.asarray(points, float)))
        )

    def minimum_absolute_weight(self, points):
        """Return the smallest absolute weight of the given points."""
        return np.min(np.abs(self._value(np.asarray(points, float))))

    def eval(self, X, Y):
        x = np.asarray(X, float)
        return self._values(x, x if X is Y else np.asarray(Y, float), False, {})

    def diagonal(self, X):
        if type(self) is not WeightedKernel:
            return super().diagonal(X)
        x = np.asarray(X, float)
        return self._values(x, x, True, {})

    def _values(self, x, y, diagonal, cache):
        base = self.base_kernel
        if type(base) is WeightedKernel:
            values = base._values(x, y, diagonal, cache)
        elif diagonal:
            values = _checked_result(base.diagonal(x), (len(x),))
        else:
            values = base._checked_eval(x, y)
        left, right = self._jets(x, y, cache)
        zero = (0,) * x.shape[1]
        a = left.derivative(zero)
        b = a if left is right else right.derivative(zero)
        with np.errstate(over="raise", invalid="raise"):
            return (a if diagonal else a[:, None]) * values * b

    def op_eval(self, X, Y, L, M):
        """Return (n,m) with L at X[i] on argument one and M at Y[j] on two."""
        if type(self) is not WeightedKernel:
            return super().op_eval(X, Y, L, M)
        return self._apply(X, Y, L, M, False)

    def op_cross_diagonal(self, X, Y, L, M):
        """Return (n,) with L on X[i] and M on Y[i] for equal-length inputs."""
        if type(self) is not WeightedKernel:
            return super().op_cross_diagonal(X, Y, L, M)
        return self._apply(X, Y, L, M, True)

    def _jets(self, x, y, cache):
        # Nested weights can refer to the same callable, even if unhashable.
        def jet(points):
            key = id(self.weight), id(points)
            if key not in cache:
                cache[key] = _WeightJet(self.weight, points)
            return cache[key]

        return jet(x), jet(y)

    def _apply(self, X, Y, L, M, diagonal, cache=None):
        if cache is None:
            cache = {}
        x = np.asarray(X, float)
        y = x if X is Y else np.asarray(Y, float)
        L._bind(*x.shape)
        M._bind(*y.shape)
        rows, cols = _active(L, x.shape), _active(M, y.shape)
        if diagonal:
            rows = cols = rows & cols
        shape = (len(x),) if diagonal else (len(x), len(y))
        if not rows.any() or not cols.any():
            return np.zeros(shape)
        a, b = self._jets(x, y, cache)
        left = a.transform(L, rows)
        right = left if a is b and L is M else b.transform(M, cols)
        base = self.base_kernel
        if type(base) is WeightedKernel:
            return base._apply(x, y, left, right, diagonal, cache)
        method = base.op_cross_diagonal if diagonal else base.op_eval
        return _checked_result(method(x, y, left, right), shape, "base kernel")

    def _partial_blocks(self, X, Y, requests, cache=None, rows=None, cols=None):
        if cache is None:
            cache = {}
        x = np.asarray(X, float)
        y = x if X is Y else np.asarray(Y, float)
        jets = self._jets(x, y, cache)
        cls = type(self)
        changed = (
            cls.eval is not WeightedKernel.eval
            and cls.partial_derivative is _BatchedPartials.partial_derivative
            and cls.partial_derivatives is _BatchedPartials.partial_derivatives
        )
        if changed:
            for alpha, beta in requests:
                yield Kernel.partial_derivative(self, x, y, alpha, beta)
            return

        # A sparse sub-request still indexes the original points. Keep the
        # row IDs across nested weights and slice only at the base formula.
        shape = (
            len(x) if rows is None else len(rows),
            len(y) if cols is None else len(cols),
        )

        def terms(jet, alpha, indices):
            active = True
            if indices is not None:
                active = np.zeros(jet.n, bool)
                active[indices] = True
            for beta in _sub_indices(alpha):
                derivative = tuple(i - j for i, j in zip(alpha, beta))
                values = jet.derivative(derivative, active)
                if indices is not None:
                    values = values[indices]
                coefficient = _binomial(alpha, beta) * values
                if coefficient.any():
                    yield beta, coefficient

        def contributions():
            for a, b in requests:
                a, b = _indices(a, b, x.shape[1])
                left = tuple(terms(jets[0], a, rows))
                right = tuple(terms(jets[1], b, cols))
                yield [(alpha, beta, u, v) for alpha, u in left for beta, v in right]

        # Batch dense pairs in order so the base can reuse its geometry.
        # Sparse rows stay separate so missing formulas are never requested
        # at sites whose coefficient vanishes.
        def dense(u, v):
            return u.all() and v.all()

        groups = list(contributions())
        pairs = [(a, b) for group in groups for a, b, u, v in group if dense(u, v)]

        def evaluate(pairs, i, j):
            if type(self.base_kernel) is WeightedKernel:
                return self.base_kernel._partial_blocks(x, y, pairs, cache, i, j)
            return self.base_kernel._checked_partials(
                x if i is None else x[i], y if j is None else y[j], pairs
            )

        blocks = evaluate(pairs, rows, cols)
        for group in groups:
            result = np.zeros(shape)
            for alpha, beta, u, v in group:
                if dense(u, v):
                    block = next(blocks)
                    result += u[:, None] * block * v
                else:
                    i, j = np.flatnonzero(u), np.flatnonzero(v)
                    (block,) = evaluate(
                        [(alpha, beta)],
                        i if rows is None else rows[i],
                        j if cols is None else cols[j],
                    )
                    result[np.ix_(i, j)] += u[i, None] * block * v[j]
            yield _checked_result(result, shape, "Weighted partial")

    def get_params(self):
        return {"base_kernel": self.base_kernel, "weight": self.weight}

    def to_dict(self):
        return {
            "kernel_type": self.name,
            "base_kernel": self.base_kernel.to_dict(),
            "weight": getattr(self.weight, "__name__", type(self.weight).__name__),
        }
