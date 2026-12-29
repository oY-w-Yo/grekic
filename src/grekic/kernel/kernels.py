"""Kernel families and their differential evaluations.

The kernels in this module are immutable, pickleable, and use explicit
parameter semantics.  They intentionally do not implement a mutable
``set_params`` interface.
"""

from __future__ import annotations

import os
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import factorial
from typing import Any

import numpy as np

from ..utils.distances import (
    _check_metric,
    _direction_projection,
    _distance,
    _point_pair,
    _squared_distance,
)
from ..utils.validation import (
    _as_finite_float_array,
    _checked_result,
    as_valid_point_matrix,
    validate_nonnegative_float,
    validate_positive_int,
)
from .differentiation import (
    DerivativeCache,
    DifferentiableFunction,
    MultiIndex,
    validate_multi_index,
)


@dataclass(frozen=True, kw_only=True)
class Kernel(ABC):
    """Base protocol for rebuilt kernel objects."""

    is_spd: bool = False
    """Strict positive-definiteness guarantee on arbitrary distinct points."""

    def is_spd_on(self, points) -> bool:
        """Return whether strict positive definiteness is guaranteed on points.

        The base implementation represents a global kernel property.  Kernels
        whose strict positive definiteness depends on the supplied point set
        can override this method without changing ``is_spd``.
        """
        x = as_valid_point_matrix(points, name="points")
        return bool(self.is_spd and len(np.unique(x, axis=0)) == len(x))

    @property
    @abstractmethod
    def name(self) -> str:
        """Concise stable kernel name."""

    @abstractmethod
    def eval(self, X, Y) -> np.ndarray:
        """Evaluate the kernel matrix ``K(X, Y)``."""

    def eval_prod(self, X, Y, v) -> np.ndarray:
        """Evaluate ``K(X, Y) @ v``.

        Faster implementations can override this later.
        """
        return self.eval(X, Y) @ _as_finite_float_array(v, name="v")

    @abstractmethod
    def diagonal(self, X) -> np.ndarray:
        """Return the kernel diagonal for rows of ``X``."""

    def gradient_wrt_first(self, X, Y) -> np.ndarray:
        """Gradient w.r.t. rows of X.

        Kernels that do not implement differential evaluations raise
        ``NotImplementedError``.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement gradient_wrt_first().")

    def partial_derivative(self, X, Y, alpha, beta) -> np.ndarray:
        """Return the concrete mixed partial ``D_x^alpha D_y^beta K(X, Y)``.

        ``alpha`` and ``beta`` are multi-indices with one entry per spatial
        coordinate. Kernels can implement only the derivative orders supported
        by their smoothness and analytic representation.
        """
        x, y = _point_pair(X, Y)
        alpha, beta = _indices(alpha, beta, x.shape[1])
        if not any(alpha) and not any(beta):
            return self.eval(x, y)
        raise NotImplementedError(
            f"{type(self).__name__} does not implement partial_derivative(alpha={alpha}, beta={beta})."
        )

    def partial_derivatives(self, X, Y, requests):
        """Yield one mixed-partial block per ``(alpha, beta)`` request.

        Kernels whose analytic representation shares work across derivative
        orders can override this method to reuse distance and profile
        evaluations. The default implementation delegates each request to
        :meth:`partial_derivative`.
        """
        for alpha, beta in requests:
            yield self.partial_derivative(X, Y, alpha, beta)

    def gradient_wrt_second(self, X, Y) -> np.ndarray:
        """Gradient w.r.t. rows of Y."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement gradient_wrt_second()."
        )

    def laplacian_wrt_first(self, X, Y) -> np.ndarray:
        """Laplacian w.r.t. rows of X."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement laplacian_wrt_first()."
        )

    def laplacian_wrt_second(self, X, Y) -> np.ndarray:
        """Laplacian w.r.t. rows of Y."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement laplacian_wrt_second()."
        )

    def bilaplacian(self, X, Y) -> np.ndarray:
        """Return Δ_x Δ_y K(X, Y)."""
        raise NotImplementedError(f"{type(self).__name__} does not implement bilaplacian().")

    def directional_derivative_wrt_first(self, X, Y, directions_first) -> np.ndarray:
        """Return ``(d_i . grad_x) K(X_i, Y_j)``."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement directional_derivative_wrt_first()."
        )

    def directional_derivative_wrt_second(self, X, Y, directions_second) -> np.ndarray:
        """Return ``(d_j . grad_y) K(X_i, Y_j)``."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement directional_derivative_wrt_second()."
        )

    def directional_second_derivative(
        self,
        X,
        Y,
        directions_first,
        directions_second,
    ) -> np.ndarray:
        """Return ``(a_i . grad_x)(b_j . grad_y) K(X_i, Y_j)``."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement directional_second_derivative()."
        )

    def laplacian_directional_derivative(self, X, Y, directions_second) -> np.ndarray:
        """Return ``Delta_x (b_j . grad_y) K(X_i, Y_j)``."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement laplacian_directional_derivative()."
        )

    def directional_derivative_laplacian(self, X, Y, directions_first) -> np.ndarray:
        """Return ``(a_i . grad_x) Delta_y K(X_i, Y_j)``."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement directional_derivative_laplacian()."
        )

    def diagonal_laplacian_wrt_first(self, X) -> np.ndarray:
        """Return ``diag(Delta_x K(X, X))``."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement diagonal_laplacian_wrt_first()."
        )

    def diagonal_laplacian_wrt_second(self, X) -> np.ndarray:
        """Return ``diag(Delta_y K(X, X))``."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement diagonal_laplacian_wrt_second()."
        )

    def diagonal_bilaplacian(self, X) -> np.ndarray:
        """Return ``diag(Delta_x Delta_y K(X, X))``."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement diagonal_bilaplacian()."
        )

    def diagonal_directional_wrt_first(self, X, directions_first) -> np.ndarray:
        """Return ``diag((a_i . grad_x) K(X, X))``."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement diagonal_directional_wrt_first()."
        )

    def diagonal_directional_wrt_second(self, X, directions_second) -> np.ndarray:
        """Return ``diag((b_i . grad_y) K(X, X))``."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement diagonal_directional_wrt_second()."
        )

    def diagonal_directional_second(
        self,
        X,
        directions_first,
        directions_second,
    ) -> np.ndarray:
        """Return ``diag((a_i . grad_x)(b_j . grad_y) K(X, X))``."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement diagonal_directional_second()."
        )

    def diagonal_laplacian_directional(self, X, directions_second) -> np.ndarray:
        """Return ``diag(Delta_x (b_j . grad_y) K(X, X))``."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement diagonal_laplacian_directional()."
        )

    def diagonal_directional_laplacian(self, X, directions_first) -> np.ndarray:
        """Return ``diag((a_i . grad_x) Delta_y K(X, X))``."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement diagonal_directional_laplacian()."
        )

    @abstractmethod
    def get_params(self) -> dict[str, Any]:
        """Return concise machine-readable reconstruction parameters."""

    @abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """Return JSON-safe diagnostic metadata."""


class KernelDifferentiableFunction(DifferentiableFunction):
    """Expose a two-argument kernel on a flat ``2 * spatial_dimension`` space.

    The evaluation argument is ``(X, Y)``. A flat multi-index is split into
    the derivative orders for the first and second kernel arguments before the
    request is delegated to ``Kernel.partial_derivative``.
    """

    def __init__(self, kernel: Kernel, spatial_dimension: int) -> None:
        if not isinstance(kernel, Kernel):
            raise TypeError("kernel must be a Kernel.")
        spatial_dimension = validate_positive_int(
            spatial_dimension,
            name="spatial_dimension",
        )
        super().__init__(dimension=2 * spatial_dimension)
        self.kernel = kernel
        self.spatial_dimension = spatial_dimension

    def _evaluate_derivative(
        self,
        argument,
        multi_index: MultiIndex,
        cache: DerivativeCache,
    ):
        del cache
        if not isinstance(argument, (tuple, list)) or len(argument) != 2:
            raise TypeError("Kernel evaluation argument must be a pair (X, Y).")
        X = as_valid_point_matrix(argument[0], name="X")
        Y = as_valid_point_matrix(argument[1], name="Y")
        if X.shape[1] != self.spatial_dimension:
            raise ValueError(
                "X dimension must match spatial_dimension; "
                f"got {X.shape[1]} and {self.spatial_dimension}."
            )
        if Y.shape[1] != self.spatial_dimension:
            raise ValueError(
                "Y dimension must match spatial_dimension; "
                f"got {Y.shape[1]} and {self.spatial_dimension}."
            )

        split = self.spatial_dimension
        alpha = multi_index[:split]
        beta = multi_index[split:]
        return self.kernel.partial_derivative(X, Y, alpha, beta)


def _indices(alpha, beta, dimension):
    return (
        validate_multi_index(alpha, dimension=dimension, name="alpha"),
        validate_multi_index(beta, dimension=dimension, name="beta"),
    )


def _operator(points, order, directions=None):
    """Coefficients of a value, a directional derivative or a Laplacian."""
    if order == 1:
        direction = as_valid_point_matrix(directions, name="directions")
        if direction.shape != np.shape(points):
            raise ValueError(
                f"directions shape {direction.shape} must match points {np.shape(points)}."
            )
        return None, direction, None
    ones = np.ones(len(points))
    return (ones, None, None) if order == 0 else (None, None, ones)


class _OperatorMethods:
    """Named operations shared by radial and multiplicatively weighted kernels."""

    def _pair(self, X, Y, i, j, a=None, b=None, *, diagonal=False):
        x, y = _point_pair(X, Y)
        return self._eval_operators(x, y, _operator(x, i, a), _operator(y, j, b), diagonal=diagonal)

    def laplacian_wrt_first(self, X, Y):
        return self._pair(X, Y, 2, 0)

    def laplacian_wrt_second(self, X, Y):
        return self._pair(X, Y, 0, 2)

    def bilaplacian(self, X, Y):
        return self._pair(X, Y, 2, 2)

    def directional_derivative_wrt_first(self, X, Y, directions_first):
        return self._pair(X, Y, 1, 0, a=directions_first)

    def directional_derivative_wrt_second(self, X, Y, directions_second):
        return self._pair(X, Y, 0, 1, b=directions_second)

    def directional_second_derivative(self, X, Y, directions_first, directions_second):
        return self._pair(X, Y, 1, 1, directions_first, directions_second)

    def laplacian_directional_derivative(self, X, Y, directions_second):
        return self._pair(X, Y, 2, 1, b=directions_second)

    def directional_derivative_laplacian(self, X, Y, directions_first):
        return self._pair(X, Y, 1, 2, a=directions_first)

    def diagonal_laplacian_wrt_first(self, X):
        return self._pair(X, X, 2, 0, diagonal=True)

    def diagonal_laplacian_wrt_second(self, X):
        return self._pair(X, X, 0, 2, diagonal=True)

    def diagonal_bilaplacian(self, X):
        return self._pair(X, X, 2, 2, diagonal=True)

    def diagonal_directional_wrt_first(self, X, directions_first):
        return self._pair(X, X, 1, 0, a=directions_first, diagonal=True)

    def diagonal_directional_wrt_second(self, X, directions_second):
        return self._pair(X, X, 0, 1, b=directions_second, diagonal=True)

    def diagonal_directional_second(self, X, directions_first, directions_second):
        return self._pair(X, X, 1, 1, directions_first, directions_second, diagonal=True)

    def diagonal_laplacian_directional(self, X, directions_second):
        return self._pair(X, X, 2, 1, b=directions_second, diagonal=True)

    def diagonal_directional_laplacian(self, X, directions_first):
        return self._pair(X, X, 1, 2, a=directions_first, diagonal=True)


class _RadialBlock:
    """One ordered point block. F(n,k) = r**(2*k-n) phi^(k)(r²/2)."""

    def __init__(self, kernel, x, y, *, diagonal=False):
        _check_metric(kernel.distance_metric)
        self.x, self.y = x, y
        self.d = x.shape[1]
        self.diagonal = diagonal
        self.r = np.zeros(len(x)) if diagonal else _distance(x, y)
        self._make_factor = kernel._factor_function(self.r)
        self.factors = {}
        self.coordinates = {}

    def factor(self, n, k):
        key = (n, k)
        if key not in self.factors:
            self.factors[key] = self._make_factor(n, k)
        return self.factors[key]

    def _unit(self, z):
        # The factor for each directional monomial vanishes at coincidence.
        return np.divide(z, self.r, out=np.zeros_like(z), where=self.r != 0)

    def unit_coordinate(self, i):
        if i not in self.coordinates:
            self.coordinates[i] = self._unit(self.x[:, i, None] - self.y[:, i])
        return self.coordinates[i]

    def project(self, directions, *, second=False):
        if self.diagonal:
            return np.zeros_like(self.r)
        return self._unit(_direction_projection(self.x, self.y, directions, second=second))

    def apply(self, left, right):
        """Contract (a I + b·∇ + c Δ) on each side, without a stack of pair blocks."""
        a, b, c = left
        p, q, t = right
        f = self.factor
        d = self.d
        if not self.diagonal:
            a = a[:, None] if a is not None else None
            c = c[:, None] if c is not None else None
        out = np.zeros_like(self.r)
        if a is not None and p is not None:
            out += a * p * f(0, 0)
        if b is not None:
            u = self.project(b)
            if p is not None:
                out += p * u * f(1, 1)
        if q is not None:
            v = self.project(q, second=True)
            if a is not None:
                out -= a * v * f(1, 1)
        if b is not None and q is not None:
            dot = np.einsum("ij,ij->i", b, q) if self.diagonal else b @ q.T
            out -= dot * f(2, 1) + u * v * f(2, 2)
        if (a is not None and t is not None) or (p is not None and c is not None):
            lap = d * f(2, 1) + f(2, 2)
            if a is not None and t is not None:
                out += a * t * lap
            if p is not None and c is not None:
                out += c * p * lap
        if (b is not None and t is not None) or (q is not None and c is not None):
            grad_lap = (d + 2) * f(3, 2) + f(3, 3)
            if b is not None and t is not None:
                out += t * u * grad_lap
            if q is not None and c is not None:
                out -= c * v * grad_lap
        if c is not None and t is not None:
            out += c * t * (d * (d + 2) * f(4, 2) + 2 * (d + 2) * f(4, 3) + f(4, 4))
        return out

    def partial(self, alpha, beta):
        """Pair disjoint equal-coordinate derivatives in the radial chain rule."""
        counts = tuple(a + b for a, b in zip(alpha, beta))
        n = sum(counts)
        out = np.zeros_like(self.r)
        for pairs in product(*(range(v // 2 + 1) for v in counts)):
            term = self.factor(n, n - sum(pairs)).copy()
            for i, (v, j) in enumerate(zip(counts, pairs)):
                unpaired = v - 2 * j
                if j:
                    term *= factorial(v) // (factorial(unpaired) * 2**j * factorial(j))
                if unpaired:
                    term *= self.unit_coordinate(i) ** unpaired
            out += term
        return -out if sum(beta) % 2 else out


def _approximate_warning():
    warnings.warn(
        "Default radial finite differences may lose precision. "
        "Provide analytic profile derivatives for differential observations.",
        RuntimeWarning,
        stacklevel=3,
    )


@dataclass(frozen=True, kw_only=True)
class RBFKernel(_OperatorMethods, Kernel):
    """Radial profiles use Euclidean distances. Strict PD requires a declaration."""

    distance_metric: str = "euclidean"

    @abstractmethod
    def evaluate_distances(self, r) -> np.ndarray:
        """Evaluate the radial kernel profile ψ(r) at distances r."""

    def evaluate_distances_gradient(self, r):
        """Legacy numerical first derivative of the radial profile."""
        _approximate_warning()
        r = _as_finite_float_array(r, name="r")
        h = 1e-8 * np.maximum(r, 1.0)
        return (self.evaluate_distances(r + h) - self.evaluate_distances(r - h)) / (2 * h)

    def evaluate_distances_laplacian(self, r):
        """Legacy numerical second derivative of the radial profile."""
        _approximate_warning()
        r = _as_finite_float_array(r, name="r")
        h = 1e-8 * np.maximum(r, 1.0)
        return (
            self.evaluate_distances_gradient(r + h) - self.evaluate_distances_gradient(r - h)
        ) / (2 * h)

    def gradient_wrt_first(self, X, Y):
        x, y = _point_pair(X, Y)
        _check_metric(self.distance_metric)
        r = _distance(x, y)
        first = self.evaluate_distances_gradient(r)
        factor = np.divide(first, r, out=np.zeros_like(r), where=r != 0)
        return factor[:, :, None] * (x[:, None, :] - y[None, :, :])

    def gradient_wrt_second(self, X, Y):
        return -self.gradient_wrt_first(X, Y)

    def laplacian_wrt_first(self, X, Y):
        x, y = _point_pair(X, Y)
        _check_metric(self.distance_metric)
        r = _distance(x, y)
        first = self.evaluate_distances_gradient(r)
        second = self.evaluate_distances_laplacian(r)
        ratio = np.divide(first, r, out=second.copy(), where=r != 0)
        return second + (x.shape[1] - 1) * ratio

    def laplacian_wrt_second(self, X, Y):
        return self.laplacian_wrt_first(X, Y)

    def _radial_derivatives(self, r_sq, *, max_order):
        """Compatibility hook for external kernels supplying analytic derivatives."""
        raise NotImplementedError(f"{type(self).__name__} has no analytic radial factors.")

    def _factor_function(self, r):
        def factor(n, k):
            if k == 0:
                return self.evaluate_distances(r)
            legacy = self._radial_derivatives(r * r, max_order=k)[k]
            old_power = max(0, 2 * k - 4)
            return legacy * r ** (2 * k - n - old_power)

        return factor

    def _eval_operators(self, X, Y, left, right, *, diagonal=False):
        x, y = _point_pair(X, Y)
        return _RadialBlock(self, x, y, diagonal=diagonal).apply(left, right)

    def eval(self, X, Y):
        _check_metric(self.distance_metric)
        r = _distance(*_point_pair(X, Y))
        return _checked_result(self.evaluate_distances(r), r.shape, "Radial profile")

    def eval_prod(self, X, Y, v, chunk_size=None) -> np.ndarray:
        """Evaluate ``K(X, Y) @ v`` with optional row-chunking.

        The Euclidean distance path avoids the naive
        ``(n, m, d)`` broadcast tensor, but ``eval_prod`` still materialises a
        kernel block with shape ``(n, m)`` before multiplying by ``v``.
        Row-chunking bounds that block to ``(chunk, m)``.

        ``chunk_size`` resolution (first match wins):
          1. Explicit ``chunk_size`` argument (when not ``None``).
          2. ``VKOGA_EVAL_PROD_CHUNK_SIZE`` environment variable.
          3. Auto-estimated from ``VKOGA_EVAL_PROD_MEMORY_MB``
             (default 64 MB), with GREKIC_EVAL_PROD_MEMORY_MB taking priority.
          4. No chunking when none of the above produces a value smaller
             than ``n``.
        """
        X_arr = as_valid_point_matrix(X, name="X")
        Y_arr = as_valid_point_matrix(Y, name="Y")
        v_arr = _as_finite_float_array(v, name="v").reshape(-1)

        m = Y_arr.shape[0]
        d = X_arr.shape[1]

        if d != Y_arr.shape[1]:
            raise ValueError(
                "X and Y must have the same feature dimension; "
                f"got X.shape={X_arr.shape} and Y.shape={Y_arr.shape}."
            )
        if m != v_arr.shape[0]:
            raise ValueError(
                f"v length must match Y.shape[0]; got len(v)={v_arr.shape[0]} and Y.shape[0]={m}."
            )

        _check_metric(self.distance_metric)
        if chunk_size is not None:
            chunk_size = validate_positive_int(chunk_size, name="chunk_size")
        return self._product(X_arr, Y_arr, v_arr, chunk_size)

    def _product(self, X_arr, Y_arr, v_arr, chunk_size=None):
        """Aligned finite inputs. Share validation across row blocks."""
        n, m = len(X_arr), len(Y_arr)
        if n == 0:
            return np.empty(0, dtype=float)

        # ---- resolve chunk_size ----
        if chunk_size is None:
            raw = os.environ.get("VKOGA_EVAL_PROD_CHUNK_SIZE", "").strip()
            if raw:
                chunk_size = int(raw)

        if chunk_size is None:
            raw_mem = (
                os.environ.get("GREKIC_EVAL_PROD_MEMORY_MB", "").strip()
                or os.environ.get("VKOGA_EVAL_PROD_MEMORY_MB", "").strip()
                or "64"
            )
            memory_mb = float(raw_mem)
            budget_bytes = int(memory_mb * 1024 * 1024 * 0.8)  # 80 % headroom
            # Peak intermediates inside eval() hold up to ~5 (chunk, m) float arrays.
            bytes_per_row = max(m * 8 * 5, 1)
            chunk_size = int(budget_bytes // bytes_per_row)

        chunk_size = max(1, chunk_size)

        def block(x):
            if type(self) in _BUILTIN_RADIAL:
                return self._eval_points(x, Y_arr)
            return _checked_result(self.eval(x, Y_arr), (len(x), m))

        if chunk_size >= n:
            return block(X_arr) @ v_arr

        out = np.empty(n, dtype=float)
        for start in range(0, n, chunk_size):
            part = slice(start, start + chunk_size)
            out[part] = block(X_arr[part]) @ v_arr
        return out

    def diagonal(self, X) -> np.ndarray:
        """Return ``K(X[i], X[i])`` for each row of ``X``.

        For radial kernels, every self-distance is zero, so the diagonal is the
        radial profile evaluated at ``r = 0`` and repeated once per input row.
        """
        X_arr = as_valid_point_matrix(X, name="X")
        _check_metric(self.distance_metric)
        values = self.evaluate_distances(np.zeros(1))
        if type(self) not in _BUILTIN_RADIAL:
            # A scalar also unambiguously represents the single evaluation at zero.
            values = _checked_result(np.atleast_1d(values), (1,), "Radial profile")
        value0 = values[0]
        return np.full(X_arr.shape[0], value0, dtype=float)


@dataclass(frozen=True, kw_only=True)
class _AnalyticRBF(RBFKernel):
    is_spd: bool = True
    gamma: float = 1.0

    def __post_init__(self):
        g = validate_nonnegative_float(self.gamma, name="gamma")
        object.__setattr__(self, "gamma", g)
        object.__setattr__(self, "is_spd", bool(self.is_spd and g > 0))

    def is_spd_on(self, points):
        _check_metric(self.distance_metric)
        if self.gamma == 0:
            return len(as_valid_point_matrix(points, name="points")) == 1
        return super().is_spd_on(points)

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.__post_init__()

    def _eval_operators(self, X, Y, left, right, *, diagonal=False):
        # Pure value combinations use the same scaled distance as eval().
        # For a constant base only value terms survive, including derivatives
        # of the weights after applying the product rule.
        if self.gamma and any(t is not None for t in (*left[1:], *right[1:])):
            return super()._eval_operators(X, Y, left, right, diagonal=diagonal)
        _check_metric(self.distance_metric)
        x, y = _point_pair(X, Y)
        a, b = left[0], right[0]
        if a is None or b is None:
            return np.zeros(len(x) if diagonal else (len(x), len(y)))
        if diagonal:
            return a * self.diagonal(x) * b
        return a[:, None] * self.eval(x, y) * b

    def gradient_wrt_first(self, X, Y):
        if self.gamma:
            return super().gradient_wrt_first(X, Y)
        _check_metric(self.distance_metric)
        x, y = _point_pair(X, Y)
        return np.zeros((len(x), len(y), x.shape[1]))

    def _radial_derivatives(self, r_sq, *, max_order):
        """Legacy tuple for extensions. Spatial derivatives use scaled factors."""
        _check_metric(self.distance_metric)
        r = np.sqrt(_as_finite_float_array(r_sq, name="r_sq"))
        f = self._factor_function(r)
        return tuple(f(min(2 * k, 4), k) for k in range(max_order + 1))

    def laplacian_wrt_first(self, X, Y):
        return self._pair(X, Y, 2, 0)

    def evaluate_distances_gradient(self, r):
        return self._factor_function(_as_finite_float_array(r, name="r"))(1, 1)

    def evaluate_distances_laplacian(self, r):
        f = self._factor_function(_as_finite_float_array(r, name="r"))
        return f(2, 1) + f(2, 2)

    def get_params(self):
        return {
            "kernel_type": self.name,
            "gamma": self.gamma,
            "distance_metric": self.distance_metric,
        }


_MIN_DIRECT_GAMMA = np.sqrt(np.finfo(float).tiny)
_MAX_DIRECT_GAMMA = np.sqrt(np.finfo(float).max)


@dataclass(frozen=True, kw_only=True)
class GaussianKernel(_AnalyticRBF):
    """Gaussian with direct coefficient gamma in exp(-gamma * r²)."""

    @property
    def name(self):
        return "gaussian"

    def eval(self, X, Y):
        _check_metric(self.distance_metric)
        return self._eval_points(*_point_pair(X, Y))

    def _eval_points(self, x, y):
        if self.gamma == 0:
            return np.ones((len(x), len(y)))
        with np.errstate(over="ignore", under="ignore"):
            # Squaring first is safe when binary64 range errors in r²
            # can only round the profile to 0 or 1. For extreme gamma,
            # scale the distance before squaring.
            if not _MIN_DIRECT_GAMMA <= self.gamma <= _MAX_DIRECT_GAMMA:
                exponent = _distance(x, y, scale=np.sqrt(self.gamma))
                np.square(exponent, out=exponent)
                np.negative(exponent, out=exponent)
            else:
                exponent = _squared_distance(x, y)
                exponent *= -self.gamma
            return np.exp(exponent, out=exponent)

    def evaluate_distances(self, r):
        r = _as_finite_float_array(r, name="r")
        with np.errstate(over="ignore", under="ignore"):
            return np.exp(-self.gamma * r * r)

    def _factor_function(self, r):
        g = self.gamma
        with np.errstate(over="ignore", under="ignore"):
            value = np.ones_like(r) if g == 0 else np.exp(-g * r * r)

        def factor(n, k):
            if k == 0:
                return value
            if g == 0:
                return np.zeros_like(r)
            # Multiply by the profile before powers of r to avoid inf * 0.
            block = value
            for _ in range(n - k):
                block = block * (-2 * g)
            for _ in range(2 * k - n):
                block = block * (-2 * g) * np.where(np.isfinite(r), r, 0.0)
            return block

        return factor

    def partial_derivative(self, X, Y, alpha, beta):
        return next(self.partial_derivatives(X, Y, [(alpha, beta)]))

    def partial_derivatives(self, X, Y, requests):
        """Retain high-order Hermite derivatives and cache only requested factors."""
        x, y = _point_pair(X, Y)
        phi = self.eval(x, y)
        root = np.sqrt(self.gamma)
        factors = {}
        for alpha, beta in requests:
            alpha, beta = _indices(alpha, beta, x.shape[1])
            block = phi.copy()
            if self.gamma == 0:
                if any(alpha) or any(beta):
                    block.fill(0.0)
                yield block
                continue
            for i, (a, b) in enumerate(zip(alpha, beta)):
                n = a + b
                if not n:
                    continue
                if (i, n) not in factors:
                    z = root * (x[:, i, None] - y[:, i])
                    coeff = np.zeros(n + 1)
                    coeff[n] = (-root) ** n
                    factors[i, n] = np.polynomial.hermite.hermval(z, coeff)
                block *= factors[i, n]
            yield -block if sum(beta) % 2 else block

    def to_dict(self) -> dict[str, Any]:
        return {
            "kernel_type": self.name,
            "name": self.name,
            "family": "rbf",
            "formula": "exp(-gamma * r^2)",
            "parameter_convention": "gamma is the coefficient in exp(-gamma * r^2)",
            "parameters": {
                "gamma": self.gamma,
                "distance_metric": self.distance_metric,
            },
        }


@lru_cache(maxsize=64)
def _matern_coefficients(numerator, n, k):
    """Polynomial numerator of a**(2k-n) Q_k(a), computed exactly.

    Use integer Laurent coefficients until after cancellation. For example
    Matérn 3/2 has Q₂(a)=1/a but the needed F₂₂ has numerator a.
    """
    poly = dict(enumerate(numerator))
    for _ in range(k):
        derived = {}
        for j, c in poly.items():
            derived[j - 2] = derived.get(j - 2, 0) + j * c
            derived[j - 1] = derived.get(j - 1, 0) - c
        poly = {j: c for j, c in derived.items() if c}
    shift = 2 * k - n
    if min(poly) + shift < 0:
        raise NotImplementedError(f"No finite Matérn factor for orders n={n}, k={k}.")
    return tuple(poly.get(j - shift, 0) for j in range(max(poly) + shift + 1))


_MATERN_TAIL = 700.0


def _matern_profile(a):
    # Avoid evaluating a polynomial at infinity. Beyond this cutoff even
    # a⁴ exp(-a) is smaller than the least binary64 subnormal.
    tail = a > _MATERN_TAIL
    correction = None
    if np.any(tail):
        a = np.minimum(a, 810.0)
        shift = np.where(tail, 100.0, 0.0)
        correction = np.exp(-shift)
        with np.errstate(under="ignore"):
            exponential = np.exp(shift - a)
    else:
        exponential = np.exp(-a)

    def evaluate(coefficients, divisor):
        polynomial = np.polynomial.polynomial.polyval(a, coefficients) / divisor
        with np.errstate(under="ignore"):
            result = polynomial * exponential
            if correction is not None:
                result *= correction
        return result

    return evaluate


@dataclass(frozen=True, kw_only=True)
class MaternKernel(RBFKernel):
    """Base for Matérn profiles, with gamma as inverse length scale."""

    gamma: float = 1.0

    def __post_init__(self):
        object.__setattr__(self, "gamma", validate_nonnegative_float(self.gamma, name="gamma"))

    @property
    def name(self):
        return "matern"


class _HalfIntegerMatern(_AnalyticRBF, MaternKernel):
    """Concrete families specify integer polynomial numerators and smoothness."""

    def eval(self, X, Y):
        _check_metric(self.distance_metric)
        return self._eval_points(*_point_pair(X, Y))

    def _eval_points(self, x, y):
        if self.gamma == 0:
            return np.ones((len(x), len(y)))
        a = _distance(x, y, scale=self.gamma)
        return _matern_profile(a)(self._polynomial, self._polynomial[0])

    def evaluate_distances(self, r):
        r = _as_finite_float_array(r, name="r")
        return self._factor_function(r)(0, 0)

    def _factor_function(self, r):
        g = self.gamma
        with np.errstate(over="ignore"):
            a = g * r if g else np.zeros_like(r)
        evaluate = _matern_profile(a)

        def factor(n, k):
            if not g:
                return np.zeros_like(r) if n else np.ones_like(r)
            if n > min(4, 2 * self._smoothness):
                method = "bilaplacian" if n == 4 else "mixed derivative"
                raise NotImplementedError(
                    f"{type(self).__name__} does not implement {method} of total order {n}."
                )
            coefficients = _matern_coefficients(self._polynomial, n, k)
            return evaluate(coefficients, self._polynomial[0]) * g**n

        return factor

    def partial_derivative(self, X, Y, alpha, beta):
        return next(self.partial_derivatives(X, Y, [(alpha, beta)]))

    def partial_derivatives(self, X, Y, requests):
        x, y = _point_pair(X, Y)
        _check_metric(self.distance_metric)
        block = None
        for alpha, beta in requests:
            alpha, beta = _indices(alpha, beta, x.shape[1])
            order = sum(alpha) + sum(beta)
            if self.gamma == 0:
                yield np.full((len(x), len(y)), float(order == 0))
                continue
            # Single-sided Hessian entries of Matérn 3/2 exist even though
            # second-order observations cannot be used on both sides.
            if max(sum(alpha), sum(beta)) > 2 or order > 2 * self._smoothness:
                raise NotImplementedError(
                    f"{type(self).__name__} does not implement partial_derivative"
                    f"(alpha={alpha}, beta={beta}) of total order {order}."
                )
            if block is None:
                block = _RadialBlock(self, x, y)
            if not order and np.isinf(block.r).any():
                # gamma * r may be finite even if r overflows.
                yield self.eval(x, y)
            else:
                yield block.partial(alpha, beta)

    def to_dict(self):
        return {
            "kernel_type": self.name,
            "name": self.name,
            "family": "matern",
            "formula": self._formula,
            "parameter_convention": "gamma = inverse length scale",
            "parameters": {
                "gamma": self.gamma,
                "distance_metric": self.distance_metric,
            },
        }


@dataclass(frozen=True, kw_only=True)
class Matern32Kernel(_HalfIntegerMatern):
    """Matérn 3/2 kernel."""

    _smoothness = 1
    _polynomial = (1, 1)
    _formula = "(1 + gamma * r) * exp(-gamma * r)"

    @property
    def name(self):
        return "matern32"


@dataclass(frozen=True, kw_only=True)
class Matern52Kernel(_HalfIntegerMatern):
    """Matérn 5/2 kernel."""

    _smoothness = 2
    _polynomial = (3, 3, 1)
    _formula = "(1 + gamma*r + (gamma*r)^2/3) * exp(-gamma*r)"

    @property
    def name(self):
        return "matern52"


@dataclass(frozen=True, kw_only=True)
class Matern72Kernel(_HalfIntegerMatern):
    """Matérn 7/2 kernel."""

    _smoothness = 3
    _polynomial = (15, 15, 6, 1)
    _formula = "(1 + gamma*r + 2*(gamma*r)^2/5 + (gamma*r)^3/15) * exp(-gamma*r)"

    @property
    def name(self):
        return "matern72"


@dataclass(frozen=True, kw_only=True)
class Matern92Kernel(_HalfIntegerMatern):
    """Matérn 9/2 kernel."""

    _smoothness = 4
    _polynomial = (105, 105, 45, 10, 1)
    _formula = (
        "(1 + gamma*r + 3*(gamma*r)^2/7 + 2*(gamma*r)^3/21 + (gamma*r)^4/105) * exp(-gamma*r)"
    )

    @property
    def name(self):
        return "matern92"


@dataclass(frozen=True, kw_only=True)
class PolynomialKernel(Kernel):
    """Polynomial kernel.

    ``K(x, y) = (offset + x dot y)^degree``
    """

    degree: int = 2
    offset: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "is_spd", False)
        object.__setattr__(self, "degree", validate_positive_int(self.degree, name="degree"))
        object.__setattr__(
            self,
            "offset",
            validate_nonnegative_float(self.offset, name="offset"),
        )

    @property
    def name(self) -> str:
        return "polynomial"

    def eval(self, X, Y) -> np.ndarray:
        """Evaluate the polynomial kernel matrix between rows of ``X`` and ``Y``."""
        X_arr = as_valid_point_matrix(X, name="X")
        Y_arr = as_valid_point_matrix(Y, name="Y")
        if X_arr.shape[1] != Y_arr.shape[1]:
            raise ValueError(
                "X and Y must have the same feature dimension; "
                f"got X.shape={X_arr.shape} and Y.shape={Y_arr.shape}."
            )
        return (self.offset + X_arr @ Y_arr.T) ** self.degree

    def diagonal(self, X) -> np.ndarray:
        """Return ``K(X[i], X[i])`` for each row of ``X``."""
        X_arr = as_valid_point_matrix(X, name="X")
        return (self.offset + np.sum(X_arr * X_arr, axis=1)) ** self.degree

    def get_params(self) -> dict[str, Any]:
        return {
            "kernel_type": self.name,
            "degree": self.degree,
            "offset": self.offset,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "kernel_type": self.name,
            "name": self.name,
            "family": "polynomial",
            "formula": "(offset + x dot y)^degree",
            "parameter_convention": "degree is a positive integer; "
            "offset is added before exponentiation",
            "parameters": {
                "degree": self.degree,
                "offset": self.offset,
            },
        }


_BUILTIN_RADIAL = (GaussianKernel, Matern32Kernel, Matern52Kernel, Matern72Kernel, Matern92Kernel)


def _training_columns(kernel, points):
    """Bind the fixed, validated point set for one interpolation fit.

    Only specialize concrete kernels. User kernels, including subclasses that
    override eval, and extreme scales keep the full pairwise evaluation path.
    """

    if type(kernel) not in _BUILTIN_RADIAL:

        def external(j):
            raw = kernel.eval(points, points[j : j + 1])
            return _checked_result(raw, (len(points), 1))[:, 0]

        return external

    _check_metric(kernel.distance_metric)

    def general(j):
        return kernel._eval_points(points, points[j : j + 1])[:, 0]

    if type(kernel) not in (GaussianKernel, Matern32Kernel):
        return general
    gamma = kernel.gamma
    # In this conservative binary64 range the smallest nonzero coordinate
    # difference is at least 2**-181. Squaring, summing over any array axis
    # and scaling stay in the normal range.
    limit = 2.0**128
    magnitude = np.abs(points)
    high = magnitude.max()
    if (
        not 1 / limit <= gamma <= limit
        or high > limit
        or ((magnitude != 0) & (magnitude < 1 / limit)).any()
    ):
        return general
    gaussian = type(kernel) is GaussianKernel

    # Keep the training layout. Even changing the stride of a two-term
    # reduction can alter the last bit, and hence a later near-tied pivot.
    delta = np.empty_like(points)
    d = points.shape[1]
    by_coordinate = len(points) >= 1024 and d in (2, 3) and points.flags.c_contiguous
    # gamma * ||x-y||² <= 4 * gamma * d * max(|X|)². With this margin
    # below -log(tiny) (~708), even roundoff cannot make exp subnormal.
    # Otherwise isolate underflow at the exponential as usual.
    normal_exp = gaussian and 4.0 * d * float(high) ** 2 * gamma < 512.0

    def column(j):
        if by_coordinate:
            for i in range(d):
                np.subtract(points[:, i], points[j, i], out=delta[:, i])
        else:
            np.subtract(points, points[j], out=delta)
        values = np.einsum("ij,ij->i", delta, delta)
        if gaussian:
            values *= -gamma
            if normal_exp:
                return np.exp(values, out=values)
            with np.errstate(under="ignore"):
                return np.exp(values, out=values)
        np.sqrt(values, out=values)
        values *= gamma
        # Branch on the computed radius, just as in the full profile.
        if values.max() > _MATERN_TAIL:
            return _matern_profile(values)(kernel._polynomial, 1)
        return (1 + values) * np.exp(-values)

    return column


def kernel_from_config(kernel_type: str, **params) -> Kernel:
    """Construct a kernel from a concise config dictionary."""
    key = str(kernel_type).strip().lower()
    if key == "gaussian":
        return GaussianKernel(**params)
    if key == "matern32":
        return Matern32Kernel(**params)
    if key == "matern52":
        return Matern52Kernel(**params)
    if key == "matern72":
        return Matern72Kernel(**params)
    if key == "matern92":
        return Matern92Kernel(**params)
    if key == "polynomial":
        return PolynomialKernel(**params)
    raise ValueError(
        f"Unsupported kernel_type '{kernel_type}'. "
        "Supported kernel types: gaussian, matern32, "
        "matern52, matern72, matern92, polynomial."
    )
