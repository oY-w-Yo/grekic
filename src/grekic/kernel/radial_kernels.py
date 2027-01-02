"""Radial profiles, their analytic derivatives and point-set evaluation."""

from __future__ import annotations

import os
import warnings
from abc import abstractmethod
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import factorial
from typing import Any

import numpy as np

from ..utils.distances import (
    _by_coordinate,
    _direction_projection,
    _distance,
    _distance_tile_rows,
    _scaled_difference,
    _squared_distance,
    _squared_distance_to_point,
)
from ..utils.validation import (
    _checked_result,
    validate_nonnegative_float,
    validate_positive_int,
)
from .kernels import Kernel, _BatchedPartials, _indices


def _point_pair(X, Y):
    return np.asarray(X, float), np.asarray(Y, float)


class _RadialBlock:
    """One ordered point block. F(n,k) = r**(2*k-n) phi^(k)(r²/2)."""

    def __init__(self, kernel, x, y, *, diagonal=False):
        self.x, self.y = x, y
        self.kernel = kernel
        self.d = x.shape[1]
        self.diagonal = diagonal
        # Matérn uses gamma*r. Keep directions and radii in the same units
        # when r itself need not be representable.
        self.scale = 1.0
        if (
            isinstance(kernel, _HalfIntegerMatern)
            and 0 < kernel.gamma < 1
            and not _square_first(kernel.gamma * kernel.gamma)
        ):
            self.scale = kernel.gamma
        if not diagonal:
            self.r = (
                _distance(x, y, scale=self.scale)
                if self.scale != 1
                else _distance(x, y)
            )
        elif x is y:
            self.r = np.zeros(len(x))
        else:
            self.r = np.hypot.reduce(_scaled_difference(x, y, self.scale), axis=1)
        if self.scale != 1:
            self._make_factor = kernel._scaled_factors(self.r)
        else:
            self._make_factor = kernel._factor_function(self.r)
        self.factors = {}
        self.coordinates = {}
        self.hermite = {}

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
            a = self.x[:, i] if self.diagonal else self.x[:, i, None]
            self.coordinates[i] = self._unit(
                _scaled_difference(a, self.y[:, i], self.scale)
            )
        return self.coordinates[i]

    def project(self, directions, *, second=False):
        if self.scale != 1:
            out = np.zeros_like(self.r)
            for i in range(self.d):
                weight = (
                    directions[:, i]
                    if self.diagonal or second
                    else directions[:, i, None]
                )
                out += self.unit_coordinate(i) * weight
            return out
        if self.diagonal:
            if self.x is self.y:
                return np.zeros_like(self.r)
            return self._unit(np.einsum("ij,ij->i", self.x - self.y, directions))
        return self._unit(
            _direction_projection(self.x, self.y, directions, second=second)
        )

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
        bt = (
            b is not None
            and t is not None
            and (not self.diagonal or np.any((b != 0) & (t[:, None] != 0)))
        )
        cq = (
            q is not None
            and c is not None
            and (not self.diagonal or np.any((q != 0) & (c[:, None] != 0)))
        )
        if bt or cq:
            grad_lap = (d + 2) * f(3, 2) + f(3, 3)
            if bt:
                out += t * u * grad_lap
            if cq:
                out -= c * v * grad_lap
        if (
            c is not None
            and t is not None
            and (not self.diagonal or np.any((c != 0) & (t != 0)))
        ):
            out += c * t * (d * (d + 2) * f(4, 2) + 2 * (d + 2) * f(4, 3) + f(4, 4))
        return out

    def partial(self, alpha, beta):
        """Pair disjoint equal-coordinate derivatives in the radial chain rule."""
        counts = tuple(a + b for a, b in zip(alpha, beta))
        n = sum(counts)
        if isinstance(self.kernel, GaussianKernel) and n > 4:
            return self._hermite_partial(counts, sum(beta))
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

    def _hermite_partial(self, counts, second_order):
        root = np.sqrt(self.kernel.gamma)
        out = self.factor(0, 0).copy()
        for i, n in enumerate(counts):
            if not n:
                continue
            if (i, n) not in self.hermite:
                a = self.x[:, i] if self.diagonal else self.x[:, i, None]
                z = root * (a - self.y[:, i])
                coeff = np.zeros(n + 1)
                coeff[n] = (-root) ** n
                self.hermite[i, n] = np.polynomial.hermite.hermval(z, coeff)
            out *= self.hermite[i, n]
        return -out if second_order % 2 else out


def _approximate_warning():
    warnings.warn(
        "Default radial finite differences may lose precision. "
        "Provide analytic profile derivatives for operator evaluation.",
        RuntimeWarning,
        stacklevel=3,
    )


def _profile_difference(profile, r):
    r = np.asarray(r, float)
    h = 1e-8 * np.maximum(r, 1.0)
    upper = _checked_result(profile(r + h), r.shape, "Radial profile")
    lower = _checked_result(profile(r - h), r.shape, "Radial profile")
    return (upper - lower) / (2 * h)


@dataclass(frozen=True, kw_only=True)
class RBFKernel(Kernel):
    """Radial profiles use Euclidean distances. Strict PD requires a declaration."""

    @abstractmethod
    def evaluate_distances(self, r) -> np.ndarray:
        """Evaluate the radial kernel profile ψ(r) at distances r."""

    def evaluate_distances_gradient(self, r):
        """Legacy numerical first derivative of the radial profile."""
        _approximate_warning()
        return _profile_difference(self.evaluate_distances, r)

    def evaluate_distances_laplacian(self, r):
        """Legacy numerical second derivative of the radial profile."""
        _approximate_warning()
        return _profile_difference(self.evaluate_distances_gradient, r)

    def eval(self, X, Y):
        x, y = _point_pair(X, Y)
        if type(self) in _BUILTIN_RADIAL:
            return self._eval_points(x, y)
        r = _distance(x, y)
        return _checked_result(self.evaluate_distances(r), r.shape, "Radial profile")

    def _checked_eval(self, X, Y):
        if type(self).eval is RBFKernel.eval:
            return self.eval(X, Y)  # eval already validates an external radial profile.
        return super()._checked_eval(X, Y)

    def eval_prod(self, X, Y, v, chunk_size=None) -> np.ndarray:
        """Evaluate ``K(X, Y) @ v`` with optional row-chunking.

        The Euclidean distance path avoids the naive
        ``(n, m, d)`` broadcast tensor, but ``eval_prod`` still materialises a
        kernel block with shape ``(n, m)`` before multiplying by ``v``.
        Row-chunking bounds that block to ``(chunk, m)``.

        A single row needs no chunking. For multiple rows, the priority is:
          1. Explicit ``chunk_size`` argument (when not ``None``).
          2. ``VKOGA_EVAL_PROD_CHUNK_SIZE`` environment variable.
          3. One squared-distance tile, reduced if needed to fit the memory
             budget (``GREKIC_EVAL_PROD_MEMORY_MB``, then
             ``VKOGA_EVAL_PROD_MEMORY_MB``, default 64 MiB).
        """
        X_arr, Y_arr = _point_pair(X, Y)
        v_arr = np.asarray(v, float)
        if chunk_size is not None:
            chunk_size = validate_positive_int(chunk_size, name="chunk_size")
        return self._product(X_arr, Y_arr, v_arr, chunk_size)

    def _product(self, X_arr, Y_arr, v_arr, chunk_size=None):
        """Aligned finite inputs. Share validation across row blocks."""
        n, m = len(X_arr), len(Y_arr)
        if n == 0:
            return np.empty(0, dtype=float)

        # ---- resolve chunk_size ----
        if n == 1:
            chunk_size = 1
        elif chunk_size is None:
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
            chunk_size = min(_distance_tile_rows(m), budget_bytes // bytes_per_row)

        chunk_size = max(1, chunk_size)

        def block(x):
            if type(self) in _BUILTIN_RADIAL:
                return self._eval_points(x, Y_arr)
            return self._checked_eval(x, Y_arr)

        def multiply(x):
            matrix = block(x)
            with np.errstate(over="raise", invalid="raise"):
                return matrix @ v_arr

        if chunk_size >= n:
            return multiply(X_arr)

        out = np.empty(n, dtype=float)
        for start in range(0, n, chunk_size):
            part = slice(start, start + chunk_size)
            out[part] = multiply(X_arr[part])
        return out

    def diagonal(self, X) -> np.ndarray:
        """Return ``K(X[i], X[i])`` for each row of ``X``.

        A custom evaluation may no longer depend on distance alone.
        """
        if type(self) in _BUILTIN_RADIAL:
            return np.ones(len(X))
        return super().diagonal(X)


@dataclass(frozen=True, kw_only=True)
class _AnalyticRBF(_BatchedPartials, RBFKernel):
    is_spd: bool | None = None
    gamma: float = 1.0

    def __post_init__(self):
        g = validate_nonnegative_float(self.gamma, name="gamma")
        object.__setattr__(self, "gamma", g)
        # A subclass may have replaced the profile. Only the concrete
        # built-ins have a strict-PD guarantee without a user declaration.
        builtin = type(self) in _BUILTIN_RADIAL
        if self.is_spd is not None:
            Kernel.__post_init__(self)
        declared = builtin if self.is_spd is None else self.is_spd
        object.__setattr__(self, "is_spd", bool(declared and (not builtin or g > 0)))

    @property
    def max_collocation_order(self):
        if type(self) not in _BUILTIN_RADIAL:
            return None
        if not self.gamma or type(self) is GaussianKernel:
            return np.inf
        return self._smoothness

    def is_spd_on(self, points):
        if type(self) in _BUILTIN_RADIAL and self.gamma == 0:
            return len(points) == 1
        return super().is_spd_on(points)

    def __setstate__(self, state):
        state.pop("distance_metric", None)
        self.__dict__.update(state)
        self.__post_init__()

    def _training_columns(self, points):
        if type(self) in _BUILTIN_RADIAL:
            return _radial_columns(self, points)
        return super()._training_columns(points)

    def op_eval(self, X, Y, L, M):
        """Return (n,m) with L at X[i] on argument one and M at Y[j] on two."""
        if type(self) not in _BUILTIN_RADIAL:
            return super().op_eval(X, Y, L, M)
        with np.errstate(over="raise", invalid="raise"):
            return self._operators(X, Y, L, M, False)

    def op_cross_diagonal(self, X, Y, L, M):
        """Return (n,) with L on X[i] and M on Y[i] for equal-length inputs."""
        if type(self) not in _BUILTIN_RADIAL:
            return super().op_cross_diagonal(X, Y, L, M)
        with np.errstate(over="raise", invalid="raise"):
            return self._operators(X, Y, L, M, True)

    def _operators(self, X, Y, L, M, diagonal):
        x, y = _point_pair(X, Y)
        L._bind(*x.shape)
        M._bind(*y.shape)
        shape = (len(x),) if diagonal else (len(x), len(y))
        if not x.size or not y.size:
            return np.zeros(shape)
        if self.gamma and type(self) is not GaussianKernel:
            a = L._orders(*x.shape)
            b = M._orders(*y.shape)
            if diagonal:
                valid = (a >= 0) & (b >= 0)
                if not valid.any():
                    return np.zeros(shape)
                order = (a[valid] + b[valid]).max()
            else:
                if a.max() < 0 or b.max() < 0:
                    return np.zeros(shape)
                order = a.max() + b.max()
            self._check_orders(order)

        if not L.partials and not M.partials:
            left = _compact(L, x.shape)
            right = _compact(M, y.shape)
            if not self.gamma or all(v is None for v in (*left[1:], *right[1:])):
                a, b = left[0], right[0]
                if a is None or b is None:
                    return np.zeros(shape)
                if not diagonal:
                    return a[:, None] * self.eval(x, y) * b
                if x is y or not self.gamma:
                    return np.multiply(a, b, out=np.empty(shape))
            else:
                return _RadialBlock(self, x, y, diagonal=diagonal).apply(left, right)

        # Only the built-in families can combine overlapping contributions.
        left = L._merged(x.shape[1])
        right = M._merged(y.shape[1])
        out = np.zeros(shape)
        block = None
        for alpha, a in left.items():
            for beta, b in right.items():
                if diagonal and not np.any((np.asarray(a) != 0) & (np.asarray(b) != 0)):
                    continue
                if not self.gamma:
                    if any(alpha + beta):
                        continue
                    term = 1.0
                else:
                    self._check_partial(alpha, beta)
                    if block is None:
                        block = _RadialBlock(self, x, y, diagonal=diagonal)
                    term = block.partial(alpha, beta)
                out += (
                    a * term * b
                    if diagonal
                    else np.asarray(a).reshape(-1, 1) * term * b
                )
        return out

    def _check_orders(self, order):
        if order > 2 * self._smoothness:
            raise ValueError(
                f"{self.name} supports total order <= {2 * self._smoothness}, got {order}."
            )

    def _check_partial(self, alpha, beta):
        if isinstance(self, GaussianKernel):
            return
        self._check_orders(sum(alpha) + sum(beta))
        if max(sum(alpha), sum(beta)) > 2:
            raise NotImplementedError(
                f"{self.name} lacks partial alpha={alpha}, beta={beta}."
            )

    def _has_custom_values(self):
        cls = type(self)
        profile = (
            GaussianKernel if isinstance(self, GaussianKernel) else _HalfIntegerMatern
        )
        return (
            cls.eval is not RBFKernel.eval
            or cls.evaluate_distances is not profile.evaluate_distances
        )

    def _partial_blocks(self, X, Y, requests):
        cls = type(self)
        # An explicit derivative override may delegate to the parent formula.
        if (
            cls not in _BUILTIN_RADIAL
            and self._has_custom_values()
            and cls.partial_derivative is _BatchedPartials.partial_derivative
            and cls.partial_derivatives is _BatchedPartials.partial_derivatives
        ):
            for alpha, beta in requests:
                yield Kernel.partial_derivative(self, X, Y, alpha, beta)
            return
        x, y = _point_pair(X, Y)
        block = None
        value = None
        for alpha, beta in requests:
            alpha, beta = _indices(alpha, beta, x.shape[1])
            if not any(alpha + beta):
                if value is None:
                    value = self._checked_eval(x, y)
                yield value.copy()
                continue
            elif not self.gamma:
                yield np.zeros((len(x), len(y)))
                continue
            self._check_partial(alpha, beta)
            if block is None:
                block = _RadialBlock(self, x, y)
            yield _checked_result(
                block.partial(alpha, beta), (len(x), len(y)), "Radial partial"
            )

    def evaluate_distances_gradient(self, r):
        if (
            self._has_custom_values()
            and type(self).evaluate_distances_gradient
            is _AnalyticRBF.evaluate_distances_gradient
        ):
            raise NotImplementedError(
                f"{type(self).__name__} has no radial gradient formula."
            )
        return self._factor_function(np.asarray(r, float))(1, 1)

    def evaluate_distances_laplacian(self, r):
        if (
            self._has_custom_values()
            and type(self).evaluate_distances_laplacian
            is _AnalyticRBF.evaluate_distances_laplacian
        ):
            raise NotImplementedError(
                f"{type(self).__name__} has no radial Laplacian formula."
            )
        f = self._factor_function(np.asarray(r, float))
        return f(2, 1) + f(2, 2)

    def get_params(self):
        return {
            "kernel_type": self.name,
            "gamma": self.gamma,
        }


def _square_first(coefficient):
    """Choose the order in c*r² once, also for the training workspace.

    In this range, loss of a square at either end of the range can only
    round the radial profile to its endpoint. Else form a scaled norm.
    """
    return _MIN_SQUARE_COEFF <= coefficient <= _MAX_SQUARE_COEFF


_MIN_SQUARE_COEFF = np.sqrt(np.finfo(float).tiny)
_MAX_SQUARE_COEFF = np.sqrt(np.finfo(float).max)


def _gaussian_profile(s):
    """Evaluate exp(-s) in the caller's private buffer."""
    np.negative(s, out=s)
    return np.exp(s, out=s)


def _compact(op, shape):
    # Keep constant coefficients as one-element arrays. NumPy broadcasts
    # them when the pair block is formed, with array overflow semantics.
    def coefficient(a):
        if isinstance(a, np.ndarray):
            return a if a.any() else None
        return np.array([a]) if a else None

    direction = op.gradient
    if direction is not None:
        direction = np.broadcast_to(direction, shape) if direction.any() else None
    return coefficient(op.value), direction, coefficient(op.laplacian)


@dataclass(frozen=True, kw_only=True)
class GaussianKernel(_AnalyticRBF):
    """Gaussian with direct coefficient gamma in exp(-gamma * r²)."""

    @property
    def name(self):
        return "gaussian"

    def _eval_points(self, x, y):
        if self.gamma == 0:
            return np.ones((len(x), len(y)))
        with np.errstate(over="ignore", under="ignore"):
            # Squaring first is safe when binary64 range errors in r²
            # can only round the profile to 0 or 1. For extreme gamma,
            # scale the distance before squaring.
            if not _square_first(self.gamma):
                exponent = _distance(x, y, scale=np.sqrt(self.gamma))
                np.square(exponent, out=exponent)
            else:
                exponent = _squared_distance(x, y)
                exponent *= self.gamma
            return _gaussian_profile(exponent)

    def evaluate_distances(self, r):
        r = np.asarray(r, float)
        with np.errstate(over="ignore", under="ignore"):
            return _gaussian_profile(np.asarray(self.gamma * r * r))

    def _factor_function(self, r):
        g = self.gamma
        with np.errstate(over="ignore", under="ignore"):
            scaled = g * r if g else np.zeros_like(r)
            s = scaled * r if g else np.zeros_like(r)
            # Compute gamma*exp(-s) directly for growing scales, uniformly
            # over the entire profile. Preserve the analytic limit at zero.
            if g > 1:
                curvature = np.asarray(np.exp(np.log(g) - s))
                np.copyto(curvature, g, where=s == 0)
            else:
                value = np.exp(-s)
                curvature = g * value
            radius, square = r, s
            finite = np.isfinite(s)
            if not finite.all():
                radius = np.where(finite, r, 0.0)
                square = np.where(finite, s, 0.0)

        def factor(n, k):
            if k == 0:
                # The profile is not needed for pure derivative requests.
                with np.errstate(under="ignore"):
                    return np.exp(-s) if g > 1 else value
            if not g:
                return np.zeros_like(r)
            with np.errstate(under="ignore"):
                if n == 1:
                    if g > 1:
                        return -2 * (curvature * radius)
                    return -2 * ((g * radius) * value)
                if n == 2:
                    return -2 * curvature if k == 1 else 4 * (curvature * square)
                block = curvature
                for _ in range(k - 1):
                    block = block * g
                for _ in range(2 * k - n):
                    block = block * radius
                return block * (-2) ** k

        return factor

    def to_dict(self) -> dict[str, Any]:
        return {
            "kernel_type": self.name,
            "name": self.name,
            "family": "rbf",
            "formula": "exp(-gamma * r^2)",
            "parameter_convention": "gamma is the coefficient in exp(-gamma * r^2)",
            "parameters": {
                "gamma": self.gamma,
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


def _matern_profile(a):
    """Share exp(-a) among the requested radial polynomials."""
    with np.errstate(under="ignore"):
        exponential = np.exp(-a)
    # A vanished exponential contributes zero in this evaluation. Avoid
    # evaluating the polynomial at infinity and forming inf * 0.
    radius = np.where(exponential == 0, 0.0, a)

    def evaluate(coefficients, divisor):
        if coefficients == (1, 1) and divisor == 1:
            polynomial = 1 + radius
        else:
            polynomial = (
                np.polynomial.polynomial.polyval(radius, coefficients) / divisor
            )
        with np.errstate(under="ignore"):
            return polynomial * exponential

    return evaluate


@dataclass(frozen=True, kw_only=True)
class MaternKernel(RBFKernel):
    """Base for Matérn profiles, with gamma as inverse length scale."""

    gamma: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(
            self, "gamma", validate_nonnegative_float(self.gamma, name="gamma")
        )

    @property
    def name(self):
        return "matern"


class _HalfIntegerMatern(_AnalyticRBF, MaternKernel):
    """Concrete families specify integer polynomial numerators and smoothness."""

    def _eval_points(self, x, y):
        if self.gamma == 0:
            return np.ones((len(x), len(y)))
        with np.errstate(over="ignore", under="ignore"):
            if _square_first(self.gamma * self.gamma):
                a = _squared_distance(x, y)
                np.sqrt(a, out=a)
                a *= self.gamma
            else:
                a = _distance(x, y, scale=self.gamma)
            return _matern_profile(a)(self._polynomial, self._polynomial[0])

    def evaluate_distances(self, r):
        r = np.asarray(r, float)
        return self._factor_function(r)(0, 0)

    def _factor_function(self, r):
        g = self.gamma
        with np.errstate(over="ignore"):
            a = g * r if g else np.zeros_like(r)
        return self._scaled_factors(a)

    def _scaled_factors(self, a):
        g = self.gamma
        evaluate = _matern_profile(a)

        def factor(n, k):
            if not g:
                return np.zeros_like(a) if n else np.ones_like(a)
            if n > min(4, 2 * self._smoothness):
                method = "bilaplacian" if n == 4 else "mixed derivative"
                raise NotImplementedError(
                    f"{type(self).__name__} does not implement {method} of total order {n}."
                )
            coefficients = _matern_coefficients(self._polynomial, n, k)
            return evaluate(coefficients, self._polynomial[0]) * g**n

        return factor

    def to_dict(self):
        return {
            "kernel_type": self.name,
            "name": self.name,
            "family": "matern",
            "formula": self._formula,
            "parameter_convention": "gamma = inverse length scale",
            "parameters": {
                "gamma": self.gamma,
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
    _formula = "(1 + gamma*r + 3*(gamma*r)^2/7 + 2*(gamma*r)^3/21 + (gamma*r)^4/105) * exp(-gamma*r)"

    @property
    def name(self):
        return "matern92"


_BUILTIN_RADIAL = (
    GaussianKernel,
    Matern32Kernel,
    Matern52Kernel,
    Matern72Kernel,
    Matern92Kernel,
)


def _radial_columns(kernel, points):
    """Reuse a single displacement buffer for the duration of a fit."""

    def general(j):
        return kernel._eval_points(points, points[j : j + 1])[:, 0]

    gaussian = type(kernel) is GaussianKernel
    gamma = kernel.gamma
    if not (gaussian or type(kernel) is Matern32Kernel):
        return general
    if not _square_first(gamma if gaussian else gamma * gamma):
        return general
    by_coordinate = _by_coordinate(points)
    scratch = np.empty(len(points)) if by_coordinate else np.empty_like(points)

    def column(j):
        with np.errstate(over="ignore", under="ignore"):
            if by_coordinate:
                values = _squared_distance_to_point(points, points[j], scratch)
            else:
                np.subtract(points, points[j], out=scratch)
                values = np.einsum("ij,ij->i", scratch, scratch)
            if gaussian:
                values *= gamma
                return _gaussian_profile(values)
            np.sqrt(values, out=values)
            values *= gamma
            return _matern_profile(values)(kernel._polynomial, kernel._polynomial[0])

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
    raise ValueError(
        f"Unsupported kernel_type '{kernel_type}'. "
        "Supported kernel types: gaussian, matern32, "
        "matern52, matern72, matern92."
    )
