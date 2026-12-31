"""Radial profiles, their analytic derivatives and point-set evaluation."""

from __future__ import annotations

import os
import warnings
from abc import abstractmethod
from dataclasses import dataclass
from functools import lru_cache
from itertools import product, tee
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
from .kernels import (
    Kernel,
    _apply_partials,
    _BatchedPartials,
    _contract_partials,
    _indices,
    _OperatorMethods,
)


class _RadialBlock:
    """One ordered point block. F(n,k) = r**(2*k-n) phi^(k)(r²/2)."""

    def __init__(self, kernel, x, y, *, diagonal=False):
        _check_metric(kernel.distance_metric)
        self.x, self.y = x, y
        self.kernel = kernel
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
            # For small inverse lengths the argument γr can fit even when
            # r itself does not. Use the same scaled norm as point evaluation.
            k = self.kernel
            if (
                not self.diagonal
                and type(k) in _BUILTIN_RADIAL
                and type(k) is not GaussianKernel
                and not _square_first(k.gamma * k.gamma)
            ):
                value = k.eval(self.x, self.y)
            else:
                value = f(0, 0)
            out += a * p * value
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
        if c is not None and t is not None and (not self.diagonal or np.any((c != 0) & (t != 0))):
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


def _profile_difference(profile, r):
    r = _as_finite_float_array(r, name="r")
    h = 1e-8 * np.maximum(r, 1.0)
    upper = _checked_result(profile(r + h), r.shape, "Radial profile")
    lower = _checked_result(profile(r - h), r.shape, "Radial profile")
    return (upper - lower) / (2 * h)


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
        return _profile_difference(self.evaluate_distances, r)

    def evaluate_distances_laplacian(self, r):
        """Legacy numerical second derivative of the radial profile."""
        _approximate_warning()
        return _profile_difference(self.evaluate_distances_gradient, r)

    def gradient_wrt_first(self, X, Y):
        x, y = _point_pair(X, Y)
        _check_metric(self.distance_metric)
        r = _distance(x, y)
        first = _checked_result(self.evaluate_distances_gradient(r), r.shape, "Radial gradient")
        diff = x[:, None, :] - y[None, :, :]
        radius = r[:, :, None]
        unit = np.divide(diff, radius, out=np.zeros_like(diff), where=radius != 0)
        return first[:, :, None] * unit

    def gradient_wrt_second(self, X, Y):
        x, y = _point_pair(X, Y)
        shape = (len(x), len(y), x.shape[1])
        return -_checked_result(self.gradient_wrt_first(x, y), shape, "Kernel gradient")

    def laplacian_wrt_first(self, X, Y):
        x, y = _point_pair(X, Y)
        _check_metric(self.distance_metric)
        r = _distance(x, y)
        first = _checked_result(self.evaluate_distances_gradient(r), r.shape, "Radial gradient")
        second = _checked_result(
            self.evaluate_distances_laplacian(r), r.shape, "Radial second derivative"
        )
        ratio = np.divide(first, r, out=second.copy(), where=r != 0)
        return second + (x.shape[1] - 1) * ratio

    def laplacian_wrt_second(self, X, Y):
        x, y = _point_pair(X, Y)
        return _checked_result(self.laplacian_wrt_first(x, y), (len(x), len(y)), "Kernel Laplacian")

    def _uses_finite_differences(self, order_x, order_y):
        """Keep legacy radial finite differences out of analytic operator paths."""
        if (order_x, order_y) not in ((0, 2), (2, 0)):
            return False
        cls = type(self)
        if cls.laplacian_wrt_first is not RBFKernel.laplacian_wrt_first:
            return False
        if order_y == 2 and cls.laplacian_wrt_second is not RBFKernel.laplacian_wrt_second:
            return False
        return (
            cls.evaluate_distances_gradient is RBFKernel.evaluate_distances_gradient
            or cls.evaluate_distances_laplacian is RBFKernel.evaluate_distances_laplacian
        )

    def _radial_derivatives(self, r_sq, *, max_order):
        """Compatibility hook for external kernels supplying analytic derivatives."""
        raise NotImplementedError(f"{type(self).__name__} has no analytic radial factors.")

    def _factor_function(self, r):
        def factor(n, k):
            if k == 0:
                return _checked_result(self.evaluate_distances(r), r.shape, "Radial profile")
            legacy = _checked_result(
                self._radial_derivatives(r * r, max_order=k)[k], r.shape, "Radial factor"
            )
            old_power = max(0, 2 * k - 4)
            return legacy * r ** (2 * k - n - old_power)

        return factor

    def _eval_named(self, X, Y, left, right, *, diagonal=False):
        x, y = _point_pair(X, Y)
        return _RadialBlock(self, x, y, diagonal=diagonal).apply(left, right)

    def eval(self, X, Y):
        _check_metric(self.distance_metric)
        x, y = _point_pair(X, Y)
        if type(self) in _BUILTIN_RADIAL:
            return self._eval_points(x, y)
        r = _distance(x, y)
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

        A custom evaluation may no longer depend on distance alone.
        """
        X_arr = as_valid_point_matrix(X, name="X")
        _check_metric(self.distance_metric)
        if type(self).eval is not RBFKernel.eval and type(self).diagonal is RBFKernel.diagonal:
            return self._diagonal_from_values(X_arr)
        values = self.evaluate_distances(np.zeros(1))
        if type(self) not in _BUILTIN_RADIAL:
            # A scalar also unambiguously represents the single evaluation at zero.
            values = _checked_result(np.atleast_1d(values), (1,), "Radial profile")
        value0 = values[0]
        return np.full(X_arr.shape[0], value0, dtype=float)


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
    def max_observation_order(self):
        if type(self) not in _BUILTIN_RADIAL:
            return None
        if not self.gamma or type(self) is GaussianKernel:
            return np.inf
        return self._smoothness

    def is_spd_on(self, points):
        _check_metric(self.distance_metric)
        if type(self) in _BUILTIN_RADIAL and self.gamma == 0:
            return len(as_valid_point_matrix(points, name="points")) == 1
        return super().is_spd_on(points)

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.__post_init__()

    @property
    def _stationary_diagonal(self):
        return type(self) in _BUILTIN_RADIAL

    def _training_columns(self, points):
        if type(self) in _BUILTIN_RADIAL:
            return _radial_columns(self, points)
        return super()._training_columns(points)

    def _operator_batch(self, x, y, requests):
        """Share radial factors across transformed partials, respecting overrides."""
        if type(self) not in _BUILTIN_RADIAL:
            yield from super()._operator_batch(x, y, requests)
            return
        stream, terms = tee((tuple(a.partials()), tuple(b.partials())) for a, b in requests)
        orders = ((i, j) for l, r in stream for i, _ in l for j, _ in r)
        blocks = iter(self.partial_derivatives(x, y, orders))
        for left, right in terms:
            result = np.zeros((len(x), len(y)))
            for _, p in left:
                for _, q in right:
                    block = _checked_result(next(blocks), result.shape)
                    result += p[:, None] * block * q
            yield result

    def _eval_operators(self, x, y, a, b, *, diagonal=False):
        if type(self) not in _BUILTIN_RADIAL:
            return super()._eval_operators(x, y, a, b, diagonal=diagonal)
        left, right = a.compact(), b.compact()
        if left is not None and right is not None:
            return self._eval_named(x, y, left, right, diagonal=diagonal)
        return _contract_partials(self, tuple(a.partials()), x, tuple(b.partials()), y, diagonal)

    def _eval_named(self, X, Y, left, right, *, diagonal=False):
        if type(self) not in _BUILTIN_RADIAL:
            x, y = _point_pair(X, Y)
            return _apply_partials(self, x, y, left, right, diagonal)
        # Pure value combinations use the same scaled distance as eval().
        # For a constant base only value terms survive, including derivatives
        # of the weights after applying the product rule.
        if self.gamma and any(t is not None for t in (*left[1:], *right[1:])):
            return super()._eval_named(X, Y, left, right, diagonal=diagonal)
        _check_metric(self.distance_metric)
        x, y = _point_pair(X, Y)
        a, b = left[0], right[0]
        if a is None or b is None:
            return np.zeros(len(x) if diagonal else (len(x), len(y)))
        if diagonal:
            return a * self.diagonal(x) * b
        return a[:, None] * self.eval(x, y) * b

    def _has_custom_values(self):
        cls = type(self)
        profile = GaussianKernel if isinstance(self, GaussianKernel) else _HalfIntegerMatern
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
        yield from self._profile_partials(X, Y, requests)

    def gradient_wrt_first(self, X, Y):
        if type(self) not in _BUILTIN_RADIAL:
            return self._gradient_from_partials(*_point_pair(X, Y), second=False)
        if self.gamma:
            return super().gradient_wrt_first(X, Y)
        _check_metric(self.distance_metric)
        x, y = _point_pair(X, Y)
        return np.zeros((len(x), len(y), x.shape[1]))

    def gradient_wrt_second(self, X, Y):
        if type(self) not in _BUILTIN_RADIAL:
            return self._gradient_from_partials(*_point_pair(X, Y), second=True)
        return -self.gradient_wrt_first(X, Y)

    def _radial_derivatives(self, r_sq, *, max_order):
        """Legacy tuple for extensions. Spatial derivatives use scaled factors."""
        _check_metric(self.distance_metric)
        r = np.sqrt(_as_finite_float_array(r_sq, name="r_sq"))
        f = self._factor_function(r)
        return tuple(f(min(2 * k, 4), k) for k in range(max_order + 1))

    def laplacian_wrt_first(self, X, Y):
        return self._pair(X, Y, 2, 0)

    def laplacian_wrt_second(self, X, Y):
        return self._pair(X, Y, 0, 2)

    def evaluate_distances_gradient(self, r):
        if (
            self._has_custom_values()
            and type(self).evaluate_distances_gradient is _AnalyticRBF.evaluate_distances_gradient
        ):
            raise NotImplementedError(f"{type(self).__name__} has no radial gradient formula.")
        return self._factor_function(_as_finite_float_array(r, name="r"))(1, 1)

    def evaluate_distances_laplacian(self, r):
        if (
            self._has_custom_values()
            and type(self).evaluate_distances_laplacian is _AnalyticRBF.evaluate_distances_laplacian
        ):
            raise NotImplementedError(f"{type(self).__name__} has no radial Laplacian formula.")
        f = self._factor_function(_as_finite_float_array(r, name="r"))
        return f(2, 1) + f(2, 2)

    def get_params(self):
        return {
            "kernel_type": self.name,
            "gamma": self.gamma,
            "distance_metric": self.distance_metric,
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


def _gaussian_slope_term(value, scaled, order):
    """Multiply by (-2 gamma z)^order, applying the exponential first."""
    # When gamma*z itself overflows, the Gaussian tail vanishes.
    slope = np.where(np.isfinite(scaled), scaled, 0.0)
    product = value * slope
    return -2 * product if order == 1 else 4 * (product * slope)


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
        r = _as_finite_float_array(r, name="r")
        with np.errstate(over="ignore", under="ignore"):
            return _gaussian_profile(np.asarray(self.gamma * r * r))

    def _factor_function(self, r):
        g = self.gamma
        with np.errstate(over="ignore", under="ignore"):
            scaled = g * r if g else np.zeros_like(r)
            value = _gaussian_profile(np.asarray(scaled * r)) if g else np.ones_like(r)

        def factor(n, k):
            if k == 0:
                return value
            if g == 0:
                return np.zeros_like(r)
            # Apply the exponential before the factor two. Forming 2*gamma*r
            # first can overflow even with finite gamma*r and vanishing tail.
            if n in (1, 2):
                if k == 1 and n == 2:
                    return -2 * (value * g)
                return _gaussian_slope_term(value, scaled, n)
            block = value
            for _ in range(n - k):
                block = block * (-2 * g)
            for _ in range(2 * k - n):
                block = block * (-2 * g) * np.where(np.isfinite(r), r, 0.0)
            return block

        return factor

    def _profile_partials(self, X, Y, requests):
        """Retain high-order Hermite derivatives and cache only requested factors."""
        x, y = _point_pair(X, Y)
        _check_metric(self.distance_metric)
        custom = type(self) not in _BUILTIN_RADIAL and self._has_custom_values()
        phi = None
        root = np.sqrt(self.gamma)
        factors = {}
        for alpha, beta in requests:
            alpha, beta = _indices(alpha, beta, x.shape[1])
            if custom and not any(alpha + beta):
                yield self.eval(x, y)
                continue
            if phi is None:
                # A super() call differentiates the Gaussian, even for shifted profiles.
                phi = self._eval_points(x, y)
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
                if n <= 2:
                    if (i, 1) not in factors:
                        with np.errstate(over="ignore"):
                            factors[i, 1] = self.gamma * (x[:, i, None] - y[:, i])
                    term = _gaussian_slope_term(block, factors[i, 1], n)
                    block = term if n == 1 else term - 2 * (block * self.gamma)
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
            polynomial = np.polynomial.polynomial.polyval(radius, coefficients) / divisor
        with np.errstate(under="ignore"):
            return polynomial * exponential

    return evaluate


@dataclass(frozen=True, kw_only=True)
class MaternKernel(RBFKernel):
    """Base for Matérn profiles, with gamma as inverse length scale."""

    gamma: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(self, "gamma", validate_nonnegative_float(self.gamma, name="gamma"))

    @property
    def name(self):
        return "matern"


class _HalfIntegerMatern(_AnalyticRBF, MaternKernel):
    """Concrete families specify integer polynomial numerators and smoothness."""

    @property
    def _max_total_order(self):
        return 2 * self._smoothness if self.gamma and type(self) in _BUILTIN_RADIAL else None

    @property
    def _gram_partial_limit(self):
        return 2 if self.gamma and type(self) in _BUILTIN_RADIAL else np.inf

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

    def _profile_partials(self, X, Y, requests):
        x, y = _point_pair(X, Y)
        _check_metric(self.distance_metric)
        block = None
        for alpha, beta in requests:
            alpha, beta = _indices(alpha, beta, x.shape[1])
            order = sum(alpha) + sum(beta)
            if not order:
                yield self.eval(x, y)
                continue
            if self.gamma == 0:
                yield np.zeros((len(x), len(y)))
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


_BUILTIN_RADIAL = (
    GaussianKernel,
    Matern32Kernel,
    Matern52Kernel,
    Matern72Kernel,
    Matern92Kernel,
)


def _radial_columns(kernel, points):
    """Reuse a single displacement buffer for the duration of a fit."""
    _check_metric(kernel.distance_metric)

    def general(j):
        return kernel._eval_points(points, points[j : j + 1])[:, 0]

    gaussian = type(kernel) is GaussianKernel
    gamma = kernel.gamma
    if not (gaussian or type(kernel) is Matern32Kernel):
        return general
    if not _square_first(gamma if gaussian else gamma * gamma):
        return general
    # Keep the training layout. Even changing the stride of a two-term
    # reduction can alter the last bit, and hence a later near-tied pivot.
    delta = np.empty_like(points)
    d = points.shape[1]
    by_coordinate = len(points) >= 1024 and d in (2, 3) and points.flags.c_contiguous

    def column(j):
        with np.errstate(over="ignore", under="ignore"):
            if by_coordinate:
                for i in range(d):
                    np.subtract(points[:, i], points[j, i], out=delta[:, i])
            else:
                np.subtract(points, points[j], out=delta)
            values = np.einsum("ij,ij->i", delta, delta)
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
