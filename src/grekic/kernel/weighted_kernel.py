"""Multiplicatively weighted kernels and their differential evaluations."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import tee

import numpy as np

from ..utils.validation import (
    _as_finite_float_array,
    _checked_result,
    as_valid_point_matrix,
)
from .differentiation import (
    DerivativeCache,
    DifferentiableFunction,
    MultiIndex,
    _binomial,
    _sub_indices,
)
from .kernels import Kernel, _indices, _OperatorMethods


class _ArgumentLift(DifferentiableFunction):
    """Compatibility class for the flattened product in old weighted-kernel pickles."""

    def __init__(
        self,
        function: DifferentiableFunction,
        *,
        argument: int,
    ) -> None:
        if not isinstance(function, DifferentiableFunction):
            raise TypeError("function must be a DifferentiableFunction.")
        if argument not in (0, 1):
            raise ValueError("argument must be 0 or 1.")
        super().__init__(2 * function.dimension)
        self.function = function
        self.spatial_dimension = function.dimension
        self.argument = argument

    def _evaluate_derivative(
        self,
        argument,
        multi_index: MultiIndex,
        cache: DerivativeCache,
    ) -> np.ndarray:
        # The lifted x and y functions receive different numerical arguments.
        # Their public derivative calls intentionally use separate caches.
        del cache
        X, Y = argument
        X_arr = np.asarray(X, dtype=float)
        Y_arr = np.asarray(Y, dtype=float)
        split = self.spatial_dimension

        if self.argument == 0:
            if any(multi_index[split:]):
                return np.zeros((len(X_arr), 1), dtype=float)
            values = self.function.derivative(X_arr, multi_index[:split])
            return _as_weight_vector(values, len(X_arr))[:, None]

        if any(multi_index[:split]):
            return np.zeros((1, len(Y_arr)), dtype=float)
        values = self.function.derivative(Y_arr, multi_index[split:])
        return _as_weight_vector(values, len(Y_arr))[None, :]


def _as_weight_vector(values, n_points: int) -> np.ndarray:
    """Return finite scalar weight values aligned with a point matrix."""
    result = _as_finite_float_array(values, name="weight derivatives")
    if result.shape == (n_points, 1):
        result = result[:, 0]
    if result.shape != (n_points,):
        raise ValueError(
            "weight derivatives must return one scalar per point; "
            f"expected shape ({n_points},), got {result.shape}."
        )
    return result


def _axis(d, i, order=1):
    return (0,) * i + (order,) + (0,) * (d - i - 1)


class _WeightJet:
    """One weight on one fixed input, reusable during a single request."""

    def __init__(self, weight, points):
        self.weight = weight
        self.points = points
        self.cache = {}
        self.d = weight.dimension
        self.value = self[(0,) * self.d]

    def __getitem__(self, orders):
        value = self.weight._derivative(self.points, orders, self.cache)
        return _as_weight_vector(value, len(self.points))

    def _active_derivative(self, orders, active):
        """Only request a coordinate derivative at points that use it."""
        if np.all(active):
            return self[orders]
        result = np.zeros_like(self.value)
        if np.any(active):
            points = self.points[active]
            result[active] = _as_weight_vector(self.weight.derivative(points, orders), len(points))
        return result

    def transform(self, operator):
        """Apply the product rule to L(w f), collecting coefficients of f, ∇f, Δf."""
        a, b, c = operator
        w = self.value
        zeroth = a * w if a is not None else np.zeros_like(w)
        direction = b * w[:, None] if b is not None else None
        lap = None
        if c is not None:
            lap = c * w
            if direction is None:
                direction = np.zeros_like(self.points)
        if b is not None or c is not None:
            for i in range(self.d):
                # A sparse directional observation does not require the full gradient.
                active = (b[:, i] != 0) if b is not None else False
                if c is not None:
                    active = active | (c != 0)
                if not np.any(active):
                    continue
                derivative = self._active_derivative(_axis(self.d, i), active)
                if b is not None:
                    zeroth += b[:, i] * derivative
                if c is not None:
                    direction[:, i] += 2 * c * derivative
                    zeroth += c * self._active_derivative(_axis(self.d, i, 2), c != 0)
        return zeroth, direction, lap

    def product_terms(self, alpha):
        """Yield base derivative indices and weight factors for Leibniz's rule."""
        for beta in _sub_indices(alpha):
            orders = tuple(a - b for a, b in zip(alpha, beta))
            yield beta, _binomial(alpha, beta) * self[orders]


def _expand(operator, d):
    a, b, c = operator
    if a is not None:
        yield (0,) * d, a
    for i in range(d):
        if b is not None and np.any(b[:, i]):
            yield _axis(d, i), b[:, i]
        if c is not None:
            yield _axis(d, i, 2), c


def _apply_partials(kernel, x, y, left, right, diagonal):
    """Fallback for base kernels with partial derivatives but no contractions."""
    args = [
        ((a, b), u, v) for a, u in _expand(left, x.shape[1]) for b, v in _expand(right, y.shape[1])
    ]
    requests = [pair for pair, _, _ in args]
    if diagonal:
        result = np.zeros(len(x))
        for i in range(len(x)):
            parts = kernel.partial_derivatives(x[i : i + 1], y[i : i + 1], requests)
            for block, (_, u, v) in zip(parts, args, strict=True):
                result[i] += u[i] * v[i] * _checked_result(block, (1, 1))[0, 0]
        return result
    result = np.zeros((len(x), len(y)))
    parts = kernel.partial_derivatives(x, y, requests)
    for block, (_, u, v) in zip(parts, args, strict=True):
        result += u[:, None] * _checked_result(block, (len(x), len(y))) * v
    return result


@dataclass(frozen=True, kw_only=True)
class MultiplicativelyWeightedKernel(_OperatorMethods, Kernel):
    """Kernel ``k_w(x, y) = w(x) k(x, y) w(y)``.

    ``is_spd`` remains false because the weight may vanish somewhere in its
    domain.  Use :meth:`is_spd_on` for a point-set-dependent guarantee.
    """

    is_spd: bool = field(default=False, init=False)
    base_kernel: Kernel
    weight: DifferentiableFunction

    def __post_init__(self) -> None:
        if not isinstance(self.base_kernel, Kernel):
            raise TypeError("base_kernel must be a Kernel.")
        if not isinstance(self.weight, DifferentiableFunction):
            raise TypeError("weight must be a DifferentiableFunction.")

        object.__setattr__(self, "_dimension", self.weight.dimension)

    def __setstate__(self, state):
        """Ignore cached products and arrays from older serialized instances."""
        self.__dict__.update(
            (key, value)
            for key, value in state.items()
            if key not in {"_flat_product", "_weight_cache"}
        )
        MultiplicativelyWeightedKernel.__post_init__(self)

    @property
    def name(self) -> str:
        return "multiplicatively_weighted"

    @property
    def dimension(self) -> int:
        return self._dimension

    def _validated_pair(self, X, Y) -> tuple[np.ndarray, np.ndarray]:
        X_arr = self._validated_points(X, name="X")
        Y_arr = self._validated_points(Y, name="Y")
        return X_arr, Y_arr

    def _validated_points(self, points, *, name: str) -> np.ndarray:
        result = as_valid_point_matrix(points, name=name)
        if result.shape[1] != self.dimension:
            raise ValueError(
                f"{name} must have {self.dimension} columns to match the "
                f"weight dimension; got shape {result.shape}."
            )
        return result

    def _weight_values(self, points: np.ndarray) -> np.ndarray:
        zero = (0,) * self.dimension
        return _as_weight_vector(
            self.weight.derivative(points, zero),
            len(points),
        )

    def _jets(self, x, y):
        left = _WeightJet(self.weight, x)
        return left, left if x is y else _WeightJet(self.weight, y)

    def eval(self, X, Y):
        x, y = self._validated_pair(X, Y)
        left, right = self._jets(x, y)
        values = _checked_result(self.base_kernel.eval(x, y), (len(x), len(y)))
        return left.value[:, None] * values * right.value

    def diagonal(self, X):
        x = self._validated_points(X, name="X")
        values = _checked_result(self.base_kernel.diagonal(x), (len(x),))
        return self._weight_values(x) ** 2 * values

    def _eval_operators(self, X, Y, left, right, *, diagonal=False):
        x, y = self._validated_pair(X, Y)
        u, v = self._jets(x, y)
        left, right = u.transform(left), v.transform(right)
        evaluate = getattr(self.base_kernel, "_eval_operators", None)
        if evaluate is not None:
            try:
                return evaluate(x, y, left, right, diagonal=diagonal)
            except NotImplementedError:
                # A custom kernel can expose only the multi-index interface.
                if (
                    type(self.base_kernel).partial_derivative is Kernel.partial_derivative
                    and type(self.base_kernel).partial_derivatives is Kernel.partial_derivatives
                ):
                    raise
        return _apply_partials(self.base_kernel, x, y, left, right, diagonal)

    def partial_derivative(self, X, Y, alpha, beta):
        return next(self.partial_derivatives(X, Y, [(alpha, beta)]))

    def partial_derivatives(self, X, Y, requests):
        """Differentiate the base kernel and weights independently in x and y."""
        x, y = self._validated_pair(X, Y)
        u, v = self._jets(x, y)

        def product_terms():
            for a, b in requests:
                a, b = _indices(a, b, self.dimension)
                for i, p in u.product_terms(a):
                    for j, q in v.product_terms(b):
                        # Each Cartesian product of subindices ends at (a, b).
                        yield (i, j), p, q, i == a and j == b

        # Interleave base evaluation and summation. A single batch shares
        # radial factors but does not store a matrix for every Leibniz term.
        stream, terms = tee(product_terms())
        orders = (term[0] for term in stream)
        blocks = self.base_kernel.partial_derivatives(x, y, orders)
        result = None
        for block, (_, p, q, last) in zip(blocks, terms, strict=True):
            if result is None:
                result = np.zeros((len(x), len(y)))
            result += p[:, None] * _checked_result(block, result.shape) * q
            if last:
                yield result
                result = None

    def _gradient(self, X, Y, *, second):
        zero = (0,) * self.dimension
        requests = []
        for i in range(self.dimension):
            order = _axis(self.dimension, i)
            requests.append((zero, order) if second else (order, zero))
        return np.stack(list(self.partial_derivatives(X, Y, requests)), axis=-1)

    def gradient_wrt_first(self, X, Y):
        return self._gradient(X, Y, second=False)

    def gradient_wrt_second(self, X, Y):
        return self._gradient(X, Y, second=True)

    def is_spd_on(self, points) -> bool:
        points_arr = self._validated_points(points, name="points")
        if not self.base_kernel.is_spd_on(points_arr):
            return False
        return bool(np.all(self._weight_values(points_arr) != 0.0))

    def minimum_absolute_weight(self, points) -> float:
        """Return ``min_i |w(x_i)|`` for point-set diagnostics."""
        points_arr = self._validated_points(points, name="points")
        return float(np.min(np.abs(self._weight_values(points_arr))))

    def _weight_metadata(self) -> dict:
        to_dict = getattr(self.weight, "to_dict", None)
        if callable(to_dict):
            return to_dict()
        return {
            "type": type(self.weight).__name__,
            "dimension": self.weight.dimension,
        }

    def get_params(self) -> dict:
        return {
            "kernel_type": self.name,
            "base_kernel": self.base_kernel.get_params(),
            "weight": self._weight_metadata(),
        }

    def to_dict(self) -> dict:
        return {
            "kernel_type": self.name,
            "name": self.name,
            "family": "weighted",
            "formula": "w(x) k(x, y) w(y)",
            "parameters": self.get_params(),
        }
