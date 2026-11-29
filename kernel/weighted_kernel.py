"""Multiplicatively weighted kernels and their differential evaluations."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..utils.validation import as_valid_point_matrix
from .differentiation import (
    DerivativeCache,
    DifferentiableFunction,
    MultiIndex,
    product_function,
    validate_multi_index,
)
from .kernels import Kernel, KernelDifferentiableFunction


class _ArgumentLift(DifferentiableFunction):
    """Lift a one-argument function to one half of a flat ``(x, y)`` input."""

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
    result = np.asarray(values, dtype=float)
    if result.shape == (n_points, 1):
        result = result[:, 0]
    if result.shape != (n_points,):
        raise ValueError(
            "weight derivatives must return one scalar per point; "
            f"expected shape ({n_points},), got {result.shape}."
        )
    if not np.all(np.isfinite(result)):
        raise ValueError("weight derivatives must contain only finite values.")
    return result


@dataclass(frozen=True, kw_only=True)
class MultiplicativelyWeightedKernel(Kernel):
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

        dimension = self.weight.dimension
        base_function = KernelDifferentiableFunction(
            self.base_kernel,
            spatial_dimension=dimension,
        )
        left_weight = _ArgumentLift(self.weight, argument=0)
        right_weight = _ArgumentLift(self.weight, argument=1)
        object.__setattr__(
            self,
            "_flat_product",
            product_function(
                left_weight,
                product_function(base_function, right_weight),
            ),
        )
        object.__setattr__(self, "_dimension", dimension)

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

    def _weight_gradient(self, points: np.ndarray) -> np.ndarray:
        gradient = np.empty((len(points), self.dimension), dtype=float)
        for coordinate in range(self.dimension):
            order = [0] * self.dimension
            order[coordinate] = 1
            gradient[:, coordinate] = _as_weight_vector(
                self.weight.derivative(points, tuple(order)),
                len(points),
            )
        return gradient

    def _weight_laplacian(self, points: np.ndarray) -> np.ndarray:
        result = np.zeros(len(points), dtype=float)
        for coordinate in range(self.dimension):
            order = [0] * self.dimension
            order[coordinate] = 2
            result += _as_weight_vector(
                self.weight.derivative(points, tuple(order)),
                len(points),
            )
        return result

    def _second_order_terms(self, points: np.ndarray):
        """Return weight coefficients for the structured bilaplacian.

        The coefficient of ``k^{(p, 0)}`` is ``w^{(2e_i - p)}``, so the
        nonvanishing orders are ``0``, ``e_i`` and ``2e_i`` with coefficients
        ``Δw``, ``2 ∂_i w`` and ``w`` respectively.
        """
        zero = (0,) * self.dimension
        value = self._weight_values(points)
        gradient = self._weight_gradient(points)
        orders = [zero]
        coefficients = {zero: self._weight_laplacian(points)}
        for coordinate in range(self.dimension):
            first = [0] * self.dimension
            first[coordinate] = 1
            second = [0] * self.dimension
            second[coordinate] = 2
            orders.append(tuple(first))
            orders.append(tuple(second))
            coefficients[tuple(first)] = 2.0 * gradient[:, coordinate]
            coefficients[tuple(second)] = value
        return orders, coefficients

    def _mixed(self, X, Y, alpha: MultiIndex, beta: MultiIndex) -> np.ndarray:
        return np.asarray(
            self._flat_product.derivative((X, Y), alpha + beta),
            dtype=float,
        )

    def eval(self, X, Y) -> np.ndarray:
        X_arr, Y_arr = self._validated_pair(X, Y)
        left = self._weight_values(X_arr)
        right = self._weight_values(Y_arr)
        return left[:, None] * self.base_kernel.eval(X_arr, Y_arr) * right[None, :]

    def diagonal(self, X) -> np.ndarray:
        X_arr = self._validated_points(X, name="X")
        weights = self._weight_values(X_arr)
        return weights**2 * self.base_kernel.diagonal(X_arr)

    def partial_derivative(self, X, Y, alpha, beta) -> np.ndarray:
        X_arr, Y_arr = self._validated_pair(X, Y)
        alpha = validate_multi_index(alpha, dimension=self.dimension, name="alpha")
        beta = validate_multi_index(beta, dimension=self.dimension, name="beta")
        return self._mixed(X_arr, Y_arr, alpha, beta)

    def gradient_wrt_first(self, X, Y) -> np.ndarray:
        X_arr, Y_arr = self._validated_pair(X, Y)
        zero = (0,) * self.dimension
        left = self._weight_values(X_arr)
        left_gradient = self._weight_gradient(X_arr)
        right = self._weight_values(Y_arr)

        requests = [(zero, zero)]
        for coordinate in range(self.dimension):
            order = [0] * self.dimension
            order[coordinate] = 1
            requests.append((tuple(order), zero))

        blocks = self.base_kernel.partial_derivatives(
            X_arr,
            Y_arr,
            requests,
        )
        base_value = next(blocks)
        result = np.empty(
            (len(X_arr), len(Y_arr), self.dimension),
            dtype=float,
        )
        for coordinate in range(self.dimension):
            block = next(blocks)
            result[:, :, coordinate] = right[None, :] * (
                left[:, None] * block
                + left_gradient[:, coordinate][:, None] * base_value
            )
        return result

    def gradient_wrt_second(self, X, Y) -> np.ndarray:
        X_arr, Y_arr = self._validated_pair(X, Y)
        zero = (0,) * self.dimension
        left = self._weight_values(X_arr)
        right = self._weight_values(Y_arr)
        right_gradient = self._weight_gradient(Y_arr)

        requests = [(zero, zero)]
        for coordinate in range(self.dimension):
            order = [0] * self.dimension
            order[coordinate] = 1
            requests.append((zero, tuple(order)))

        blocks = self.base_kernel.partial_derivatives(
            X_arr,
            Y_arr,
            requests,
        )
        base_value = next(blocks)
        result = np.empty(
            (len(X_arr), len(Y_arr), self.dimension),
            dtype=float,
        )
        for coordinate in range(self.dimension):
            block = next(blocks)
            result[:, :, coordinate] = left[:, None] * (
                right[None, :] * block
                + right_gradient[:, coordinate][None, :] * base_value
            )
        return result

    def laplacian_wrt_first(self, X, Y) -> np.ndarray:
        X_arr, Y_arr = self._validated_pair(X, Y)
        zero = (0,) * self.dimension
        orders, coefficients = self._second_order_terms(X_arr)
        right = self._weight_values(Y_arr)

        requests = [(order, zero) for order in orders]
        blocks = self.base_kernel.partial_derivatives(
            X_arr,
            Y_arr,
            requests,
        )
        result = np.zeros((len(X_arr), len(Y_arr)), dtype=float)
        for order, block in zip(orders, blocks):
            result += coefficients[order][:, None] * block
        return result * right[None, :]

    def laplacian_wrt_second(self, X, Y) -> np.ndarray:
        X_arr, Y_arr = self._validated_pair(X, Y)
        zero = (0,) * self.dimension
        left = self._weight_values(X_arr)
        orders, coefficients = self._second_order_terms(Y_arr)

        requests = [(zero, order) for order in orders]
        blocks = self.base_kernel.partial_derivatives(
            X_arr,
            Y_arr,
            requests,
        )
        result = np.zeros((len(X_arr), len(Y_arr)), dtype=float)
        for order, block in zip(orders, blocks):
            result += coefficients[order][None, :] * block
        return result * left[:, None]

    def bilaplacian(self, X, Y) -> np.ndarray:
        X_arr, Y_arr = self._validated_pair(X, Y)
        left_orders, left_coefficients = self._second_order_terms(X_arr)
        right_orders, right_coefficients = self._second_order_terms(Y_arr)

        requests = [
            (left, right)
            for left in left_orders
            for right in right_orders
        ]
        blocks = self.base_kernel.partial_derivatives(
            X_arr,
            Y_arr,
            requests,
        )
        result = np.zeros((len(X_arr), len(Y_arr)), dtype=float)
        for (left, right), block in zip(requests, blocks):
            result += (
                left_coefficients[left][:, None]
                * right_coefficients[right][None, :]
                * block
            )
        return result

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
