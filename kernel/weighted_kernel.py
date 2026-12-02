"""Multiplicatively weighted kernels and their differential evaluations."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np

from ..utils.distances import pairwise_squared_euclidean_distance
from ..utils.validation import as_valid_point_matrix
from .differentiation import (
    DerivativeCache,
    DifferentiableFunction,
    MultiIndex,
    product_function,
    validate_multi_index,
)
from .kernels import Kernel, KernelDifferentiableFunction, RBFKernel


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
        object.__setattr__(self, "_weight_cache", OrderedDict())

    def __getstate__(self) -> dict:
        state = dict(self.__dict__)
        state.pop("_weight_cache", None)
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        object.__setattr__(self, "_weight_cache", OrderedDict())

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

    def _weight_jet(
        self,
        points: np.ndarray,
        *,
        need_grad: bool = False,
        need_lap: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Return ``(w, grad_w, lap_w)``, caching immutable point arrays."""
        cacheable = not points.flags.writeable
        key = id(points) if cacheable else None
        if key is not None:
            entry = self._weight_cache.get(key)
            if entry is not None and entry[0] is points:
                _, val, grad, lap = entry
                if (not need_grad or grad is not None) and (not need_lap or lap is not None):
                    self._weight_cache.move_to_end(key)
                    return val, grad, lap
            else:
                val, grad, lap = None, None, None
        else:
            val, grad, lap = None, None, None

        if val is None:
            val = self._weight_values(points)
        if need_grad and grad is None:
            grad = self._weight_gradient(points)
        if need_lap and lap is None:
            lap = self._weight_laplacian(points)

        if key is not None:
            self._weight_cache[key] = (points, val, grad, lap)
            self._weight_cache.move_to_end(key)
            if len(self._weight_cache) > 8:
                self._weight_cache.popitem(last=False)
        return val, grad, lap

    def _try_rbf_derivatives(
        self,
        X_arr: np.ndarray,
        Y_arr: np.ndarray,
        *,
        max_order: int,
    ) -> tuple[np.ndarray, tuple[np.ndarray, ...]] | None:
        if not isinstance(self.base_kernel, RBFKernel):
            return None
        r_sq = pairwise_squared_euclidean_distance(X_arr, Y_arr)
        try:
            derivs = self.base_kernel._radial_derivatives(r_sq, max_order=max_order)
        except NotImplementedError:
            return None
        return r_sq, derivs

    def _try_rbf_zero_derivatives(
        self,
        *,
        max_order: int,
    ) -> tuple[np.ndarray, ...] | None:
        if not isinstance(self.base_kernel, RBFKernel):
            return None
        try:
            return self.base_kernel._radial_derivatives(
                np.zeros((1, 1), dtype=float),
                max_order=max_order,
            )
        except NotImplementedError:
            return None

    def _validated_direction(self, directions, points: np.ndarray, *, name: str) -> np.ndarray:
        arr = as_valid_point_matrix(directions, name=name)
        if arr.shape != points.shape:
            raise ValueError(
                f"{name} shape must match points; got {arr.shape} and {points.shape}."
            )
        return arr

    def _mixed(self, X, Y, alpha: MultiIndex, beta: MultiIndex) -> np.ndarray:
        return np.asarray(
            self._flat_product.derivative((X, Y), alpha + beta),
            dtype=float,
        )

    def eval(self, X, Y) -> np.ndarray:
        X_arr, Y_arr = self._validated_pair(X, Y)
        left, _, _ = self._weight_jet(X_arr)
        right, _, _ = self._weight_jet(Y_arr)
        return left[:, None] * self.base_kernel.eval(X_arr, Y_arr) * right[None, :]

    def diagonal(self, X) -> np.ndarray:
        X_arr = self._validated_points(X, name="X")
        weights, _, _ = self._weight_jet(X_arr)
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
        rbf = self._try_rbf_derivatives(X_arr, Y_arr, max_order=2)
        if rbf is not None:
            r_sq, (phi_0, phi_1, phi_2) = rbf
            wx, gx, lx = self._weight_jet(X_arr, need_grad=True, need_lap=True)
            wy, _, _ = self._weight_jet(Y_arr)
            assert gx is not None and lx is not None
            d = self.dimension
            gx_dot_diff = np.sum(gx * X_arr, axis=1, keepdims=True) - gx @ Y_arr.T
            lap_k = r_sq * phi_2 + d * phi_1
            result = lx[:, None] * phi_0
            result += 2.0 * gx_dot_diff * phi_1
            result += wx[:, None] * lap_k
            result *= wy[None, :]
            return result

        zero = (0,) * self.dimension
        orders, coefficients = self._second_order_terms(X_arr)
        right, _, _ = self._weight_jet(Y_arr)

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
        rbf = self._try_rbf_derivatives(X_arr, Y_arr, max_order=2)
        if rbf is not None:
            r_sq, (phi_0, phi_1, phi_2) = rbf
            wx, _, _ = self._weight_jet(X_arr)
            wy, gy, ly = self._weight_jet(Y_arr, need_grad=True, need_lap=True)
            assert gy is not None and ly is not None
            d = self.dimension
            gy_dot_diff = X_arr @ gy.T - np.sum(gy * Y_arr, axis=1)
            lap_k = r_sq * phi_2 + d * phi_1
            result = ly[None, :] * phi_0
            result -= 2.0 * gy_dot_diff * phi_1
            result += wy[None, :] * lap_k
            result *= wx[:, None]
            return result

        zero = (0,) * self.dimension
        left, _, _ = self._weight_jet(X_arr)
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
        rbf = self._try_rbf_derivatives(X_arr, Y_arr, max_order=4)
        if rbf is not None:
            r_sq, (phi_0, phi_1, phi_2, two_s_phi_3, four_s2_phi_4) = rbf
            wx, gx, lx = self._weight_jet(X_arr, need_grad=True, need_lap=True)
            wy, gy, ly = self._weight_jet(Y_arr, need_grad=True, need_lap=True)
            assert gx is not None and lx is not None
            assert gy is not None and ly is not None
            d = self.dimension
            gx_dot_diff = np.sum(gx * X_arr, axis=1, keepdims=True) - gx @ Y_arr.T
            gy_dot_diff = X_arr @ gy.T - np.sum(gy * Y_arr, axis=1)
            gx_dot_gy = gx @ gy.T
            lap_k = r_sq * phi_2 + d * phi_1
            lap_d_factor = (d + 2.0) * phi_2 + two_s_phi_3
            bilap_k = (
                d * (d + 2.0) * phi_2
                + 2.0 * (d + 2.0) * two_s_phi_3
                + four_s2_phi_4
            )
            result = (lx[:, None] * ly[None, :]) * phi_0
            result += 2.0 * (lx[:, None] * (-phi_1 * gy_dot_diff) + ly[None, :] * (phi_1 * gx_dot_diff))
            result += (lx[:, None] * wy[None, :] + wx[:, None] * ly[None, :]) * lap_k
            result -= 4.0 * (phi_1 * gx_dot_gy + phi_2 * (gx_dot_diff * gy_dot_diff))
            result += 2.0 * (
                wy[None, :] * (lap_d_factor * gx_dot_diff)
                - wx[:, None] * (lap_d_factor * gy_dot_diff)
            )
            result += (wx[:, None] * wy[None, :]) * bilap_k
            return result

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

    def directional_derivative_wrt_first(self, X, Y, directions_first) -> np.ndarray:
        X_arr, Y_arr = self._validated_pair(X, Y)
        A_arr = self._validated_direction(directions_first, X_arr, name="directions_first")
        rbf = self._try_rbf_derivatives(X_arr, Y_arr, max_order=1)
        if rbf is None:
            raise NotImplementedError(
                f"{type(self).__name__} requires a smooth RBF base_kernel for directional_derivative_wrt_first()."
            )
        _, (phi_0, phi_1) = rbf
        wx, gx, _ = self._weight_jet(X_arr, need_grad=True)
        wy, _, _ = self._weight_jet(Y_arr)
        assert gx is not None
        a_dot_gx = np.sum(A_arr * gx, axis=1)
        a_dot_diff = np.sum(A_arr * X_arr, axis=1, keepdims=True) - A_arr @ Y_arr.T
        return (a_dot_gx[:, None] * phi_0 + wx[:, None] * (phi_1 * a_dot_diff)) * wy[None, :]

    def directional_derivative_wrt_second(self, X, Y, directions_second) -> np.ndarray:
        X_arr, Y_arr = self._validated_pair(X, Y)
        B_arr = self._validated_direction(directions_second, Y_arr, name="directions_second")
        rbf = self._try_rbf_derivatives(X_arr, Y_arr, max_order=1)
        if rbf is None:
            raise NotImplementedError(
                f"{type(self).__name__} requires a smooth RBF base_kernel for directional_derivative_wrt_second()."
            )
        _, (phi_0, phi_1) = rbf
        wx, _, _ = self._weight_jet(X_arr)
        wy, gy, _ = self._weight_jet(Y_arr, need_grad=True)
        assert gy is not None
        b_dot_gy = np.sum(B_arr * gy, axis=1)
        b_dot_diff = X_arr @ B_arr.T - np.sum(B_arr * Y_arr, axis=1)
        return wx[:, None] * (b_dot_gy[None, :] * phi_0 - wy[None, :] * (phi_1 * b_dot_diff))

    def directional_second_derivative(
        self,
        X,
        Y,
        directions_first,
        directions_second,
    ) -> np.ndarray:
        X_arr, Y_arr = self._validated_pair(X, Y)
        A_arr = self._validated_direction(directions_first, X_arr, name="directions_first")
        B_arr = self._validated_direction(directions_second, Y_arr, name="directions_second")
        rbf = self._try_rbf_derivatives(X_arr, Y_arr, max_order=2)
        if rbf is None:
            raise NotImplementedError(
                f"{type(self).__name__} requires a smooth RBF base_kernel for directional_second_derivative()."
            )
        _, (phi_0, phi_1, phi_2) = rbf
        wx, gx, _ = self._weight_jet(X_arr, need_grad=True)
        wy, gy, _ = self._weight_jet(Y_arr, need_grad=True)
        assert gx is not None and gy is not None
        a_dot_gx = np.sum(A_arr * gx, axis=1)
        b_dot_gy = np.sum(B_arr * gy, axis=1)
        a_dot_diff = np.sum(A_arr * X_arr, axis=1, keepdims=True) - A_arr @ Y_arr.T
        b_dot_diff = X_arr @ B_arr.T - np.sum(B_arr * Y_arr, axis=1)
        a_dot_b = A_arr @ B_arr.T
        result = (a_dot_gx[:, None] * b_dot_gy[None, :]) * phi_0
        result -= (a_dot_gx[:, None] * wy[None, :]) * (phi_1 * b_dot_diff)
        result += (wx[:, None] * b_dot_gy[None, :]) * (phi_1 * a_dot_diff)
        result -= (wx[:, None] * wy[None, :]) * (phi_1 * a_dot_b + phi_2 * (a_dot_diff * b_dot_diff))
        return result

    def laplacian_directional_derivative(self, X, Y, directions_second) -> np.ndarray:
        X_arr, Y_arr = self._validated_pair(X, Y)
        B_arr = self._validated_direction(directions_second, Y_arr, name="directions_second")
        rbf = self._try_rbf_derivatives(X_arr, Y_arr, max_order=3)
        if rbf is None:
            raise NotImplementedError(
                f"{type(self).__name__} requires a smooth RBF base_kernel for laplacian_directional_derivative()."
            )
        r_sq, (phi_0, phi_1, phi_2, two_s_phi_3) = rbf
        wx, gx, lx = self._weight_jet(X_arr, need_grad=True, need_lap=True)
        wy, gy, _ = self._weight_jet(Y_arr, need_grad=True)
        assert gx is not None and lx is not None and gy is not None
        d = self.dimension
        b_dot_gy = np.sum(B_arr * gy, axis=1)
        gx_dot_diff = np.sum(gx * X_arr, axis=1, keepdims=True) - gx @ Y_arr.T
        b_dot_diff = X_arr @ B_arr.T - np.sum(B_arr * Y_arr, axis=1)
        gx_dot_b = gx @ B_arr.T
        lap_k = r_sq * phi_2 + d * phi_1
        lap_x_wk = lx[:, None] * phi_0 + 2.0 * (phi_1 * gx_dot_diff) + wx[:, None] * lap_k
        lap_x_dy_k = -((d + 2.0) * phi_2 + two_s_phi_3) * b_dot_diff
        grad_x_dy_k = -(phi_1 * gx_dot_b + phi_2 * (gx_dot_diff * b_dot_diff))
        return (
            lap_x_wk * b_dot_gy[None, :]
            + wy[None, :] * (
                lx[:, None] * (-phi_1 * b_dot_diff)
                + 2.0 * grad_x_dy_k
                + wx[:, None] * lap_x_dy_k
            )
        )

    def directional_derivative_laplacian(self, X, Y, directions_first) -> np.ndarray:
        X_arr, Y_arr = self._validated_pair(X, Y)
        A_arr = self._validated_direction(directions_first, X_arr, name="directions_first")
        rbf = self._try_rbf_derivatives(X_arr, Y_arr, max_order=3)
        if rbf is None:
            raise NotImplementedError(
                f"{type(self).__name__} requires a smooth RBF base_kernel for directional_derivative_laplacian()."
            )
        r_sq, (phi_0, phi_1, phi_2, two_s_phi_3) = rbf
        wx, gx, _ = self._weight_jet(X_arr, need_grad=True)
        wy, gy, ly = self._weight_jet(Y_arr, need_grad=True, need_lap=True)
        assert gx is not None and gy is not None and ly is not None
        d = self.dimension
        a_dot_gx = np.sum(A_arr * gx, axis=1)
        gy_dot_diff = X_arr @ gy.T - np.sum(gy * Y_arr, axis=1)
        a_dot_diff = np.sum(A_arr * X_arr, axis=1, keepdims=True) - A_arr @ Y_arr.T
        a_dot_gy = A_arr @ gy.T
        lap_k = r_sq * phi_2 + d * phi_1
        lap_y_kw = ly[None, :] * phi_0 - 2.0 * (phi_1 * gy_dot_diff) + wy[None, :] * lap_k
        dx_lap_y_k = ((d + 2.0) * phi_2 + two_s_phi_3) * a_dot_diff
        dx_grad_y_k = -(phi_1 * a_dot_gy + phi_2 * (a_dot_diff * gy_dot_diff))
        return (
            a_dot_gx[:, None] * lap_y_kw
            + wx[:, None] * (
                ly[None, :] * (phi_1 * a_dot_diff)
                + 2.0 * dx_grad_y_k
                + wy[None, :] * dx_lap_y_k
            )
        )

    def diagonal_laplacian_wrt_first(self, X) -> np.ndarray:
        X_arr = self._validated_points(X, name="X")
        derivs = self._try_rbf_zero_derivatives(max_order=1)
        if derivs is None:
            raise NotImplementedError(
                f"{type(self).__name__} requires a smooth RBF base_kernel for diagonal_laplacian_wrt_first()."
            )
        phi_0 = float(derivs[0][0, 0])
        phi_1 = float(derivs[1][0, 0])
        w, _, lap_w = self._weight_jet(X_arr, need_lap=True)
        assert lap_w is not None
        return w * lap_w * phi_0 + self.dimension * (w * w) * phi_1

    def diagonal_laplacian_wrt_second(self, X) -> np.ndarray:
        return self.diagonal_laplacian_wrt_first(X)

    def diagonal_bilaplacian(self, X) -> np.ndarray:
        X_arr = self._validated_points(X, name="X")
        derivs = self._try_rbf_zero_derivatives(max_order=4)
        if derivs is None:
            raise NotImplementedError(
                f"{type(self).__name__} requires a smooth RBF base_kernel for diagonal_bilaplacian()."
            )
        phi_0 = float(derivs[0][0, 0])
        phi_1 = float(derivs[1][0, 0])
        phi_2 = float(derivs[2][0, 0])
        w, grad_w, lap_w = self._weight_jet(X_arr, need_grad=True, need_lap=True)
        assert grad_w is not None and lap_w is not None
        d = self.dimension
        grad_sq = np.sum(grad_w * grad_w, axis=1)
        return (
            (lap_w * lap_w) * phi_0
            + (2.0 * d * w * lap_w - 4.0 * grad_sq) * phi_1
            + (d * (d + 2.0) * (w * w)) * phi_2
        )

    def diagonal_directional_wrt_first(self, X, directions_first) -> np.ndarray:
        X_arr = self._validated_points(X, name="X")
        A_arr = self._validated_direction(directions_first, X_arr, name="directions_first")
        derivs = self._try_rbf_zero_derivatives(max_order=1)
        if derivs is None:
            raise NotImplementedError(
                f"{type(self).__name__} requires a smooth RBF base_kernel for diagonal_directional_wrt_first()."
            )
        phi_0 = float(derivs[0][0, 0])
        w, grad_w, _ = self._weight_jet(X_arr, need_grad=True)
        assert grad_w is not None
        return w * np.sum(A_arr * grad_w, axis=1) * phi_0

    def diagonal_directional_wrt_second(self, X, directions_second) -> np.ndarray:
        return self.diagonal_directional_wrt_first(X, directions_second)

    def diagonal_directional_second(
        self,
        X,
        directions_first,
        directions_second,
    ) -> np.ndarray:
        X_arr = self._validated_points(X, name="X")
        A_arr = self._validated_direction(directions_first, X_arr, name="directions_first")
        B_arr = self._validated_direction(directions_second, X_arr, name="directions_second")
        derivs = self._try_rbf_zero_derivatives(max_order=2)
        if derivs is None:
            raise NotImplementedError(
                f"{type(self).__name__} requires a smooth RBF base_kernel for diagonal_directional_second()."
            )
        phi_0 = float(derivs[0][0, 0])
        phi_1 = float(derivs[1][0, 0])
        w, grad_w, _ = self._weight_jet(X_arr, need_grad=True)
        assert grad_w is not None
        a_dot_g = np.sum(A_arr * grad_w, axis=1)
        b_dot_g = np.sum(B_arr * grad_w, axis=1)
        a_dot_b = np.sum(A_arr * B_arr, axis=1)
        return (a_dot_g * b_dot_g) * phi_0 - (w * w) * a_dot_b * phi_1

    def diagonal_laplacian_directional(self, X, directions_second) -> np.ndarray:
        X_arr = self._validated_points(X, name="X")
        B_arr = self._validated_direction(directions_second, X_arr, name="directions_second")
        derivs = self._try_rbf_zero_derivatives(max_order=3)
        if derivs is None:
            raise NotImplementedError(
                f"{type(self).__name__} requires a smooth RBF base_kernel for diagonal_laplacian_directional()."
            )
        phi_0 = float(derivs[0][0, 0])
        phi_1 = float(derivs[1][0, 0])
        w, grad_w, lap_w = self._weight_jet(X_arr, need_grad=True, need_lap=True)
        assert grad_w is not None and lap_w is not None
        b_dot_g = np.sum(B_arr * grad_w, axis=1)
        return b_dot_g * (lap_w * phi_0 + (self.dimension - 2.0) * w * phi_1)

    def diagonal_directional_laplacian(self, X, directions_first) -> np.ndarray:
        return self.diagonal_laplacian_directional(X, directions_first)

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
