"""Multiplicatively weighted kernels and their differential evaluations."""

from __future__ import annotations

from dataclasses import dataclass, field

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
    _axis,
    _binomial,
    _DifferentialOperator,
    _sub_indices,
)
from .functionals import (
    DirectionalDerivativeFunctional,
    LaplacianFunctional,
    PartialDerivativeFunctional,
    ValueFunctional,
)
from .kernels import (
    Kernel,
    _apply_partials,
    _BatchedPartials,
    _indices,
    _OperatorMethods,
)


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


class _WeightJet:
    """One weight on one fixed input, reusable during a single request."""

    def __init__(self, weight, points):
        self.weight = weight
        self.points = points
        self.cache = {}
        self.d = weight.dimension
        self.value = self[(0,) * self.d]

    def __getitem__(self, orders):
        value = self.weight._component_derivative(self.points, orders, self.cache)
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
        """Collect the coefficients of L(w f) before asking for base derivatives."""
        a, b, q = operator.value, operator.gradient, operator.diagonal_hessian
        w = self.value
        value = a * w if a is not None else np.zeros_like(w)
        direction = b * w[:, None] if b is not None else None
        if q is not None and direction is None:
            direction = np.zeros_like(self.points)
        if b is not None or q is not None:
            for i in range(self.d):
                active = (b[:, i] != 0) if b is not None else False
                if q is not None:
                    active = active | (q[:, i] != 0)
                if not np.any(active):
                    continue
                derivative = self._active_derivative(_axis(self.d, i), active)
                if b is not None:
                    value += b[:, i] * derivative
                if q is not None:
                    c = q[:, i]
                    direction[:, i] += 2 * c * derivative
                    value += c * self._active_derivative(_axis(self.d, i, 2), c != 0)

        result = _DifferentialOperator(
            operator.shape, value, direction, None if q is None else q * w[:, None]
        )
        for alpha, multiplier in operator.remaining_partials.items():
            active = multiplier != 0
            for beta in _sub_indices(alpha):
                orders = tuple(a - b for a, b in zip(alpha, beta))
                derivative = self._active_derivative(orders, active)
                result.add_partial(beta, multiplier * _binomial(alpha, beta) * derivative)
        return result.reduced()

    def transform_partial(self, alpha):
        operator = _DifferentialOperator(self.points.shape)
        operator.add_partial(alpha, np.ones(len(self.points)))
        return self.transform(operator)

    def terms(self, functional):
        """Apply one weight to a single bound primitive, retaining its dispatch type."""
        kind = type(functional)
        if kind is PartialDerivativeFunctional and any(functional.multi_index):
            for index, coefficient in self.transform_partial(functional.multi_index).partials():
                term = PartialDerivativeFunctional(index) if any(index) else ValueFunctional()
                yield coefficient, term
            return
        if kind in (DirectionalDerivativeFunctional, LaplacianFunctional):
            op = _DifferentialOperator(self.points.shape)
            if kind is DirectionalDerivativeFunctional:
                op.add_gradient(functional.directions)
            else:
                op.add_laplacian(np.ones(len(self.points)))
            transformed = self.transform(op)
            if transformed.value is not None:
                yield transformed.value, ValueFunctional()
            if kind is LaplacianFunctional and transformed.gradient is not None:
                grad = transformed.gradient / 2
                yield np.where(np.any(grad, axis=1), 2., 0.), DirectionalDerivativeFunctional(grad)
        elif kind not in (ValueFunctional, PartialDerivativeFunctional):
            raise TypeError("Only built-in differential functionals have a weight transform.")
        if np.any(self.value):
            # In particular, an explicit P_0 remains a P_0, even for w = 1.
            yield self.value, functional


@dataclass(frozen=True, kw_only=True)
class MultiplicativelyWeightedKernel(_BatchedPartials, _OperatorMethods, Kernel):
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
    def max_observation_order(self):
        if type(self) is MultiplicativelyWeightedKernel:
            return self.base_kernel.max_observation_order
        return None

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
        cls = type(self)
        if (
            cls.eval is not MultiplicativelyWeightedKernel.eval
            and cls.diagonal is MultiplicativelyWeightedKernel.diagonal
        ):
            return self._diagonal_from_values(x)
        values = _checked_result(self.base_kernel.diagonal(x), (len(x),))
        w = self._weight_values(x)
        return (w * values) * w

    def _eval_named(self, X, Y, left, right, *, diagonal=False):
        x, y = self._validated_pair(X, Y)
        if type(self) is not MultiplicativelyWeightedKernel:
            return _apply_partials(self, x, y, left, right, diagonal)
        a = _DifferentialOperator.from_compact(x.shape, *left)
        b = _DifferentialOperator.from_compact(y.shape, *right)
        return self._apply_weight(x, y, a, b, diagonal)

    def _eval_operators(self, x, y, a, b, *, diagonal=False):
        if type(self) is not MultiplicativelyWeightedKernel:
            return super()._eval_operators(x, y, a, b, diagonal=diagonal)
        x, y = self._validated_pair(x, y)
        rows = a.orders() >= 0
        cols = b.orders() >= 0
        if diagonal:
            active = rows & cols
            if not active.all():
                out = np.zeros(len(x))
                if active.any():
                    points = x[active]
                    out[active] = self._apply_weight(
                        points, points, a.restrict(active), b.restrict(active), True
                    )
                return out
        elif not (rows.all() and cols.all()):
            out = np.zeros((len(x), len(y)))
            if rows.any() and cols.any():
                out[np.ix_(rows, cols)] = self._apply_weight(
                    x[rows], y[cols], a.restrict(rows), b.restrict(cols), False
                )
            return out
        return self._apply_weight(x, y, a, b, diagonal)

    def _apply_weight(self, x, y, a, b, diagonal):
        u, v = self._jets(x, y)
        return self.base_kernel._eval_operators(
            x, y, u.transform(a), v.transform(b), diagonal=diagonal
        )

    def _partial_blocks(self, X, Y, requests):
        """Share weight derivatives while the base chooses its evaluation path."""
        x, y = self._validated_pair(X, Y)
        cls = type(self)
        if (
            cls.eval is not MultiplicativelyWeightedKernel.eval
            and cls.partial_derivative is _BatchedPartials.partial_derivative
            and cls.partial_derivatives is _BatchedPartials.partial_derivatives
        ):
            for alpha, beta in requests:
                alpha, beta = _indices(alpha, beta, self.dimension)
                yield Kernel.partial_derivative(self, x, y, alpha, beta)
            return
        u, v = self._jets(x, y)

        def transformed():
            for a, b in requests:
                a, b = _indices(a, b, self.dimension)
                yield u.transform_partial(a), v.transform_partial(b)

        yield from self.base_kernel._operator_batch(x, y, transformed())

    def gradient_wrt_first(self, X, Y):
        return self._gradient_from_partials(*self._validated_pair(X, Y), second=False)

    def gradient_wrt_second(self, X, Y):
        return self._gradient_from_partials(*self._validated_pair(X, Y), second=True)

    def is_spd_on(self, points) -> bool:
        points_arr = self._validated_points(points, name="points")
        if type(self) is not MultiplicativelyWeightedKernel:
            return super().is_spd_on(points_arr)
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
