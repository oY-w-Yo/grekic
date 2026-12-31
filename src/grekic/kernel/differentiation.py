"""Recursive numerical differentiation of products of known functions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from itertools import product
from math import comb
from typing import Any

import numpy as np

from ..utils.validation import (
    _as_finite_float_array,
    _is_integer,
    validate_positive_int,
)

MultiIndex = tuple[int, ...]
DerivativeFunction = Callable[[Any], Any]
DerivativeCache = dict[tuple[int, MultiIndex], np.ndarray]


def _axis(d, i, order=1):
    return (0,) * i + (order,) + (0,) * (d - i - 1)


@dataclass(slots=True)
class _DifferentialOperator:
    """Coefficients of a bound linear differential operator, grouped by index.

    The three dense slots are disjoint from remaining_partials. Only populated
    slots allocate storage. No formula availability or kernel identity enters here.
    """

    shape: tuple[int, int]
    value: np.ndarray | None = None
    gradient: np.ndarray | None = None
    diagonal_hessian: np.ndarray | None = None
    remaining_partials: dict[MultiIndex, np.ndarray] = field(default_factory=dict)

    @classmethod
    def from_compact(cls, shape, value, gradient, laplacian):
        q = None if laplacian is None else np.broadcast_to(laplacian[:, None], shape)
        return cls(shape, value, gradient, q)

    def compact(self):
        """Return the coefficients of I, grad, Δ if the whole block permits it."""
        if self.remaining_partials:
            return None
        q = self.diagonal_hessian
        if q is not None and not np.all(q == q[:, :1]):
            return None
        return self.value, self.gradient, None if q is None else q[:, 0]

    def _accumulate(self, name, term):
        old = getattr(self, name)
        setattr(self, name, term if old is None else old + term)

    def add_gradient(self, vector):
        self._accumulate("gradient", vector)

    def add_laplacian(self, coefficient):
        self._accumulate("diagonal_hessian", np.broadcast_to(coefficient[:, None], self.shape))

    def add_partial(self, index, coefficient):
        order = sum(index)
        if not order:
            self._accumulate("value", coefficient)
        elif order == 1 or (order == 2 and 2 in index):
            name = "gradient" if order == 1 else "diagonal_hessian"
            data = getattr(self, name)
            # Broadcast arrays and caller-owned directions may be read-only.
            data = np.zeros(self.shape) if data is None else data.copy()
            data[:, index.index(order)] += coefficient
            setattr(self, name, data)
        else:
            old = self.remaining_partials.get(index)
            self.remaining_partials[index] = coefficient if old is None else old + coefficient

    def reduced(self):
        """Discard exactly zero slots only after collecting all contributions."""
        for name in ("value", "gradient", "diagonal_hessian"):
            data = getattr(self, name)
            if data is not None and not np.any(data):
                setattr(self, name, None)
        self.remaining_partials = {k: v for k, v in self.remaining_partials.items() if np.any(v)}
        return self

    def __bool__(self):
        return (
            self.value is not None
            or self.gradient is not None
            or self.diagonal_hessian is not None
            or bool(self.remaining_partials)
        )

    def restrict(self, indices):
        selection = np.asarray(indices)
        if selection.dtype == np.bool_:
            if selection.shape != (self.shape[0],):
                raise ValueError("Boolean mask must have one entry per operator row.")
            indices = np.flatnonzero(selection)

        def take(data):
            return None if data is None else data[indices]

        return _DifferentialOperator(
            (len(indices), self.shape[1]),
            take(self.value),
            take(self.gradient),
            take(self.diagonal_hessian),
            {k: v[indices] for k, v in self.remaining_partials.items()},
        ).reduced()

    def components(self):
        """Split into disjoint value, direction, row-wise trace and other partials."""
        if self.value is not None:
            yield 0, _DifferentialOperator(self.shape, value=self.value)
        if self.gradient is not None:
            yield 1, _DifferentialOperator(self.shape, gradient=self.gradient)
        q = self.diagonal_hessian
        if q is not None:
            uniform = np.all(q == q[:, :1], axis=1)
            if np.any(uniform & (q[:, 0] != 0)):
                yield (
                    2,
                    _DifferentialOperator(
                        self.shape, diagonal_hessian=np.where(uniform[:, None], q, 0.0)
                    ),
                )
            q = None if uniform.all() else np.where(uniform[:, None], 0.0, q)
        if q is not None or self.remaining_partials:
            yield (
                None,
                _DifferentialOperator(
                    self.shape,
                    diagonal_hessian=q,
                    remaining_partials=self.remaining_partials,
                ),
            )

    def partials(self):
        d = self.shape[1]
        if self.value is not None:
            yield (0,) * d, self.value
        for order, data in enumerate((self.gradient, self.diagonal_hessian), 1):
            if data is not None:
                for i in range(d):
                    if np.any(data[:, i]):
                        yield _axis(d, i, order), data[:, i]
        yield from self.remaining_partials.items()

    def orders(self):
        """Highest active order on each row, or -1 for the zero operator."""
        orders = np.full(self.shape[0], -1, dtype=int)
        if self.value is not None:
            orders[self.value != 0] = 0
        for order, data in enumerate((self.gradient, self.diagonal_hessian), 1):
            if data is not None:
                orders[np.any(data, axis=1)] = order
        for index, coeff in self.remaining_partials.items():
            order = sum(index)
            # Two active orders are added before checking a mixed derivative.
            if order > np.iinfo(int).max // 2 and orders.dtype != object:
                orders = orders.astype(object)
            np.maximum(orders, order, out=orders, where=coeff != 0)
        return orders


class DerivativeUnavailableError(NotImplementedError):
    """Raised when a leaf function does not provide a requested derivative."""


def validate_multi_index(
    multi_index,
    *,
    dimension: int | None = None,
    name: str = "multi_index",
) -> MultiIndex:
    """Return a validated tuple of nonnegative derivative orders."""
    try:
        values = tuple(multi_index)
    except TypeError as exc:
        raise TypeError(f"{name} must be an iterable of nonnegative integers.") from exc
    if dimension is not None:
        dimension = validate_positive_int(dimension, name="dimension")
    if dimension is not None and len(values) != dimension:
        raise ValueError(f"{name} must have length {dimension}; got {len(values)}.")
    if not values:
        raise ValueError(f"{name} must contain at least one derivative order.")
    result = []
    for value in values:
        if not _is_integer(value):
            if isinstance(value, (bool, np.bool_)):
                raise TypeError(f"{name} must contain integers, not booleans.")
            raise TypeError(f"{name} must contain only integers.")
        if value < 0:
            raise ValueError(f"{name} must contain only nonnegative orders.")
        result.append(int(value))
    return tuple(result)


def sub_multi_indices(multi_index: MultiIndex):
    """Iterate over all componentwise sub-multi-indices."""
    alpha = validate_multi_index(multi_index)
    yield from _sub_indices(alpha)


def _sub_indices(alpha):
    return product(*(range(order + 1) for order in alpha))


def multi_binomial(alpha: MultiIndex, beta: MultiIndex) -> int:
    """Return the multi-index binomial coefficient ``alpha choose beta``."""
    alpha = validate_multi_index(alpha, name="alpha")
    beta = validate_multi_index(beta, dimension=len(alpha), name="beta")
    if any(right > left for left, right in zip(alpha, beta)):
        return 0
    return _binomial(alpha, beta)


def _binomial(alpha, beta):
    """Here beta is a sub-index of validated alpha."""
    result = 1
    for left, right in zip(alpha, beta):
        result *= comb(left, right)
    return result


class DifferentiableFunction(ABC):
    """A numerical function that supplies derivatives by multi-index."""

    def __init__(self, dimension: int) -> None:
        if not _is_integer(dimension):
            raise TypeError("dimension must be a positive integer.")
        if int(dimension) <= 0:
            raise ValueError("dimension must be a positive integer.")
        self._dimension = int(dimension)

    @property
    def dimension(self) -> int:
        return self._dimension

    def derivative(self, argument, multi_index) -> np.ndarray:
        """Evaluate a derivative with a fresh cache for this request."""
        alpha = validate_multi_index(
            multi_index,
            dimension=self.dimension,
        )
        return np.asarray(
            self._derivative(argument, alpha, cache={}),
            dtype=float,
        )

    def _derivative(
        self,
        argument,
        multi_index: MultiIndex,
        cache: DerivativeCache,
    ) -> np.ndarray:
        key = (id(self), multi_index)
        if key not in cache:
            cache[key] = _as_finite_float_array(
                self._evaluate_derivative(argument, multi_index, cache),
                name=f"derivative {multi_index}",
            )
        return cache[key]

    def _component_derivative(self, argument, multi_index, cache):
        """Share a request cache without bypassing a factor's public definition."""
        if type(self).derivative is DifferentiableFunction.derivative:
            return self._derivative(argument, multi_index, cache)
        key = (id(self), multi_index)
        if key not in cache:
            # An override may itself call super().derivative with a fresh cache.
            cache[key] = _as_finite_float_array(
                self.derivative(argument, multi_index), name=f"derivative {multi_index}"
            )
        return cache[key]

    @abstractmethod
    def _evaluate_derivative(
        self,
        argument,
        multi_index: MultiIndex,
        cache: DerivativeCache,
    ) -> np.ndarray:
        """Evaluate one derivative, using ``cache`` for recursive requests."""
        ...

    def __mul__(self, other):
        if not isinstance(other, DifferentiableFunction):
            return NotImplemented
        return ProductDifferentiableFunction(self, other)


class AnalyticDifferentiableFunction(DifferentiableFunction):
    """Leaf function with explicitly supplied derivative callables."""

    def __init__(
        self,
        *,
        dimension: int,
        derivatives: Mapping[MultiIndex, DerivativeFunction],
        name: str = "analytic_function",
    ) -> None:
        super().__init__(dimension)
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name must be a non-empty string.")
        validated: dict[MultiIndex, DerivativeFunction] = {}
        for multi_index, derivative_function in derivatives.items():
            alpha = validate_multi_index(
                multi_index,
                dimension=self.dimension,
                name="derivative multi_index",
            )
            if not callable(derivative_function):
                raise TypeError(f"Derivative provider for {alpha} must be callable.")
            validated[alpha] = derivative_function
        if tuple(0 for _ in range(self.dimension)) not in validated:
            raise ValueError("derivatives must provide the zero-order value.")
        self._derivatives = validated
        self._name = name.strip()

    @property
    def name(self) -> str:
        return self._name

    def _evaluate_derivative(
        self,
        argument,
        multi_index: MultiIndex,
        cache: DerivativeCache,
    ) -> np.ndarray:
        del cache
        try:
            derivative_function = self._derivatives[multi_index]
        except KeyError as exc:
            raise DerivativeUnavailableError(
                f"{self.name} does not provide derivative {multi_index}."
            ) from exc
        return derivative_function(argument)


def _align_scalar_rows(a, b):
    """Pointwise scalars may be vectors or columns, never an outer product."""
    if a.ndim == 1 and b.shape == (a.size, 1):
        return a, b[:, 0]
    if b.ndim == 1 and a.shape == (b.size, 1):
        return a[:, 0], b
    return a, b


class ProductDifferentiableFunction(DifferentiableFunction):
    """Product of two differentiable functions using multi-index Leibniz rule."""

    def __init__(
        self,
        left: DifferentiableFunction,
        right: DifferentiableFunction,
    ) -> None:
        if not isinstance(left, DifferentiableFunction):
            raise TypeError("left must be a DifferentiableFunction.")
        if not isinstance(right, DifferentiableFunction):
            raise TypeError("right must be a DifferentiableFunction.")
        if left.dimension != right.dimension:
            raise ValueError(
                "Product factors must have the same dimension; "
                f"got {left.dimension} and {right.dimension}."
            )
        super().__init__(left.dimension)
        self.left = left
        self.right = right

    def _evaluate_derivative(
        self,
        argument,
        multi_index: MultiIndex,
        cache: DerivativeCache,
    ) -> np.ndarray:
        result = None
        for left_index in _sub_indices(multi_index):
            right_index = tuple(
                total - left_order for total, left_order in zip(multi_index, left_index)
            )
            left = self.left._component_derivative(argument, left_index, cache)
            right = self.right._component_derivative(argument, right_index, cache)
            # Kernel products use paired arguments with intentional row/column lifting.
            if isinstance(argument, np.ndarray) and argument.ndim == 2:
                n = len(argument)
                for factor in (left, right):
                    if factor.shape not in ((n,), (n, 1)):
                        raise ValueError(
                            f"Product factor must return one scalar per point, got {factor.shape}."
                        )
            left, right = _align_scalar_rows(left, right)
            term = _binomial(multi_index, left_index) * left * right
            if result is None:
                result = np.asarray(term, dtype=float)
            else:
                result, term = _align_scalar_rows(result, term)
                result = result + term
        assert result is not None
        return result


def product_function(
    left: DifferentiableFunction,
    right: DifferentiableFunction,
) -> ProductDifferentiableFunction:
    """Construct a recursively differentiable product."""
    return ProductDifferentiableFunction(left, right)
