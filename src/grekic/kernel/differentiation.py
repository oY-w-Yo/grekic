"""Recursive numerical differentiation of products of known functions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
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
            term = (
                _binomial(multi_index, left_index)
                * self.left._derivative(argument, left_index, cache)
                * self.right._derivative(argument, right_index, cache)
            )
            result = np.array(term, dtype=float, copy=True) if result is None else result + term
        assert result is not None
        return result


def product_function(
    left: DifferentiableFunction,
    right: DifferentiableFunction,
) -> ProductDifferentiableFunction:
    """Construct a recursively differentiable product."""
    return ProductDifferentiableFunction(left, right)
