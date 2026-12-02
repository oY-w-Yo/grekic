"""Registry for primitive functional-pair evaluations on kernels."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .data import (
    DirectionalDerivativeFunctional,
    LaplacianFunctional,
    LinearFunctional,
    ValueFunctional,
)
from ..kernel.kernels import Kernel


FunctionalPairEvaluator = Callable[
    [Kernel, LinearFunctional, np.ndarray, LinearFunctional, np.ndarray],
    np.ndarray,
]
FunctionalPairDiagonalEvaluator = Callable[
    [Kernel, LinearFunctional, LinearFunctional, np.ndarray],
    np.ndarray,
]


class FunctionalPairRegistry:
    """Map directed pairs of functional types to primitive evaluators.

    Lookup is intentionally based on the exact concrete functional types.
    Linear-combination expansion and validation of points or returned matrices
    belong to the generalized-kernel evaluator rather than this registry.
    """

    def __init__(self) -> None:
        self._evaluators: dict[
            tuple[type[LinearFunctional], type[LinearFunctional]],
            FunctionalPairEvaluator,
        ] = {}
        self._diagonal_evaluators: dict[
            tuple[type[LinearFunctional], type[LinearFunctional]],
            FunctionalPairDiagonalEvaluator,
        ] = {}

    def register(
        self,
        row_type: type[LinearFunctional],
        column_type: type[LinearFunctional],
        evaluator: FunctionalPairEvaluator,
        *,
        diagonal_evaluator: FunctionalPairDiagonalEvaluator | None = None,
    ) -> None:
        """Register an evaluator for one directed functional-type pair."""
        self._validate_functional_type(row_type, name="row_type")
        self._validate_functional_type(column_type, name="column_type")
        if not callable(evaluator):
            raise TypeError("evaluator must be callable.")
        if diagonal_evaluator is not None and not callable(diagonal_evaluator):
            raise TypeError("diagonal_evaluator must be callable or None.")

        key = (row_type, column_type)
        if key in self._evaluators:
            raise ValueError(
                "An evaluator is already registered for "
                f"{row_type.__name__} x {column_type.__name__}."
            )
        self._evaluators[key] = evaluator
        if diagonal_evaluator is not None:
            self._diagonal_evaluators[key] = diagonal_evaluator

    def resolve(
        self,
        row_functional: LinearFunctional,
        column_functional: LinearFunctional,
    ) -> FunctionalPairEvaluator:
        """Return the evaluator registered for the exact functional types."""
        self._validate_functional(row_functional, name="row_functional")
        self._validate_functional(column_functional, name="column_functional")

        key = (type(row_functional), type(column_functional))
        try:
            return self._evaluators[key]
        except KeyError:
            raise NotImplementedError(
                "No functional-pair evaluator is registered for "
                f"{row_functional.name} ({type(row_functional).__name__}) x "
                f"{column_functional.name} "
                f"({type(column_functional).__name__})."
            ) from None

    def supports(
        self,
        row_functional: LinearFunctional,
        column_functional: LinearFunctional,
    ) -> bool:
        """Return whether the exact functional-type pair is registered."""
        self._validate_functional(row_functional, name="row_functional")
        self._validate_functional(column_functional, name="column_functional")
        return (type(row_functional), type(column_functional)) in self._evaluators

    def resolve_diagonal(
        self,
        row_functional: LinearFunctional,
        column_functional: LinearFunctional,
    ) -> FunctionalPairDiagonalEvaluator | None:
        """Return the optional aligned-diagonal evaluator for a pair.

        The primitive matrix pair must be registered. A ``None`` result means
        that callers should use their generic aligned-point fallback.
        """
        self.resolve(row_functional, column_functional)
        key = (type(row_functional), type(column_functional))
        return self._diagonal_evaluators.get(key)

    def copy(self) -> FunctionalPairRegistry:
        """Return an independently extensible registry with the same entries."""
        result = FunctionalPairRegistry()
        result._evaluators.update(self._evaluators)
        result._diagonal_evaluators.update(self._diagonal_evaluators)
        return result

    @staticmethod
    def _validate_functional_type(value, *, name: str) -> None:
        if not isinstance(value, type) or not issubclass(value, LinearFunctional):
            raise TypeError(f"{name} must be a LinearFunctional type.")

    @staticmethod
    def _validate_functional(value, *, name: str) -> None:
        if not isinstance(value, LinearFunctional):
            raise TypeError(f"{name} must be a LinearFunctional.")


def _evaluate_value_value(
    kernel: Kernel,
    row_functional: LinearFunctional,
    row_points: np.ndarray,
    column_functional: LinearFunctional,
    column_points: np.ndarray,
) -> np.ndarray:
    del row_functional, column_functional
    return kernel.eval(row_points, column_points)


def _evaluate_laplacian_value(
    kernel: Kernel,
    row_functional: LinearFunctional,
    row_points: np.ndarray,
    column_functional: LinearFunctional,
    column_points: np.ndarray,
) -> np.ndarray:
    del row_functional, column_functional
    return kernel.laplacian_wrt_first(row_points, column_points)


def _evaluate_value_laplacian(
    kernel: Kernel,
    row_functional: LinearFunctional,
    row_points: np.ndarray,
    column_functional: LinearFunctional,
    column_points: np.ndarray,
) -> np.ndarray:
    del row_functional, column_functional
    return kernel.laplacian_wrt_second(row_points, column_points)


def _evaluate_laplacian_laplacian(
    kernel: Kernel,
    row_functional: LinearFunctional,
    row_points: np.ndarray,
    column_functional: LinearFunctional,
    column_points: np.ndarray,
) -> np.ndarray:
    del row_functional, column_functional
    return kernel.bilaplacian(row_points, column_points)


def _evaluate_directional_value(
    kernel: Kernel,
    row_functional: LinearFunctional,
    row_points: np.ndarray,
    column_functional: LinearFunctional,
    column_points: np.ndarray,
) -> np.ndarray:
    del column_functional
    assert isinstance(row_functional, DirectionalDerivativeFunctional)
    return kernel.directional_derivative_wrt_first(
        row_points,
        column_points,
        row_functional.directions,
    )


def _evaluate_value_directional(
    kernel: Kernel,
    row_functional: LinearFunctional,
    row_points: np.ndarray,
    column_functional: LinearFunctional,
    column_points: np.ndarray,
) -> np.ndarray:
    del row_functional
    assert isinstance(column_functional, DirectionalDerivativeFunctional)
    return kernel.directional_derivative_wrt_second(
        row_points,
        column_points,
        column_functional.directions,
    )


def _evaluate_directional_directional(
    kernel: Kernel,
    row_functional: LinearFunctional,
    row_points: np.ndarray,
    column_functional: LinearFunctional,
    column_points: np.ndarray,
) -> np.ndarray:
    assert isinstance(row_functional, DirectionalDerivativeFunctional)
    assert isinstance(column_functional, DirectionalDerivativeFunctional)
    return kernel.directional_second_derivative(
        row_points,
        column_points,
        row_functional.directions,
        column_functional.directions,
    )


def _evaluate_laplacian_directional(
    kernel: Kernel,
    row_functional: LinearFunctional,
    row_points: np.ndarray,
    column_functional: LinearFunctional,
    column_points: np.ndarray,
) -> np.ndarray:
    del row_functional
    assert isinstance(column_functional, DirectionalDerivativeFunctional)
    return kernel.laplacian_directional_derivative(
        row_points,
        column_points,
        column_functional.directions,
    )


def _evaluate_directional_laplacian(
    kernel: Kernel,
    row_functional: LinearFunctional,
    row_points: np.ndarray,
    column_functional: LinearFunctional,
    column_points: np.ndarray,
) -> np.ndarray:
    del column_functional
    assert isinstance(row_functional, DirectionalDerivativeFunctional)
    return kernel.directional_derivative_laplacian(
        row_points,
        column_points,
        row_functional.directions,
    )


def _diagonal_value_value(
    kernel: Kernel,
    row_functional: LinearFunctional,
    column_functional: LinearFunctional,
    points: np.ndarray,
) -> np.ndarray:
    del row_functional, column_functional
    return kernel.diagonal(points)


def _diagonal_laplacian_value(
    kernel: Kernel,
    row_functional: LinearFunctional,
    column_functional: LinearFunctional,
    points: np.ndarray,
) -> np.ndarray:
    del row_functional, column_functional
    return kernel.diagonal_laplacian_wrt_first(points)


def _diagonal_value_laplacian(
    kernel: Kernel,
    row_functional: LinearFunctional,
    column_functional: LinearFunctional,
    points: np.ndarray,
) -> np.ndarray:
    del row_functional, column_functional
    return kernel.diagonal_laplacian_wrt_second(points)


def _diagonal_laplacian_laplacian(
    kernel: Kernel,
    row_functional: LinearFunctional,
    column_functional: LinearFunctional,
    points: np.ndarray,
) -> np.ndarray:
    del row_functional, column_functional
    return kernel.diagonal_bilaplacian(points)


def _diagonal_directional_value(
    kernel: Kernel,
    row_functional: LinearFunctional,
    column_functional: LinearFunctional,
    points: np.ndarray,
) -> np.ndarray:
    del column_functional
    assert isinstance(row_functional, DirectionalDerivativeFunctional)
    return kernel.diagonal_directional_wrt_first(points, row_functional.directions)


def _diagonal_value_directional(
    kernel: Kernel,
    row_functional: LinearFunctional,
    column_functional: LinearFunctional,
    points: np.ndarray,
) -> np.ndarray:
    del row_functional
    assert isinstance(column_functional, DirectionalDerivativeFunctional)
    return kernel.diagonal_directional_wrt_second(points, column_functional.directions)


def _diagonal_directional_directional(
    kernel: Kernel,
    row_functional: LinearFunctional,
    column_functional: LinearFunctional,
    points: np.ndarray,
) -> np.ndarray:
    assert isinstance(row_functional, DirectionalDerivativeFunctional)
    assert isinstance(column_functional, DirectionalDerivativeFunctional)
    return kernel.diagonal_directional_second(
        points,
        row_functional.directions,
        column_functional.directions,
    )


def _diagonal_laplacian_directional(
    kernel: Kernel,
    row_functional: LinearFunctional,
    column_functional: LinearFunctional,
    points: np.ndarray,
) -> np.ndarray:
    del row_functional
    assert isinstance(column_functional, DirectionalDerivativeFunctional)
    return kernel.diagonal_laplacian_directional(points, column_functional.directions)


def _diagonal_directional_laplacian(
    kernel: Kernel,
    row_functional: LinearFunctional,
    column_functional: LinearFunctional,
    points: np.ndarray,
) -> np.ndarray:
    del column_functional
    assert isinstance(row_functional, DirectionalDerivativeFunctional)
    return kernel.diagonal_directional_laplacian(points, row_functional.directions)


def create_default_functional_pair_registry() -> FunctionalPairRegistry:
    """Create an independent registry containing the built-in pairs."""
    registry = FunctionalPairRegistry()
    registry.register(
        ValueFunctional,
        ValueFunctional,
        _evaluate_value_value,
        diagonal_evaluator=_diagonal_value_value,
    )
    registry.register(
        LaplacianFunctional,
        ValueFunctional,
        _evaluate_laplacian_value,
        diagonal_evaluator=_diagonal_laplacian_value,
    )
    registry.register(
        ValueFunctional,
        LaplacianFunctional,
        _evaluate_value_laplacian,
        diagonal_evaluator=_diagonal_value_laplacian,
    )
    registry.register(
        LaplacianFunctional,
        LaplacianFunctional,
        _evaluate_laplacian_laplacian,
        diagonal_evaluator=_diagonal_laplacian_laplacian,
    )
    registry.register(
        DirectionalDerivativeFunctional,
        ValueFunctional,
        _evaluate_directional_value,
        diagonal_evaluator=_diagonal_directional_value,
    )
    registry.register(
        ValueFunctional,
        DirectionalDerivativeFunctional,
        _evaluate_value_directional,
        diagonal_evaluator=_diagonal_value_directional,
    )
    registry.register(
        DirectionalDerivativeFunctional,
        DirectionalDerivativeFunctional,
        _evaluate_directional_directional,
        diagonal_evaluator=_diagonal_directional_directional,
    )
    registry.register(
        LaplacianFunctional,
        DirectionalDerivativeFunctional,
        _evaluate_laplacian_directional,
        diagonal_evaluator=_diagonal_laplacian_directional,
    )
    registry.register(
        DirectionalDerivativeFunctional,
        LaplacianFunctional,
        _evaluate_directional_laplacian,
        diagonal_evaluator=_diagonal_directional_laplacian,
    )
    return registry
