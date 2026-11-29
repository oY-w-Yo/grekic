"""Evaluation and assembly of generalized kernel matrices."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .data import (
    CollocationData,
    FunctionalConditions,
    LinearCombinationFunctional,
    LinearFunctional,
)
from .functional_registry import (
    FunctionalPairRegistry,
    create_default_functional_pair_registry,
)
from ..kernel.kernels import Kernel
from ..utils.validation import _as_valid_finite_point_matrix, validate_index_range


@dataclass(frozen=True)
class GeneralizedKernelEvaluator:
    """Evaluate kernels under linear functionals on both arguments.

    Primitive functional pairs are delegated to ``pair_registry``. Finite
    linear combinations are expanded recursively before primitive dispatch.
    The same evaluation mechanism is used to assemble collocation matrices,
    diagonals, and columns.
    """

    kernel: Kernel
    pair_registry: FunctionalPairRegistry = field(
        default_factory=create_default_functional_pair_registry
    )

    def __post_init__(self) -> None:
        if not isinstance(self.kernel, Kernel):
            raise TypeError("kernel must be a Kernel.")
        if not isinstance(self.pair_registry, FunctionalPairRegistry):
            raise TypeError("pair_registry must be a FunctionalPairRegistry.")

    def evaluate(
        self,
        row_functional: LinearFunctional,
        row_points,
        column_functional: LinearFunctional,
        column_points,
    ) -> np.ndarray:
        """Evaluate one rectangular generalized kernel matrix."""
        self._validate_functional(row_functional, name="row_functional")
        self._validate_functional(column_functional, name="column_functional")

        X = _as_valid_finite_point_matrix(row_points, name="row_points")
        Y = _as_valid_finite_point_matrix(column_points, name="column_points")
        if X.shape[1] != Y.shape[1]:
            raise ValueError(
                "row_points and column_points must have the same dimension; "
                f"got {X.shape} and {Y.shape}."
            )
        row_functional.validate_collocation_points(X)
        column_functional.validate_collocation_points(Y)
        return self._evaluate_validated(row_functional, X, column_functional, Y)

    def _evaluate_validated(
        self,
        row_functional: LinearFunctional,
        row_points: np.ndarray,
        column_functional: LinearFunctional,
        column_points: np.ndarray,
    ) -> np.ndarray:
        expected_shape = (len(row_points), len(column_points))

        if isinstance(row_functional, LinearCombinationFunctional):
            result = np.zeros(expected_shape, dtype=float)
            for term in row_functional.terms:
                if term.coefficient != 0.0:
                    result += term.coefficient * self._evaluate_validated(
                        term.functional,
                        row_points,
                        column_functional,
                        column_points,
                    )
            return result

        if isinstance(column_functional, LinearCombinationFunctional):
            result = np.zeros(expected_shape, dtype=float)
            for term in column_functional.terms:
                if term.coefficient != 0.0:
                    result += term.coefficient * self._evaluate_validated(
                        row_functional,
                        row_points,
                        term.functional,
                        column_points,
                    )
            return result

        pair_evaluator = self.pair_registry.resolve(
            row_functional,
            column_functional,
        )
        result = pair_evaluator(
            self.kernel,
            row_functional,
            row_points,
            column_functional,
            column_points,
        )
        return self._validated_matrix(result, expected_shape=expected_shape)

    def evaluate_conditions(
        self,
        row_conditions: FunctionalConditions,
        column_conditions: FunctionalConditions,
    ) -> np.ndarray:
        """Evaluate between two named groups of functional conditions."""
        if not isinstance(row_conditions, FunctionalConditions):
            raise TypeError("row_conditions must be FunctionalConditions.")
        if not isinstance(column_conditions, FunctionalConditions):
            raise TypeError("column_conditions must be FunctionalConditions.")
        return self.evaluate(
            row_conditions.functional,
            row_conditions.collocation_points,
            column_conditions.functional,
            column_conditions.collocation_points,
        )

    def diagonal(
        self,
        functional: LinearFunctional,
        collocation_points,
    ) -> np.ndarray:
        """Evaluate the same-functional aligned diagonal at given points."""
        self._validate_functional(functional, name="functional")
        points = _as_valid_finite_point_matrix(
            collocation_points,
            name="collocation_points",
        )
        functional.validate_collocation_points(points)
        return self._diagonal_validated(functional, functional, points)

    def _diagonal_validated(
        self,
        row_functional: LinearFunctional,
        column_functional: LinearFunctional,
        points: np.ndarray,
    ) -> np.ndarray:
        if isinstance(row_functional, LinearCombinationFunctional):
            result = np.zeros(len(points), dtype=float)
            for term in row_functional.terms:
                if term.coefficient != 0.0:
                    result += term.coefficient * self._diagonal_validated(
                        term.functional,
                        column_functional,
                        points,
                    )
            return result

        if isinstance(column_functional, LinearCombinationFunctional):
            result = np.zeros(len(points), dtype=float)
            for term in column_functional.terms:
                if term.coefficient != 0.0:
                    result += term.coefficient * self._diagonal_validated(
                        row_functional,
                        term.functional,
                        points,
                    )
            return result

        diagonal_evaluator = self.pair_registry.resolve_diagonal(
            row_functional,
            column_functional,
        )
        if diagonal_evaluator is not None:
            result = diagonal_evaluator(
                self.kernel,
                row_functional,
                column_functional,
                points,
            )
            return self._validated_vector(result, expected_length=len(points))

        pair_evaluator = self.pair_registry.resolve(
            row_functional,
            column_functional,
        )
        result = np.empty(len(points), dtype=float)
        for index in range(len(points)):
            point = points[index:index + 1]
            value = pair_evaluator(
                self.kernel,
                row_functional,
                point,
                column_functional,
                point,
            )
            result[index] = self._validated_matrix(
                value,
                expected_shape=(1, 1),
            )[0, 0]
        return result

    def assemble_matrix(
        self,
        row_data: CollocationData,
        column_data: CollocationData,
    ) -> np.ndarray:
        """Assemble the full block matrix between two collocation datasets."""
        self._validate_data(row_data, name="row_data")
        self._validate_data(column_data, name="column_data")
        if row_data.dim != column_data.dim:
            raise ValueError(
                "row_data and column_data must have the same dimension; "
                f"got {row_data.dim} and {column_data.dim}."
            )
        return np.block([
            [
                self.evaluate_conditions(row_conditions, column_conditions)
                for column_conditions in column_data.conditions
            ]
            for row_conditions in row_data.conditions
        ])

    def assemble_diagonal(self, data: CollocationData) -> np.ndarray:
        """Assemble the generalized-kernel diagonal for all conditions."""
        self._validate_data(data, name="data")
        return np.concatenate([
            self.diagonal(item.functional, item.collocation_points)
            for item in data.conditions
        ])

    def assemble_column(
        self,
        data: CollocationData,
        global_condition_index: int,
    ) -> np.ndarray:
        """Assemble one generalized-kernel column over all conditions."""
        self._validate_data(data, name="data")
        index = validate_index_range(
            global_condition_index,
            lo=0,
            hi=data.n_conditions,
            name="global_condition_index",
        )
        selected_condition = data.condition(index)
        return np.concatenate([
            self.evaluate(
                row_conditions.functional,
                row_conditions.collocation_points,
                selected_condition.functional,
                selected_condition.point[None, :],
            )[:, 0]
            for row_conditions in data.conditions
        ])

    @staticmethod
    def _validate_functional(value, *, name: str) -> None:
        if not isinstance(value, LinearFunctional):
            raise TypeError(f"{name} must be a LinearFunctional.")

    @staticmethod
    def _validate_data(value, *, name: str) -> None:
        if not isinstance(value, CollocationData):
            raise TypeError(f"{name} must be CollocationData.")

    @staticmethod
    def _validated_matrix(value, *, expected_shape: tuple[int, int]) -> np.ndarray:
        result = np.asarray(value, dtype=float)
        if result.shape != expected_shape:
            raise ValueError(
                "Functional-pair evaluator returned shape "
                f"{result.shape}; expected {expected_shape}."
            )
        if not np.all(np.isfinite(result)):
            raise ValueError("Functional-pair evaluator returned non-finite values.")
        return result

    @staticmethod
    def _validated_vector(value, *, expected_length: int) -> np.ndarray:
        result = np.asarray(value, dtype=float)
        expected_shape = (expected_length,)
        if result.shape != expected_shape:
            raise ValueError(
                "Functional-pair diagonal evaluator returned shape "
                f"{result.shape}; expected {expected_shape}."
            )
        if not np.all(np.isfinite(result)):
            raise ValueError(
                "Functional-pair diagonal evaluator returned non-finite values."
            )
        return result
