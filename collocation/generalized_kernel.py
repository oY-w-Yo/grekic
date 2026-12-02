"""Evaluation and assembly of generalized kernel matrices."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .data import (
    CollocationData,
    DirectionalDerivativeFunctional,
    FunctionalConditions,
    LaplacianFunctional,
    LinearCombinationFunctional,
    LinearFunctional,
    ValueFunctional,
)
from .functional_registry import (
    FunctionalPairRegistry,
    _evaluate_directional_directional,
    _evaluate_directional_laplacian,
    _evaluate_directional_value,
    _evaluate_laplacian_directional,
    _evaluate_laplacian_laplacian,
    _evaluate_laplacian_value,
    _evaluate_value_directional,
    _evaluate_value_laplacian,
    _evaluate_value_value,
    create_default_functional_pair_registry,
)
from ..kernel.kernels import Kernel, RBFKernel
from ..utils.distances import pairwise_squared_euclidean_distance
from ..utils.validation import _as_valid_finite_point_matrix, validate_index_range


_PRIMITIVE_PAIR_ORDER = {
    ValueFunctional: 0,
    DirectionalDerivativeFunctional: 1,
    LaplacianFunctional: 2,
}
_BUILTIN_PAIR_EVALUATORS = {
    (ValueFunctional, ValueFunctional): _evaluate_value_value,
    (LaplacianFunctional, ValueFunctional): _evaluate_laplacian_value,
    (ValueFunctional, LaplacianFunctional): _evaluate_value_laplacian,
    (LaplacianFunctional, LaplacianFunctional): _evaluate_laplacian_laplacian,
    (DirectionalDerivativeFunctional, ValueFunctional): _evaluate_directional_value,
    (ValueFunctional, DirectionalDerivativeFunctional): _evaluate_value_directional,
    (DirectionalDerivativeFunctional, DirectionalDerivativeFunctional): _evaluate_directional_directional,
    (LaplacianFunctional, DirectionalDerivativeFunctional): _evaluate_laplacian_directional,
    (DirectionalDerivativeFunctional, LaplacianFunctional): _evaluate_directional_laplacian,
}


def _flatten_functional_terms(
    functional: LinearFunctional,
    scale: float = 1.0,
) -> list[tuple[float, LinearFunctional]]:
    if isinstance(functional, LinearCombinationFunctional):
        terms: list[tuple[float, LinearFunctional]] = []
        for term in functional.terms:
            coeff = scale * term.coefficient
            if coeff != 0.0:
                terms.extend(_flatten_functional_terms(term.functional, coeff))
        return terms
    return [(scale, functional)] if scale != 0.0 else []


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

    def _try_evaluate_rbf_combination(
        self,
        row_functional: LinearFunctional,
        row_points: np.ndarray,
        column_functional: LinearFunctional,
        column_points: np.ndarray,
    ) -> np.ndarray | None:
        """Evaluate combined primitive pairs on an RBFKernel with one distance pass."""
        if not isinstance(self.kernel, RBFKernel):
            return None
        row_terms = _flatten_functional_terms(row_functional)
        col_terms = _flatten_functional_terms(column_functional)
        if not row_terms or not col_terms:
            return np.zeros((len(row_points), len(column_points)), dtype=float)

        max_row_order = 0
        max_col_order = 0
        for _, rf in row_terms:
            order = _PRIMITIVE_PAIR_ORDER.get(type(rf))
            if order is None:
                return None
            if order > max_row_order:
                max_row_order = order
        for _, cf in col_terms:
            order = _PRIMITIVE_PAIR_ORDER.get(type(cf))
            if order is None:
                return None
            if order > max_col_order:
                max_col_order = order

        for _, rf in row_terms:
            for _, cf in col_terms:
                expected_fn = _BUILTIN_PAIR_EVALUATORS.get((type(rf), type(cf)))
                if expected_fn is None or self.pair_registry.resolve(rf, cf) is not expected_fn:
                    return None

        r_sq = pairwise_squared_euclidean_distance(row_points, column_points)
        try:
            derivs = self.kernel._radial_derivatives(
                r_sq,
                max_order=max_row_order + max_col_order,
            )
        except NotImplementedError:
            return None

        d = row_points.shape[1]
        result = np.zeros((len(row_points), len(column_points)), dtype=float)
        a_dot_diff_cache: dict[int, np.ndarray] = {}
        b_dot_diff_cache: dict[int, np.ndarray] = {}

        def get_a_dot_diff(rf: DirectionalDerivativeFunctional) -> np.ndarray:
            key = id(rf)
            cached = a_dot_diff_cache.get(key)
            if cached is None:
                A = rf.directions
                cached = np.sum(A * row_points, axis=1, keepdims=True) - A @ column_points.T
                a_dot_diff_cache[key] = cached
            return cached

        def get_b_dot_diff(cf: DirectionalDerivativeFunctional) -> np.ndarray:
            key = id(cf)
            cached = b_dot_diff_cache.get(key)
            if cached is None:
                B = cf.directions
                cached = row_points @ B.T - np.sum(B * column_points, axis=1)
                b_dot_diff_cache[key] = cached
            return cached

        for cr, rf in row_terms:
            for cc, cf in col_terms:
                w = cr * cc
                if isinstance(rf, ValueFunctional) and isinstance(cf, ValueFunctional):
                    result += w * derivs[0]
                elif isinstance(rf, LaplacianFunctional) and isinstance(cf, ValueFunctional):
                    result += w * (r_sq * derivs[2] + d * derivs[1])
                elif isinstance(rf, ValueFunctional) and isinstance(cf, LaplacianFunctional):
                    result += w * (r_sq * derivs[2] + d * derivs[1])
                elif isinstance(rf, LaplacianFunctional) and isinstance(cf, LaplacianFunctional):
                    result += w * (
                        d * (d + 2.0) * derivs[2]
                        + 2.0 * (d + 2.0) * derivs[3]
                        + derivs[4]
                    )
                elif isinstance(rf, DirectionalDerivativeFunctional) and isinstance(cf, ValueFunctional):
                    result += w * (derivs[1] * get_a_dot_diff(rf))
                elif isinstance(rf, ValueFunctional) and isinstance(cf, DirectionalDerivativeFunctional):
                    result += (-w) * (derivs[1] * get_b_dot_diff(cf))
                elif isinstance(rf, DirectionalDerivativeFunctional) and isinstance(cf, DirectionalDerivativeFunctional):
                    a_dot_b = rf.directions @ cf.directions.T
                    result += w * (
                        -derivs[1] * a_dot_b
                        - derivs[2] * (get_a_dot_diff(rf) * get_b_dot_diff(cf))
                    )
                elif isinstance(rf, LaplacianFunctional) and isinstance(cf, DirectionalDerivativeFunctional):
                    result += (-w) * (
                        ((d + 2.0) * derivs[2] + derivs[3]) * get_b_dot_diff(cf)
                    )
                elif isinstance(rf, DirectionalDerivativeFunctional) and isinstance(cf, LaplacianFunctional):
                    result += w * (
                        ((d + 2.0) * derivs[2] + derivs[3]) * get_a_dot_diff(rf)
                    )
        return self._validated_matrix(result, expected_shape=result.shape)

    def _evaluate_validated(
        self,
        row_functional: LinearFunctional,
        row_points: np.ndarray,
        column_functional: LinearFunctional,
        column_points: np.ndarray,
    ) -> np.ndarray:
        expected_shape = (len(row_points), len(column_points))

        if isinstance(row_functional, LinearCombinationFunctional) or isinstance(
            column_functional,
            LinearCombinationFunctional,
        ):
            combined = self._try_evaluate_rbf_combination(
                row_functional,
                row_points,
                column_functional,
                column_points,
            )
            if combined is not None:
                return combined

        if isinstance(row_functional, LinearCombinationFunctional):
            nonzero = [t for t in row_functional.terms if t.coefficient != 0.0]
            if len(nonzero) == 1:
                sub = self._evaluate_validated(
                    nonzero[0].functional,
                    row_points,
                    column_functional,
                    column_points,
                )
                return sub if nonzero[0].coefficient == 1.0 else nonzero[0].coefficient * sub
            result = np.zeros(expected_shape, dtype=float)
            for term in nonzero:
                result += term.coefficient * self._evaluate_validated(
                    term.functional,
                    row_points,
                    column_functional,
                    column_points,
                )
            return result

        if isinstance(column_functional, LinearCombinationFunctional):
            nonzero = [t for t in column_functional.terms if t.coefficient != 0.0]
            if len(nonzero) == 1:
                sub = self._evaluate_validated(
                    row_functional,
                    row_points,
                    nonzero[0].functional,
                    column_points,
                )
                return sub if nonzero[0].coefficient == 1.0 else nonzero[0].coefficient * sub
            result = np.zeros(expected_shape, dtype=float)
            for term in nonzero:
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
            nonzero = [t for t in row_functional.terms if t.coefficient != 0.0]
            if len(nonzero) == 1:
                sub = self._diagonal_validated(
                    nonzero[0].functional,
                    column_functional,
                    points,
                )
                return sub if nonzero[0].coefficient == 1.0 else nonzero[0].coefficient * sub
            result = np.zeros(len(points), dtype=float)
            for term in nonzero:
                result += term.coefficient * self._diagonal_validated(
                    term.functional,
                    column_functional,
                    points,
                )
            return result

        if isinstance(column_functional, LinearCombinationFunctional):
            nonzero = [t for t in column_functional.terms if t.coefficient != 0.0]
            if len(nonzero) == 1:
                sub = self._diagonal_validated(
                    row_functional,
                    nonzero[0].functional,
                    points,
                )
                return sub if nonzero[0].coefficient == 1.0 else nonzero[0].coefficient * sub
            result = np.zeros(len(points), dtype=float)
            for term in nonzero:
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
            try:
                result = diagonal_evaluator(
                    self.kernel,
                    row_functional,
                    column_functional,
                    points,
                )
                return self._validated_vector(result, expected_length=len(points))
            except NotImplementedError:
                pass

        pair_evaluator = self.pair_registry.resolve(
            row_functional,
            column_functional,
        )
        result = np.empty(len(points), dtype=float)
        for index in range(len(points)):
            point = points[index:index + 1]
            idx_arr = np.array([index], dtype=int)
            value = pair_evaluator(
                self.kernel,
                row_functional.restrict(idx_arr),
                point,
                column_functional.restrict(idx_arr),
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
        offset = 0
        col_point = None
        col_functional = None
        for item in data.conditions:
            next_offset = offset + item.n_conditions
            if index < next_offset:
                local_index = index - offset
                col_point = item.collocation_points[local_index:local_index + 1]
                col_functional = item.functional.restrict(
                    np.array([local_index], dtype=int)
                )
                break
            offset = next_offset
        assert col_point is not None and col_functional is not None
        return np.concatenate([
            self._evaluate_validated(
                row_conditions.functional,
                row_conditions.collocation_points,
                col_functional,
                col_point,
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
