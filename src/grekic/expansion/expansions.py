"""Evaluate finite expansions without access to the original training targets."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..kernel.functionals import (
    LinearFunctional,
    ObservationGroup,
    Observations,
    ValueFunctional,
)
from ..kernel.generalized_kernel import GeneralizedKernelEvaluator
from ..kernel.kernels import Kernel, _product_rows
from ..utils.validation import (
    _ArrayView,
    _as_1d_finite_array,
    _as_valid_finite_point_matrix,
    _checked_result,
    _immutable_copy,
)


def _frozen(values):
    """Own contiguous storage whose write flag cannot be reset via a public view."""
    a = np.asarray(values, dtype=float)
    return _immutable_copy(a)


def _coefficients(values, n):
    a = _as_1d_finite_array(values, name="coefficients")
    if len(a) != n:
        raise ValueError(f"Expected {n} coefficients, got {len(a)}.")
    return _frozen(a)


@dataclass(frozen=True, eq=False)
class _Representers:
    """An ordered family in one of the two supported query backends."""

    backend: Kernel | GeneralizedKernelEvaluator
    centers: np.ndarray | None
    observations: Observations | None

    @classmethod
    def point(cls, kernel, centers):
        x = _as_valid_finite_point_matrix(centers, name="centers")
        if not len(x):
            raise ValueError("centers must contain at least one point.")
        if not callable(getattr(kernel, "eval", None)) or not callable(
            getattr(kernel, "eval_prod", None)
        ):
            raise TypeError("kernel must provide eval and eval_prod.")
        # Point models need no functional registry, even for thousands of local fits.
        return cls(kernel, _frozen(x), None)

    @classmethod
    def generalized(cls, evaluator, observations):
        if not isinstance(evaluator, GeneralizedKernelEvaluator):
            raise TypeError("evaluator must be a GeneralizedKernelEvaluator.")
        if not isinstance(observations, Observations):
            observations = Observations.from_data(observations)
        if not observations.n_conditions:
            raise ValueError("observations must contain at least one term.")
        evaluator.validate_observations(observations, require_gram=False)
        return cls(evaluator, None, observations)

    def __len__(self):
        return len(self.centers) if self.centers is not None else self.observations.n_conditions

    def _query_points(self, functional, X):
        if not isinstance(functional, LinearFunctional):
            raise TypeError("functional must be a LinearFunctional.")
        x = _as_valid_finite_point_matrix(X, name="X")
        dim = self.centers.shape[1] if self.centers is not None else self.observations.dim
        if x.shape[1] != dim:
            raise ValueError(f"Query dimension must match the model dimension {dim}.")
        return x

    def query(self, functional, X, coefficients=None):
        x = self._query_points(functional, X)
        if not len(x) and type(functional) is ValueFunctional:
            return np.empty((0, len(self)) if coefficients is None else (0,))
        if self.centers is not None and type(functional) is ValueFunctional:
            kernel = self.backend
            if coefficients is None:
                return _checked_result(kernel.eval(x, self.centers), (len(x), len(self)))
            values = kernel.eval_prod(x, self.centers, coefficients)
            if np.shape(values) == (len(x), 1):
                return _checked_result(values, (len(x), 1), "Kernel product")[:, 0]
            return _checked_result(values, (len(x),), "Kernel product")
        rows = Observations((ObservationGroup(functional, x),))
        return self._query_rows(rows, coefficients)

    def _query_rows(self, rows, coefficients=None):
        """Evaluate previously bound rows without invoking functional.bind again."""
        evaluator = self.backend
        columns = self.observations
        if columns is None:
            evaluator = GeneralizedKernelEvaluator(self.backend)
            columns = Observations((ObservationGroup(ValueFunctional(), self.centers),))
        if coefficients is None:
            matrix = evaluator.assemble_matrix(rows, columns)
            if type(evaluator) is GeneralizedKernelEvaluator:
                return matrix
            return _checked_result(matrix, (rows.n_conditions, len(self)), "Generalized kernel")
        values = evaluator.eval_prod(rows, columns, coefficients)
        return _checked_result(values, (rows.n_conditions,), "Generalized kernel product")

    def gram(self):
        if self.centers is not None:
            return _checked_result(
                self.backend.eval(self.centers, self.centers), (len(self), len(self))
            )
        self.backend.validate_observations(self.observations)
        matrix = self.backend.assemble_matrix(self.observations, self.observations)
        if type(self.backend) is GeneralizedKernelEvaluator:
            return matrix
        return _checked_result(matrix, (len(self), len(self)), "Generalized Gram matrix")

    def __reduce__(self):
        if self.centers is not None:
            return type(self).point, (self.backend, self.centers)
        return type(self).generalized, (self.backend, self.observations)


@dataclass(frozen=True, eq=False)
class KernelExpansion:
    """Weighted sum of representers, in original observation order and scale."""

    _terms: _Representers
    coefficients: np.ndarray = _ArrayView()

    def __post_init__(self):
        object.__setattr__(self, "coefficients", _coefficients(self.coefficients, len(self._terms)))

    @classmethod
    def from_kernel(cls, kernel, centers, coefficients):
        """Construct a point-centered expansion. Repeated terms are allowed."""
        return cls(_Representers.point(kernel, centers), coefficients)

    @classmethod
    def from_generalized_kernel(cls, evaluator, observations, coefficients):
        """Construct a sum of observation representers without fitting."""
        return cls(_Representers.generalized(evaluator, observations), coefficients)

    def eval(self, X):
        """Return one value per query point."""
        return self.evaluate(ValueFunctional(), X)

    def evaluate(self, functional, X):
        """Apply the functional on the query side."""
        return self._terms.query(functional, X, self.coefficients)

    def _evaluate_bound(self, rows):
        return self._terms._query_rows(rows, self.coefficients)

    def __reduce__(self):
        return type(self), (self._terms, self.coefficients)


@dataclass(frozen=True, eq=False)
class NewtonBasis:
    """Orthonormalize representers in the caller's order, without pivoting.

    Standalone construction requires linearly independent representers.
    The caller ensures independence. Factorization checks numerical success.
    """

    _terms: _Representers
    _lower: np.ndarray
    _scales: np.ndarray

    def __post_init__(self):
        n = len(self._terms)
        L = np.asarray(self._lower)
        scales = np.asarray(self._scales)
        if L.shape != (n, n) or not np.isfinite(L).all() or np.any(L.diagonal() <= 0):
            raise ValueError("Newton basis requires a finite factor with positive diagonal.")
        if scales.shape != (n,) or not np.isfinite(scales).all() or np.any(scales <= 0):
            raise ValueError("Newton basis requires finite positive scales.")
        object.__setattr__(self, "_lower", _frozen(L))
        object.__setattr__(self, "_scales", _frozen(scales))

    @classmethod
    def _factor(cls, terms):
        gram = terms.gram()
        try:
            lower = np.linalg.cholesky(gram)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Newton basis requires a positive definite Gram matrix.") from exc
        return cls(terms, lower, np.ones(len(terms)))

    @classmethod
    def from_kernel(cls, kernel, centers):
        return cls._factor(_Representers.point(kernel, centers))

    @classmethod
    def from_generalized_kernel(cls, evaluator, observations):
        return cls._factor(_Representers.generalized(evaluator, observations))

    def eval(self, X):
        return self.evaluate(ValueFunctional(), X)

    def evaluate(self, functional, X):
        """Solve U L.T = Q D^-1 for the columns of the query matrix."""
        return self._solve(self._terms.query(functional, X))

    def _solve(self, matrix):
        u = matrix / self._scales
        for j, row in enumerate(self._lower):
            u[:, j] = (u[:, j] - u[:, :j] @ row[:j]) / row[j]
        return _checked_result(u, (len(u), len(self._terms)), "Newton basis")

    def __reduce__(self):
        return type(self), (self._terms, self._lower, self._scales)


@dataclass(frozen=True, eq=False)
class NewtonExpansion:
    """A linear combination of the columns of an ordered Newton basis."""

    basis: NewtonBasis
    coefficients: np.ndarray = _ArrayView()

    def __post_init__(self):
        if not isinstance(self.basis, NewtonBasis):
            raise TypeError("basis must be a NewtonBasis.")
        object.__setattr__(
            self, "coefficients", _coefficients(self.coefficients, len(self.basis._terms))
        )

    def eval(self, X):
        return self.evaluate(ValueFunctional(), X)

    def evaluate(self, functional, X):
        terms = self.basis._terms
        x = terms._query_points(functional, X)
        if type(functional) is ValueFunctional:
            # Keep the direct point path, including kernels without a registry.
            return self._product(len(x), lambda part: terms.query(functional, x[part]))
        return self._evaluate_bound(Observations((ObservationGroup(functional, x),)))

    def _evaluate_bound(self, rows):
        def block(part):
            subset = rows
            if part.start or part.stop < rows.n_conditions:
                subset = rows.restrict(np.arange(part.start, part.stop))
            return self.basis._terms._query_rows(subset)

        return self._product(rows.n_conditions, block)

    def _product(self, n, block):
        size = _product_rows(len(self.coefficients))
        result = np.empty(n)
        for start in range(0, n, size):
            part = slice(start, min(start + size, n))
            result[part] = self._combine(self.basis._solve(block(part)))
        return result

    def _combine(self, matrix):
        return _checked_result(matrix @ self.coefficients, (len(matrix),), "Newton expansion")

    def __reduce__(self):
        return type(self), (self.basis, self.coefficients)
