"""Kernel families and their differential evaluations.

The kernels in this module are immutable, pickleable, and use explicit
parameter semantics.  They intentionally do not implement a mutable
``set_params`` interface.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict

import numpy as np

from ..utils.distances import (
    pairwise_distance,
    pairwise_euclidean_distance,
    pairwise_squared_euclidean_distance,
)
from .differentiation import (
    DerivativeCache,
    DifferentiableFunction,
    MultiIndex,
    validate_multi_index,
)
from ..utils.validation import (
    as_valid_point_matrix,
    validate_nonnegative_float,
    validate_positive_int,
)


@dataclass(frozen=True, kw_only=True)
class Kernel(ABC):
    """Base protocol for rebuilt kernel objects."""

    is_spd: bool = False
    """Whether this kernel is symmetric positive definite.

    Controls whether the solver computes a condition number in
    ``model_summary()`` (only when ``n_selected <= 2000``).
    """

    def is_spd_on(self, points) -> bool:
        """Return whether strict positive definiteness is guaranteed on points.

        The base implementation represents a global kernel property.  Kernels
        whose strict positive definiteness depends on the supplied point set
        can override this method without changing ``is_spd``.
        """
        del points
        return self.is_spd

    @property
    @abstractmethod
    def name(self) -> str:
        """Concise stable kernel name."""

    @abstractmethod
    def eval(self, X, Y) -> np.ndarray:
        """Evaluate the kernel matrix ``K(X, Y)``."""

    def eval_prod(self, X, Y, v) -> np.ndarray:
        """Evaluate ``K(X, Y) @ v``.

        Faster implementations can override this later.
        """
        return self.eval(X, Y) @ np.asarray(v)

    @abstractmethod
    def diagonal(self, X) -> np.ndarray:
        """Return the kernel diagonal for rows of ``X``."""

    def gradient_wrt_first(self, X, Y) -> np.ndarray:
        """Gradient w.r.t. rows of X.

        Kernels that do not implement differential evaluations raise
        ``NotImplementedError``.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement gradient_wrt_first()."
        )

    def partial_derivative(self, X, Y, alpha, beta) -> np.ndarray:
        """Return the concrete mixed partial ``D_x^alpha D_y^beta K(X, Y)``.

        ``alpha`` and ``beta`` are multi-indices with one entry per spatial
        coordinate. Kernels can implement only the derivative orders supported
        by their smoothness and analytic representation.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement partial_derivative()."
        )

    def partial_derivatives(self, X, Y, requests):
        """Yield one mixed-partial block per ``(alpha, beta)`` request.

        Kernels whose analytic representation shares work across derivative
        orders can override this method to reuse distance and profile
        evaluations. The default implementation delegates each request to
        :meth:`partial_derivative`.
        """
        for alpha, beta in requests:
            yield self.partial_derivative(X, Y, alpha, beta)

    def gradient_wrt_second(self, X, Y) -> np.ndarray:
        """Gradient w.r.t. rows of Y."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement gradient_wrt_second()."
        )

    def laplacian_wrt_first(self, X, Y) -> np.ndarray:
        """Laplacian w.r.t. rows of X."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement laplacian_wrt_first()."
        )

    def laplacian_wrt_second(self, X, Y) -> np.ndarray:
        """Laplacian w.r.t. rows of Y."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement laplacian_wrt_second()."
        )

    def bilaplacian(self, X, Y) -> np.ndarray:
        """Return Δ_x Δ_y K(X, Y)."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement bilaplacian()."
        )

    def directional_derivative_wrt_first(self, X, Y, directions_first) -> np.ndarray:
        """Return ``(d_i . grad_x) K(X_i, Y_j)``."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement directional_derivative_wrt_first()."
        )

    def directional_derivative_wrt_second(self, X, Y, directions_second) -> np.ndarray:
        """Return ``(d_j . grad_y) K(X_i, Y_j)``."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement directional_derivative_wrt_second()."
        )

    def directional_second_derivative(
        self,
        X,
        Y,
        directions_first,
        directions_second,
    ) -> np.ndarray:
        """Return ``(a_i . grad_x)(b_j . grad_y) K(X_i, Y_j)``."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement directional_second_derivative()."
        )

    def laplacian_directional_derivative(self, X, Y, directions_second) -> np.ndarray:
        """Return ``Delta_x (b_j . grad_y) K(X_i, Y_j)``."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement laplacian_directional_derivative()."
        )

    def directional_derivative_laplacian(self, X, Y, directions_first) -> np.ndarray:
        """Return ``(a_i . grad_x) Delta_y K(X_i, Y_j)``."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement directional_derivative_laplacian()."
        )

    def diagonal_laplacian_wrt_first(self, X) -> np.ndarray:
        """Return ``diag(Delta_x K(X, X))``."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement diagonal_laplacian_wrt_first()."
        )

    def diagonal_laplacian_wrt_second(self, X) -> np.ndarray:
        """Return ``diag(Delta_y K(X, X))``."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement diagonal_laplacian_wrt_second()."
        )

    def diagonal_bilaplacian(self, X) -> np.ndarray:
        """Return ``diag(Delta_x Delta_y K(X, X))``."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement diagonal_bilaplacian()."
        )

    def diagonal_directional_wrt_first(self, X, directions_first) -> np.ndarray:
        """Return ``diag((a_i . grad_x) K(X, X))``."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement diagonal_directional_wrt_first()."
        )

    def diagonal_directional_wrt_second(self, X, directions_second) -> np.ndarray:
        """Return ``diag((b_i . grad_y) K(X, X))``."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement diagonal_directional_wrt_second()."
        )

    def diagonal_directional_second(
        self,
        X,
        directions_first,
        directions_second,
    ) -> np.ndarray:
        """Return ``diag((a_i . grad_x)(b_j . grad_y) K(X, X))``."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement diagonal_directional_second()."
        )

    def diagonal_laplacian_directional(self, X, directions_second) -> np.ndarray:
        """Return ``diag(Delta_x (b_j . grad_y) K(X, X))``."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement diagonal_laplacian_directional()."
        )

    def diagonal_directional_laplacian(self, X, directions_first) -> np.ndarray:
        """Return ``diag((a_i . grad_x) Delta_y K(X, X))``."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement diagonal_directional_laplacian()."
        )

    @abstractmethod
    def get_params(self) -> Dict[str, Any]:
        """Return concise machine-readable reconstruction parameters."""

    @abstractmethod
    def to_dict(self) -> Dict[str, Any]:
        """Return JSON-safe diagnostic metadata."""


class KernelDifferentiableFunction(DifferentiableFunction):
    """Expose a two-argument kernel on a flat ``2 * spatial_dimension`` space.

    The evaluation argument is ``(X, Y)``. A flat multi-index is split into
    the derivative orders for the first and second kernel arguments before the
    request is delegated to ``Kernel.partial_derivative``.
    """

    def __init__(self, kernel: Kernel, spatial_dimension: int) -> None:
        if not isinstance(kernel, Kernel):
            raise TypeError("kernel must be a Kernel.")
        spatial_dimension = validate_positive_int(
            spatial_dimension,
            name="spatial_dimension",
        )
        super().__init__(dimension=2 * spatial_dimension)
        self.kernel = kernel
        self.spatial_dimension = spatial_dimension

    def _evaluate_derivative(
        self,
        argument,
        multi_index: MultiIndex,
        cache: DerivativeCache,
    ):
        del cache
        if not isinstance(argument, (tuple, list)) or len(argument) != 2:
            raise TypeError("Kernel evaluation argument must be a pair (X, Y).")
        X = as_valid_point_matrix(argument[0], name="X")
        Y = as_valid_point_matrix(argument[1], name="Y")
        if X.shape[1] != self.spatial_dimension:
            raise ValueError(
                "X dimension must match spatial_dimension; "
                f"got {X.shape[1]} and {self.spatial_dimension}."
            )
        if Y.shape[1] != self.spatial_dimension:
            raise ValueError(
                "Y dimension must match spatial_dimension; "
                f"got {Y.shape[1]} and {self.spatial_dimension}."
            )

        split = self.spatial_dimension
        alpha = multi_index[:split]
        beta = multi_index[split:]
        return self.kernel.partial_derivative(X, Y, alpha, beta)


@dataclass(frozen=True, kw_only=True)
class RBFKernel(Kernel):
    """Base class for radial kernels evaluated from pairwise distances."""

    is_spd: bool = True
    distance_metric: str = "euclidean"

    @abstractmethod
    def evaluate_distances(self, r) -> np.ndarray:
        """Evaluate the radial kernel profile ψ(r) at distances ``r``."""

    def evaluate_distances_gradient(self, r) -> np.ndarray:
        """First derivative ψ'(r) of the radial profile.

        Default implementation uses a finite-difference fallback.
        Subclasses SHOULD override with an analytic formula.
        """
        eps = 1e-8 * (np.maximum(np.asarray(r, dtype=float), 1.0))
        return (self.evaluate_distances(r + eps) - self.evaluate_distances(r - eps)) / (2.0 * eps)

    def evaluate_distances_laplacian(self, r) -> np.ndarray:
        """Second derivative ψ''(r) of the radial profile.

        Default implementation uses a finite-difference fallback.
        Subclasses SHOULD override with an analytic formula.
        """
        eps = 1e-8 * (np.maximum(np.asarray(r, dtype=float), 1.0))
        return (self.evaluate_distances_gradient(r + eps)
                - self.evaluate_distances_gradient(r - eps)) / (2.0 * eps)

    def gradient_wrt_first(self, X, Y) -> np.ndarray:
        """Gradient w.r.t. rows of X: ∇_x ψ(||X_i - Y_j||).

        Returns
        -------
        ndarray, shape (len(X), len(Y), d)
        """
        X_arr = as_valid_point_matrix(X, name="X")
        Y_arr = as_valid_point_matrix(Y, name="Y")
        diff = X_arr[:, np.newaxis, :] - Y_arr[np.newaxis, :, :]  # (n, m, d)
        r = pairwise_euclidean_distance(X_arr, Y_arr)              # (n, m)
        psi_prime = self.evaluate_distances_gradient(r)            # (n, m)

        # ∇φ = ψ'(r) · (x-y)/r, with limit 0 at r=0
        factor = np.divide(psi_prime, r, out=np.zeros_like(psi_prime), where=r > 0)
        return factor[:, :, np.newaxis] * diff

    def gradient_wrt_second(self, X, Y) -> np.ndarray:
        """Gradient w.r.t. rows of Y: ∇_y ψ(||X_i - Y_j||).

        For radial kernels, ``∇_y K(x, y) = -∇_x K(x, y)``.
        """
        return -self.gradient_wrt_first(X, Y)

    def laplacian_wrt_first(self, X, Y) -> np.ndarray:
        """Laplacian w.r.t. rows of X: Δ_x ψ(||X_i - Y_j||).

        Formula: ψ''(r) + (d-1)·ψ'(r)/r, where ``d = X.shape[1]``.

        Returns
        -------
        ndarray, shape (len(X), len(Y))
        """
        X_arr = as_valid_point_matrix(X, name="X")
        Y_arr = as_valid_point_matrix(Y, name="Y")
        d = X_arr.shape[1]

        r = pairwise_euclidean_distance(X_arr, Y_arr)    # (n, m)
        psi_prime = self.evaluate_distances_gradient(r)    # (n, m)
        psi_dprime = self.evaluate_distances_laplacian(r)  # (n, m)

        # ψ'(r)/r at r=0 → ψ''(0) (limit from Taylor expansion)
        psi_prime_over_r = np.divide(psi_prime, r, out=psi_dprime.copy(), where=r > 0)

        return psi_dprime + (d - 1.0) * psi_prime_over_r

    def laplacian_wrt_second(self, X, Y) -> np.ndarray:
        """Laplacian w.r.t. rows of Y: Δ_y ψ(||X_i - Y_j||).

        For scalar radial kernels this equals ``laplacian_wrt_first``.
        """
        return self.laplacian_wrt_first(X, Y)

    def _radial_derivatives(self, r_sq: np.ndarray, *, max_order: int) -> tuple[np.ndarray, ...]:
        """Return radial derivatives w.r.t. ``s = r^2 / 2`` up to ``max_order``.

        Subclasses implementing smooth radial profiles override this to return
        ``(phi_0, phi_1, ...,)`` where ``phi_k = d^k phi / ds^k`` for ``k <= 2``,
        ``2 * s * phi_3`` for ``k == 3``, and ``4 * s^2 * phi_4`` for ``k == 4``.
        """
        del r_sq, max_order
        raise NotImplementedError(
            f"{type(self).__name__} does not implement _radial_derivatives()."
        )

    @staticmethod
    def _validate_point_pair_and_directions(
        X,
        Y,
        *,
        directions_first=None,
        directions_second=None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
        X_arr = as_valid_point_matrix(X, name="X")
        Y_arr = as_valid_point_matrix(Y, name="Y")
        if X_arr.shape[1] != Y_arr.shape[1]:
            raise ValueError(
                "X and Y must have the same feature dimension; "
                f"got X.shape={X_arr.shape} and Y.shape={Y_arr.shape}."
            )
        A_arr = None
        if directions_first is not None:
            A_arr = as_valid_point_matrix(directions_first, name="directions_first")
            if A_arr.shape != X_arr.shape:
                raise ValueError(
                    "directions_first shape must match X; "
                    f"got {A_arr.shape} and {X_arr.shape}."
                )
        B_arr = None
        if directions_second is not None:
            B_arr = as_valid_point_matrix(directions_second, name="directions_second")
            if B_arr.shape != Y_arr.shape:
                raise ValueError(
                    "directions_second shape must match Y; "
                    f"got {B_arr.shape} and {Y_arr.shape}."
                )
        return X_arr, Y_arr, A_arr, B_arr

    def _require_radial_derivatives(
        self,
        r_sq: np.ndarray,
        *,
        max_order: int,
        method_name: str,
    ) -> tuple[np.ndarray, ...]:
        try:
            return self._radial_derivatives(r_sq, max_order=max_order)
        except NotImplementedError as exc:
            raise NotImplementedError(
                f"{type(self).__name__} does not implement {method_name}()."
            ) from exc

    def directional_derivative_wrt_first(self, X, Y, directions_first) -> np.ndarray:
        """Return ``(a_i . grad_x) K(X_i, Y_j) = phi_1 * (a_i . (x_i - y_j))``."""
        X_arr, Y_arr, A_arr, _ = self._validate_point_pair_and_directions(
            X, Y, directions_first=directions_first,
        )
        assert A_arr is not None
        r_sq = pairwise_squared_euclidean_distance(X_arr, Y_arr)
        _, phi_1 = self._require_radial_derivatives(
            r_sq, max_order=1, method_name="directional_derivative_wrt_first",
        )
        a_dot_x = np.sum(A_arr * X_arr, axis=1, keepdims=True)
        a_dot_diff = a_dot_x - A_arr @ Y_arr.T
        return phi_1 * a_dot_diff

    def directional_derivative_wrt_second(self, X, Y, directions_second) -> np.ndarray:
        """Return ``(b_j . grad_y) K(X_i, Y_j) = -phi_1 * (b_j . (x_i - y_j))``."""
        X_arr, Y_arr, _, B_arr = self._validate_point_pair_and_directions(
            X, Y, directions_second=directions_second,
        )
        assert B_arr is not None
        r_sq = pairwise_squared_euclidean_distance(X_arr, Y_arr)
        _, phi_1 = self._require_radial_derivatives(
            r_sq, max_order=1, method_name="directional_derivative_wrt_second",
        )
        b_dot_y = np.sum(B_arr * Y_arr, axis=1)
        b_dot_diff = X_arr @ B_arr.T - b_dot_y
        return -phi_1 * b_dot_diff

    def directional_second_derivative(
        self,
        X,
        Y,
        directions_first,
        directions_second,
    ) -> np.ndarray:
        """Return ``(a_i . grad_x)(b_j . grad_y) K(X_i, Y_j)``."""
        X_arr, Y_arr, A_arr, B_arr = self._validate_point_pair_and_directions(
            X, Y, directions_first=directions_first, directions_second=directions_second,
        )
        assert A_arr is not None and B_arr is not None
        r_sq = pairwise_squared_euclidean_distance(X_arr, Y_arr)
        _, phi_1, phi_2 = self._require_radial_derivatives(
            r_sq, max_order=2, method_name="directional_second_derivative",
        )
        a_dot_x = np.sum(A_arr * X_arr, axis=1, keepdims=True)
        b_dot_y = np.sum(B_arr * Y_arr, axis=1)
        a_dot_diff = a_dot_x - A_arr @ Y_arr.T
        b_dot_diff = X_arr @ B_arr.T - b_dot_y
        a_dot_b = A_arr @ B_arr.T
        return -phi_1 * a_dot_b - phi_2 * (a_dot_diff * b_dot_diff)

    def laplacian_directional_derivative(self, X, Y, directions_second) -> np.ndarray:
        """Return ``Delta_x (b_j . grad_y) K(X_i, Y_j)``."""
        X_arr, Y_arr, _, B_arr = self._validate_point_pair_and_directions(
            X, Y, directions_second=directions_second,
        )
        assert B_arr is not None
        d = X_arr.shape[1]
        r_sq = pairwise_squared_euclidean_distance(X_arr, Y_arr)
        _, _, phi_2, two_s_phi_3 = self._require_radial_derivatives(
            r_sq, max_order=3, method_name="laplacian_directional_derivative",
        )
        b_dot_y = np.sum(B_arr * Y_arr, axis=1)
        b_dot_diff = X_arr @ B_arr.T - b_dot_y
        return -((d + 2.0) * phi_2 + two_s_phi_3) * b_dot_diff

    def directional_derivative_laplacian(self, X, Y, directions_first) -> np.ndarray:
        """Return ``(a_i . grad_x) Delta_y K(X_i, Y_j)``."""
        X_arr, Y_arr, A_arr, _ = self._validate_point_pair_and_directions(
            X, Y, directions_first=directions_first,
        )
        assert A_arr is not None
        d = X_arr.shape[1]
        r_sq = pairwise_squared_euclidean_distance(X_arr, Y_arr)
        _, _, phi_2, two_s_phi_3 = self._require_radial_derivatives(
            r_sq, max_order=3, method_name="directional_derivative_laplacian",
        )
        a_dot_x = np.sum(A_arr * X_arr, axis=1, keepdims=True)
        a_dot_diff = a_dot_x - A_arr @ Y_arr.T
        return ((d + 2.0) * phi_2 + two_s_phi_3) * a_dot_diff

    def bilaplacian(self, X, Y) -> np.ndarray:
        """Return Δ_x Δ_y K(X, Y).

        Subclasses should override ``_radial_derivatives`` (or this method) with
        stable analytic formulas when the derivative exists.
        """
        X_arr, Y_arr, _, _ = self._validate_point_pair_and_directions(X, Y)
        d = X_arr.shape[1]
        r_sq = pairwise_squared_euclidean_distance(X_arr, Y_arr)
        _, _, phi_2, two_s_phi_3, four_s2_phi_4 = self._require_radial_derivatives(
            r_sq, max_order=4, method_name="bilaplacian",
        )
        return (
            d * (d + 2.0) * phi_2
            + 2.0 * (d + 2.0) * two_s_phi_3
            + four_s2_phi_4
        )

    def diagonal_laplacian_wrt_first(self, X) -> np.ndarray:
        X_arr = as_valid_point_matrix(X, name="X")
        d = X_arr.shape[1]
        r_sq0 = np.zeros((1, 1), dtype=float)
        try:
            _, phi_1 = self._radial_derivatives(r_sq0, max_order=1)
            val0 = float(phi_1[0, 0])
        except NotImplementedError:
            val0 = float(
                self.evaluate_distances_laplacian(np.zeros(1, dtype=float))[0]
            )
            return np.full(X_arr.shape[0], d * val0, dtype=float)
        return np.full(X_arr.shape[0], d * val0, dtype=float)

    def diagonal_laplacian_wrt_second(self, X) -> np.ndarray:
        return self.diagonal_laplacian_wrt_first(X)

    def diagonal_bilaplacian(self, X) -> np.ndarray:
        X_arr = as_valid_point_matrix(X, name="X")
        d = X_arr.shape[1]
        r_sq0 = np.zeros((1, 1), dtype=float)
        _, _, phi_2, _, _ = self._require_radial_derivatives(
            r_sq0, max_order=4, method_name="diagonal_bilaplacian",
        )
        return np.full(X_arr.shape[0], d * (d + 2.0) * float(phi_2[0, 0]), dtype=float)

    def diagonal_directional_wrt_first(self, X, directions_first) -> np.ndarray:
        X_arr = as_valid_point_matrix(X, name="X")
        A_arr = as_valid_point_matrix(directions_first, name="directions_first")
        if A_arr.shape != X_arr.shape:
            raise ValueError(
                "directions_first shape must match X; "
                f"got {A_arr.shape} and {X_arr.shape}."
            )
        self._require_radial_derivatives(
            np.zeros((1, 1), dtype=float),
            max_order=1,
            method_name="diagonal_directional_wrt_first",
        )
        return np.zeros(X_arr.shape[0], dtype=float)

    def diagonal_directional_wrt_second(self, X, directions_second) -> np.ndarray:
        X_arr = as_valid_point_matrix(X, name="X")
        B_arr = as_valid_point_matrix(directions_second, name="directions_second")
        if B_arr.shape != X_arr.shape:
            raise ValueError(
                "directions_second shape must match X; "
                f"got {B_arr.shape} and {X_arr.shape}."
            )
        self._require_radial_derivatives(
            np.zeros((1, 1), dtype=float),
            max_order=1,
            method_name="diagonal_directional_wrt_second",
        )
        return np.zeros(X_arr.shape[0], dtype=float)

    def diagonal_directional_second(
        self,
        X,
        directions_first,
        directions_second,
    ) -> np.ndarray:
        X_arr = as_valid_point_matrix(X, name="X")
        A_arr = as_valid_point_matrix(directions_first, name="directions_first")
        B_arr = as_valid_point_matrix(directions_second, name="directions_second")
        if A_arr.shape != X_arr.shape:
            raise ValueError(
                "directions_first shape must match X; "
                f"got {A_arr.shape} and {X_arr.shape}."
            )
        if B_arr.shape != X_arr.shape:
            raise ValueError(
                "directions_second shape must match X; "
                f"got {B_arr.shape} and {X_arr.shape}."
            )
        _, phi_1, _ = self._require_radial_derivatives(
            np.zeros((1, 1), dtype=float),
            max_order=2,
            method_name="diagonal_directional_second",
        )
        return -float(phi_1[0, 0]) * np.sum(A_arr * B_arr, axis=1)

    def diagonal_laplacian_directional(self, X, directions_second) -> np.ndarray:
        X_arr = as_valid_point_matrix(X, name="X")
        B_arr = as_valid_point_matrix(directions_second, name="directions_second")
        if B_arr.shape != X_arr.shape:
            raise ValueError(
                "directions_second shape must match X; "
                f"got {B_arr.shape} and {X_arr.shape}."
            )
        self._require_radial_derivatives(
            np.zeros((1, 1), dtype=float),
            max_order=3,
            method_name="diagonal_laplacian_directional",
        )
        return np.zeros(X_arr.shape[0], dtype=float)

    def diagonal_directional_laplacian(self, X, directions_first) -> np.ndarray:
        X_arr = as_valid_point_matrix(X, name="X")
        A_arr = as_valid_point_matrix(directions_first, name="directions_first")
        if A_arr.shape != X_arr.shape:
            raise ValueError(
                "directions_first shape must match X; "
                f"got {A_arr.shape} and {X_arr.shape}."
            )
        self._require_radial_derivatives(
            np.zeros((1, 1), dtype=float),
            max_order=3,
            method_name="diagonal_directional_laplacian",
        )
        return np.zeros(X_arr.shape[0], dtype=float)

    def eval(self, X, Y) -> np.ndarray:
        """Evaluate ``K(X, Y)`` from pairwise distances.

        The current Euclidean ``pairwise_distance`` path avoids the naive
        ``(n, m, d)`` broadcast tensor and returns a distance block with shape
        ``(n, m)``. ``evaluate_distances`` then applies the radial profile
        elementwise to produce the kernel block with the same shape.
        """
        r = pairwise_distance(X, Y, metric=self.distance_metric)
        return self.evaluate_distances(r)

    def eval_prod(self, X, Y, v, chunk_size=None) -> np.ndarray:
        """Evaluate ``K(X, Y) @ v`` with optional row-chunking.

        The current Euclidean ``pairwise_distance`` path avoids the naive
        ``(n, m, d)`` broadcast tensor, but ``eval_prod`` still materialises a
        kernel block with shape ``(n, m)`` before multiplying by ``v``.
        Row-chunking bounds that block to ``(chunk, m)``.

        ``chunk_size`` resolution (first match wins):
          1. Explicit ``chunk_size`` argument (when not ``None``).
          2. ``VKOGA_EVAL_PROD_CHUNK_SIZE`` environment variable.
          3. Auto-estimated from ``VKOGA_EVAL_PROD_MEMORY_MB``
             (default 256 MB) — each row of the distance tensor costs
             ``m * d * 8`` bytes.
          4. No chunking when none of the above produces a value smaller
             than ``n``.
        """
        X_arr = as_valid_point_matrix(X, name="X")
        Y_arr = as_valid_point_matrix(Y, name="Y")
        v_arr = np.asarray(v, dtype=float).reshape(-1)

        n = X_arr.shape[0]
        m = Y_arr.shape[0]
        d = X_arr.shape[1]

        if d != Y_arr.shape[1]:
            raise ValueError(
                "X and Y must have the same feature dimension; "
                f"got X.shape={X_arr.shape} and Y.shape={Y_arr.shape}."
            )
        if m != v_arr.shape[0]:
            raise ValueError(
                "v length must match Y.shape[0]; "
                f"got len(v)={v_arr.shape[0]} and Y.shape[0]={m}."
            )

        if n == 0:
            return np.empty(0, dtype=float)

        # ---- resolve chunk_size ----
        if chunk_size is None:
            raw = os.environ.get("VKOGA_EVAL_PROD_CHUNK_SIZE", "").strip()
            if raw:
                chunk_size = int(raw)

        if chunk_size is None:
            raw_mem = (
                os.environ.get("GREKIC_EVAL_PROD_MEMORY_MB", "").strip()
                or os.environ.get("VKOGA_EVAL_PROD_MEMORY_MB", "").strip()
                or "64"
            )
            memory_mb = float(raw_mem)
            budget_bytes = int(memory_mb * 1024 * 1024 * 0.8)  # 80 % headroom
            # Peak intermediates inside eval() hold up to ~5 (chunk, m) float arrays.
            bytes_per_row = max(m * 8 * 5, 1)
            chunk_size = int(budget_bytes // bytes_per_row)

        if chunk_size is not None:
            chunk_size = max(1, int(chunk_size))

        # ---- evaluate ----
        if chunk_size is None or chunk_size >= n:
            return self.eval(X_arr, Y_arr) @ v_arr

        out = np.empty(n, dtype=float)
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            out[start:end] = self.eval(X_arr[start:end], Y_arr) @ v_arr
        return out

    def diagonal(self, X) -> np.ndarray:
        """Return ``K(X[i], X[i])`` for each row of ``X``.

        For radial kernels, every self-distance is zero, so the diagonal is the
        radial profile evaluated at ``r = 0`` and repeated once per input row.
        """
        X_arr = as_valid_point_matrix(X, name="X")
        value0 = np.asarray(
            self.evaluate_distances(np.asarray([0.0], dtype=float)),
            dtype=float,
        ).reshape(-1)[0]
        return np.full(X_arr.shape[0], value0, dtype=float)


@dataclass(frozen=True, kw_only=True)
class GaussianKernel(RBFKernel):
    """Gaussian RBF with direct-kernel gamma convention.

    ``K(r) = exp(-gamma * r^2)``
    """

    gamma: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "gamma", validate_nonnegative_float(self.gamma, name="gamma"))

    @property
    def name(self) -> str:
        return "gaussian"

    def eval(self, X, Y) -> np.ndarray:
        if self.distance_metric == "euclidean":
            r_sq = pairwise_squared_euclidean_distance(X, Y)
            r_sq *= -self.gamma
            return np.exp(r_sq, out=r_sq)
        return super().eval(X, Y)

    def evaluate_distances(self, r) -> np.ndarray:
        r_arr = np.asarray(r, dtype=float)
        return np.exp(-self.gamma * r_arr * r_arr)

    def evaluate_distances_gradient(self, r) -> np.ndarray:
        r_arr = np.asarray(r, dtype=float)
        return -2.0 * self.gamma * r_arr * np.exp(-self.gamma * r_arr * r_arr)

    def evaluate_distances_laplacian(self, r) -> np.ndarray:
        r_arr = np.asarray(r, dtype=float)
        phi = np.exp(-self.gamma * r_arr * r_arr)
        return 2.0 * self.gamma * phi * (2.0 * self.gamma * r_arr * r_arr - 1.0)

    def _radial_derivatives(self, r_sq: np.ndarray, *, max_order: int) -> tuple[np.ndarray, ...]:
        g = self.gamma
        phi_0 = np.exp(-g * r_sq)
        if max_order == 0:
            return (phi_0,)
        c1 = -2.0 * g
        phi_1 = c1 * phi_0
        if max_order == 1:
            return (phi_0, phi_1)
        phi_2 = (c1 * c1) * phi_0
        if max_order == 2:
            return (phi_0, phi_1, phi_2)
        c3 = -8.0 * g**3
        two_s_phi_3 = (c3 * r_sq) * phi_0
        if max_order == 3:
            return (phi_0, phi_1, phi_2, two_s_phi_3)
        c4 = 16.0 * g**4
        four_s2_phi_4 = (c4 * r_sq * r_sq) * phi_0
        return (phi_0, phi_1, phi_2, two_s_phi_3, four_s2_phi_4)

    def partial_derivative(self, X, Y, alpha, beta) -> np.ndarray:
        """Return ``D_x^alpha D_y^beta K(X, Y)`` for the Gaussian kernel."""
        X_arr = as_valid_point_matrix(X, name="X")
        Y_arr = as_valid_point_matrix(Y, name="Y")
        if X_arr.shape[1] != Y_arr.shape[1]:
            raise ValueError(
                "X and Y must have the same feature dimension; "
                f"got X.shape={X_arr.shape} and Y.shape={Y_arr.shape}."
            )
        dimension = X_arr.shape[1]
        alpha = validate_multi_index(alpha, dimension=dimension, name="alpha")
        beta = validate_multi_index(beta, dimension=dimension, name="beta")

        difference = X_arr[:, np.newaxis, :] - Y_arr[np.newaxis, :, :]
        sqrt_gamma = float(np.sqrt(self.gamma))
        derivative_factor = np.ones(
            (len(X_arr), len(Y_arr)),
            dtype=float,
        )
        for coordinate, total_order in enumerate(
            left + right for left, right in zip(alpha, beta)
        ):
            if total_order == 0:
                continue
            coefficients = np.zeros(total_order + 1, dtype=float)
            coefficients[total_order] = 1.0
            hermite_value = np.polynomial.hermite.hermval(
                sqrt_gamma * difference[:, :, coordinate],
                coefficients,
            )
            derivative_factor *= (-sqrt_gamma) ** total_order * hermite_value

        second_argument_sign = -1.0 if sum(beta) % 2 else 1.0
        return second_argument_sign * derivative_factor * self.eval(X_arr, Y_arr)

    def partial_derivatives(self, X, Y, requests):
        """Yield mixed-partial blocks for the Gaussian kernel.

        The distance matrix, profile values and Hermite factors are computed
        once and shared across all requested derivative orders.
        """
        X_arr = as_valid_point_matrix(X, name="X")
        Y_arr = as_valid_point_matrix(Y, name="Y")
        if X_arr.shape[1] != Y_arr.shape[1]:
            raise ValueError(
                "X and Y must have the same feature dimension; "
                f"got X.shape={X_arr.shape} and Y.shape={Y_arr.shape}."
            )
        dimension = X_arr.shape[1]
        validated = []
        for alpha, beta in requests:
            validated.append(
                (
                    validate_multi_index(
                        alpha,
                        dimension=dimension,
                        name="alpha",
                    ),
                    validate_multi_index(
                        beta,
                        dimension=dimension,
                        name="beta",
                    ),
                )
            )

        difference = X_arr[:, np.newaxis, :] - Y_arr[np.newaxis, :, :]
        phi = self.eval(X_arr, Y_arr)
        sqrt_gamma = float(np.sqrt(self.gamma))

        required_orders = [set() for _ in range(dimension)]
        for alpha, beta in validated:
            for coordinate in range(dimension):
                required_orders[coordinate].add(
                    alpha[coordinate] + beta[coordinate]
                )
        hermite_values = []
        for coordinate in range(dimension):
            scaled = sqrt_gamma * difference[:, :, coordinate]
            values = {}
            for order in required_orders[coordinate]:
                if order == 0:
                    continue
                coefficients = np.zeros(order + 1, dtype=float)
                coefficients[order] = 1.0
                values[order] = np.polynomial.hermite.hermval(
                    scaled,
                    coefficients,
                )
            hermite_values.append(values)

        for alpha, beta in validated:
            factor = phi.copy()
            for coordinate in range(dimension):
                order = alpha[coordinate] + beta[coordinate]
                if order:
                    factor *= (
                        (-sqrt_gamma) ** order
                        * hermite_values[coordinate][order]
                    )
            if sum(beta) % 2:
                factor = -factor
            yield factor

    def bilaplacian(self, X, Y) -> np.ndarray:
        """Return Δ_x Δ_y K(X, Y) for ``K = exp(-gamma * ||x-y||^2)``."""
        X_arr = as_valid_point_matrix(X, name="X")
        Y_arr = as_valid_point_matrix(Y, name="Y")
        if X_arr.shape[1] != Y_arr.shape[1]:
            raise ValueError(
                "X and Y must have the same feature dimension; "
                f"got X.shape={X_arr.shape} and Y.shape={Y_arr.shape}."
            )
        d = X_arr.shape[1]
        gamma = self.gamma
        r = pairwise_euclidean_distance(X_arr, Y_arr)
        r_sq = r * r
        phi = np.exp(-gamma * r_sq)
        factor = (
            16.0 * gamma**4 * r_sq * r_sq
            - 16.0 * gamma**3 * (d + 2.0) * r_sq
            + 4.0 * gamma**2 * d * (d + 2.0)
        )
        return factor * phi

    def get_params(self) -> Dict[str, Any]:
        return {
            "kernel_type": self.name,
            "gamma": self.gamma,
            "distance_metric": self.distance_metric,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kernel_type": self.name,
            "name": self.name,
            "family": "rbf",
            "formula": "exp(-gamma * r^2)",
            "parameter_convention": "gamma is the coefficient in exp(-gamma * r^2)",
            "parameters": {
                "gamma": self.gamma,
                "distance_metric": self.distance_metric,
            },
        }


@dataclass(frozen=True, kw_only=True)
class MaternKernel(RBFKernel):
    """Base class for Matérn-family kernels.

    The rebuilt Matérn convention uses ``gamma`` as inverse length scale.
    """

    gamma: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "gamma", validate_nonnegative_float(self.gamma, name="gamma"))

    @property
    def name(self) -> str:
        return "matern"


@dataclass(frozen=True, kw_only=True)
class Matern32Kernel(MaternKernel):
    """Matérn 3/2 kernel with gamma as inverse length scale.

    ``K(r) = (1 + gamma * r) * exp(-gamma * r)``
    """

    @property
    def name(self) -> str:
        return "matern32"

    def evaluate_distances(self, r) -> np.ndarray:
        r_arr = np.asarray(r, dtype=float)
        return (1.0 + self.gamma * r_arr) * np.exp(- self.gamma * r_arr)

    def evaluate_distances_gradient(self, r) -> np.ndarray:
        r_arr = np.asarray(r, dtype=float)
        g = self.gamma
        return -g * g * r_arr * np.exp(-g * r_arr)

    def evaluate_distances_laplacian(self, r) -> np.ndarray:
        r_arr = np.asarray(r, dtype=float)
        g = self.gamma
        a = g * r_arr
        return g * g * (a - 1.0) * np.exp(-a)

    def get_params(self) -> Dict[str, Any]:
        return {
            "kernel_type": self.name,
            "gamma": self.gamma,
            "distance_metric": self.distance_metric,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kernel_type": self.name,
            "name": self.name,
            "family": "matern",
            "formula": "(1 + gamma * r) * exp(-gamma * r)",
            "parameter_convention": "gamma = inverse length scale",
            "parameters": {
                "gamma": self.gamma,
                "distance_metric": self.distance_metric,
            },
        }


@dataclass(frozen=True, kw_only=True)
class Matern52Kernel(MaternKernel):
    """Matérn 5/2 kernel with gamma as inverse length scale.

    ``K(r) = (1 + gamma*r + (gamma*r)^2/3) * exp(-gamma*r)``
    """

    @property
    def name(self) -> str:
        return "matern52"

    def evaluate_distances(self, r) -> np.ndarray:
        r_arr = np.asarray(r, dtype=float)
        a = self.gamma * r_arr
        return (1.0 + a + a * a / 3.0) * np.exp(-a)

    def evaluate_distances_gradient(self, r) -> np.ndarray:
        r_arr = np.asarray(r, dtype=float)
        g = self.gamma
        a = g * r_arr
        return -g * a / 3.0 * (1.0 + a) * np.exp(-a)

    def evaluate_distances_laplacian(self, r) -> np.ndarray:
        r_arr = np.asarray(r, dtype=float)
        g = self.gamma
        a = g * r_arr
        return -g * g / 3.0 * (1.0 + a - a * a) * np.exp(-a)

    def _radial_derivatives(self, r_sq: np.ndarray, *, max_order: int) -> tuple[np.ndarray, ...]:
        g = self.gamma
        a = g * np.sqrt(r_sq)
        exp_neg_a = np.exp(-a)
        phi_0 = (1.0 + a + (a * a) / 3.0) * exp_neg_a
        if max_order == 0:
            return (phi_0,)
        g2 = g * g
        phi_1 = -(g2 / 3.0) * (1.0 + a) * exp_neg_a
        if max_order == 1:
            return (phi_0, phi_1)
        g4_third = (g2 * g2) / 3.0
        phi_2 = g4_third * exp_neg_a
        if max_order == 2:
            return (phi_0, phi_1, phi_2)
        two_s_phi_3 = -g4_third * a * exp_neg_a
        if max_order == 3:
            return (phi_0, phi_1, phi_2, two_s_phi_3)
        four_s2_phi_4 = g4_third * a * (1.0 + a) * exp_neg_a
        return (phi_0, phi_1, phi_2, two_s_phi_3, four_s2_phi_4)

    def get_params(self) -> Dict[str, Any]:
        return {
            "kernel_type": self.name,
            "gamma": self.gamma,
            "distance_metric": self.distance_metric,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kernel_type": self.name,
            "name": self.name,
            "family": "matern",
            "formula": "(1 + gamma*r + (gamma*r)^2/3) * exp(-gamma*r)",
            "parameter_convention": "gamma = inverse length scale",
            "parameters": {
                "gamma": self.gamma,
                "distance_metric": self.distance_metric,
            },
        }


@dataclass(frozen=True, kw_only=True)
class Matern72Kernel(MaternKernel):
    """Matérn 7/2 kernel with gamma as inverse length scale.

    ``K(r) = (1 + gamma*r + 2*(gamma*r)^2/5 + (gamma*r)^3/15) * exp(-gamma*r)``
    """

    @property
    def name(self) -> str:
        return "matern72"

    def evaluate_distances(self, r) -> np.ndarray:
        r_arr = np.asarray(r, dtype=float)
        a = self.gamma * r_arr
        a2 = a * a
        return (1.0 + a + 0.4 * a2 + (a2 * a) / 15.0) * np.exp(-a)

    def evaluate_distances_gradient(self, r) -> np.ndarray:
        r_arr = np.asarray(r, dtype=float)
        g = self.gamma
        a = g * r_arr
        return -g * a / 5.0 * (1.0 + a + (a * a) / 3.0) * np.exp(-a)

    def evaluate_distances_laplacian(self, r) -> np.ndarray:
        r_arr = np.asarray(r, dtype=float)
        g = self.gamma
        a = g * r_arr
        return -g * g / 5.0 * (1.0 + a - (a * a * a) / 3.0) * np.exp(-a)

    def _radial_derivatives(self, r_sq: np.ndarray, *, max_order: int) -> tuple[np.ndarray, ...]:
        g = self.gamma
        a = g * np.sqrt(r_sq)
        a2 = a * a
        a3 = a2 * a
        exp_neg_a = np.exp(-a)
        phi_0 = (1.0 + a + 0.4 * a2 + a3 / 15.0) * exp_neg_a
        if max_order == 0:
            return (phi_0,)
        g2 = g * g
        phi_1 = -(g2 / 5.0) * (1.0 + a + a2 / 3.0) * exp_neg_a
        if max_order == 1:
            return (phi_0, phi_1)
        g4_fifteen = (g2 * g2) / 15.0
        phi_2 = g4_fifteen * (1.0 + a) * exp_neg_a
        if max_order == 2:
            return (phi_0, phi_1, phi_2)
        two_s_phi_3 = -g4_fifteen * a2 * exp_neg_a
        if max_order == 3:
            return (phi_0, phi_1, phi_2, two_s_phi_3)
        four_s2_phi_4 = g4_fifteen * a3 * exp_neg_a
        return (phi_0, phi_1, phi_2, two_s_phi_3, four_s2_phi_4)

    def get_params(self) -> Dict[str, Any]:
        return {
            "kernel_type": self.name,
            "gamma": self.gamma,
            "distance_metric": self.distance_metric,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kernel_type": self.name,
            "name": self.name,
            "family": "matern",
            "formula": "(1 + gamma*r + 2*(gamma*r)^2/5 + (gamma*r)^3/15) * exp(-gamma*r)",
            "parameter_convention": "gamma = inverse length scale",
            "parameters": {
                "gamma": self.gamma,
                "distance_metric": self.distance_metric,
            },
        }


@dataclass(frozen=True, kw_only=True)
class Matern92Kernel(MaternKernel):
    """Matérn 9/2 kernel with gamma as inverse length scale.

    ``K(r) = (1 + gamma*r + 3*(gamma*r)^2/7 + 2*(gamma*r)^3/21 + (gamma*r)^4/105) * exp(-gamma*r)``
    """

    @property
    def name(self) -> str:
        return "matern92"

    def evaluate_distances(self, r) -> np.ndarray:
        r_arr = np.asarray(r, dtype=float)
        a = self.gamma * r_arr
        a2 = a * a
        a3 = a2 * a
        a4 = a2 * a2
        return (1.0 + a + (3.0 / 7.0) * a2 + (2.0 / 21.0) * a3 + a4 / 105.0) * np.exp(-a)

    def evaluate_distances_gradient(self, r) -> np.ndarray:
        r_arr = np.asarray(r, dtype=float)
        g = self.gamma
        a = g * r_arr
        a2 = a * a
        return -g * a / 7.0 * (1.0 + a + 0.4 * a2 + (a2 * a) / 15.0) * np.exp(-a)

    def evaluate_distances_laplacian(self, r) -> np.ndarray:
        r_arr = np.asarray(r, dtype=float)
        g = self.gamma
        a = g * r_arr
        a2 = a * a
        a3 = a2 * a
        a4 = a2 * a2
        return -g * g / 7.0 * (1.0 + a + 0.2 * a2 - (2.0 / 15.0) * a3 - a4 / 15.0) * np.exp(-a)

    def _radial_derivatives(self, r_sq: np.ndarray, *, max_order: int) -> tuple[np.ndarray, ...]:
        g = self.gamma
        a = g * np.sqrt(r_sq)
        a2 = a * a
        a3 = a2 * a
        a4 = a2 * a2
        exp_neg_a = np.exp(-a)
        phi_0 = (1.0 + a + (3.0 / 7.0) * a2 + (2.0 / 21.0) * a3 + a4 / 105.0) * exp_neg_a
        if max_order == 0:
            return (phi_0,)
        g2 = g * g
        phi_1 = -(g2 / 7.0) * (1.0 + a + 0.4 * a2 + a3 / 15.0) * exp_neg_a
        if max_order == 1:
            return (phi_0, phi_1)
        g4 = g2 * g2
        phi_2 = (g4 / 35.0) * (1.0 + a + a2 / 3.0) * exp_neg_a
        if max_order == 2:
            return (phi_0, phi_1, phi_2)
        g4_105 = g4 / 105.0
        two_s_phi_3 = -g4_105 * a2 * (1.0 + a) * exp_neg_a
        if max_order == 3:
            return (phi_0, phi_1, phi_2, two_s_phi_3)
        four_s2_phi_4 = g4_105 * a4 * exp_neg_a
        return (phi_0, phi_1, phi_2, two_s_phi_3, four_s2_phi_4)

    def get_params(self) -> Dict[str, Any]:
        return {
            "kernel_type": self.name,
            "gamma": self.gamma,
            "distance_metric": self.distance_metric,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kernel_type": self.name,
            "name": self.name,
            "family": "matern",
            "formula": "(1 + gamma*r + 3*(gamma*r)^2/7 + 2*(gamma*r)^3/21 + (gamma*r)^4/105) * exp(-gamma*r)",
            "parameter_convention": "gamma = inverse length scale",
            "parameters": {
                "gamma": self.gamma,
                "distance_metric": self.distance_metric,
            },
        }


@dataclass(frozen=True, kw_only=True)
class PolynomialKernel(Kernel):
    """Polynomial kernel.

    ``K(x, y) = (offset + x dot y)^degree``
    """

    degree: int = 2
    offset: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "degree", validate_positive_int(self.degree, name="degree"))
        object.__setattr__(
            self,
            "offset",
            validate_nonnegative_float(self.offset, name="offset"),
        )

    @property
    def name(self) -> str:
        return "polynomial"

    def eval(self, X, Y) -> np.ndarray:
        """Evaluate the polynomial kernel matrix between rows of ``X`` and ``Y``."""
        X_arr = as_valid_point_matrix(X, name="X")
        Y_arr = as_valid_point_matrix(Y, name="Y")
        if X_arr.shape[1] != Y_arr.shape[1]:
            raise ValueError(
                "X and Y must have the same feature dimension; "
                f"got X.shape={X_arr.shape} and Y.shape={Y_arr.shape}."
            )
        return (self.offset + X_arr @ Y_arr.T) ** self.degree

    def diagonal(self, X) -> np.ndarray:
        """Return ``K(X[i], X[i])`` for each row of ``X``."""
        X_arr = as_valid_point_matrix(X, name="X")
        return (self.offset + np.sum(X_arr * X_arr, axis=1)) ** self.degree

    def get_params(self) -> Dict[str, Any]:
        return {
            "kernel_type": self.name,
            "degree": self.degree,
            "offset": self.offset,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kernel_type": self.name,
            "name": self.name,
            "family": "polynomial",
            "formula": "(offset + x dot y)^degree",
            "parameter_convention":
                "degree is a positive integer; "
                "offset is added before exponentiation",
            "parameters": {
                "degree": self.degree,
                "offset": self.offset,
            },
        }


def kernel_from_config(kernel_type: str, **params) -> Kernel:
    """Construct a kernel from a concise config dictionary."""
    key = str(kernel_type).strip().lower()
    if key == "gaussian":
        return GaussianKernel(**params)
    if key == "matern32":
        return Matern32Kernel(**params)
    if key == "matern52":
        return Matern52Kernel(**params)
    if key == "matern72":
        return Matern72Kernel(**params)
    if key == "matern92":
        return Matern92Kernel(**params)
    if key == "polynomial":
        return PolynomialKernel(**params)
    raise ValueError(
        f"Unsupported kernel_type '{kernel_type}'. "
        "Supported kernel types: gaussian, matern32, "
        "matern52, matern72, matern92, polynomial."
    )
