"""Kernel protocol and evaluation of reduced differential operators.

The kernels in this module are immutable, pickleable, and use explicit
parameter semantics.  They intentionally do not implement a mutable
``set_params`` interface.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from ..utils.distances import _point_pair
from ..utils.validation import (
    _as_finite_float_array,
    _checked_result,
    as_valid_point_matrix,
    validate_positive_int,
)
from .differentiation import (
    DerivativeCache,
    DerivativeUnavailableError,
    DifferentiableFunction,
    MultiIndex,
    _DifferentialOperator,
    _axis,
    validate_multi_index,
)


_PRODUCT_ELEMENTS = 64 * 1024**2 // 8


def _product_rows(n_columns):
    """Target 64 MiB per binary64 matrix block, with at least one row."""
    return max(1, _PRODUCT_ELEMENTS // max(1, n_columns))


@dataclass(frozen=True, kw_only=True)
class Kernel(ABC):
    """Base protocol for rebuilt kernel objects."""

    is_spd: bool = False
    """Strict positive-definiteness guarantee on arbitrary distinct points."""

    def __post_init__(self):
        if type(self.is_spd) is not bool:
            raise ValueError("is_spd must be a bool.")

    @property
    def max_observation_order(self) -> int | float | None:
        """Smoothness bound for symmetric collocation, or None when unknown.

        A legal order does not imply a formula is implemented for every pairing.
        """
        return None

    def is_spd_on(self, points) -> bool:
        """Return whether strict positive definiteness is guaranteed on points.

        The base implementation represents a global kernel property.  Kernels
        whose strict positive definiteness depends on the supplied point set
        can override this method without changing ``is_spd``.
        """
        x = as_valid_point_matrix(points, name="points")
        return bool(self.is_spd and len(np.unique(x, axis=0)) == len(x))

    @property
    @abstractmethod
    def name(self) -> str:
        """Concise stable kernel name."""

    @abstractmethod
    def eval(self, X, Y) -> np.ndarray:
        """Evaluate the kernel matrix ``K(X, Y)``."""

    def eval_prod(self, X, Y, v) -> np.ndarray:
        """Evaluate K(X, Y) @ v in row blocks."""
        x, y = _point_pair(X, Y)
        vector = _as_finite_float_array(v, name="v")
        rows = _product_rows(len(y))

        def product(block):
            return _checked_result(self.eval(block, y), (len(block), len(y))) @ vector

        if len(x) <= rows:
            return product(x)
        parts = [product(x[i : i + rows]) for i in range(0, len(x), rows)]
        return np.concatenate(parts, axis=0 if vector.ndim == 1 else -2)

    @abstractmethod
    def diagonal(self, X) -> np.ndarray:
        """Return the kernel diagonal for rows of ``X``."""

    _stationary_diagonal = False
    _gram_partial_limit = np.inf
    # A bound for symmetric training alone does not imply a joint smoothness bound.
    _max_total_order = None

    def _diagonal_from_values(self, points, method=None, directions=()):
        """Evaluate aligned entries when an override invalidates the diagonal shortcut."""
        if method is None:
            method = self.eval
        out = np.empty(len(points))
        for i in range(len(points)):
            point = points[i : i + 1]
            block = method(point, point, *(v[i : i + 1] for v in directions))
            out[i] = _checked_result(block, (1, 1))[0, 0]
        return out

    def _uses_finite_differences(self, order_x, order_y):
        return False

    def _training_columns(self, points):
        def column(j):
            raw = self.eval(points, points[j : j + 1])
            return _checked_result(raw, (len(points), 1))[:, 0]

        return column

    def _operator_batch(self, x, y, requests):
        """Contract explicit partials from a weight, without inferring named operators."""
        for a, b in requests:
            yield _contract_partials(
                self, tuple(a.partials()), x, tuple(b.partials()), y, False, use_value=False
            )

    def _eval_operators(self, x, y, a, b, *, diagonal=False):
        """Apply reduced operators. Named methods are leaves, never call back here."""
        shape = (len(x),) if diagonal else (len(x), len(y))
        out = np.zeros(shape)
        if not a or not b:
            return out
        columns = tuple(b.components())
        for i, left in a.components():
            for j, right in columns:
                if i is not None and j is not None:
                    try:
                        out += _named_pair(self, x, y, i, left, j, right, diagonal)
                        continue
                    except DerivativeUnavailableError:
                        raise
                    except NotImplementedError:
                        pass
                out += _contract_partials(
                    self,
                    tuple(left.partials()),
                    x,
                    tuple(right.partials()),
                    y,
                    diagonal,
                )
        return out

    def gradient_wrt_first(self, X, Y) -> np.ndarray:
        """Gradient w.r.t. rows of X.

        Kernels that do not implement differential evaluations raise
        ``NotImplementedError``.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement gradient_wrt_first().")

    def partial_derivative(self, X, Y, alpha, beta) -> np.ndarray:
        """Return the concrete mixed partial ``D_x^alpha D_y^beta K(X, Y)``.

        ``alpha`` and ``beta`` are multi-indices with one entry per spatial
        coordinate. Kernels can implement only the derivative orders supported
        by their smoothness and analytic representation.
        """
        x, y = _point_pair(X, Y)
        alpha, beta = _indices(alpha, beta, x.shape[1])
        if not any(alpha) and not any(beta):
            return _checked_result(self.eval(x, y), (len(x), len(y)))
        raise NotImplementedError(
            f"{type(self).__name__} does not implement partial_derivative(alpha={alpha}, beta={beta})."
        )

    def partial_derivatives(self, X, Y, requests):
        """Yield one mixed-partial block per ``(alpha, beta)`` request.

        Kernels whose analytic representation shares work across derivative
        orders can override this method to reuse distance and profile
        evaluations. The default implementation delegates each request to
        :meth:`partial_derivative`.
        """
        x, y = _point_pair(X, Y)
        for alpha, beta in requests:
            alpha, beta = _indices(alpha, beta, x.shape[1])
            block = self.partial_derivative(x, y, alpha, beta)
            yield _checked_result(block, (len(x), len(y)), "Kernel partial")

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
        raise NotImplementedError(f"{type(self).__name__} does not implement bilaplacian().")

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
    def get_params(self) -> dict[str, Any]:
        """Return concise machine-readable reconstruction parameters."""

    @abstractmethod
    def to_dict(self) -> dict[str, Any]:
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
        block = self.kernel.partial_derivative(X, Y, alpha, beta)
        return _checked_result(block, (len(X), len(Y)), "Kernel partial")


def _indices(alpha, beta, dimension):
    return (
        validate_multi_index(alpha, dimension=dimension, name="alpha"),
        validate_multi_index(beta, dimension=dimension, name="beta"),
    )


def _operator(points, order, directions=None):
    """Coefficients of a value, a directional derivative or a Laplacian."""
    if order == 1:
        direction = as_valid_point_matrix(directions, name="directions")
        if direction.shape != np.shape(points):
            raise ValueError(
                f"directions shape {direction.shape} must match points {np.shape(points)}."
            )
        return None, direction, None
    ones = np.ones(len(points))
    return (ones, None, None) if order == 0 else (None, None, ones)


def _apply_partials(kernel, x, y, left, right, diagonal):
    """Express a named operation in terms of public partial derivatives."""
    a = _DifferentialOperator.from_compact(x.shape, *left)
    b = _DifferentialOperator.from_compact(y.shape, *right)
    return _contract_partials(kernel, tuple(a.partials()), x, tuple(b.partials()), y, diagonal)


def _contract_partials(kernel, left, x, right, y, diagonal, *, use_value=True):
    """Apply two sums of partials. Each weight is scalar or indexed by site."""
    shape = (len(x),) if diagonal else (len(x), len(y))
    out = np.zeros(shape)
    if not out.size or not left or not right:
        return out
    if use_value and len(left) == len(right) == 1 and not any(left[0][0] + right[0][0]):
        a, b = left[0][1], right[0][1]
        if diagonal:
            return a * _checked_result(kernel.diagonal(x), shape) * b
        return np.asarray(a).reshape(-1, 1) * _checked_result(kernel.eval(x, y), shape) * b

    def vectors(terms, n):
        return [(index, np.broadcast_to(w, (n,))) for index, w in terms]

    rows, cols = vectors(left, len(x)), vectors(right, len(y))
    if diagonal and not kernel._stationary_diagonal:
        # A custom or weighted kernel need not be stationary.
        for i in range(len(x)):
            a = [(k, w[i]) for k, w in rows if w[i]]
            b = [(k, w[i]) for k, w in cols if w[i]]
            out[i] = _contract_partials(
                kernel, a, x[i : i + 1], b, y[i : i + 1], False, use_value=use_value
            )[0, 0]
        return out

    pairs = [
        (alpha, beta, a, b)
        for alpha, a in rows
        for beta, b in cols
        if not diagonal or np.any((a != 0) & (b != 0))
    ]
    if not pairs:
        return out
    if not diagonal and any(not np.all(w) for _, w in (*rows, *cols)):
        # Inactive weights must not request unavailable coordinate derivatives.
        for alpha, beta, a, b in pairs:
            i, j = np.flatnonzero(a), np.flatnonzero(b)
            if i.size and j.size:
                (block,) = kernel.partial_derivatives(x[i], y[j], [(alpha, beta)])
                out[np.ix_(i, j)] += a[i, None] * _checked_result(block, (len(i), len(j))) * b[j]
        return out

    # Stationary partials have the same value at every coincident pair.
    if diagonal:
        x = y = x[:1]
    blocks = kernel.partial_derivatives(x, y, [(alpha, beta) for alpha, beta, _, _ in pairs])
    for (_, _, a, b), block in zip(pairs, blocks, strict=True):
        block = _checked_result(block, (len(x), len(y)))
        out += a * block[0, 0] * b if diagonal else a[:, None] * block * b
    return out


class _BatchedPartials:
    """Share a batch implementation without shadowing a public override."""

    def _gradient_from_partials(self, x, y, *, second):
        dim = x.shape[1]
        zero = (0,) * dim
        requests = [(zero, _axis(dim, i)) if second else (_axis(dim, i), zero) for i in range(dim)]
        blocks = self.partial_derivatives(x, y, requests)
        result = np.empty((len(x), len(y), dim))
        for i, block in zip(range(dim), blocks, strict=True):
            result[:, :, i] = _checked_result(block, (len(x), len(y)), "Kernel partial")
        return result

    def partial_derivative(self, X, Y, alpha, beta):
        # A single override calling super() must not re-enter itself.
        batch = self._partial_blocks
        if type(self).partial_derivative is _BatchedPartials.partial_derivative:
            batch = self.partial_derivatives
        (block,) = batch(X, Y, [(alpha, beta)])
        return _checked_result(block, (len(X), len(Y)), "Kernel partial")

    def partial_derivatives(self, X, Y, requests):
        if type(self).partial_derivative is not _BatchedPartials.partial_derivative:
            return Kernel.partial_derivatives(self, X, Y, requests)
        return self._partial_blocks(X, Y, requests)


class _OperatorMethods:
    """Named operations shared by radial and multiplicatively weighted kernels."""

    def _pair(self, X, Y, i, j, a=None, b=None, *, diagonal=False):
        x, y = _point_pair(X, Y)
        left, right = _operator(x, i, a), _operator(y, j, b)
        # An inherited diagonal that expands into partials must not bypass
        # a custom full matrix formula. Explicit diagonal overrides take priority.
        if diagonal and not self._stationary_diagonal:
            name, diag = _NAMED[i][j], _DIAGONAL[i][j]
            if (
                getattr(type(self), diag) is getattr(_OperatorMethods, diag)
                and getattr(type(self), name) is not getattr(_OperatorMethods, name)
                and not self._uses_finite_differences(i, j)
            ):
                directions = [v for v in (left[1], right[1]) if v is not None]
                return self._diagonal_from_values(x, getattr(self, name), directions)
        return self._eval_named(x, y, left, right, diagonal=diagonal)

    def laplacian_wrt_first(self, X, Y):
        return self._pair(X, Y, 2, 0)

    def laplacian_wrt_second(self, X, Y):
        return self._pair(X, Y, 0, 2)

    def bilaplacian(self, X, Y):
        return self._pair(X, Y, 2, 2)

    def directional_derivative_wrt_first(self, X, Y, directions_first):
        return self._pair(X, Y, 1, 0, a=directions_first)

    def directional_derivative_wrt_second(self, X, Y, directions_second):
        return self._pair(X, Y, 0, 1, b=directions_second)

    def directional_second_derivative(self, X, Y, directions_first, directions_second):
        return self._pair(X, Y, 1, 1, directions_first, directions_second)

    def laplacian_directional_derivative(self, X, Y, directions_second):
        return self._pair(X, Y, 2, 1, b=directions_second)

    def directional_derivative_laplacian(self, X, Y, directions_first):
        return self._pair(X, Y, 1, 2, a=directions_first)

    def diagonal_laplacian_wrt_first(self, X):
        return self._pair(X, X, 2, 0, diagonal=True)

    def diagonal_laplacian_wrt_second(self, X):
        return self._pair(X, X, 0, 2, diagonal=True)

    def diagonal_bilaplacian(self, X):
        return self._pair(X, X, 2, 2, diagonal=True)

    def diagonal_directional_wrt_first(self, X, directions_first):
        return self._pair(X, X, 1, 0, a=directions_first, diagonal=True)

    def diagonal_directional_wrt_second(self, X, directions_second):
        return self._pair(X, X, 0, 1, b=directions_second, diagonal=True)

    def diagonal_directional_second(self, X, directions_first, directions_second):
        return self._pair(X, X, 1, 1, directions_first, directions_second, diagonal=True)

    def diagonal_laplacian_directional(self, X, directions_second):
        return self._pair(X, X, 2, 1, b=directions_second, diagonal=True)

    def diagonal_directional_laplacian(self, X, directions_first):
        return self._pair(X, X, 1, 2, a=directions_first, diagonal=True)


_NAMED = (
    ("eval", "directional_derivative_wrt_second", "laplacian_wrt_second"),
    (
        "directional_derivative_wrt_first",
        "directional_second_derivative",
        "directional_derivative_laplacian",
    ),
    ("laplacian_wrt_first", "laplacian_directional_derivative", "bilaplacian"),
)


_DIAGONAL = (
    ("diagonal", "diagonal_directional_wrt_second", "diagonal_laplacian_wrt_second"),
    (
        "diagonal_directional_wrt_first",
        "diagonal_directional_second",
        "diagonal_directional_laplacian",
    ),
    (
        "diagonal_laplacian_wrt_first",
        "diagonal_laplacian_directional",
        "diagonal_bilaplacian",
    ),
)


def _named_pair(kernel, x, y, i, left, j, right, diagonal):
    """Contract one value, direction or trace on the active sites only."""
    a, b = left.compact()[i], right.compact()[j]
    keep_x = np.any(a, axis=1) if i == 1 else a != 0
    keep_y = np.any(b, axis=1) if j == 1 else b != 0
    if diagonal:
        keep_x = keep_y = keep_x & keep_y
    if not keep_x.all() or not keep_y.all():
        out = np.zeros(len(x) if diagonal else (len(x), len(y)))
        if keep_x.any() and keep_y.any():
            pos = keep_x if diagonal else np.ix_(keep_x, keep_y)
            out[pos] = _named_pair(
                kernel,
                x[keep_x],
                y[keep_y],
                i,
                left.restrict(keep_x),
                j,
                right.restrict(keep_y),
                diagonal,
            )
        return out
    args = [v for k, v in ((i, a), (j, b)) if k == 1]
    if diagonal:
        try:
            block = _checked_result(getattr(kernel, _DIAGONAL[i][j])(x, *args), (len(x),))
        except DerivativeUnavailableError:
            raise
        except NotImplementedError:
            return np.array(
                [
                    _named_pair(
                        kernel,
                        x[t : t + 1],
                        y[t : t + 1],
                        i,
                        left.restrict([t]),
                        j,
                        right.restrict([t]),
                        False,
                    ).item()
                    for t in range(len(x))
                ]
            )
    else:
        if kernel._uses_finite_differences(i, j):
            # A legacy radial extension can still supply analytic radial factors.
            return _checked_result(
                kernel._eval_named(x, y, left.compact(), right.compact()), (len(x), len(y))
            )
        block = _checked_result(getattr(kernel, _NAMED[i][j])(x, y, *args), (len(x), len(y)))
    if i != 1:
        block = (a if diagonal else a[:, None]) * block
    return block if j == 1 else block * b


def _training_columns(kernel, points):
    """Bind the fit workspace, retaining support for external point kernels."""
    if isinstance(kernel, Kernel):
        return kernel._training_columns(points)
    return Kernel._training_columns(kernel, points)


if TYPE_CHECKING:
    from .radial_kernels import (
        GaussianKernel,
        Matern32Kernel,
        Matern52Kernel,
        Matern72Kernel,
        Matern92Kernel,
        MaternKernel,
        RBFKernel,
        kernel_from_config,
    )


# Old explicit imports and pickle globals must resolve to the original classes.
# Lazy lookup keeps the general kernel independent of radial implementations.
__all__ = [
    "GaussianKernel",
    "Kernel",
    "KernelDifferentiableFunction",
    "Matern32Kernel",
    "Matern52Kernel",
    "Matern72Kernel",
    "Matern92Kernel",
    "MaternKernel",
    "RBFKernel",
    "kernel_from_config",
]


def __getattr__(name):
    if name in __all__:
        from . import radial_kernels

        return getattr(radial_kernels, name)
    raise AttributeError(name)
