"""Point kernels, partial derivatives and single-block operator evaluation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..utils.validation import _checked_result
from . import generalized_kernels as _ops
from .differentiation import validate_multi_index


@dataclass(frozen=True, kw_only=True)
class Kernel(ABC):
    """Implement eval(X,Y) on finite real matrices with a common spatial dimension."""

    is_spd: bool = False

    def __post_init__(self):
        if type(self.is_spd) is not bool:
            raise ValueError("is_spd must be a bool.")

    @property
    def max_collocation_order(self):
        """Symmetric training bound per side, or None for unknown regularity."""
        return None

    def check_collocation_order(self, X, L):
        """Check all aligned rows before forming any training diagonal or column."""
        _ops.check_collocation_order(self, X, L)

    def is_spd_on(self, points):
        """Whether strict positive definiteness is guaranteed on this point set."""
        return bool(self.is_spd and len(np.unique(points, axis=0)) == len(points))

    @property
    def name(self):
        return type(self).__name__

    def get_params(self):
        return {"kernel_type": self.name}

    def to_dict(self):
        return self.get_params()

    @abstractmethod
    def eval(self, X, Y):
        """Return K(X[i],Y[j]) with shape (n,m) for n rows of X and m of Y."""

    def _checked_eval(self, X, Y):
        return _checked_result(self.eval(X, Y), (len(X), len(Y)))

    def diagonal(self, X):
        """Return K(X[i],X[i]) for each of the n rows as a vector (n,)."""
        out = np.empty(len(X))
        for i in range(len(X)):
            point = X[i : i + 1]
            out[i] = self._checked_eval(point, point)[0, 0]
        return out

    def eval_prod(self, X, Y, c):
        """Multiply K(X,Y) by c, shape (m,), returning one value per X row (n,)."""
        return _ops.block_product(X, Y, c, lambda i, j: self.eval(X[i], Y[j]))

    def _training_columns(self, points):
        def column(j):
            return self._checked_eval(points, points[j : j + 1])[:, 0]

        return column

    def partial_derivative(self, X, Y, alpha, beta):
        """Return the (n,m) derivative with orders alpha on X and beta on Y."""
        alpha, beta = _indices(alpha, beta, np.shape(X)[1])
        if not any(alpha + beta):
            return self._checked_eval(X, Y)
        raise NotImplementedError(
            f"{type(self).__name__} does not implement partial_derivative(alpha={alpha}, beta={beta})."
        )

    def partial_derivatives(self, X, Y, requests):
        """Yield one (n,m) matrix for each ordered pair (alpha,beta), including repeats."""
        for alpha, beta in requests:
            alpha, beta = _indices(alpha, beta, np.shape(X)[1])
            block = self.partial_derivative(X, Y, alpha, beta)
            if (
                getattr(self.partial_derivative, "__func__", None)
                is not Kernel.partial_derivative
            ):
                block = _checked_result(block, (len(X), len(Y)), "Kernel partial")
            yield block

    def _checked_partials(self, X, Y, requests):
        """Validate an external batch at its boundary, once per block."""
        batch = self.partial_derivatives
        blocks = batch(X, Y, requests)
        if getattr(batch, "__func__", None) in (
            Kernel.partial_derivatives,
            _BatchedPartials.partial_derivatives,
        ):
            yield from blocks
            return
        for block in blocks:
            yield _checked_result(block, (len(X), len(Y)), "Kernel partial")

    def op_eval_direct(self, X, Y, L, M):
        """Optional complete (n,m) formula for one component per side, including coefficients."""
        raise NotImplementedError

    def op_eval(self, X, Y, L, M):
        """Return (n,m) with L at X[i] acting on argument one and M at Y[j] on two."""
        return _ops.op_eval(self, X, Y, L, M)

    def op_cross_diagonal(self, X, Y, L, M):
        """Return (n,) with L on X[i] and M on Y[i] for equal-length inputs."""
        return _ops.op_cross_diagonal(self, X, Y, L, M)

    def op_diagonal(self, X, L):
        """Return (n,) self-pairings, with L at each X[i] acting on both arguments."""
        return self.op_cross_diagonal(X, X, L, L)

    def op_eval_prod(self, X, Y, c, L, M):
        """Multiply L at X[i], M at Y[j] pairings by c[j] (m,), returning (n,)."""
        L._bind(*np.shape(X))
        M._bind(*np.shape(Y))

        def evaluate(i, j):
            return self.op_eval(X[i], Y[j], L.restrict(i), M.restrict(j))

        return _ops.block_product(X, Y, c, evaluate)


def _indices(alpha, beta, dimension):
    return (
        validate_multi_index(alpha, dimension=dimension, name="alpha"),
        validate_multi_index(beta, dimension=dimension, name="beta"),
    )


class _BatchedPartials:
    """Share a batch implementation without shadowing a public override."""

    def partial_derivative(self, X, Y, alpha, beta):
        # A single override calling super() must not re-enter itself.
        pairs = [(alpha, beta)]
        if type(self).partial_derivative is _BatchedPartials.partial_derivative:
            (block,) = self._checked_partials(X, Y, pairs)
        else:
            (block,) = self._partial_blocks(X, Y, pairs)
        return block

    def partial_derivatives(self, X, Y, requests):
        if type(self).partial_derivative is not _BatchedPartials.partial_derivative:
            return Kernel.partial_derivatives(self, X, Y, requests)
        return self._partial_blocks(X, Y, requests)


def _checked_point_product(kernel, x, centers, coefficients):
    values = kernel.eval_prod(x, centers, coefficients)
    result = _checked_result(values, (len(x),), "Kernel product")
    # A custom product can return an input view, e.g. c for an identity block.
    if np.may_share_memory(result, coefficients) or np.may_share_memory(
        result, centers
    ):
        return result.copy()
    return result


def _training_columns(kernel, points):
    """Bind the fit workspace, retaining support for external point kernels."""
    if isinstance(kernel, Kernel):
        return kernel._training_columns(points)

    def column(j):
        return Kernel._checked_eval(kernel, points, points[j : j + 1])[:, 0]

    return column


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
