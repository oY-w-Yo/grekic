"""Feature kernels, analytic weights and comparisons of derivative interfaces."""

import numpy as np

from grekic.kernel import (
    DerivativeUnavailableError,
    GaussianKernel,
    Kernel,
    WeightedKernel,
)


def quadratic_features(x):
    """Map a scalar to [1, x, x, x²] without rounding a square-root factor."""
    return np.column_stack((np.ones(len(x)), x, x, x * x))


class FeatureKernel(Kernel):
    """Finite-dimensional inner product with no derivative implementation."""

    name = "test_features"

    def __init__(self, features=np.asarray):
        self.features = features

    def eval(self, X, Y):
        return self.features(X) @ self.features(Y).T

    def diagonal(self, X):
        f = self.features(X)
        return np.einsum("ij,ij->i", f, f)

    def get_params(self):
        return {"kernel_type": self.name, "features": self.features.__name__}

    def to_dict(self):
        return self.get_params()


def gradients_from_partials(kernel, x, y):
    """Check the 2D named operations via the scalar derivative interface."""
    zero = (0, 0)
    axes = ((1, 0), (0, 1))
    first = np.stack([kernel.partial_derivative(x, y, a, zero) for a in axes], axis=2)
    second = np.stack([kernel.partial_derivative(x, y, zero, b) for b in axes], axis=2)
    return first, second


def laplacians_from_partials(kernel, x, y):
    """Return Δ_x, Δ_y and Δ_x Δ_y on the same pair of 2D point sets."""
    zero = (0, 0)
    axes = ((2, 0), (0, 2))
    first = sum(kernel.partial_derivative(x, y, a, zero) for a in axes)
    second = sum(kernel.partial_derivative(x, y, zero, b) for b in axes)
    both = sum(kernel.partial_derivative(x, y, a, b) for a in axes for b in axes)
    return first, second, both


class FirstCoordinateWeight:
    """The two-dimensional test weight ``w(x) = x_1``."""

    def __call__(self, argument, multi_index):
        points = np.asarray(argument, dtype=float)
        if multi_index == (0, 0):
            return points[:, 0]
        if multi_index == (1, 0):
            return np.ones(len(points), dtype=float)
        return np.zeros(len(points), dtype=float)


class QuadraticWeight:
    """The two-dimensional test weight ``w(x) = x_1**2 * x_2**2``.

    Unlike ``FirstCoordinateWeight``, this weight has a nonzero Laplacian and
    nonzero mixed derivatives, so it exercises every term of the structured
    product rule.
    """

    def __call__(self, argument, multi_index):
        points = np.asarray(argument, dtype=float)
        x1 = points[:, 0]
        x2 = points[:, 1]
        derivatives = {
            (0, 0): x1**2 * x2**2,
            (1, 0): 2.0 * x1 * x2**2,
            (0, 1): 2.0 * x1**2 * x2,
            (2, 0): 2.0 * x2**2,
            (0, 2): 2.0 * x1**2,
            (1, 1): 4.0 * x1 * x2,
            (2, 1): 4.0 * x2,
            (1, 2): 4.0 * x1,
            (2, 2): np.full(len(points), 4.0),
        }
        return derivatives.get(
            tuple(multi_index),
            np.zeros(len(points), dtype=float),
        )


def first_coordinate_kernel() -> WeightedKernel:
    return WeightedKernel(
        base_kernel=GaussianKernel(gamma=0.7),
        weight=FirstCoordinateWeight(),
    )


class AnalyticWeight:
    def __init__(self, dimension, derivatives):
        self.dimension = dimension
        self.derivatives = derivatives

    def __call__(self, X, alpha):
        assert len(alpha) == self.dimension
        if alpha not in self.derivatives:
            raise DerivativeUnavailableError(f"missing derivative {alpha}")
        return self.derivatives[alpha](X)
