"""Analytic weights shared by component and end-to-end checks."""

import numpy as np

from grekic.kernel import DifferentiableFunction


class FirstCoordinateWeight(DifferentiableFunction):
    """The two-dimensional test weight ``w(x) = x_1``."""

    def __init__(self) -> None:
        super().__init__(dimension=2)

    def _evaluate_derivative(self, argument, multi_index, cache):
        del cache
        points = np.asarray(argument, dtype=float)
        if multi_index == (0, 0):
            return points[:, 0]
        if multi_index == (1, 0):
            return np.ones(len(points), dtype=float)
        return np.zeros(len(points), dtype=float)


class QuadraticWeight(DifferentiableFunction):
    """The two-dimensional test weight ``w(x) = x_1**2 * x_2**2``.

    Unlike ``FirstCoordinateWeight``, this weight has a nonzero Laplacian and
    nonzero mixed derivatives, so it exercises every term of the structured
    product rule.
    """

    def __init__(self) -> None:
        super().__init__(dimension=2)

    def _evaluate_derivative(self, argument, multi_index, cache):
        del cache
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
