"""Finite sums of kernel translates or Riesz representers."""

from copy import deepcopy

import numpy as np

from .collocation.data import Group, grouped_arrays
from .collocation.evaluation import product
from .kernel.generalized_kernels import Operator
from .kernel.kernels import _checked_point_product
from .utils.validation import (
    _as_finite_float_array,
    as_valid_point_matrix,
    check_dimension,
    check_shape,
)


class KernelExpansion:
    """An independent solution in original units. No targets or Gram solve required."""

    def __init__(self, kernel, X, c, L=None):
        self.kernel = kernel
        self._points_only = L is None
        self._single = L is None or isinstance(L, Operator)
        if L is None:
            x = as_valid_point_matrix(X, name="X")
            if not len(x):
                raise ValueError("An expansion requires at least one center.")
            vector = _as_finite_float_array(c, name="c")
            check_shape(vector, (len(x),), name="c")
            self._groups = (Group(x.copy(), Operator(value=1)),)
            self._coefficients = (vector.copy(),)
        else:
            self._groups, self._coefficients = deepcopy(grouped_arrays(X, L, c, "c"))

    @classmethod
    def _from_points(cls, kernel, centers, coefficients):
        expansion = cls._from_groups(
            kernel, (Group(centers, Operator(value=1)),), (coefficients,)
        )
        expansion._points_only = True
        expansion._single = True
        return expansion

    @classmethod
    def _from_groups(cls, kernel, groups, coefficients):
        # The fitted solver already owns these arrays and never mutates them.
        expansion = cls.__new__(cls)
        expansion.kernel = kernel
        expansion._groups = groups
        expansion._coefficients = coefficients
        expansion._single = expansion._points_only = False
        return expansion

    @property
    def X(self):
        return (
            self._groups[0].X.copy()
            if self._single
            else tuple(g.X.copy() for g in self._groups)
        )

    @property
    def c(self):
        return (
            self._coefficients[0].copy()
            if self._single
            else deepcopy(self._coefficients)
        )

    @property
    def L(self):
        if self._points_only:
            return None
        return (
            self._groups[0].L.copy()
            if self._single
            else tuple(g.L.copy() for g in self._groups)
        )

    def _points(self, Z):
        points = as_valid_point_matrix(Z, name="Z")
        check_dimension(points, self._groups[0].X.shape[1], name="Z")
        return points

    def eval(self, Z):
        points = self._points(Z)
        if not len(points):
            return np.empty(0)
        if self._points_only:
            return _checked_point_product(
                self.kernel, points, self._groups[0].X, self._coefficients[0]
            )
        return product(
            self.kernel, points, Operator(value=1), self._groups, self._coefficients
        )

    def evaluate(self, Z, M):
        points = self._points(Z)
        if not isinstance(M, Operator):
            raise TypeError("M must be an Operator.")
        return product(
            self.kernel,
            points,
            M._bind(*points.shape),
            self._groups,
            self._coefficients,
        )
