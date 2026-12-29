"""Compatibility imports for the original collocation data module."""

from ..kernel.functionals import (
    DirectionalDerivativeFunctional,
    FunctionalTerm,
    LaplacianFunctional,
    LinearCombinationFunctional,
    LinearFunctional,
    PartialDerivativeFunctional,
    ValueFunctional,
    neumann_functional,
    robin_functional,
    second_order_elliptic_functional,
)
from .conditions import CollocationCondition, CollocationData, FunctionalConditions

__all__ = [
    "CollocationCondition",
    "CollocationData",
    "DirectionalDerivativeFunctional",
    "FunctionalConditions",
    "FunctionalTerm",
    "LaplacianFunctional",
    "LinearCombinationFunctional",
    "LinearFunctional",
    "PartialDerivativeFunctional",
    "ValueFunctional",
    "neumann_functional",
    "robin_functional",
    "second_order_elliptic_functional",
]
