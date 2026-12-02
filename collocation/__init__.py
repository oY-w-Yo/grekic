"""Greedy generalized kernel collocation."""

from .collocator import GreKCollocator
from .data import (
    CollocationCondition,
    CollocationData,
    DirectionalDerivativeFunctional,
    FunctionalConditions,
    FunctionalTerm,
    LaplacianFunctional,
    LinearCombinationFunctional,
    LinearFunctional,
    ValueFunctional,
    neumann_functional,
    robin_functional,
    second_order_elliptic_functional,
)
from .generalized_kernel import GeneralizedKernelEvaluator
from .functional_registry import (
    FunctionalPairRegistry,
    create_default_functional_pair_registry,
)

__all__ = [
    "CollocationCondition",
    "CollocationData",
    "DirectionalDerivativeFunctional",
    "FunctionalConditions",
    "GeneralizedKernelEvaluator",
    "FunctionalPairRegistry",
    "FunctionalTerm",
    "GreKCollocator",
    "LaplacianFunctional",
    "LinearCombinationFunctional",
    "LinearFunctional",
    "ValueFunctional",
    "create_default_functional_pair_registry",
    "neumann_functional",
    "robin_functional",
    "second_order_elliptic_functional",
]
