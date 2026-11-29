"""Greedy generalized kernel collocation."""

from .collocator import GreKCollocator
from .data import (
    CollocationCondition,
    CollocationData,
    FunctionalConditions,
    FunctionalTerm,
    LaplacianFunctional,
    LinearCombinationFunctional,
    LinearFunctional,
    ValueFunctional,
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
    "second_order_elliptic_functional",
]
