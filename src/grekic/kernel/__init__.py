"""Kernel families and their differential evaluation machinery."""

from .differentiation import (
    AnalyticDifferentiableFunction,
    DerivativeUnavailableError,
    DifferentiableFunction,
    ProductDifferentiableFunction,
    multi_binomial,
    product_function,
    sub_multi_indices,
    validate_multi_index,
)
from .functional_registry import (
    FunctionalPairRegistry,
    create_default_functional_pair_registry,
)
from .functionals import (
    DirectionalDerivativeFunctional,
    FunctionalTerm,
    LaplacianFunctional,
    LinearCombinationFunctional,
    LinearFunctional,
    ObservationGroup,
    Observations,
    PartialDerivativeFunctional,
    ValueFunctional,
    neumann_functional,
    robin_functional,
    second_order_elliptic_functional,
)
from .generalized_kernel import GeneralizedKernelEvaluator
from .kernels import Kernel, KernelDifferentiableFunction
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
from .weighted_kernel import MultiplicativelyWeightedKernel

__all__ = [
    "AnalyticDifferentiableFunction",
    "DerivativeUnavailableError",
    "DifferentiableFunction",
    "DirectionalDerivativeFunctional",
    "FunctionalPairRegistry",
    "FunctionalTerm",
    "GaussianKernel",
    "GeneralizedKernelEvaluator",
    "Kernel",
    "KernelDifferentiableFunction",
    "LaplacianFunctional",
    "LinearCombinationFunctional",
    "LinearFunctional",
    "Matern32Kernel",
    "Matern52Kernel",
    "Matern72Kernel",
    "Matern92Kernel",
    "MaternKernel",
    "MultiplicativelyWeightedKernel",
    "ObservationGroup",
    "Observations",
    "PartialDerivativeFunctional",
    "ProductDifferentiableFunction",
    "RBFKernel",
    "ValueFunctional",
    "create_default_functional_pair_registry",
    "kernel_from_config",
    "multi_binomial",
    "neumann_functional",
    "product_function",
    "robin_functional",
    "second_order_elliptic_functional",
    "sub_multi_indices",
    "validate_multi_index",
]
