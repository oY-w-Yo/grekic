"""Old registry imports and lookup of directed formulas in legacy pickles."""

from ..kernel import functional_registry as _impl
from ..kernel.functional_registry import (
    FunctionalPairDiagonalEvaluator,
    FunctionalPairEvaluator,
    FunctionalPairRegistry,
    create_default_functional_pair_registry,
)

__all__ = [
    "FunctionalPairDiagonalEvaluator",
    "FunctionalPairEvaluator",
    "FunctionalPairRegistry",
    "create_default_functional_pair_registry",
]


def __getattr__(name):
    # Old registries serialized the module and name of each registered function.
    if name.startswith(("_evaluate_", "_diagonal_")):
        return getattr(_impl, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
