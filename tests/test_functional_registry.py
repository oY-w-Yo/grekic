import numpy as np
import pytest

from grekic import (
    FunctionalPairRegistry,
    GaussianKernel,
    LaplacianFunctional,
    LinearFunctional,
    ValueFunctional,
    create_default_functional_pair_registry,
)


class CustomFunctional(LinearFunctional):
    @property
    def name(self):
        return "custom"

    def validate_collocation_points(self, collocation_points):
        pass

    def restrict(self, indices):
        return self

    def to_dict(self):
        return {"type": self.name}


class ValueSubclass(ValueFunctional):
    pass


def _evaluate(registry, kernel, row_functional, X, column_functional, Y):
    evaluator = registry.resolve(row_functional, column_functional)
    return evaluator(kernel, row_functional, X, column_functional, Y)


@pytest.mark.parametrize(
    ("row_functional", "column_functional", "expected_method"),
    [
        (ValueFunctional(), ValueFunctional(), "eval"),
        (LaplacianFunctional(), ValueFunctional(), "laplacian_wrt_first"),
        (ValueFunctional(), LaplacianFunctional(), "laplacian_wrt_second"),
        (LaplacianFunctional(), LaplacianFunctional(), "bilaplacian"),
    ],
)
def test_default_registry_evaluators_match_kernel_operations(
    row_functional,
    column_functional,
    expected_method,
):
    registry = create_default_functional_pair_registry()
    kernel = GaussianKernel(gamma=0.7)
    X = np.array([[-0.8, 0.2], [0.1, -0.3], [0.9, 0.4]])
    Y = np.array([[-0.4, -0.1], [0.6, 0.7]])

    actual = _evaluate(
        registry,
        kernel,
        row_functional,
        X,
        column_functional,
        Y,
    )
    expected = getattr(kernel, expected_method)(X, Y)

    np.testing.assert_array_equal(actual, expected)


def test_empty_registry_can_register_and_resolve_custom_pair():
    registry = FunctionalPairRegistry()

    def evaluator(kernel, row_functional, X, column_functional, Y):
        assert isinstance(row_functional, CustomFunctional)
        assert isinstance(column_functional, ValueFunctional)
        return kernel.eval(X, Y)

    registry.register(CustomFunctional, ValueFunctional, evaluator)

    assert registry.supports(CustomFunctional(), ValueFunctional())
    assert registry.resolve(CustomFunctional(), ValueFunctional()) is evaluator


def test_register_rejects_duplicate_pair():
    registry = create_default_functional_pair_registry()

    with pytest.raises(ValueError, match="already registered"):
        registry.register(
            ValueFunctional,
            ValueFunctional,
            lambda kernel, row_functional, X, column_functional, Y: kernel.eval(X, Y),
        )


def test_lookup_is_directional():
    registry = FunctionalPairRegistry()
    registry.register(
        CustomFunctional,
        ValueFunctional,
        lambda kernel, row_functional, X, column_functional, Y: kernel.eval(X, Y),
    )

    assert registry.supports(CustomFunctional(), ValueFunctional())
    assert not registry.supports(ValueFunctional(), CustomFunctional())


def test_lookup_uses_exact_functional_types():
    registry = create_default_functional_pair_registry()

    assert not registry.supports(ValueSubclass(), ValueFunctional())
    with pytest.raises(NotImplementedError, match="ValueSubclass"):
        registry.resolve(ValueSubclass(), ValueFunctional())


def test_copy_is_independently_extensible():
    original = create_default_functional_pair_registry()
    copied = original.copy()
    copied.register(
        CustomFunctional,
        ValueFunctional,
        lambda kernel, row_functional, X, column_functional, Y: kernel.eval(X, Y),
    )

    assert copied.supports(CustomFunctional(), ValueFunctional())
    assert not original.supports(CustomFunctional(), ValueFunctional())


def test_default_value_diagonal_uses_kernel_diagonal():
    registry = create_default_functional_pair_registry()
    kernel = GaussianKernel(gamma=0.6)
    value = ValueFunctional()
    X = np.array([[-0.8], [0.1], [0.7]])

    diagonal_evaluator = registry.resolve_diagonal(value, value)

    assert diagonal_evaluator is not None
    np.testing.assert_array_equal(
        diagonal_evaluator(kernel, value, value, X),
        kernel.diagonal(X),
    )


def test_missing_optional_diagonal_evaluator_returns_none():
    registry = create_default_functional_pair_registry()

    assert registry.resolve_diagonal(
        LaplacianFunctional(),
        ValueFunctional(),
    ) is None


@pytest.mark.parametrize(
    ("row_type", "column_type", "evaluator", "message"),
    [
        (object, ValueFunctional, lambda *args: None, "row_type"),
        (ValueFunctional, object, lambda *args: None, "column_type"),
        (ValueFunctional, ValueFunctional, None, "evaluator"),
    ],
)
def test_register_validates_registration_arguments(
    row_type,
    column_type,
    evaluator,
    message,
):
    registry = FunctionalPairRegistry()

    with pytest.raises(TypeError, match=message):
        registry.register(row_type, column_type, evaluator)


def test_register_validates_optional_diagonal_evaluator():
    registry = FunctionalPairRegistry()

    with pytest.raises(TypeError, match="diagonal_evaluator"):
        registry.register(
            ValueFunctional,
            ValueFunctional,
            lambda *args: None,
            diagonal_evaluator=1,
        )


def test_resolve_reports_unregistered_pair():
    registry = create_default_functional_pair_registry()

    with pytest.raises(
        NotImplementedError,
        match=r"custom \(CustomFunctional\) x value \(ValueFunctional\)",
    ):
        registry.resolve(CustomFunctional(), ValueFunctional())
