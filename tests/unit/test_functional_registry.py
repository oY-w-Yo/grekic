import pickle
import warnings

import numpy as np
import pytest

from grekic import (
    DirectionalDerivativeFunctional,
    FunctionalPairRegistry,
    GaussianKernel,
    GeneralizedKernelEvaluator,
    LaplacianFunctional,
    LinearFunctional,
    ValueFunctional,
    create_default_functional_pair_registry,
)


def test_warn_at_registration():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        create_default_functional_pair_registry()
        reg = FunctionalPairRegistry()
        with pytest.warns(UserWarning) as record:
            reg.register(ValueFunctional, ValueFunctional, lambda k, a, x, b, y: k.eval(x, y))
        assert len(record) == 1
        assert "responsible for consistency" in str(record[0].message)
        assert "another equivalent pair" not in str(record[0].message)
        e = GeneralizedKernelEvaluator(GaussianKernel(), reg.copy())
        np.testing.assert_array_equal(
            e.evaluate(ValueFunctional(), [[0.0]], ValueFunctional(), [[0.0]]), [[1.0]]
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


def test_default_registry_supports_all_directional_pairs():
    registry = create_default_functional_pair_registry()
    kernel = GaussianKernel(gamma=0.7)
    X = np.array([[-0.8, 0.2], [0.1, -0.3], [0.9, 0.4]])
    Y = np.array([[-0.4, -0.1], [0.6, 0.7]])
    A = np.array([[1.0, 0.0], [0.0, 1.0], [-0.5, 0.5]])
    B = np.array([[0.0, -1.0], [1.0, 1.0]])
    d_row = DirectionalDerivativeFunctional(A)
    d_col = DirectionalDerivativeFunctional(B)
    val = ValueFunctional()
    lap = LaplacianFunctional()

    np.testing.assert_array_equal(
        _evaluate(registry, kernel, d_row, X, val, Y),
        kernel.directional_derivative_wrt_first(X, Y, A),
    )
    np.testing.assert_array_equal(
        _evaluate(registry, kernel, val, X, d_col, Y),
        kernel.directional_derivative_wrt_second(X, Y, B),
    )
    np.testing.assert_array_equal(
        _evaluate(registry, kernel, d_row, X, d_col, Y),
        kernel.directional_second_derivative(X, Y, A, B),
    )
    np.testing.assert_array_equal(
        _evaluate(registry, kernel, lap, X, d_col, Y),
        kernel.laplacian_directional_derivative(X, Y, B),
    )
    np.testing.assert_array_equal(
        _evaluate(registry, kernel, d_row, X, lap, Y),
        kernel.directional_derivative_laplacian(X, Y, A),
    )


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


def test_registry_origin_survives_copy_extension_and_pickle():
    factory = create_default_functional_pair_registry()
    manual = FunctionalPairRegistry()
    for key, formula in factory._evaluators.items():
        with pytest.warns(UserWarning):
            manual.register(*key, formula, diagonal_evaluator=factory._diagonal_evaluators.get(key))
    for source, expected in ((factory, True), (manual, False)):
        assert source._native_defaults is expected
        copied = source.copy()
        copied.register(
            CustomFunctional, ValueFunctional, source.resolve(ValueFunctional(), ValueFunctional())
        )
        assert copied._native_defaults is expected
        restored = pickle.loads(pickle.dumps(copied))
        assert restored._native_defaults is expected
        assert restored.supports(CustomFunctional(), ValueFunctional())
        assert not source.supports(CustomFunctional(), ValueFunctional())


def test_legacy_registry_without_origin_is_explicit():
    registry = create_default_functional_pair_registry()
    del registry._native_defaults
    restored = pickle.loads(pickle.dumps(registry))
    assert restored._native_defaults is False
    assert restored.copy()._native_defaults is False
    assert restored.supports(ValueFunctional(), ValueFunctional())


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
    registry = FunctionalPairRegistry()
    registry.register(
        CustomFunctional,
        ValueFunctional,
        lambda kernel, row_functional, X, column_functional, Y: kernel.eval(X, Y),
    )

    assert (
        registry.resolve_diagonal(
            CustomFunctional(),
            ValueFunctional(),
        )
        is None
    )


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
