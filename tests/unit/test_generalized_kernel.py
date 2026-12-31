import numpy as np
import pytest

import grekic as g
from grekic import (
    CollocationData,
    DirectionalDerivativeFunctional,
    FunctionalConditions,
    FunctionalPairRegistry,
    FunctionalTerm,
    GaussianKernel,
    GeneralizedKernelEvaluator,
    LaplacianFunctional,
    LinearCombinationFunctional,
    LinearFunctional,
    Matern32Kernel,
    Matern52Kernel,
    Matern72Kernel,
    Matern92Kernel,
    PartialDerivativeFunctional,
    ValueFunctional,
    robin_functional,
    second_order_elliptic_functional,
)
from grekic.kernel import ObservationGroup

from ..kernels import laplacians_from_partials


class UnsupportedFunctional(LinearFunctional):
    @property
    def name(self):
        return "unsupported"

    def validate_collocation_points(self, collocation_points):
        pass

    def restrict(self, indices):
        return self

    def to_dict(self):
        return {"type": self.name}


def _split_value_data(X, y):
    return CollocationData(
        (
            FunctionalConditions("left", X[:2], y[:2], ValueFunctional()),
            FunctionalConditions("right", X[2:], y[2:], ValueFunctional()),
        )
    )


def test_value_value_evaluation_equals_base_kernel_matrix():
    kernel = GaussianKernel(gamma=0.8)
    generalized_kernel_evaluator = GeneralizedKernelEvaluator(kernel)
    X = np.array([[-1.0], [-0.2], [0.7]])
    Y = np.array([[-0.8], [0.1], [1.0], [1.4]])

    actual = generalized_kernel_evaluator.evaluate(
        ValueFunctional(),
        X,
        ValueFunctional(),
        Y,
    )

    np.testing.assert_array_equal(actual, kernel.eval(X, Y))


def test_value_diagonal_equals_base_kernel_diagonal():
    kernel = GaussianKernel(gamma=1.3)
    generalized_kernel_evaluator = GeneralizedKernelEvaluator(kernel)
    X = np.array([[-1.0, 0.0], [0.2, 0.5], [1.0, -0.3]])

    actual = generalized_kernel_evaluator.diagonal(ValueFunctional(), X)

    np.testing.assert_array_equal(actual, kernel.diagonal(X))


def test_value_value_evaluation_preserves_kernel_symmetry():
    kernel = GaussianKernel(gamma=0.6)
    generalized_kernel_evaluator = GeneralizedKernelEvaluator(kernel)
    X = np.array([[-0.7], [0.0], [0.4], [1.0]])
    value = ValueFunctional()

    matrix = generalized_kernel_evaluator.evaluate(value, X, value, X)

    np.testing.assert_array_equal(matrix, matrix.T)


def test_unsupported_functional_pair_has_explicit_error():
    generalized_kernel_evaluator = GeneralizedKernelEvaluator(GaussianKernel(gamma=1.0))

    with pytest.raises(
        NotImplementedError,
        match=r"unsupported \(UnsupportedFunctional\) x value",
    ):
        generalized_kernel_evaluator.evaluate(
            UnsupportedFunctional(),
            np.array([[0.0]]),
            ValueFunctional(),
            np.array([[0.0]]),
        )


@pytest.mark.parametrize(
    "family,k",
    [(Matern32Kernel, 1), (Matern52Kernel, 2), (Matern72Kernel, 3), (Matern92Kernel, 4)],
)
def test_matern_order_limits_precede_registered_formulas(family, k):
    x = np.zeros((1, 1))
    high = PartialDerivativeFunctional((k + 1,))
    low = PartialDerivativeFunctional((k - 1,))
    limit = PartialDerivativeFunctional((k,))

    def boundary_pair(kernel, row, X, col, Y):
        # At unit scale the coefficient of h^(2k) is (-1)^k / (2k)!.
        assert (row, col) == (high, low)
        np.testing.assert_array_equal(X, Y)
        return np.array([[-1.0]])

    registry = FunctionalPairRegistry()
    with pytest.warns(UserWarning):
        registry.register(PartialDerivativeFunctional, PartialDerivativeFunctional, boundary_pair)
    evaluator = GeneralizedKernelEvaluator(family(), registry)
    np.testing.assert_array_equal(evaluator.evaluate(high, x, low, x), [[-1.0]])
    evaluator.validate_observations(ObservationGroup(limit, x))
    with pytest.raises(ValueError, match="order"):
        evaluator.validate_observations(ObservationGroup(high, x))
    with pytest.raises(ValueError, match="total order"):
        evaluator.evaluate(high, x, limit, x + 1)
    with pytest.raises(ValueError, match="total order"):
        evaluator.diagonal(high, x)


def test_matern_total_order_uses_reduced_rows_and_active_diagonal_intersections():
    x = np.array([[0.0], [1.0]])
    fourth = PartialDerivativeFunctional((4,))
    left = LinearCombinationFunctional(
        (
            FunctionalTerm(1, fourth),
            FunctionalTerm([0, -1], fourth),
            FunctionalTerm([0, 1], LaplacianFunctional()),
        )
    )
    right = LinearCombinationFunctional((FunctionalTerm([0, 1], ValueFunctional()),))
    evaluator = GeneralizedKernelEvaluator(Matern32Kernel())
    # The diagonal requests only P4 × 0 and P2 × I. The rectangle includes P4 × I.
    np.testing.assert_array_equal(evaluator.cross_diagonal(left, right, x), [0, -1])
    with pytest.raises(ValueError, match="total order"):
        evaluator.evaluate(left, x, right, x)


def test_matern_missing_partial_within_total_order_and_zero_scale_exception():
    x = np.zeros((1, 1))
    third = PartialDerivativeFunctional((3,))
    with pytest.raises(NotImplementedError):
        GeneralizedKernelEvaluator(Matern52Kernel()).evaluate(third, x, ValueFunctional(), x)
    constant = GeneralizedKernelEvaluator(Matern32Kernel(gamma=0))
    constant.validate_observations(ObservationGroup(third, x))
    np.testing.assert_array_equal(constant.diagonal(third, x), [0.0])


def test_direct_laplacian_pair_checks_only_known_matern_order_limits():
    class CustomProfile(Matern32Kernel):
        def evaluate_distances(self, r):
            return np.exp(-(r**2))

    def bilaplacian(kernel, row, X, col, Y):
        assert type(kernel) is CustomProfile
        return GaussianKernel().bilaplacian(X, Y)

    x = np.zeros((1, 1))
    lap = LaplacianFunctional()
    registry = FunctionalPairRegistry()
    with pytest.warns(UserWarning):
        registry.register(LaplacianFunctional, LaplacianFunctional, bilaplacian)
    with pytest.raises(ValueError, match="total order"):
        GeneralizedKernelEvaluator(Matern32Kernel(), registry).evaluate(lap, x, lap, x)
    evaluator = GeneralizedKernelEvaluator(CustomProfile(), registry)
    evaluator.validate_observations(ObservationGroup(lap, x))
    np.testing.assert_array_equal(evaluator.diagonal(lap, x), [12.0])


@pytest.fixture
def identity_layers():
    def zero(x):
        return np.zeros(len(x))

    weight = g.AnalyticDifferentiableFunction(
        dimension=2,
        derivatives={
            (0, 0): lambda x: np.ones(len(x)),
            (1, 0): zero,
            (0, 1): zero,
            (2, 0): zero,
            (0, 2): zero,
        },
    )
    base = GaussianKernel()
    inner = g.MultiplicativelyWeightedKernel(base_kernel=base, weight=weight)
    outer = g.MultiplicativelyWeightedKernel(base_kernel=inner, weight=weight)
    return outer, inner, base


def _laplacian_registry(pair):
    registry = FunctionalPairRegistry()
    with pytest.warns(UserWarning):
        registry.register(LaplacianFunctional, ValueFunctional, pair)
    with pytest.warns(UserWarning):
        registry.register(PartialDerivativeFunctional, ValueFunctional, pair)
    return registry


@pytest.mark.parametrize(
    "available,success_layer",
    [
        (("LAB", "L", "L"), 0),
        (("AB", "L", "L"), 0),
        (("A", "L", "L"), 1),
        (("A", "A", "AB"), 2),
        (("A", "B", ""), None),
    ],
)
def test_weighted_expansion_restarts_from_the_laplacian(identity_layers, available, success_layer):
    # L = Laplacian, A = P(2, 0), B = P(0, 2). Each layer has the same kernel values.
    x = np.zeros((1, 2))
    labels = {
        LaplacianFunctional(): "L",
        PartialDerivativeFunctional((2, 0)): "A",
        PartialDerivativeFunctional((0, 2)): "B",
    }
    calls = ["", "", ""]

    def pair(kernel, row, X, col, Y):
        level = identity_layers.index(kernel)
        name = labels[row]
        calls[level] += name
        if name not in available[level]:
            raise NotImplementedError(f"missing {name} at level {level}")
        return np.array([[-4.0 if name == "L" else -2.0]])

    evaluator = GeneralizedKernelEvaluator(identity_layers[0], _laplacian_registry(pair))
    if success_layer is None:
        # A from the outer layer and B from the inner layer cannot be combined.
        with pytest.raises(NotImplementedError):
            evaluator.evaluate(LaplacianFunctional(), x, ValueFunctional(), x)
    else:
        result = evaluator.evaluate(LaplacianFunctional(), x, ValueFunctional(), x)
        np.testing.assert_array_equal(result, [[-4.0]])

    for level, (supported, visited) in enumerate(zip(available, calls)):
        if success_layer is not None and level > success_layer:
            assert not visited
            continue
        assert visited.startswith("L")
        if "L" in supported:
            assert visited == "L"
        elif level == success_layer:
            assert sorted(visited[1:]) == ["A", "B"]
        else:
            # Either partial may be tried first. A missing term permits an early exit.
            assert set(visited[1:]) - set(supported)


@pytest.mark.parametrize("partial_registered", [True, False])
def test_identity_weights_preserve_zero_order_registration(identity_layers, partial_registered):
    x = np.zeros((1, 2))
    calls = []
    value, partial = ValueFunctional(), PartialDerivativeFunctional((0, 0))
    registered, other = (partial, value) if partial_registered else (value, partial)

    def base_only(kernel, row, X, col, Y):
        calls.append((kernel, row))
        if kernel is not identity_layers[-1]:
            raise NotImplementedError("base only")
        return kernel.eval(X, Y)

    registry = FunctionalPairRegistry()
    with pytest.warns(UserWarning):
        registry.register(type(registered), ValueFunctional, base_only)
    evaluator = GeneralizedKernelEvaluator(identity_layers[0], registry)
    with pytest.raises(NotImplementedError):
        evaluator.evaluate(other, x, ValueFunctional(), x)
    assert not calls
    result = evaluator.cross_diagonal(registered, ValueFunctional(), x)
    np.testing.assert_array_equal(result, [1.0])
    assert calls == [(kernel, registered) for kernel in identity_layers]


@pytest.mark.parametrize("error", [g.DerivativeUnavailableError, RuntimeError])
def test_failed_partial_stops_before_weight_removal(identity_layers, error):
    x = np.zeros((1, 2))
    outer = identity_layers[0]

    def pair(kernel, row, X, col, Y):
        assert kernel is outer
        if type(row) is LaplacianFunctional:
            raise NotImplementedError("expand")
        if row.multi_index == (0, 2):
            raise error("required weight derivative")
        return np.array([[-2.0]])

    evaluator = GeneralizedKernelEvaluator(outer, _laplacian_registry(pair))
    with pytest.raises(error, match="required weight derivative"):
        evaluator.evaluate(LaplacianFunctional(), x, ValueFunctional(), x)


@pytest.mark.parametrize("supply_first_derivative", [True, False])
def test_only_incomplete_directions_need_weight_derivatives(supply_first_derivative):
    x, y = np.eye(2), np.zeros((1, 2))
    direction, value = DirectionalDerivativeFunctional(x), ValueFunctional()
    first, second = (1, 0), (0, 1)
    derivatives = {(0, 0): lambda z: np.ones(len(z)), second: lambda z: np.zeros(len(z))}
    if supply_first_derivative:
        derivatives[first] = derivatives[second]
    base = GaussianKernel()
    weight = g.AnalyticDifferentiableFunction(dimension=2, derivatives=derivatives)
    outer = g.MultiplicativelyWeightedKernel(base_kernel=base, weight=weight)
    calls = []

    def pair(kernel, row, X, col, Y):
        # Availability depends only on the kernel and index, never on the sites.
        index = row.multi_index
        calls.append(("base" if kernel is base else "outer", index))
        if index != (second if kernel is base else first):
            raise NotImplementedError("unsupported coordinate")
        return base.partial_derivative(X, Y, index, (0, 0))

    registry = FunctionalPairRegistry()
    with pytest.warns(UserWarning):
        registry.register(PartialDerivativeFunctional, ValueFunctional, pair)
    evaluator = GeneralizedKernelEvaluator(outer, registry)
    expected = np.full(2, -2 / np.e)
    rows, cols = ObservationGroup(direction, x), ObservationGroup(value, y)
    np.testing.assert_allclose(evaluator.assemble_matrix(rows, cols), expected[:, None])
    assert sorted(calls) == [("base", second), ("outer", second), ("outer", first)]
    for size in (1, 2):
        product = evaluator.eval_prod(rows, cols, [1], row_chunk_size=size)
        np.testing.assert_allclose(product, expected)
    np.testing.assert_array_equal(evaluator.cross_diagonal(direction, value, x), [0, 0])


def test_weighted_expansion_respects_both_direction_supports(identity_layers):
    _, outer, base = identity_layers
    x = np.eye(2)
    direction = DirectionalDerivativeFunctional(x)

    def pair(kernel, row, X, col, Y):
        # Equal coordinates are available only outside, mixed coordinates only inside.
        same = row.multi_index == col.multi_index
        if same != (kernel is outer):
            raise NotImplementedError("unsupported coordinate pair")
        return base.partial_derivative(X, Y, row.multi_index, col.multi_index)

    registry = FunctionalPairRegistry()
    with pytest.warns(UserWarning):
        registry.register(PartialDerivativeFunctional, PartialDerivativeFunctional, pair)
    evaluator = GeneralizedKernelEvaluator(outer, registry)
    cross = 4 * np.exp(-2)
    expected = np.array([[2, cross], [cross, 2]])
    np.testing.assert_allclose(evaluator.evaluate(direction, x, direction, x), expected)
    np.testing.assert_array_equal(evaluator.diagonal(direction, x), [2, 2])
    fixed = DirectionalDerivativeFunctional([[1, 0], [1, 0]])
    np.testing.assert_array_equal(evaluator.cross_diagonal(direction, fixed, x), [2, 0])


def test_cross_diagonal_with_distinct_sites_needs_only_aligned_matrix_entries():
    x, y = np.array([[0.0], [1.0], [2.0]]), np.array([[1.0], [-1.0], [2.0]])
    v = ValueFunctional()
    calls = []

    def pair(k, a, u, b, z):
        calls.append((u.item(), z.item()))
        return k.eval(u, z)

    reg = FunctionalPairRegistry()
    with pytest.warns(UserWarning):
        reg.register(
            ValueFunctional,
            ValueFunctional,
            pair,
            diagonal_evaluator=lambda k, a, b, u: k.diagonal(u),
        )
    ev = GeneralizedKernelEvaluator(GaussianKernel(), reg)
    np.testing.assert_allclose(
        ev.cross_diagonal(v, v, x, column_points=y), np.exp([-1.0, -4.0, 0.0])
    )
    assert calls == [(0.0, 1.0), (1.0, -1.0)]
    with pytest.raises(ValueError, match="length"):
        ev.cross_diagonal(v, v, x, column_points=y[:0])


def test_disjoint_direction_support_requires_no_weight_derivatives_on_a_custom_base():
    class Custom(GaussianKernel):
        pass

    weight = g.AnalyticDifferentiableFunction(
        dimension=1, derivatives={(0,): lambda x: np.ones(len(x))}
    )
    ev = GeneralizedKernelEvaluator(
        g.MultiplicativelyWeightedKernel(base_kernel=Custom(), weight=weight)
    )
    x = np.array([[0.0], [1.0]])
    a = DirectionalDerivativeFunctional(x)
    b = DirectionalDerivativeFunctional(1 - x)
    np.testing.assert_array_equal(ev.cross_diagonal(a, b, x), [0.0, 0.0])
    np.testing.assert_array_equal(
        ev.evaluate(a.restrict([0]), x[:1], LaplacianFunctional(), x), [[0.0, 0.0]]
    )
    with pytest.raises(g.DerivativeUnavailableError):
        ev.evaluate(a, x, b, x)


def test_incompatible_weight_dimension_fails_before_callbacks(identity_layers):
    outer, _, _ = identity_layers
    with pytest.raises(ValueError, match="weight dimension 2"):
        GeneralizedKernelEvaluator(outer, FunctionalPairRegistry()).evaluate(
            ValueFunctional(), [[1.0]], ValueFunctional(), [[2.0]]
        )


def test_batch_refusal_does_not_trigger_a_search_for_smaller_batches():
    x = np.eye(2)
    calls = []

    def singles(k, a, u, b, z):
        calls.append(len(u))
        if len(u) > 1:
            raise NotImplementedError("singletons only")
        return k.eval(u, z)

    reg = FunctionalPairRegistry()
    with pytest.warns(UserWarning):
        reg.register(ValueFunctional, ValueFunctional, singles)
    ev = GeneralizedKernelEvaluator(GaussianKernel(), reg)
    rows = ObservationGroup(ValueFunctional(), x)
    with pytest.raises(NotImplementedError, match="singletons only"):
        ev.assemble_matrix(rows, rows)
    assert calls == [2]
    np.testing.assert_allclose(ev.eval_prod(rows, rows, [1, 1], row_chunk_size=1), 1 + np.exp(-2))


def test_value_groups_preserve_diagonal_column_and_matrix_order():
    X = np.array([[-1.0], [-0.4], [0.2], [0.8], [1.0]])
    y = np.linspace(1.0, 2.0, len(X))
    kernel = GaussianKernel(gamma=0.75)
    evaluator = GeneralizedKernelEvaluator(kernel)
    data = _split_value_data(X, y)
    matrix = evaluator.assemble_matrix(data, data)
    diagonal = evaluator.assemble_diagonal(data)
    np.testing.assert_array_equal(diagonal, kernel.diagonal(X))
    np.testing.assert_array_equal(diagonal, np.diag(matrix))
    for j in range(data.n_conditions):
        column = evaluator.assemble_column(data, j)
        np.testing.assert_array_equal(column, kernel.eval(X, X[j : j + 1])[:, 0])
        np.testing.assert_allclose(column, matrix[:, j], rtol=1e-15, atol=1e-15)


@pytest.mark.parametrize(
    ("returned_value", "message"),
    [
        (np.zeros((2, 2)), "returned shape"),
        (np.array([[np.nan], [0.0], [1.0]]), "non-finite"),
    ],
)
def test_primitive_pair_output_is_validated(returned_value, message):
    registry = FunctionalPairRegistry()
    registry.register(
        UnsupportedFunctional,
        ValueFunctional,
        lambda kernel, row_functional, X, column_functional, Y: returned_value,
    )
    evaluator = GeneralizedKernelEvaluator(
        GaussianKernel(gamma=0.8),
        pair_registry=registry,
    )

    with pytest.raises(ValueError, match=message):
        evaluator.evaluate(
            UnsupportedFunctional(),
            np.array([[-0.5], [0.0], [0.5]]),
            ValueFunctional(),
            np.array([[0.2]]),
        )


def test_laplacian_functional_matches_named_and_partial_derivatives():
    kernel = GaussianKernel(gamma=0.7)
    generalized_kernel_evaluator = GeneralizedKernelEvaluator(kernel)
    X = np.array([[-0.8, 0.1], [0.2, -0.3], [0.9, 0.4]])
    Y = np.array([[-0.5, -0.2], [0.6, 0.7]])
    value = ValueFunctional()
    laplacian = LaplacianFunctional()
    lx, ly, both = laplacians_from_partials(kernel, X, Y)
    left = generalized_kernel_evaluator.evaluate(laplacian, X, value, Y)
    right = generalized_kernel_evaluator.evaluate(value, X, laplacian, Y)
    mixed = generalized_kernel_evaluator.evaluate(laplacian, X, laplacian, Y)
    np.testing.assert_array_equal(left, kernel.laplacian_wrt_first(X, Y))
    np.testing.assert_array_equal(right, kernel.laplacian_wrt_second(X, Y))
    np.testing.assert_array_equal(mixed, kernel.bilaplacian(X, Y))
    np.testing.assert_allclose(left, lx, rtol=0.0, atol=2e-14)
    np.testing.assert_allclose(right, ly, rtol=0.0, atol=2e-14)
    np.testing.assert_allclose(mixed, both, rtol=1e-14, atol=5e-14)


def test_laplacian_diagonal_equals_bilaplacian_matrix_diagonal():
    kernel = GaussianKernel(gamma=1.1)
    generalized_kernel_evaluator = GeneralizedKernelEvaluator(kernel)
    X = np.array([[-0.6], [-0.1], [0.5], [0.9]])

    np.testing.assert_array_equal(
        generalized_kernel_evaluator.diagonal(LaplacianFunctional(), X),
        np.diag(kernel.bilaplacian(X, X)),
    )


def test_constant_elliptic_functional_expands_on_both_kernel_arguments():
    kernel = GaussianKernel(gamma=0.9)
    generalized_kernel_evaluator = GeneralizedKernelEvaluator(kernel)
    X = np.array([[-0.7, 0.2], [0.1, -0.3], [0.8, 0.5]])
    Y = np.array([[-0.4, -0.1], [0.6, 0.9]])
    diffusion = 1.7
    reaction = 0.4
    elliptic = second_order_elliptic_functional(diffusion, reaction)
    value = ValueFunctional()

    expected_left = -diffusion * kernel.laplacian_wrt_first(X, Y) + reaction * kernel.eval(X, Y)
    expected_right = -diffusion * kernel.laplacian_wrt_second(X, Y) + reaction * kernel.eval(X, Y)
    expected_double = (
        diffusion**2 * kernel.bilaplacian(X, Y)
        - diffusion * reaction * kernel.laplacian_wrt_first(X, Y)
        - diffusion * reaction * kernel.laplacian_wrt_second(X, Y)
        + reaction**2 * kernel.eval(X, Y)
    )

    np.testing.assert_allclose(
        generalized_kernel_evaluator.evaluate(elliptic, X, value, Y),
        expected_left,
        rtol=0.0,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        generalized_kernel_evaluator.evaluate(value, X, elliptic, Y),
        expected_right,
        rtol=0.0,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        generalized_kernel_evaluator.evaluate(elliptic, X, elliptic, Y),
        expected_double,
        rtol=1e-14,
        atol=5e-14,
    )


def test_linear_combination_functional_is_recursive():
    kernel = GaussianKernel(gamma=0.8)
    generalized_kernel_evaluator = GeneralizedKernelEvaluator(kernel)
    X = np.array([[-0.5], [0.2], [0.9]])
    Y = np.array([[-0.1], [0.6]])
    inner = second_order_elliptic_functional(1.2, 0.3)
    outer = LinearCombinationFunctional(
        (
            FunctionalTerm(2.0, inner),
            FunctionalTerm(-0.5, ValueFunctional()),
        )
    )

    expected = -2.4 * kernel.laplacian_wrt_first(X, Y) + 0.1 * kernel.eval(X, Y)
    np.testing.assert_allclose(
        generalized_kernel_evaluator.evaluate(outer, X, ValueFunctional(), Y),
        expected,
        rtol=0.0,
        atol=1e-14,
    )


def test_constant_elliptic_diagonal_uses_full_functional_pairing():
    kernel = GaussianKernel(gamma=1.1)
    generalized_kernel_evaluator = GeneralizedKernelEvaluator(kernel)
    X = np.array([[-0.6], [-0.1], [0.5], [0.9]])
    elliptic = second_order_elliptic_functional(1.5, 0.25)

    np.testing.assert_allclose(
        generalized_kernel_evaluator.diagonal(elliptic, X),
        np.diag(generalized_kernel_evaluator.evaluate(elliptic, X, elliptic, X)),
        rtol=1e-15,
        atol=1e-14,
    )


@pytest.mark.parametrize(
    "kernel",
    [
        GaussianKernel(gamma=1.2),
        Matern52Kernel(gamma=1.6),
        Matern72Kernel(gamma=1.6),
        Matern92Kernel(gamma=1.6),
    ],
)
def test_vectorized_diagonals(kernel):
    evaluator = GeneralizedKernelEvaluator(kernel)
    X = np.array([[-0.6, 0.2], [0.1, -0.4], [0.7, 0.5]])
    np.array([[-0.3, -0.2], [0.5, 0.8]])
    A = np.array([[1.0, 0.0], [0.6, -0.8], [0.0, 2.0]])
    B = np.array([[0.0, 1.0], [-1.0, 1.0]])

    val = ValueFunctional()
    lap = LaplacianFunctional()
    d_x = DirectionalDerivativeFunctional(A)
    elliptic = second_order_elliptic_functional(1.3, 0.7)
    rob_x = robin_functional(A, alpha=2.0, beta=0.5)
    robin_functional(B, alpha=1.2, beta=-0.8)

    for func in (val, lap, d_x, elliptic, rob_x):
        pts = X
        diag = evaluator.diagonal(func, pts)
        mat_diag = np.diag(evaluator.evaluate(func, pts, func, pts))
        np.testing.assert_allclose(diag, mat_diag, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize(
    "kernel",
    [
        GaussianKernel(gamma=1.2),
        Matern52Kernel(gamma=1.6),
        Matern72Kernel(gamma=1.6),
        Matern92Kernel(gamma=1.6),
    ],
)
def test_shared_combinations(kernel):
    evaluator = GeneralizedKernelEvaluator(kernel)
    X = np.array([[-0.6, 0.2], [0.1, -0.4], [0.7, 0.5]])
    Y = np.array([[-0.3, -0.2], [0.5, 0.8]])
    A = np.array([[1.0, 0.0], [0.6, -0.8], [0.0, 2.0]])
    B = np.array([[0.0, 1.0], [-1.0, 1.0]])

    val = ValueFunctional()
    LaplacianFunctional()
    d_x = DirectionalDerivativeFunctional(A)
    elliptic = second_order_elliptic_functional(1.3, 0.7)
    rob_x = robin_functional(A, alpha=2.0, beta=0.5)
    rob_y = robin_functional(B, alpha=1.2, beta=-0.8)
    # Verify shared RBF combination against explicit term-by-term expansion
    expected_rob_ell = 2.0 * evaluator.evaluate(val, X, elliptic, Y) + 0.5 * evaluator.evaluate(
        d_x, X, elliptic, Y
    )
    np.testing.assert_allclose(
        evaluator.evaluate(rob_x, X, elliptic, Y),
        expected_rob_ell,
        rtol=1e-13,
        atol=1e-13,
    )
    expected_rob_rob = (
        2.0 * 1.2 * evaluator.evaluate(val, X, val, Y)
        + 2.0 * (-0.8) * evaluator.evaluate(val, X, DirectionalDerivativeFunctional(B), Y)
        + 0.5 * 1.2 * evaluator.evaluate(d_x, X, val, Y)
        + 0.5 * (-0.8) * evaluator.evaluate(d_x, X, DirectionalDerivativeFunctional(B), Y)
    )
    np.testing.assert_allclose(
        evaluator.evaluate(rob_x, X, rob_y, Y),
        expected_rob_rob,
        rtol=1e-13,
        atol=1e-13,
    )


@pytest.mark.parametrize("operation", ["column", "matrix", "product", "fit"])
def test_generalized_blocks_cannot_truncate_or_broadcast(operation):
    class BadBlock(g.GeneralizedKernelEvaluator):
        def evaluate_conditions(self, r, c):
            result = super().evaluate_conditions(r, c)
            return np.c_[2 * result, result] if c.n_conditions == 1 else result[:1]

    ev = BadBlock(g.GaussianKernel())
    data = CollocationData(
        (FunctionalConditions("v", [[0.0], [1.0]], [1.0, 2.0], ValueFunctional()),)
    )
    solver = g.GreKCollocator(
        ev, g.BetaGreedyPointSelectionRule(0.0), 2, g.KeepLastModelSelectionRule()
    )
    with pytest.raises(ValueError, match="shape"):
        if operation == "column":
            ev.assemble_column(data, 0)
        elif operation == "matrix":
            ev.assemble_matrix(data, data)
        elif operation == "product":
            ev.eval_prod(data, data, [1.0, 2.0])
        else:
            solver.fit(data)
    assert not solver.is_fitted_
