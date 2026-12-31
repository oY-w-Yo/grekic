"""Functional construction, binding, restriction and observation order."""

import json
import pickle
from dataclasses import FrozenInstanceError, dataclass

import numpy as np
import pytest

from grekic.collocation import CollocationData, FunctionalConditions
from grekic.kernel import (
    AnalyticDifferentiableFunction,
    DirectionalDerivativeFunctional,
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
    MultiplicativelyWeightedKernel,
    ObservationGroup,
    Observations,
    PartialDerivativeFunctional,
    ValueFunctional,
    neumann_functional,
    robin_functional,
    second_order_elliptic_functional,
)
from grekic.kernel.functionals import _terms


@pytest.mark.parametrize(
    "cls,name", [(ValueFunctional, "value"), (LaplacianFunctional, "laplacian")]
)
def test_immutable_linear_functional(cls, name):
    functional = cls()
    assert isinstance(functional, LinearFunctional)
    assert functional.name == name
    assert functional.to_dict() == {"type": name}
    json.dumps(functional.to_dict(), allow_nan=False)
    with pytest.raises(FrozenInstanceError):
        functional.extra = 1


@pytest.mark.parametrize(
    "points",
    [
        np.array([[0.0], [1.0]]),
        np.array([[0.0, 1.0], [1.0, 0.0]]),
        np.empty((0, 3)),
    ],
)
def test_value_functional_accepts_point_matrices(points):
    ValueFunctional().validate_collocation_points(points)


@pytest.mark.parametrize("points", [np.array([0.0, 1.0]), np.zeros((1, 2, 3))])
def test_value_functional_rejects_nonmatrix_points(points):
    with pytest.raises(ValueError, match=r"shape \(n, d\)"):
        ValueFunctional().validate_collocation_points(points)


def test_laplacian_functional_validates_point_matrix_shape():
    LaplacianFunctional().validate_collocation_points(np.array([[0.0, 1.0], [1.0, 0.0]]))

    with pytest.raises(ValueError, match=r"shape \(n, d\)"):
        LaplacianFunctional().validate_collocation_points(np.array([0.0, 1.0]))


def test_linear_combination_functional_stores_validated_terms():
    functional = LinearCombinationFunctional(
        (
            FunctionalTerm(-2.0, LaplacianFunctional()),
            FunctionalTerm(0.5, ValueFunctional()),
        )
    )

    functional.validate_collocation_points(np.array([[0.0], [1.0]]))

    assert functional.name == "linear_combination"
    assert functional.to_dict() == {
        "type": "linear_combination",
        "terms": [
            {
                "coefficient": -2.0,
                "functional": {"type": "laplacian"},
            },
            {
                "coefficient": 0.5,
                "functional": {"type": "value"},
            },
        ],
    }
    json.dumps(functional.to_dict(), allow_nan=False)


def test_second_order_elliptic_functional_has_expected_terms():
    functional = second_order_elliptic_functional(
        diffusion=2.0,
        reaction=0.5,
    )

    assert functional == LinearCombinationFunctional(
        (
            FunctionalTerm(-2.0, LaplacianFunctional()),
            FunctionalTerm(0.5, ValueFunctional()),
        )
    )


def test_linear_combination_functional_rejects_invalid_terms():
    with pytest.raises(ValueError, match="at least one term"):
        LinearCombinationFunctional(())
    with pytest.raises(TypeError, match="FunctionalTerm objects"):
        LinearCombinationFunctional((ValueFunctional(),))


def test_functional_term_validates_coefficient_and_functional():
    with pytest.raises(ValueError, match="coefficient must be finite"):
        FunctionalTerm(np.inf, ValueFunctional())
    with pytest.raises(TypeError, match="must be a LinearFunctional"):
        FunctionalTerm(1.0, object())


def test_directional_derivative_functional_owns_immutable_directions_and_restricts():
    raw_directions = np.array([[2.0, 0.0], [0.0, -3.0], [1.0, 1.0]])
    functional = DirectionalDerivativeFunctional(raw_directions)
    raw_directions[0, 0] = 99.0

    assert isinstance(functional, LinearFunctional)
    assert functional.name == "directional_derivative"
    assert functional.n_directions == 3
    assert functional.dim == 2
    assert functional.directions.flags.writeable is False
    np.testing.assert_array_equal(
        functional.directions,
        [[2.0, 0.0], [0.0, -3.0], [1.0, 1.0]],
    )
    functional.validate_collocation_points(np.zeros((3, 2)))
    with pytest.raises(ValueError, match="must match directions shape"):
        functional.validate_collocation_points(np.zeros((2, 2)))

    restricted = functional.restrict([2, 0])
    assert isinstance(restricted, DirectionalDerivativeFunctional)
    np.testing.assert_array_equal(restricted.directions, [[1.0, 1.0], [2.0, 0.0]])
    json.dumps(functional.to_dict(), allow_nan=False)


def test_restrict_requires_integer_indices_before_numpy_promotion():
    direction = DirectionalDerivativeFunctional([[1.0], [2.0]])
    group = ObservationGroup(direction, [[3.0], [4.0]])
    for obj in (ValueFunctional(), LaplacianFunctional(), PartialDerivativeFunctional((1,)),
                direction, group):
        for bad in ([1.0], ["0"], [True], [0, False]):
            with pytest.raises(ValueError, match="integer"):
                obj.restrict(bad)
    mixed = [np.uint64(1), 0, np.int32(1)]
    np.testing.assert_array_equal(direction.restrict(mixed).directions, [[2], [1], [2]])
    np.testing.assert_array_equal(group.restrict(mixed).collocation_points, [[4], [3], [4]])


def test_robin_validates_normals_even_when_derivative_term_is_inactive():
    for beta in (0.0, [0.0, 0.0], lambda x: 0.0):
        for mismatched in ([[1.0]], [[1.0, 0.0], [1.0, 0.0]]):
            with pytest.raises(ValueError):
                robin_functional(mismatched, beta=beta).bind([[0.0], [1.0]])


def test_neumann_and_robin_functionals_preserve_normals_and_validate():
    normals = np.array([[2.0, 0.0], [0.0, 3.0]])
    neumann = neumann_functional(normals)
    assert isinstance(neumann, DirectionalDerivativeFunctional)
    np.testing.assert_array_equal(neumann.directions, normals)

    robin = robin_functional(normals, alpha=1.5, beta=0.5)
    assert isinstance(robin, LinearCombinationFunctional)
    assert len(robin.terms) == 2
    assert robin.terms[0] == FunctionalTerm(1.5, ValueFunctional())
    assert robin.terms[1].coefficient == 0.5
    assert robin.terms[1].functional == neumann

    data = CollocationData(
        (
            FunctionalConditions(
                name="robin_bc",
                collocation_points=np.array([[1.0, 0.0], [0.0, 1.0]]),
                targets=np.array([0.0, 1.0]),
                functional=robin,
            ),
        )
    )
    cond = data.condition(1)
    assert isinstance(cond.functional, LinearCombinationFunctional)
    np.testing.assert_array_equal(
        cond.functional.terms[1].functional.directions,
        [[0.0, 3.0]],
    )


def test_neumann_and_robin_reject_degenerate_parameters():
    normals = np.array([[2.0, 0.0], [0.0, 3.0]])
    with pytest.raises(ValueError, match="nonzero"):
        neumann_functional(np.array([[0.0, 0.0], [1.0, 0.0]]))
    with pytest.raises(ValueError, match="At least one of alpha and beta"):
        robin_functional(normals, alpha=0.0, beta=0.0)


def test_partial_is_dimension_checked_at_binding_and_keeps_its_type():
    from grekic.collocation.data import PartialDerivativeFunctional as Compat

    assert Compat is PartialDerivativeFunctional
    partial = Compat(multi_index=[np.int64(1), 0])
    assert partial.multi_index == (1, 0)
    assert partial.restrict([0]) is partial
    with pytest.raises(ValueError, match="length"):
        ObservationGroup(partial, [[0.0]])
    for invalid in [(), (2, -1), (False,), (1.0,), ("1",)]:
        with pytest.raises((ValueError, TypeError)):
            Compat(invalid)


@pytest.mark.parametrize(
    "bad", [[1], [1, np.nan], [1, np.inf], [[1], [1]], [1j, 0], ["1", "2"], True, "2"]
)
def test_bad_variable_coefficient_rejected_at_binding(bad):
    f = second_order_elliptic_functional(lambda _: bad)
    with pytest.raises((TypeError, ValueError)):
        FunctionalConditions("bad", [[0.0], [1.0]], [0.0, 0.0], f)


def test_robin_rejects_rowwise_zero_but_elliptic_allows_it():
    X = np.array([[0.0], [1.0], [2.0]])
    bad = robin_functional(np.ones_like(X), alpha=[0, 0, 1], beta=lambda _: [1, 0, 1])
    with pytest.raises(ValueError, match="row 1"):
        ObservationGroup(bad, X)
    group = ObservationGroup(second_order_elliptic_functional([1, 0, 0], [1, 0, 1]), X)
    diag = GeneralizedKernelEvaluator(GaussianKernel(gamma=1.0)).assemble_diagonal(group)
    np.testing.assert_array_equal(diag, [17.0, 0.0, 1.0])


def test_callables_bind_once_and_bound_data_survive_restriction_and_pickle():
    calls = []
    x = np.arange(3.0)[:, None]
    weights = np.array([4.0, 7.0, 8.0])

    def coefficient(points):
        calls.append(len(points))
        return weights

    nested = LinearCombinationFunctional(
        (FunctionalTerm([2, 1, 3], second_order_elliptic_functional(coefficient, 1)),)
    )
    g = FunctionalConditions("L", x, x[:, 0], nested)
    x[:] = 0
    weights[:] = 0
    data = pickle.loads(pickle.dumps(CollocationData((g,))))
    obs = Observations.from_data(data).restrict([2, 0, 2])
    outer = obs.groups[0].functional.terms[0]
    np.testing.assert_array_equal(outer.coefficient, [3, 2, 3])
    c = outer.functional.terms[0].coefficient
    np.testing.assert_array_equal(c, [-8, -4, -8])
    with pytest.raises(ValueError):
        c.setflags(write=True)
    np.testing.assert_array_equal(obs.groups[0].collocation_points[:, 0], [2, 0, 2])
    evaluator = GeneralizedKernelEvaluator(Matern52Kernel(gamma=1.5))
    evaluator.assemble_column(obs, 1)
    evaluator.eval_prod(obs, data, [2, 1, 0], row_chunk_size=1, column_chunk_size=2)
    json.dumps(data.to_dict(), allow_nan=False)
    assert calls == [3]


@dataclass(frozen=True)
class _MeanScaledValue(ValueFunctional):
    scale: float = 1.0
    bindings: int = 0

    def bind(self, points):
        return type(self)(float(np.mean(points)), self.bindings + 1)


def test_external_binding_is_frozen_across_columns_chunks_and_restore():
    group = ObservationGroup(_MeanScaledValue(), [[1.0], [3.0]])
    reg = FunctionalPairRegistry()
    reg.register(
        _MeanScaledValue, _MeanScaledValue, lambda k, a, x, b, y: a.scale * b.scale * k.eval(x, y)
    )
    ev = GeneralizedKernelEvaluator(GaussianKernel(), reg)
    expected = [4.0, 4.0 * np.exp(-4)]
    for g in (group, pickle.loads(pickle.dumps(group))):
        assert g.functional == _MeanScaledValue(2.0, 1)
        np.testing.assert_allclose(ev.assemble_matrix(g, g)[:, 0], expected)
        np.testing.assert_allclose(ev.assemble_column(g, 0), expected)
        prod = ev.eval_prod(g, g, [1.0, 0.0], row_chunk_size=1, column_chunk_size=1)
        np.testing.assert_allclose(prod, expected)


def test_bound_training_rows_are_never_rebound():
    data = CollocationData(
        (FunctionalConditions("mean", [[1.0], [4.0], [1.0]], [1, 2, 1], _MeanScaledValue()),)
    )
    expected = _MeanScaledValue(2.0, 1)
    restored = pickle.loads(pickle.dumps(data))
    assert restored.conditions[0].functional == expected
    single = restored.condition(0)
    assert single.functional == expected
    assert pickle.loads(pickle.dumps(single)).functional == expected
    unique, _, _ = restored.deduplicate()
    assert unique.n_conditions == 2
    assert unique.conditions[0].functional == expected


def test_external_combination_inheriting_validation_does_not_rebind():
    calls = []

    class CustomCombination(LinearCombinationFunctional):
        def bind(self, points):
            calls.append(len(points))
            return super().bind(points)

    f = CustomCombination((FunctionalTerm([2, 3], _MeanScaledValue()),))
    sub = ObservationGroup(f, [[1.0], [3.0]]).restrict([0])
    assert calls == [2]
    assert sub.functional.terms[0].functional == _MeanScaledValue(2.0, 1)


def test_nested_bound_terms_preserve_original_types_and_interleaved_rows():
    inner = LinearCombinationFunctional(
        (
            FunctionalTerm([2, 3], _MeanScaledValue()),
            FunctionalTerm(-1, PartialDerivativeFunctional((0,))),
            FunctionalTerm(1, ValueFunctional()),
        )
    )
    f = LinearCombinationFunctional((FunctionalTerm([4, 5], inner),))
    obs = Observations(
        (ObservationGroup(f, [[1.0], [3.0]]), ObservationGroup(ValueFunctional(), [[0.0]])),
        positions=([2, 0], [1]),
    )
    sub = pickle.loads(pickle.dumps(obs.restrict([0, 1, 2, 0])))
    np.testing.assert_array_equal(sub.positions[0], [0, 2, 3])
    np.testing.assert_array_equal(sub.groups[0].collocation_points[:, 0], [3, 1, 3])
    terms = list(_terms(sub.groups[0].functional))
    assert [f for _, f in terms] == [
        _MeanScaledValue(2.0, 1),
        PartialDerivativeFunctional((0,)),
        ValueFunctional(),
    ]
    np.testing.assert_array_equal([c for c, _ in terms], [[15, 8, 15], [-5, -4, -5], [5, 4, 5]])


def test_weighted_mixed_partial_diagonal_uses_only_active_rows():
    weight = AnalyticDifferentiableFunction(
        dimension=2,
        derivatives={
            (0, 0): lambda x: np.ones(len(x)),
            (1, 0): lambda x: np.zeros(len(x)),
            (0, 1): lambda x: np.zeros(len(x)),
            (1, 1): lambda x: np.zeros(len(x)),
        },
    )
    kernel = MultiplicativelyWeightedKernel(base_kernel=GaussianKernel(), weight=weight)
    f = LinearCombinationFunctional(
        (FunctionalTerm([1, 0, 2], PartialDerivativeFunctional((1, 1))),)
    )
    g = ObservationGroup(f, [[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]])
    ev = GeneralizedKernelEvaluator(kernel)
    np.testing.assert_allclose(ev.assemble_diagonal(g), [4, 0, 16])
    np.testing.assert_allclose(ev.assemble_matrix(g, g).diagonal(), [4, 0, 16])


def test_assembly_positions_and_block_dimensions_checked():
    group = ObservationGroup(ValueFunctional(), [[0.0], [1.0]])
    for bad in [([0, 0],), ([1, 2],), ([0],), ([0.0, 1.0],)]:
        with pytest.raises(ValueError, match="positions"):
            Observations((group,), positions=bad)
    G = GeneralizedKernelEvaluator(GaussianKernel(gamma=1.0))
    with pytest.raises(ValueError, match="vector"):
        G.eval_prod(group, group, [1.0])
    for bad in [0, False, 2.0, -1]:
        with pytest.raises(ValueError, match="chunk"):
            G.eval_prod(group, group, [1, 2], column_chunk_size=bad)
    with pytest.raises(ValueError):
        G.assemble_column(group, 1.0)
    with pytest.raises(IndexError):
        Observations((group,)).restrict([-1])


def test_symmetric_training_check_distinguishes_smoothness_from_missing_code():
    X = [[0.0], [1.0]]
    lap = ObservationGroup(LaplacianFunctional(), X)
    d3 = ObservationGroup(PartialDerivativeFunctional((3,)), X)
    G = GeneralizedKernelEvaluator(Matern32Kernel(gamma=1.0))
    with pytest.raises(ValueError, match="LaplacianFunctional.*order 2"):
        G.validate_observations(lap)
    np.testing.assert_allclose(
        G.cross_diagonal(lap.functional, ValueFunctional(), X),
        [-1.0, -1.0],
        rtol=2e-15,
        atol=1e-15,
    )
    GeneralizedKernelEvaluator(Matern32Kernel(gamma=0.0)).validate_observations(lap)
    with pytest.raises(ValueError, match="order 3"):
        GeneralizedKernelEvaluator(Matern52Kernel(gamma=1.0)).validate_observations(d3)
    with pytest.raises(NotImplementedError, match="order 3"):
        GeneralizedKernelEvaluator(Matern72Kernel(gamma=1.0)).validate_observations(d3)
