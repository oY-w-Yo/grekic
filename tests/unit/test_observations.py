"""Contracts for bound coefficients, training inputs and target-free groups."""

import json
import pickle
from dataclasses import dataclass

import numpy as np
import pytest

from grekic.collocation import CollocationData, FunctionalConditions
from grekic.kernel import (
    DirectionalDerivativeFunctional,
    FunctionalTerm,
    GaussianKernel,
    GeneralizedKernelEvaluator,
    LaplacianFunctional,
    LinearCombinationFunctional,
    LinearFunctional,
    Matern32Kernel,
    Matern52Kernel,
    Matern72Kernel,
    ObservationGroup,
    Observations,
    PartialDerivativeFunctional,
    PolynomialKernel,
    ValueFunctional,
    robin_functional,
    second_order_elliptic_functional,
)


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


class _Opaque(LinearFunctional):
    name = "opaque"

    def __init__(self, value):
        self.value = value

    def restrict(self, indices):
        return type(self)(self.value)

    def validate_collocation_points(self, collocation_points):
        pass

    def to_dict(self):
        return {"type": self.name}


@dataclass
class _Comparable(_Opaque):
    value: int


def _pair(a, b):
    return CollocationData(
        (
            FunctionalConditions("a", [[1.0, 0.0]], [0.0], a),
            FunctionalConditions("b", [[1.0, 0.0]], [1.0], b),
        )
    )


def test_training_duplicates_use_actual_parameters_only_if_comparable():
    a = DirectionalDerivativeFunctional([[1, 0]])
    b = DirectionalDerivativeFunctional([[0, 1]])
    assert a.to_dict() == b.to_dict()
    _pair(a, b).validate_unique()
    _pair(ValueFunctional(), PartialDerivativeFunctional((0, 0))).validate_unique()
    _pair(_Opaque(1), _Opaque(1)).validate_unique()
    _pair(_Comparable(1), _Comparable(2)).validate_unique()
    for pair in [
        (a, a),
        (_Comparable(1), _Comparable(1)),
        (
            second_order_elliptic_functional(1),
            second_order_elliptic_functional(lambda _: [1]),
        ),
    ]:
        with pytest.raises(ValueError, match="Duplicate observation"):
            _pair(*pair).validate_unique()


def test_cross_group_and_intra_group_bound_parameters_compared_by_row():
    X = np.array([[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]])
    directions = [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]
    for coeff, duplicate in [([1.0, 1.0, 2.0], False), ([1.0, 2.0, 1.0], True)]:
        f = robin_functional(directions, alpha=coeff, beta=1)
        data = CollocationData((FunctionalConditions("bc", X, [0, 0, 0], f),))
        if duplicate:
            with pytest.raises(ValueError, match="Duplicate"):
                data.validate_unique()
        else:
            data.validate_unique()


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
    with pytest.raises(NotImplementedError, match="order 2"):
        GeneralizedKernelEvaluator(PolynomialKernel(degree=2)).validate_observations(lap)
