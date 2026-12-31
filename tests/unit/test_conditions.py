"""Conditions, row identity, duplicate groups and cleaning."""

import json
from dataclasses import FrozenInstanceError, dataclass

import numpy as np
import pytest

import grekic as g
from grekic.collocation import (
    CollocationCondition,
    CollocationData,
    DirectionalDerivativeFunctional,
    FunctionalConditions,
    LinearFunctional,
    ValueFunctional,
    robin_functional,
    second_order_elliptic_functional,
)
from grekic.kernel import PartialDerivativeFunctional


def test_cross_group_cleaning_keeps_parameters_and_source_indices():
    calls = []

    def weight(x):
        calls.append(len(x))
        return np.ones(len(x))

    v = g.ValueFunctional()
    d = g.CollocationData(
        (
            g.FunctionalConditions("a", [[1.0], [2.0]], [1.0, 2.0], v),
            g.FunctionalConditions("b", [[1.0]], [1.0], v),
            g.FunctionalConditions(
                "c",
                [[1.0], [1.0], [1.0]],
                [3.0, 3.0, 4.0],
                g.robin_functional([[1.0], [1.0], [-1.0]], alpha=weight, beta=1.0),
            ),
            g.FunctionalConditions("d", [[1.0], [3.0]], [1.0, 5.0], v),
        )
    )
    assert [entry.indices for entry in d.duplicate_groups()] == [(0, 2, 6), (3, 4)]
    cleaned, keep, inverse = d.deduplicate()
    np.testing.assert_array_equal(keep, [0, 1, 3, 5, 7])
    np.testing.assert_array_equal(cleaned.targets[inverse], d.targets)
    assert [group.name for group in cleaned.conditions] == ["a", "c", "d"]
    assert calls == [3]
    assert not cleaned.duplicate_groups()
    ev = g.GeneralizedKernelEvaluator(g.GaussianKernel())
    gram = ev.assemble_matrix(d, d)
    np.testing.assert_allclose(ev.assemble_matrix(cleaned, cleaned), gram[np.ix_(keep, keep)])
    assert calls == [3]


@pytest.mark.parametrize("conflict", [False, True])
def test_optional_zero_terms_do_not_make_cleaning_order_dependent(conflict):
    from itertools import permutations

    single = g.LinearCombinationFunctional((g.FunctionalTerm(1.0, g.ValueFunctional()),))
    operators = [
        single,
        g.robin_functional([[1.0]], beta=0.0),
        g.robin_functional([[1.0]], beta=[0.0]),
        g.robin_functional([[2.0]], beta=[0.0]),
    ]
    rows = [
        g.FunctionalConditions(str(i), [[1.0]], [3.0 if i == 2 and conflict else 2.0], f)
        for i, f in enumerate(operators)
    ]
    for ordering in permutations(rows):
        data = g.CollocationData(ordering)
        if conflict:
            with pytest.raises(ValueError, match="onflict"):
                data.deduplicate()
        else:
            cleaned, keep, inverse = data.deduplicate()
            assert cleaned.n_conditions == 1
            np.testing.assert_array_equal(keep, [0])
            np.testing.assert_array_equal(inverse, [0, 0, 0, 0])


class EllipticFunctional(LinearFunctional):
    @property
    def name(self):
        return "elliptic"

    def validate_collocation_points(self, collocation_points):
        pass

    def restrict(self, indices):
        return self

    def to_dict(self):
        return {"type": self.name}


@dataclass(frozen=True)
class PointMetadataFunctional(LinearFunctional):
    metadata: np.ndarray

    @property
    def name(self):
        return "point_metadata"

    def validate_collocation_points(self, collocation_points):
        if len(collocation_points) != len(self.metadata):
            raise ValueError("metadata must align with collocation_points.")

    def restrict(self, indices):
        return PointMetadataFunctional(np.asarray(self.metadata)[indices].copy())

    def to_dict(self):
        return {"type": self.name}


def _interior() -> FunctionalConditions:
    return FunctionalConditions(
        name="interior",
        collocation_points=np.array([[0.25], [0.5], [0.75]]),
        targets=np.array([1.0, 2.0, 3.0]),
        functional=EllipticFunctional(),
    )


def _dirichlet() -> FunctionalConditions:
    return FunctionalConditions(
        name="dirichlet",
        collocation_points=np.array([[0.0], [1.0]]),
        targets=np.array([0.0, 0.0]),
        functional=ValueFunctional(),
    )


def test_functional_conditions_validate_and_own_immutable_arrays():
    collocation_points = np.array([[0.0], [1.0]])
    targets = np.array([2.0, 3.0])
    conditions = FunctionalConditions(
        name=" values ",
        collocation_points=collocation_points,
        targets=targets,
        functional=ValueFunctional(),
    )

    collocation_points[0, 0] = 99.0
    targets[0] = 99.0

    assert conditions.name == "values"
    assert conditions.n_conditions == 2
    assert conditions.dim == 1
    np.testing.assert_allclose(conditions.collocation_points[:, 0], [0.0, 1.0])
    np.testing.assert_allclose(conditions.targets, [2.0, 3.0])
    assert conditions.collocation_points.flags.writeable is False
    assert conditions.targets.flags.writeable is False
    with pytest.raises(FrozenInstanceError):
        conditions.name = "changed"


@pytest.mark.parametrize("name", ["", "   ", None, 3])
def test_functional_conditions_require_nonempty_string_name(name):
    with pytest.raises(ValueError, match="name"):
        FunctionalConditions(name, np.array([[0.0]]), np.array([1.0]), ValueFunctional())


def test_functional_conditions_validate_collocation_points_targets_and_functional():
    with pytest.raises(ValueError, match="at least one"):
        FunctionalConditions("empty", np.empty((0, 2)), np.empty(0), ValueFunctional())
    with pytest.raises(ValueError, match=r"len\(targets\)"):
        FunctionalConditions("bad", np.array([[0.0], [1.0]]), np.array([1.0]), ValueFunctional())
    with pytest.raises(TypeError, match="functional"):
        FunctionalConditions("bad", np.array([[0.0]]), np.array([1.0]), None)


def test_collocation_data_flattens_conditions_in_declared_order():
    data = CollocationData((_interior(), _dirichlet()))

    assert data.n_conditions == 5
    assert data.dim == 1
    np.testing.assert_allclose(
        data.collocation_points[:, 0],
        [0.25, 0.5, 0.75, 0.0, 1.0],
    )
    np.testing.assert_allclose(data.targets, [1.0, 2.0, 3.0, 0.0, 0.0])
    assert data.condition_names.tolist() == [
        "interior",
        "interior",
        "interior",
        "dirichlet",
        "dirichlet",
    ]


def test_collocation_data_resolves_complete_scalar_conditions():
    data = CollocationData((_interior(), _dirichlet()))

    condition = data.condition(3)

    assert isinstance(condition, CollocationCondition)
    assert condition.global_index == 3
    assert condition.group_name == "dirichlet"
    assert condition.local_index == 0
    assert condition.target == 0.0
    assert condition.functional is data.conditions[1].functional
    np.testing.assert_array_equal(condition.point, [0.0])
    assert condition.point.flags.writeable is False
    with pytest.raises(IndexError, match="global_index"):
        data.condition(5)


def test_resolved_condition_restricts_point_dependent_functional_metadata():
    functional = PointMetadataFunctional(metadata=np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]))
    conditions = FunctionalConditions(
        name="directional",
        collocation_points=np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]),
        targets=np.array([1.0, 2.0, 3.0]),
        functional=functional,
    )

    condition = CollocationData((conditions,)).condition(1)

    assert isinstance(condition.functional, PointMetadataFunctional)
    np.testing.assert_array_equal(condition.point, [0.3, 0.4])
    np.testing.assert_array_equal(condition.functional.metadata, [[0.0, 1.0]])
    assert condition.target == 2.0


def test_collocation_data_requires_unique_names_and_common_dimension():
    duplicate = FunctionalConditions(
        "interior", np.array([[0.1]]), np.array([1.0]), ValueFunctional()
    )
    with pytest.raises(ValueError, match="unique"):
        CollocationData((_interior(), duplicate))

    two_dimensional = FunctionalConditions(
        "boundary", np.array([[0.0, 1.0]]), np.array([0.0]), ValueFunctional()
    )
    with pytest.raises(ValueError, match="spatial dimension"):
        CollocationData((_interior(), two_dimensional))


def test_collocation_data_summary_is_json_safe():
    data = CollocationData((_interior(), _dirichlet()))

    summary = data.to_dict()

    assert summary["n_conditions"] == 5
    assert summary["n_groups"] == 2
    assert summary["conditions"][0]["functional"] == {"type": "elliptic"}
    json.dumps(summary, allow_nan=False)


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


@pytest.mark.parametrize("which", ["reaction", "alpha", "beta"])
@pytest.mark.parametrize("zero", [[0.0], lambda x: np.zeros(len(x)), lambda x: 0.0])
def test_equal_bound_parameters_cannot_bypass_duplicate_detection(which, zero):
    def functional(value):
        if which == "reaction":
            return g.second_order_elliptic_functional(1.0, value)
        return g.robin_functional([[1.0]], **{which: value})

    groups = tuple(
        g.FunctionalConditions(str(i), [[0.25]], [float(i)], functional(value))
        for i, value in enumerate((0.0, zero))
    )
    s = g.GreKCollocator(
        g.GeneralizedKernelEvaluator(g.GaussianKernel()), g.BetaGreedyPointSelectionRule(1.0), 1
    )
    data = g.CollocationData(groups)
    with pytest.raises(ValueError, match="Duplicate"):
        data.validate_unique()
    with pytest.raises(ValueError, match="Conflicting"):
        data.deduplicate()
    s.fit(data)
    assert s.n_selected_ == 1
