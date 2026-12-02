from dataclasses import dataclass, FrozenInstanceError
import json

import numpy as np
import pytest

from grekic.collocation import (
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
        "interior", "interior", "interior", "dirichlet", "dirichlet"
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
    functional = PointMetadataFunctional(
        metadata=np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    )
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


def test_value_functional_is_an_immutable_linear_functional():
    functional = ValueFunctional()

    assert isinstance(functional, LinearFunctional)
    assert functional.name == "value"
    assert functional.to_dict() == {"type": "value"}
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


def test_value_functional_is_available_from_package_root():
    from grekic import ValueFunctional as RootValueFunctional

    assert RootValueFunctional is ValueFunctional


def test_laplacian_functional_is_an_immutable_linear_functional():
    functional = LaplacianFunctional()

    assert isinstance(functional, LinearFunctional)
    assert functional.name == "laplacian"
    assert functional.to_dict() == {"type": "laplacian"}
    json.dumps(functional.to_dict(), allow_nan=False)
    with pytest.raises(FrozenInstanceError):
        functional.extra = 1


def test_laplacian_functional_validates_point_matrix_shape():
    LaplacianFunctional().validate_collocation_points(
        np.array([[0.0, 1.0], [1.0, 0.0]])
    )

    with pytest.raises(ValueError, match=r"shape \(n, d\)"):
        LaplacianFunctional().validate_collocation_points(
            np.array([0.0, 1.0])
        )


def test_laplacian_functional_is_available_from_package_root():
    from grekic import LaplacianFunctional as RootLaplacianFunctional

    assert RootLaplacianFunctional is LaplacianFunctional


def test_linear_combination_functional_stores_validated_terms():
    functional = LinearCombinationFunctional((
        FunctionalTerm(-2.0, LaplacianFunctional()),
        FunctionalTerm(0.5, ValueFunctional()),
    ))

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

    assert functional == LinearCombinationFunctional((
        FunctionalTerm(-2.0, LaplacianFunctional()),
        FunctionalTerm(0.5, ValueFunctional()),
    ))


def test_linear_combination_functional_rejects_invalid_terms():
    with pytest.raises(ValueError, match="at least one term"):
        LinearCombinationFunctional(())
    with pytest.raises(TypeError, match="FunctionalTerm objects"):
        LinearCombinationFunctional((ValueFunctional(),))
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

    data = CollocationData((
        FunctionalConditions(
            name="robin_bc",
            collocation_points=np.array([[1.0, 0.0], [0.0, 1.0]]),
            targets=np.array([0.0, 1.0]),
            functional=robin,
        ),
    ))
    cond = data.condition(1)
    assert isinstance(cond.functional, LinearCombinationFunctional)
    np.testing.assert_array_equal(
        cond.functional.terms[1].functional.directions,
        [[0.0, 3.0]],
    )

    with pytest.raises(ValueError, match="nonzero"):
        neumann_functional(np.array([[0.0, 0.0], [1.0, 0.0]]))
    with pytest.raises(ValueError, match="At least one of alpha and beta"):
        robin_functional(normals, alpha=0.0, beta=0.0)
