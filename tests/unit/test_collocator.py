"""Solver delivery, condition scaling, repeated rows and input ownership."""

import pickle

import numpy as np
import pytest

import grekic as g
from grekic.collocation.data import CollocationData
from grekic.collocation.evaluation import training_columns

from ..kernels import FeatureKernel


def model(**options):
    return g.GreKCollocator(
        g.GaussianKernel(gamma=2),
        g.BetaGreedyPointSelectionRule(1),
        2,
        model_selection_rule=g.KeepLastModelSelectionRule(),
        **options,
    )


@pytest.mark.parametrize("normalize,first,maximum", [(False, 1, 3.0), (True, 0, 2.0)])
def test_same_point_different_functionals(normalize, first, maximum):
    inputs = (
        [[[0]], [[0]]],
        [g.Operator(value=1), g.Operator(gradient=[1])],
        [[3], [4]],
    )
    m = model(normalize_conditions=normalize, residual_max_tol=3.5).fit(*inputs)
    assert m.selected_indices_.tolist() == [first]
    assert m.retained_quality_["residual_max"] == maximum
    m = model(normalize_conditions=normalize, retain_fit_state=True).fit(
        *inputs, preselected_indices=[0]
    )
    state = m.retained_state_.at_iteration(0)
    np.testing.assert_array_equal(state.residual, [0, 2 if normalize else 4])
    np.testing.assert_array_equal(m.selected_points_, [[0], [0]])


def test_nonzero_cross_term_both_sides():
    X, L, y = (
        [[[0]], [[0.5]]],
        [g.Operator(value=1), g.Operator(gradient=[1])],
        [[3], [4]],
    )
    data = CollocationData(X, L, y)
    q = np.exp(-0.5)
    gram = np.array([[1, -2 * q], [-2 * q, 4]])
    for normalize in (False, True):
        m = model(normalize_conditions=normalize)
        col = training_columns(
            m.kernel,
            data.groups,
            data.offsets,
            np.array([1.0, 2.0]) if normalize else None,
        )
        np.testing.assert_allclose(
            np.stack([col(0), col(1)], axis=1),
            [[1, -q], [-q, 1]] if normalize else gram,
            rtol=3e-15,
            atol=0,
        )
        m.fit(X, L, y)
        expected = np.linalg.solve(gram, [3, 4])[m.selected_indices_]
        np.testing.assert_allclose(
            m.selected_kernel_coefficients_, expected, rtol=3e-15
        )


def test_signed_coefficient_model_selection():
    for sign, step in ((1, 2), (-1, 1)):
        m = g.GreKCollocator(
            FeatureKernel(),
            g.BetaGreedyPointSelectionRule(1),
            2,
            normalize_conditions=True,
            model_selection_rule=g.BestScoreModelSelectionRule("coefficient"),
        )
        m.fit(np.eye(2), g.Operator(value=[sign, 1]), [2 * sign, 1])
        assert m.history_.get_field_values("selected_candidate_index").tolist() == [
            0,
            1,
        ]
        assert m.history_.get_field_values("coefficient").tolist() == [2 * sign, 1]
        assert m.retained_iteration_ == step


def test_operator_rows_snapshotted_after_fit(tmp_path):
    X = np.array([[0.25, 0.25], [0.5, 0.5], [0.75, 0.75]])
    N = np.array([[-1.0, 0.0], [1.0, 0.0]])
    Z = np.array([[0.3, 0.4], [0.6, 0.7]])
    m = g.GreKCollocator(
        g.GaussianKernel(),
        g.BetaGreedyPointSelectionRule(1),
        5,
        normalize_conditions=True,
        retain_fit_state=True,
        model_selection_rule=g.KeepLastModelSelectionRule(),
    )
    m.fit(
        (X, [[0, 0.5], [1, 0.5]]),
        (g.Operator(laplacian=-1, value=0.5), g.Operator(value=1, gradient=N)),
        ([1, 2, 1.5], [0.2, -0.3]),
        names=["interior", "robin"],
    )
    expected = m.predict(Z)
    assert m.predict_summary() == {
        "n_points": 2,
        "n_selected": 5,
        "predict_time_sec": m.predict_time_sec,
    }
    assert m.result_summary()["data"]["names"] == ["interior", "robin"]
    X.fill(0)
    N.fill(0)
    m.collocation_data_.targets.fill(0)
    m.selected_indices_.fill(0)
    m.selected_points_.fill(0)
    m.selected_kernel_coefficients_.fill(0)
    assert m.collocation_data_.groups[1].L.gradient[0, 0] == -1
    assert m.collocation_data_.groups[0].X[0, 0] == 0.25
    assert m.collocation_data_.targets[0] == 1
    with pytest.warns(RuntimeWarning):
        m.save(tmp_path / "full", mode="full")
    for item in (m, m.load(tmp_path / "full"), pickle.loads(pickle.dumps(m))):
        np.testing.assert_array_equal(item.predict(Z), expected)
        np.testing.assert_allclose(
            item.evaluate(g.Operator(value=1), Z), expected, rtol=2e-14
        )
        np.testing.assert_array_equal(item.selected_points_, m.selected_points_)


def test_invalid_normalization():
    with pytest.raises((ValueError, TypeError)):
        model(normalize_conditions=1)
    m = model()
    m.normalize_conditions = np.bool_(True)
    with pytest.raises((ValueError, TypeError)):
        m.fit([[0]], g.Operator(value=1), [1])
    m.normalize_conditions = True
    with pytest.raises(ValueError):
        m.fit([[0]], g.Operator(value=0), [1])
    with pytest.raises(FloatingPointError, match="targets"):
        m.fit([[0]], g.Operator(value=2), [np.nextafter(0.0, 1.0)])
    assert not m.is_fitted_


def test_constant_direction_is_owned_even_without_retained_state():
    direction = np.array([1.0, 0.0])
    solver = model().fit(
        [[0.0, 0.0], [1.0, 0.0]], g.Operator(gradient=direction), [2.0, 3.0]
    )
    expansion = solver.get_kernel_expansion()
    expected = solver.predict([[0.5, 0.5]])
    direction.fill(0)
    np.testing.assert_array_equal(solver.predict([[0.5, 0.5]]), expected)
    np.testing.assert_array_equal(expansion.eval([[0.5, 0.5]]), expected)
