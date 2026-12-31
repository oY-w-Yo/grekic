"""State, individual Newton updates, failure boundaries and path construction."""

import pickle

import numpy as np
import pytest

from grekic import GaussianKernel, GreKInterpolator, build_training_data
from grekic.greedy import (
    BetaGreedyPointSelectionRule,
    PointSelectionResult,
    point_selection_rule_from_config,
)
from grekic.greedy import path_construction as path
from grekic.interpolation import GreedySolverState


def make_state():
    return path.GreedyState.from_initial_data(
        targets=[1.0, 2.0], initial_power_candidates_sq=[1.0, 1.0], max_centers=2
    )


@pytest.mark.parametrize("writable", [False, True])
@pytest.mark.parametrize("validate", [False, True])
def test_borrowed_gram_columns_are_never_scratch_space(writable, validate):
    gram = np.array([[1.0, 0.5], [0.5, 1.0]])
    expected = gram.copy()
    gram.flags.writeable = writable
    state = make_state()
    for i in [0, 1]:
        step = path.compute_newton_basis_values(
            state=state,
            selected_candidate_index=i,
            raw_column=gram[:, i],
            power_tol=0.0,
            validate_column=validate,
        )
        assert not np.shares_memory(step[-1], gram)
        state.update(*step)
        np.testing.assert_array_equal(gram, expected)
        assert state.power_candidates_sq[i] == 0
    np.testing.assert_allclose(state.representer_coefficients(), [0.0, 2.0], atol=2e-15, rtol=0)


def test_newton_diagonal_failure_has_no_partial_update():
    state = make_state()
    with pytest.warns(RuntimeWarning, match="Nonpositive Newton"):
        result = path.run_greedy_process(
            state=state,
            n_candidates=2,
            max_steps=2,
            residual_tol=0.0,
            point_selection_rule=BetaGreedyPointSelectionRule(0),
            basis_builder=lambda i: (i, 1.0, np.array([1.0, 0.0])),
        )
    assert result.stop_reason == "nonpositive_newton_diagonal"
    assert state.n_selected == len(result.history) == 1
    np.testing.assert_array_equal(state.residual, [0.0, 2.0])
    np.testing.assert_array_equal(state.power_candidates_sq, [0.0, 1.0])
    # Small positive pivots do not trigger a new condition-based cutoff.
    state.update(1, 1.0, np.array([0.0, 1e-120]))
    assert state.representer_coefficients()[1] == pytest.approx(2e120, abs=0.0, rel=1e-15)


def test_greedy_process_empty_domain_and_invalid_custom_rule_are_distinct():
    state = make_state()
    state.power_candidates_sq[:] = 0.0
    options = {
        "state": state,
        "n_candidates": 2,
        "max_steps": 2,
        "residual_tol": 0.0,
        "basis_builder": lambda i: pytest.fail("No column should be requested"),
    }
    result = path.run_greedy_process(
        point_selection_rule=BetaGreedyPointSelectionRule(np.inf), **options
    )
    assert result.stop_reason == "no_eligible_candidate"
    assert not result.history

    class Invalid(BetaGreedyPointSelectionRule):
        def select(self, *args):
            raise ValueError("custom error")

    with pytest.raises(ValueError, match="custom error"):
        path.run_greedy_process(point_selection_rule=Invalid(np.inf), **options)


@pytest.mark.parametrize("bad_index", [False, 0.5, "1", np.bool_(True)])
def test_prefix_and_index_inputs_are_not_silently_truncated(bad_index):
    state = make_state()
    for method in (state.at_iteration, state.slice_prefix, state.representer_coefficients):
        with pytest.raises(ValueError):
            method(bad_index)
    with pytest.raises(ValueError):
        state.update(bad_index, 1.0, np.array([1.0, 0.0]))


def test_readonly_prefix_protects_mutable_workspace_across_serialization():
    state = make_state()
    state.update(0, 1.0, np.array([1.0, 0.0]))
    prefix = state.at_iteration(1)
    for snapshot in (prefix, pickle.loads(pickle.dumps(prefix))):
        with pytest.raises(AttributeError):
            snapshot.n_selected = 3
        with pytest.raises(ValueError):
            snapshot.residual[0] = 100
        with pytest.raises(ValueError):
            snapshot.basis_values.flags.writeable = True
    state.update(1, 1.0, np.array([0.0, 1.0]))
    np.testing.assert_array_equal(prefix.residual, [0.0, 2.0])


@pytest.mark.parametrize("column", [[0.0, np.inf], [np.nan, 0.0], [1.0], [1j, 1.0]])
def test_bad_column_cannot_be_a_numerical_stop_or_mutate_the_state(column):
    state = make_state()
    with pytest.raises(ValueError):
        path.run_greedy_process(
            state=state,
            n_candidates=2,
            max_steps=1,
            residual_tol=0.0,
            point_selection_rule=BetaGreedyPointSelectionRule(0),
            basis_builder=lambda i: (i, 1.0, column),
        )
    assert state.n_selected == 0
    np.testing.assert_array_equal(state.residual, state.initial_residual)


@pytest.mark.parametrize("index", [0, -1, 2, 1.2, True, np.timedelta64(1, "h")])
def test_custom_point_rule_must_return_a_valid_unselected_index(index):
    state = make_state()
    state.update(0, 1.0, np.array([1.0, 0.0]))

    class Custom:
        def select(self, abs_residual, power, selected_mask):
            selected_mask[:] = False
            return PointSelectionResult(index, abs_residual=1.0, power=1.0, rule_name="custom")

    with pytest.raises((ValueError, IndexError)):
        path.run_greedy_process(
            state=state,
            n_candidates=2,
            max_steps=1,
            residual_tol=0.0,
            point_selection_rule=Custom(),
            basis_builder=lambda i: pytest.fail("A bad index must fail before column access"),
        )
    assert state.n_selected == 1


def test_unselected_tiny_positive_power_is_preserved_in_every_prefix():
    state = make_state()
    tiny = np.spacing(1.0)
    state.update(0, 1.0, np.array([np.nextafter(1.0, 0.0), np.nextafter(1.0, 0.0)]))
    np.testing.assert_array_equal(state.power_candidates_sq, [0.0, tiny])
    state.update(1, np.sqrt(tiny), np.array([0.0, np.sqrt(tiny)]))
    np.testing.assert_array_equal(state.power_candidates_sq, [0.0, 0.0])
    np.testing.assert_array_equal(state.at_iteration(1).power_candidates_sq, [0.0, tiny])


def test_overflow_preserves_committed_newton_prefix():
    from grekic.greedy.path_construction import GreedyState

    state = GreedyState.from_initial_data(
        targets=[1.0, 1.0, 0.0], initial_power_candidates_sq=[1.0, 1.0, 1.0], max_centers=2
    )
    state.update(0, 1.0, [1.0, 0.0, 0.0])

    def prefix():
        k = state.n_selected
        return (
            state.basis_values[:, :k],
            state.selected_candidate_indices[:k],
            state.newton_coefficients[:k],
            state.newton_normalizers[:k],
            state.residual,
            state.power_candidates_sq,
        )

    before = [a.copy() for a in prefix()]
    with np.errstate(over="ignore"), pytest.raises(FloatingPointError):
        state.update(1, 1.0, [0.0, 1.0, 1e200])
    assert state.n_selected == 1
    for actual, expected in zip(prefix(), before):
        np.testing.assert_array_equal(actual, expected)


def _solver(kernel, max_centers, power_tol=1e-14):
    return GreKInterpolator(
        kernel=kernel,
        point_selection_rule=point_selection_rule_from_config("f_greedy"),
        max_centers=max_centers,
        power_tol=power_tol,
    )


def _simple_data():
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([1.0, -2.0, 3.0])
    return build_training_data(X, y)


def test_initialize_state_preallocates_full_capacity():
    data = _simple_data()

    kernel = GaussianKernel(gamma=1.0)

    workspace = GreedySolverState.create(data, kernel, max_centers=4)

    assert isinstance(workspace, GreedySolverState)
    assert workspace.n_selected == 0
    assert len(workspace.residual) == data.n_training_points
    assert workspace.basis_values.shape == (data.n_training_points, 4)
    assert workspace.basis_values.flags.f_contiguous
    assert workspace.selected_candidate_indices.shape == (4,)
    assert workspace.newton_coefficients.shape == (4,)
    assert workspace.newton_normalizers.shape == (4,)
    np.testing.assert_allclose(
        workspace.initial_power_candidates_sq, kernel.diagonal(data.X_candidates)
    )
    np.testing.assert_allclose(workspace.power_candidates_sq, workspace.initial_power_candidates_sq)
    np.testing.assert_allclose(workspace.initial_residual, data.y_candidates)
    np.testing.assert_allclose(workspace.residual, data.y_candidates)


def test_new_basis_eval_values_match_candidate_values():
    data = _simple_data()
    kernel = GaussianKernel(gamma=0.8)
    state = GreedySolverState.create(data, kernel, max_centers=data.n_training_points)

    x = data.X_candidates
    gram = np.exp(-0.8 * (x - x.T) ** 2)
    order = [0, 2]
    lower = np.linalg.cholesky(gram[np.ix_(order, order)])
    expected = np.linalg.solve(lower, gram[order]).T
    for j, idx in enumerate(order):
        _, normalizer, basis_values = _solver(
            kernel, max_centers=state.selected_candidate_indices.shape[0]
        )._compute_new_basis_values(data, state, idx)
        assert basis_values.shape == (data.n_training_points,)
        np.testing.assert_allclose(basis_values, expected[:, j], rtol=0, atol=2e-15)
        np.testing.assert_allclose(normalizer, lower[j, j], rtol=0, atol=2e-15)
        state.update(idx, normalizer, basis_values)


def test_first_newton_basis_step_has_expected_values():
    data = _simple_data()
    kernel = GaussianKernel(gamma=0.5)
    state = GreedySolverState.create(data, kernel, max_centers=data.n_training_points)
    selected_index = 1

    _, normalizer, basis_values = _solver(
        kernel, max_centers=state.selected_candidate_indices.shape[0]
    )._compute_new_basis_values(data, state, selected_index)

    expected = np.array([np.exp(-0.5), 1.0, np.exp(-0.5)])
    np.testing.assert_allclose(basis_values, expected, rtol=0, atol=2e-15)
    assert basis_values.shape == (3,)
    assert np.isclose(basis_values[selected_index], 1.0)
    assert np.isclose(normalizer, 1.0)


def test_second_newton_basis_step_orthogonalizes_against_first_selected_center():
    data = build_training_data(
        np.array([[0.0], [10.0], [20.0]]),
        np.array([1.0, -2.0, 3.0]),
    )
    kernel = GaussianKernel(gamma=1.0)

    state = GreedySolverState.create(data, kernel, max_centers=data.n_training_points)
    idx0, normalizer0, basis_values0 = _solver(
        kernel, max_centers=state.selected_candidate_indices.shape[0]
    )._compute_new_basis_values(data, state, 0)
    state.update(idx0, normalizer0, basis_values0)

    _, _, basis_values1 = _solver(
        kernel, max_centers=state.selected_candidate_indices.shape[0]
    )._compute_new_basis_values(data, state, 1)

    assert abs(basis_values1[0]) < 1e-12
    assert np.isclose(basis_values1[1], 1.0)


def test_state_update_appends_selected_index_coefficient_and_updates_residual_power():
    data = _simple_data()
    kernel = GaussianKernel(gamma=1.0)
    state = GreedySolverState.create(data, kernel, max_centers=data.n_training_points)
    selected_index = 0

    _, normalizer, basis_values = _solver(
        kernel, max_centers=state.selected_candidate_indices.shape[0]
    )._compute_new_basis_values(data, state, selected_index)
    state.update(_, normalizer, basis_values)

    assert state.n_selected == 1
    assert state.selected_candidate_indices[0] == selected_index
    assert np.isclose(state.newton_normalizers[0], normalizer)
    assert np.isclose(state.newton_coefficients[0], data.y_candidates[selected_index])
    assert abs(state.residual[selected_index]) < 1e-12
    assert abs(state.power_candidates_sq[selected_index]) < 1e-12


def test_three_ordered_updates_interpolate_all_points():
    data = _simple_data()
    kernel = GaussianKernel(gamma=0.8)
    state = GreedySolverState.create(data, kernel, max_centers=data.n_training_points)

    for idx in [0, 2, 1]:
        _idx, _norm, _bv = _solver(
            kernel, max_centers=state.selected_candidate_indices.shape[0]
        )._compute_new_basis_values(data, state, idx)
        state.update(_idx, _norm, _bv)

    assert state.n_selected == 3
    assert len(np.unique(state.selected_candidate_indices[:3])) == 3
    assert state.newton_coefficients[2] != 0.0
    assert state.newton_normalizers[2] != 0.0
    assert np.isclose(np.linalg.norm(state.residual), 0.0)
    np.testing.assert_array_equal(state.selected_candidate_indices[:3], [0, 2, 1])
    np.testing.assert_array_equal(state.power_candidates_sq, np.zeros(3))


def test_state_update_rejects_over_capacity():
    data = _simple_data()
    kernel = GaussianKernel(gamma=1.0)
    state = GreedySolverState.create(data, kernel, max_centers=1)

    idx0, norm0, bv0 = _solver(
        kernel, max_centers=state.selected_candidate_indices.shape[0]
    )._compute_new_basis_values(data, state, 0)
    state.update(idx0, norm0, bv0)
    idx1, norm1, bv1 = _solver(
        kernel, max_centers=state.selected_candidate_indices.shape[0]
    )._compute_new_basis_values(data, state, 1)

    with pytest.raises(ValueError, match="already full"):
        state.update(idx1, norm1, bv1)


def test_compute_new_basis_values_raises_when_selected_power_below_tol():
    data = _simple_data()
    kernel = GaussianKernel(gamma=1.0)
    state = GreedySolverState.create(data, kernel, max_centers=data.n_training_points)
    state.power_candidates_sq[1] = 1e-40

    with pytest.raises(ValueError, match="too small"):
        _solver(
            kernel, max_centers=state.selected_candidate_indices.shape[0], power_tol=1e-14
        )._compute_new_basis_values(data, state, 1)


def test_slice_state_prefix_reconstructs_residual_and_power_from_initial_quantities():
    data = _simple_data()
    kernel = GaussianKernel(gamma=0.8)
    state = GreedySolverState.create(data, kernel, max_centers=data.n_training_points)
    for idx in [0, 2, 1]:
        _, normalizer, basis_values = _solver(
            kernel, max_centers=state.selected_candidate_indices.shape[0]
        )._compute_new_basis_values(data, state, idx)
        state.update(idx, normalizer, basis_values)

    prefix = state.slice_prefix(2)

    assert prefix.selected_candidate_indices.shape == (2,)
    assert prefix.newton_coefficients.shape == (2,)
    assert prefix.newton_normalizers.shape == (2,)
    assert prefix.basis_values.shape == (data.n_training_points, 2)

    expected_residual = (
        state.initial_residual - state.basis_values[:, :2] @ state.newton_coefficients[:2]
    )
    expected_power = state.initial_power_candidates_sq - np.sum(
        state.basis_values[:, :2] ** 2, axis=1
    )
    expected_power = np.maximum(expected_power, 0.0)

    expected_power[prefix.selected_candidate_indices] = 0.0
    np.testing.assert_array_equal(
        prefix.power_candidates_sq[prefix.selected_candidate_indices], 0.0
    )
    np.testing.assert_allclose(prefix.residual, expected_residual)
    np.testing.assert_allclose(prefix.power_candidates_sq, expected_power)


def test_slice_state_prefix_rejects_invalid_prefix_length():
    data = _simple_data()
    kernel = GaussianKernel(gamma=1.0)
    state = GreedySolverState.create(data, kernel, max_centers=data.n_training_points)

    with pytest.raises(ValueError, match="n_selected"):
        state.slice_prefix(1)
