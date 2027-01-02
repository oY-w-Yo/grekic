"""State, individual Newton updates, failure boundaries and path construction."""

import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from grekic.greedy import (
    BetaGreedyPointSelectionRule,
    GreedyState,
    PointSelectionResult,
    run_greedy_process,
)


def make_state(y=(1.0, 2.0), capacity=None):
    return GreedyState.from_initial_data(
        targets=y,
        initial_power_candidates_sq=np.ones(len(y)),
        max_centers=len(y) if capacity is None else capacity,
    )


def run(state, column, rule=None, steps=2, **options):
    if rule is None:
        rule = BetaGreedyPointSelectionRule(0)
    return run_greedy_process(
        state=state, max_steps=steps, selection_rule=rule, column=column, **options
    )


@pytest.mark.parametrize("writable", [False, True])
@pytest.mark.parametrize("standalone", [False, True])
def test_borrowed_gram_columns_are_never_scratch_space(writable, standalone):
    gram = np.array([[1.0, 0.5], [0.5, 1.0]])
    expected = gram.copy()
    gram.flags.writeable = writable
    state = make_state()
    for i in [0, 1]:
        if standalone:
            run(state, lambda j: gram[:, j], steps=1)
        else:
            state.update(i, gram[:, i])
        assert not np.shares_memory(state.basis_values, gram)
        np.testing.assert_array_equal(gram, expected)
        assert state.power_candidates_sq[i] == 0
    np.testing.assert_allclose(
        state.kernel_coefficients(), [0.0, 2.0], atol=2e-15, rtol=0
    )


def test_newton_diagonal_failure_has_no_partial_update():
    state = make_state()
    with pytest.warns(RuntimeWarning, match="Nonpositive Newton"):
        result = run(state, lambda i: [1.0, 0.0])
    assert result.stop_reason == "nonpositive_newton_diagonal"
    assert state.n_selected == len(result.history) == 1
    np.testing.assert_array_equal(state.residual, [0.0, 2.0])
    np.testing.assert_array_equal(state.power_candidates_sq, [0.0, 1.0])
    state.update(1, [0.0, 1e-120])
    assert state.kernel_coefficients()[1] == pytest.approx(2e120, abs=0.0, rel=1e-15)


def test_greedy_process_empty_domain_and_invalid_custom_rule_are_distinct():
    state = make_state()
    state.power_candidates_sq[:] = 0.0

    def unexpected(i):
        pytest.fail("No column should be requested")

    result = run(state, unexpected, BetaGreedyPointSelectionRule(np.inf))
    assert result.stop_reason == "no_eligible_candidate"
    assert not result.history

    class Invalid(BetaGreedyPointSelectionRule):
        def select(self, *args):
            raise ValueError("custom error")

    with pytest.raises(ValueError, match="custom error"):
        run(state, unexpected, Invalid(np.inf))


@pytest.mark.parametrize("bad_index", [False, 0.5, "1", np.bool_(True)])
def test_prefix_and_index_inputs_are_not_silently_truncated(bad_index):
    state = make_state()
    for method in (state.at_iteration, state.slice_prefix, state.kernel_coefficients):
        with pytest.raises(ValueError):
            method(bad_index)
    with pytest.raises(ValueError):
        state.update(bad_index, [1.0, 0.0])


def test_readonly_prefix_protects_mutable_workspace_across_serialization():
    state = make_state()
    state.update(0, [1.0, 0.0])
    prefix = state.at_iteration(1)
    for snapshot in (prefix, pickle.loads(pickle.dumps(prefix))):
        with pytest.raises(AttributeError):
            snapshot.n_selected = 3
        with pytest.raises(ValueError):
            snapshot.residual[0] = 100
        with pytest.raises(ValueError):
            snapshot.basis_values.flags.writeable = True
    state.update(1, [0.0, 1.0])
    np.testing.assert_array_equal(prefix.residual, [0.0, 2.0])


@pytest.mark.parametrize(
    "column", [[0.0, np.inf], [np.nan, 0.0], [1.0], [1j, 1.0], [True, 1]]
)
def test_bad_column_cannot_be_a_numerical_stop_or_mutate_the_state(column):
    state = make_state()
    with pytest.raises(ValueError):
        run(state, lambda i: column)
    assert state.n_selected == 0
    np.testing.assert_array_equal(state.residual, state.initial_residual)


@pytest.mark.parametrize("index", [0, -1, 2, 1.2, True, np.timedelta64(1, "h")])
def test_custom_point_rule_must_return_a_valid_unselected_index(index):
    state = make_state()
    state.update(0, [1.0, 0.0])

    class Custom:
        def select(self, abs_residual, power, selected_mask):
            selected_mask[:] = False
            return PointSelectionResult(
                index, abs_residual=1.0, power=1.0, rule_name="custom"
            )

    with pytest.raises((ValueError, IndexError)):
        run(
            state,
            lambda i: pytest.fail("Bad index must fail before column access"),
            Custom(),
        )
    assert state.n_selected == 1


@pytest.mark.parametrize("field", ["score", "log_score"])
@pytest.mark.parametrize("bad", [True, np.bool_(False), "1", 1j, np.array(1.0)])
def test_invalid_scores_cannot_be_converted_before_model_selection(field, bad):
    class Rule:
        def select(self, a, p, mask):
            return SimpleNamespace(
                candidate_index=0,
                abs_residual=a[0],
                power=p[0],
                rule_name="bad",
                **{field: bad},
            )

    with pytest.raises(ValueError, match="real number"):
        run(make_state(), lambda i: pytest.fail("Invalid score was accepted"), Rule())


def test_unselected_tiny_positive_power_is_preserved_in_every_prefix():
    state = make_state()
    tiny = np.spacing(1.0)
    state.update(0, [np.nextafter(1.0, 0.0)] * 2)
    np.testing.assert_array_equal(state.power_candidates_sq, [0.0, tiny])
    state.update(1, [np.nextafter(1.0, 0.0), 1.0])
    np.testing.assert_array_equal(state.power_candidates_sq, [0.0, 0.0])
    np.testing.assert_array_equal(
        state.at_iteration(1).power_candidates_sq, [0.0, tiny]
    )


def test_overflow_preserves_committed_newton_prefix():
    state = make_state([1.0, 1.0, 0.0], 2)
    state.update(0, [1.0, 0.0, 0.0])
    before = state.at_iteration(1)
    with np.errstate(over="ignore"), pytest.raises(FloatingPointError):
        state.update(1, [0.0, 1.0, 1e200])
    assert state.n_selected == 1
    for name in (
        "selected_candidate_indices",
        "newton_coefficients",
        "newton_normalizers",
    ):
        np.testing.assert_array_equal(getattr(state, name)[:1], getattr(before, name))
    np.testing.assert_array_equal(state.basis_values[:, :1], before.basis_values)
    np.testing.assert_array_equal(state.selected_mask, before.selected_mask)


def test_initialize_state_preallocates_full_capacity():
    y = np.array([1.0, -2.0, 3.0])
    workspace = make_state(y, 4)
    assert workspace.n_selected == 0
    assert len(workspace.residual) == len(y)
    assert workspace.basis_values.shape == (len(y), 4)
    assert workspace.basis_values.flags.f_contiguous
    assert workspace.selected_candidate_indices.shape == (4,)
    assert workspace.newton_coefficients.shape == (4,)
    assert workspace.newton_normalizers.shape == (4,)
    np.testing.assert_array_equal(
        workspace.initial_power_candidates_sq, np.ones(len(y))
    )
    np.testing.assert_array_equal(
        workspace.power_candidates_sq, workspace.initial_power_candidates_sq
    )
    np.testing.assert_array_equal(workspace.initial_residual, y)
    np.testing.assert_array_equal(workspace.residual, y)


def test_three_ordered_updates_interpolate_all_points():
    y = np.array([1.0, -2.0, 3.0])
    x = np.arange(3)
    gram = np.exp(-0.8 * (x[:, None] - x) ** 2)
    order = [0, 2, 1]
    lower = np.linalg.cholesky(gram[np.ix_(order, order)])
    expected = np.linalg.solve(lower, gram[order]).T
    state = make_state(y)
    for j, idx in enumerate(order):
        state.update(idx, gram[:, idx])
        assert state.n_selected == j + 1
        np.testing.assert_array_equal(
            state.selected_candidate_indices[: j + 1], order[: j + 1]
        )
        np.testing.assert_allclose(
            state.basis_values[:, j], expected[:, j], rtol=0, atol=2e-15
        )
        np.testing.assert_allclose(
            state.newton_normalizers[j], lower[j, j], rtol=0, atol=2e-15
        )
        assert abs(state.residual[idx]) < 1e-12
        assert state.power_candidates_sq[idx] == 0.0
    assert state.newton_coefficients[0] == y[0]
    assert state.newton_coefficients[2] != 0.0
    assert state.newton_normalizers[2] != 0.0
    assert np.isclose(np.linalg.norm(state.residual), 0.0)
    np.testing.assert_array_equal(state.power_candidates_sq, np.zeros(3))

    prefix = state.slice_prefix(2)
    assert prefix.selected_candidate_indices.shape == (2,)
    assert prefix.newton_coefficients.shape == (2,)
    assert prefix.newton_normalizers.shape == (2,)
    assert prefix.basis_values.shape == (3, 2)
    expected_residual = (
        state.initial_residual
        - state.basis_values[:, :2] @ state.newton_coefficients[:2]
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


def test_first_basis_values_and_orthogonalization():
    state = make_state([1.0, -2.0, 3.0])
    expected = np.array([np.exp(-0.5), 1.0, np.exp(-0.5)])
    state.update(1, expected)
    np.testing.assert_allclose(state.basis_values[:, 0], expected, rtol=0, atol=2e-15)
    assert state.newton_normalizers[0] == 1.0
    state = make_state([1.0, -2.0, 3.0])
    x = np.array([0, 10, 20])
    gram = np.exp(-((x[:, None] - x) ** 2))
    state.update(0, gram[:, 0])
    state.update(1, gram[:, 1])
    assert abs(state.basis_values[0, 1]) < 1e-12
    assert np.isclose(state.basis_values[1, 1], 1.0)


def test_capacity_prefix_and_default_power_threshold():
    state = make_state(capacity=1)
    with pytest.raises(ValueError, match="n_selected"):
        state.slice_prefix(1)
    state.update(0, [1.0, 0.0])
    with pytest.raises(ValueError, match="already full"):
        state.update(1, [0.0, 1.0])
    state = make_state()
    state.power_candidates_sq[:] = 1e-40
    result = run(state, lambda i: pytest.fail("Threshold must precede column access"))
    assert not result.history and result.stop_reason == "power_too_small"
