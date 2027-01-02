"""B. Budget, precision and the stop reason reported by each solver."""

import json
import math

import numpy as np
import pytest

from grekic.greedy import BetaGreedyPointSelectionRule, GreedyState, run_greedy_process

from ..factories import (
    interpolator,
    solver_for_values,
    value_collocator,
    value_conditions,
)
from ..kernels import FeatureKernel


def test_max_functionals_larger_than_condition_count_selects_each_condition_once():
    data = value_conditions()
    collocator = value_collocator(max_functionals=20).fit(*data)

    assert collocator.n_selected_terminal_ == len(data[0])
    assert len(
        np.unique(collocator.history_.get_field_values("selected_candidate_index"))
    ) == len(data[0])
    assert collocator.stop_reason_ == "all_candidates_selected"


def test_fit_stops_when_all_candidates_selected_if_budget_exceeds_candidates():
    X = np.array([[0.0], [1.0]])
    y = np.array([1.0, -1.0])
    solver = interpolator(max_centers=5)

    solver.fit(X, y)

    assert solver.n_selected_ == 2
    assert solver.stop_reason_ == "all_candidates_selected"


def test_fit_stops_when_residual_becomes_small_enough():
    X = np.linspace(-1.0, 1.0, 10)[:, None]
    y = np.sin(np.pi * X[:, 0])
    solver = interpolator(max_centers=10, gamma=0.9, residual_tol=0.25)

    solver.fit(X, y)

    assert solver.stop_reason_ == "residual_too_small"
    assert solver.n_selected_ < 10
    assert len(solver.history_) >= 1
    assert solver.history_.records[-1].residual_rmse <= solver.residual_tol


@pytest.mark.parametrize("kind", ["point", "raw"])
@pytest.mark.parametrize("direct", [True, False])
def test_effective_config_is_used_for_stop_and_serialization(kind, direct, tmp_path):
    config = {
        "residual_tol": np.longdouble(0.5),
        "residual_max_tol": 2**53 + 3,
        "power_max_tol": np.float64(0),
        "power_tol": np.longdouble(0),
        "stopping_mode": "any",
    }
    model, data = solver_for_values(
        kind, [[0.0], [1000.0]], [2.0**55, 2.0**53 + 4], **(config if direct else {})
    )
    if not direct:
        for key, value in config.items():
            setattr(model, key, value)
    model.fit(*data)
    with pytest.warns(RuntimeWarning):
        model.save(tmp_path / "model", mode="full")
    for m in (model, model.load(tmp_path / "model")):
        s = json.loads(json.dumps(m.result_summary(), allow_nan=False))
        q = s["terminal_model"]["quality"]
        assert s["stop_reason"] == "accuracy_reached"
        assert s["config"]["residual_max_tol"] == 2**53 + 3
        # On ARM, NumPy can pickle longdouble and float64 with the same dtype.
        if m is model:
            assert type(m.fit_config_["residual_tol"]) is np.longdouble
        assert m.fit_config_["residual_tol"].dtype == np.dtype(np.longdouble)
        assert q["residual_max"] == float(s["config"]["residual_max_tol"]) == 2**53 + 4
        assert q["residual_rmse"] > s["config"]["residual_tol"] == 0.5


@pytest.mark.parametrize("kind", ["point", "raw"])
@pytest.mark.parametrize("order", [[0, 1, 2], [1, 0, 2]])
def test_power_stop_uses_history_and_does_not_certify_the_true_power(
    kind, order, recwarn
):
    x = np.zeros((3, 6))
    x[0, 0] = x[1, -1] = 1.0
    x[2] = np.array([3, 2, 1, 1, 1, 2**28]) * 2.0**-28
    # Orthogonal projection removes the first and last coordinates exactly.
    reference = np.linalg.norm(x[2, 1:-1])
    assert reference == math.sqrt(7 * 2.0**-56) > 1e-10
    model, args = solver_for_values(
        kind,
        x[order],
        np.array([1.0, 2.0, 3.0])[order],
        beta=0,
        kernel=FeatureKernel(),
        power_max_tol=1.0e-10,
        retain_fit_state=True,
    )
    model.fit(*args, preselected_indices=[0, 1])
    initial = model.result_summary()["initial_model"]
    assert "meets_tolerance" not in initial
    computed = np.sqrt(model.retained_state_.at_iteration(0).power_candidates_sq.max())
    if not len(model.history_):
        assert computed == model.retained_quality_["power_max"]
    if model.stop_reason_ == "nonpositive_newton_diagonal":
        assert "Nonpositive Newton diagonal" in str(recwarn.pop(RuntimeWarning).message)
    assert not recwarn
    assert (model.stop_reason_ == "accuracy_reached") == (computed <= 1e-10)
    assert abs(computed**2 - reference**2) <= np.finfo(float).eps


@pytest.mark.parametrize(
    "budget,options,expected,reason",
    [
        (100, {"power_tol": 0.0}, 3, "all_candidates_selected"),
        (2, {}, 2, "max_centers"),
    ],
    ids=["exhausted", "budget"],
)
def test_candidate_budget(budget, options, expected, reason):
    data = (np.array([[0.0], [0.5], [1.0]]), np.array([0.0, 1.0, 0.0]))
    model = interpolator(max_centers=budget, **options)
    model.fit(*data)
    assert model.stop_reason_ == reason
    assert model.n_selected_terminal_ == expected


@pytest.mark.parametrize("kind", ["point", "raw"])
@pytest.mark.parametrize("budget", [1, 2])
@pytest.mark.parametrize("preselected", [False, True])
@pytest.mark.parametrize(
    "options,reason",
    [
        ({"residual_tol": 0.25}, "residual_too_small"),
        ({"residual_max_tol": 0.25}, "accuracy_reached"),
        (
            {"residual_tol": 0.25, "power_max_tol": 0.5, "stopping_mode": "any"},
            "accuracy_reached",
        ),
    ],
)
def test_accuracy_reason_has_priority_across_interfaces_and_saves(
    kind, budget, preselected, options, reason, tmp_path
):
    x, y = np.eye(2), [1.0, 0.0]
    solver, args = solver_for_values(
        kind, x, y, kernel=FeatureKernel(), budget=budget, **options
    )
    solver.fit(*args, preselected_indices=[0] if preselected else None)
    state = GreedyState.from_initial_data(
        targets=y, initial_power_candidates_sq=[1, 1], max_centers=budget
    )
    if preselected:
        state.update(0, x[:, 0])
    segment = run_greedy_process(
        state=state,
        column=lambda i: x[:, i],
        selection_rule=BetaGreedyPointSelectionRule(1),
        max_steps=budget - int(preselected),
        **options,
    )
    assert segment.stop_reason == reason
    assert segment.history.records_to_dicts() == solver.history_.records_to_dicts()
    assert solver.stop_reason_ == solver.result_summary()["stop_reason"] == reason
    assert len(solver.history_) == int(not preselected)
    solver.save(tmp_path / "compact")
    with pytest.warns(RuntimeWarning):
        solver.save(tmp_path / "full", mode="full")
    assert solver.load(tmp_path / "compact").stop_reason_ == reason
    full = solver.load(tmp_path / "full")
    assert full.stop_reason_ == full.result_summary()["stop_reason"] == reason
