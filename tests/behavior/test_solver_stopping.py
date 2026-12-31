"""B. Budget, precision and the stop reason reported by each solver."""

import json
import math

import numpy as np
import pytest

from grekic import build_training_data
from grekic.greedy.process import STOP_ALL_CANDIDATES, STOP_RESIDUAL_TOO_SMALL

from ..factories import (
    interpolator,
    solver_for_values,
    value_collocator,
    value_conditions,
)
from ..kernels import FeatureKernel


def test_max_terms_larger_than_condition_count_selects_each_condition_once():
    data = value_conditions()
    collocator = value_collocator(max_terms=20).fit(data)

    assert collocator.n_selected_full_ == data.n_conditions
    assert (
        len(np.unique(collocator.history_.get_field_values("selected_candidate_index")))
        == data.n_conditions
    )
    assert collocator.stop_reason_ == "all_candidates_selected"


def test_fit_stops_when_all_candidates_selected_if_budget_exceeds_candidates():
    X = np.array([[0.0], [1.0]])
    y = np.array([1.0, -1.0])
    solver = interpolator(max_centers=5)

    solver.fit(X, y)

    assert solver.n_selected_ == 2
    assert solver.stop_reason_ == STOP_ALL_CANDIDATES


def test_fit_stops_when_residual_becomes_small_enough():
    X = np.linspace(-1.0, 1.0, 10)[:, None]
    y = np.sin(np.pi * X[:, 0])
    solver = interpolator(max_centers=10, gamma=0.9, residual_tol=0.25)

    solver.fit(X, y)

    assert solver.stop_reason_ == STOP_RESIDUAL_TOO_SMALL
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
        assert q["residual_max"] == s["config"]["residual_max_tol"] == 2**53 + 4
        assert q["residual_rmse"] > s["config"]["residual_tol"] == 0.5


@pytest.mark.parametrize("kind", ["point", "raw"])
@pytest.mark.parametrize("order", [[0, 1, 2], [1, 0, 2]])
def test_power_stop_uses_history_and_does_not_certify_the_true_power(kind, order, recwarn):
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
    )
    model.fit(*args, preselected_indices=[0, 1])
    initial = model.result_summary()["initial_model"]
    assert "meets_tolerance" not in initial
    computed = initial["quality"]["power_max"]
    if model.stop_reason_ == "nonpositive_newton_diagonal":
        assert "Nonpositive Newton diagonal" in str(recwarn.pop(RuntimeWarning).message)
    assert not recwarn
    assert (model.stop_reason_ == "accuracy_reached") == (computed <= 1e-10)
    assert abs(computed**2 - reference**2) <= np.finfo(float).eps


@pytest.mark.parametrize(
    "budget,options,expected,reason",
    [(100, {"power_tol": 0.0}, 3, STOP_ALL_CANDIDATES), (2, {}, 2, "max_centers")],
    ids=["exhausted", "budget"],
)
def test_candidate_budget(budget, options, expected, reason):
    data = build_training_data(np.array([[0.0], [0.5], [1.0]]), np.array([0.0, 1.0, 0.0]))
    model = interpolator(max_centers=budget, **options)
    model.fit(data.X_candidates, data.y_candidates)
    assert model.stop_reason_ == reason
    assert model.n_selected_full_ == expected
