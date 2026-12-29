"""B1, B4–B6. Both front ends share the one-successful-fit contract."""

import inspect
import json
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

import grekic as g


def _case(kind, X, y, **kwargs):
    kernel = g.GaussianKernel(gamma=1.2)
    rule = g.point_selection_rule_from_config("f_greedy")
    if kind == "point":
        return g.GreKInterpolator(kernel, rule, 3, **kwargs), (X, y)
    data = g.CollocationData((g.FunctionalConditions("v", X, y, g.ValueFunctional()),))
    return g.GreKCollocator(g.GeneralizedKernelEvaluator(kernel), rule, 3, **kwargs), (data,)


@pytest.fixture(params=["point", "collocation"])
def kind(request):
    return request.param


def samples():
    return np.linspace(-1.0, 1.0, 5)[:, None], np.array([0.3, 1.0, -0.2, 0.8, 0.3])


@pytest.mark.parametrize("retain", [False, True])
@pytest.mark.parametrize("mode", ["default", "full"])
def test_save_and_load_capabilities(kind, mode, retain, tmp_path):
    X, y = samples()
    model, data = _case(kind, X, y, retain_fit_state=retain)
    model.fit(*data, preselected_indices={2})
    pred = model.predict(X)
    p = tmp_path / "solver"
    if mode == "full":
        with pytest.warns(RuntimeWarning, match="slow"):
            model.save(p, mode=mode)
    else:
        model.save(p)
    loaded = type(model).load(p)
    other = g.GreKCollocator if kind == "point" else g.GreKInterpolator
    with pytest.raises(TypeError):
        other.load(p)
    for m in (model, loaded, pickle.loads(pickle.dumps(loaded))):
        assert m.is_fitted_
        with pytest.raises(RuntimeError, match="fitted"):
            m.fit(*data)
        np.testing.assert_array_equal(m.predict(X), pred)
        np.testing.assert_array_equal(m.kernel_expansion_.eval(X), pred)
        assert m.n_selected_ == model.n_selected_
        assert m.predict_summary()["n_points"] == len(X)
    if mode == "full":
        assert loaded.result_summary() == model.result_summary()
        assert len(loaded.history_) == 2
        if retain:
            np.testing.assert_allclose(
                loaded.get_newton_expansion().eval(X), pred, atol=2e-15, rtol=2e-15
            )
            with pytest.raises(ValueError):
                loaded.retained_state_.basis_values[0, 0] = 10
            with pytest.raises(ValueError):
                loaded.retained_state_.residual[0] = 10
    else:
        with pytest.raises(RuntimeError, match="full"):
            loaded.result_summary()
        with pytest.raises(RuntimeError, match="compact"):
            loaded.save(p, mode="full")
    if not retain or mode == "default":
        with pytest.raises(RuntimeError, match="full" if retain else "retain_fit_state"):
            loaded.get_newton_expansion()
    with pytest.raises(RuntimeError):
        pickle.loads(pickle.dumps(model)).result_summary()
    with pytest.raises(ValueError):
        model.save(p, mode="invalid")


def test_failed_fit_retry_readonly_and_last_successful_prediction(kind, monkeypatch):
    from grekic import _solver

    X, y = samples()
    model, data = _case(kind, X, y, retain_fit_state=True)
    with pytest.raises(ValueError):
        model.fit(*data, preselected_indices={0, 1, 2, 3})
    assert not model.is_fitted_ and not hasattr(model, "history_")
    ticks = iter(
        [
            10.0,
            14.0,
            21.0,
            27.0,
            31.0,
            32.0,
            33.0,
            34.0,
            35.0,
            36.0,
            37.0,
            38.0,
            39.0,
            40.0,
            41.0,
            42.0,
        ]
    )
    monkeypatch.setattr(_solver, "time", SimpleNamespace(perf_counter=lambda: next(ticks)))
    assert model.fit(*data) is model
    assert model.fit_time_sec == 4.0
    with pytest.raises(RuntimeError):
        model.predict_summary()
    q = X.copy()
    pred = model.predict(q)
    timing = model.predict_summary()
    assert timing["predict_wall_time_sec"] == 6.0
    y[:] = 3.0
    X[:] = 0.0
    summary = model.result_summary()
    external = model.result_summary()
    external["training_history"].clear()
    for mutation in (
        lambda: model.history_.append(model.history_.records[0]),
        lambda: setattr(model, "is_fitted_", False),
        lambda: setattr(model, "n_selected_", 1000),
        lambda: setattr(model.history_.records[0], "iteration", 0),
        lambda: setattr(model.retained_state_, "n_selected", 0),
    ):
        with pytest.raises((TypeError, AttributeError, RuntimeError)):
            mutation()
    with pytest.raises(RuntimeError):
        model.fit(*data)
    for invalid in ([[np.inf]], [[np.nan]], [[2j]], np.zeros((2, 2))):
        with pytest.raises((ValueError, TypeError)):
            model.predict(invalid)
    if kind == "collocation":
        model.evaluate(g.PartialDerivativeFunctional((1,)), q)
    assert model.predict_summary() == timing
    assert model.result_summary() == summary
    np.testing.assert_array_equal(model.predict(q), pred)
    assert model.predict(q[:0]).shape == (0,)
    assert model.predict_summary()["n_points"] == 0


def test_preselection_without_new_steps_and_default_zero_scores(kind):
    X, y = samples()
    solver, args = _case(kind, X, y, residual_max_tol=100.0)
    solver.fit(*args, preselected_indices=[3, 0, 3])
    summary = solver.result_summary()
    assert len(solver.history_) == solver.retained_iteration_ == 0
    assert solver.n_selected_ == solver.n_selected_full_ == 2
    assert summary["initial_model"] == summary["terminal_model"]
    assert summary["initial_model"]["quality"] == summary["model"]["quality"]
    assert summary["model"]["meets_tolerance"] is True
    np.testing.assert_allclose(solver.predict(X[[0, 3]]), y[[0, 3]], rtol=0.0, atol=2e-15)
    zero, args = _case(
        kind,
        X,
        np.zeros_like(y),
        model_selection_rule=g.BestScoreModelSelectionRule("selection_log_score"),
    )
    with pytest.raises(ValueError, match="iteration 0"):
        zero.fit(*args, preselected_indices={0})
    zero.fit(*args)
    assert zero.n_selected_ == 1 and zero.n_selected_full_ == 3
    assert zero.history_.records[0].selection_log_score == -np.inf
    info = json.loads(json.dumps(zero.result_summary(), allow_nan=False))
    assert all(
        r["selection_score"] == 0 and r["selection_log_score"] == "-inf"
        for r in info["training_history"]
    )


@pytest.mark.parametrize("targets", [[1.0, 1.0, 0.0], [1.0, 2.0, 0.0]])
def test_duplicate_rows_are_preserved_and_preselection_is_by_index(kind, targets):
    X = np.array([[0.0], [0.0], [1.0]])
    model, args = _case(kind, X, targets, retain_fit_state=True)
    model.fit(*args, preselected_indices=[1, 1])
    state = model.retained_state_
    np.testing.assert_array_equal(state.initial_residual, targets)
    assert state.selected_candidate_indices[0] == 1
    assert model.result_summary()["initial_model"]["quality"]["residual_rmse"] == pytest.approx(
        np.sqrt(((np.array(targets) - targets[1] * np.exp(-1.2 * X[:, 0] ** 2)) ** 2).mean())
    )
    retry, args = _case(kind, X, targets)
    with pytest.raises(ValueError, match="pivot"):
        retry.fit(*args, preselected_indices=[0, 1])
    assert not retry.is_fitted_
    retry.fit(*args)


@pytest.mark.parametrize(
    "option",
    [
        dict(power_max_tol=-1.0),
        dict(residual_tol=np.inf),
        dict(residual_max_tol=np.nan),
        dict(stopping_mode="both"),
        dict(stopping_mode=None),
        dict(retain_fit_state=1),
    ],
)
def test_stop_and_retention_validation(kind, option):
    with pytest.raises((ValueError, TypeError)):
        _case(kind, *samples(), **option)


def test_collocation_signature_and_legacy_positional_call():
    X, y = samples()
    _, args = _case("collocation", X, y)
    evaluation = g.GeneralizedKernelEvaluator(g.GaussianKernel(gamma=1.2))
    rule = g.BetaGreedyPointSelectionRule(1.0)
    keep = g.KeepLastModelSelectionRule()
    c = g.GreKCollocator(evaluation, rule, 3, keep, 1e-14, 0.0, False, True)
    p = g.GreKInterpolator(evaluation.kernel, rule, 3, keep, 1e-14, 0.0, False, 10, False, True)
    np.testing.assert_array_equal(c.fit(*args).predict(X), p.fit(X, y).predict(X))
    param = inspect.signature(c.fit).parameters["preselected_indices"]
    assert param.default is None and param.kind == inspect.Parameter.KEYWORD_ONLY
    with pytest.raises(ValueError, match="mutually exclusive"):
        _case("collocation", X, y, normalize_conditions=True, normalize_selection_only=True)


def test_compact_repr_and_point_storage():
    model, args = _case("point", *samples())
    assert "not fitted" in repr(model)
    model.fit(*args)
    restored = pickle.loads(pickle.dumps(model))
    assert "n_selected" in repr(restored)
    assert np.shares_memory(
        restored._selected_kernel_coefficients, restored.kernel_expansion_.coefficients
    )


@pytest.mark.parametrize("x,y,n", [([[1.0]], [2j], 1), ([[np.nan]], [2.0], 1), ([[1.0]], [2.0], 2)])
def test_training_data_cannot_bypass_validation(x, y, n):
    with pytest.raises((ValueError, TypeError)):
        g.TrainingData(x, y, n)


def test_public_headers_do_not_change_retained_geometry_or_coefficients(kind):
    import warnings

    X, y = samples()
    model, args = _case(kind, X, y, retain_fit_state=True)
    model.fit(*args)
    expected = model.predict(X)
    basis = model.get_newton_expansion().eval(X)
    state = model.retained_state_
    for field in (model.kernel_expansion_.coefficients, state.newton_coefficients):
        # Older NumPy allows changing dtype even on read-only arrays.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            try:
                field.dtype = np.int64
            except (TypeError, ValueError, AttributeError):
                pass
        while isinstance(field, np.ndarray):
            with pytest.raises(ValueError):
                field.flags.writeable = True
            field = field.base
        assert isinstance(field, bytes)
    assert np.shares_memory(state.basis_values, model.retained_state_.basis_values)
    np.testing.assert_array_equal(model.predict(X), expected)
    np.testing.assert_array_equal(model.get_newton_expansion().eval(X), basis)


def test_diagnostics_drop_per_site_arrays_after_fit():
    X = np.linspace(0, 1, 128)[:, None]
    op = g.second_order_elliptic_functional(1.0, lambda x: x[:, 0])
    data = g.CollocationData((g.FunctionalConditions("pde", X, np.ones(len(X)), op),))
    m = g.GreKCollocator(
        g.GeneralizedKernelEvaluator(g.GaussianKernel()), g.BetaGreedyPointSelectionRule(0), 1
    ).fit(data)
    terms = m.result_summary()["data"]["conditions"][0]["functional"]["terms"]
    assert terms[0]["coefficient"] == -1.0
    assert terms[1]["coefficient"] == dict(type="pointwise", count=len(X), min=0.0, max=1.0)
    assert m._collocation_data is None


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


def test_durations_cannot_stand_in_for_numbers():
    dt = np.timedelta64(3, "ns")
    with pytest.raises(ValueError):
        g.CollocationCondition(dt, "x", 0, [1.0], 0.0, g.ValueFunctional())
    with pytest.raises(ValueError):
        g.FunctionalTerm(dt, g.ValueFunctional())


def test_large_gram_condition_number_has_representable_ratio():
    X = np.sqrt(1.4e308) * np.array([[1.0, 0.0], [0.5, np.sqrt(0.75)]])
    solver = g.GreKInterpolator(
        g.PolynomialKernel(degree=1, offset=0.0),
        g.BetaGreedyPointSelectionRule(1.0),
        2,
        g.KeepLastModelSelectionRule(),
    )
    with np.errstate(over="raise"):
        solver.fit(X, [1.0, -0.25])
        # G = scale * [[1,.5],[.5,1]], so kappa = 1.5/.5
        assert solver.estimate_cond() == pytest.approx(3.0, abs=0.0, rel=5e-15)


@pytest.mark.parametrize("keep_first", [False, True])
def test_retained_basis_owns_exactly_the_chosen_prefix(kind, keep_first):
    X, y = samples()
    rule = (
        g.BestScoreModelSelectionRule("iteration") if keep_first else g.KeepLastModelSelectionRule()
    )
    model, args = _case(kind, X, y, retain_fit_state=True, model_selection_rule=rule)
    model.fit(*args, preselected_indices=[0])
    state = model.retained_state_
    k = 1 if keep_first else 3
    assert model.n_selected_full_ == 3 and state.n_selected == k
    assert state.basis_values.shape == (len(y), k)
    assert state.basis_values.flags.f_contiguous
    assert np.shares_memory(state.basis_values, state.at_iteration(0).basis_values)
    assert np.shares_memory(state.basis_values, model.retained_state_.basis_values)
    owner = state.basis_values
    while isinstance(owner, np.ndarray):
        with pytest.raises(ValueError):
            owner.flags.writeable = True
        owner = owner.base
    assert isinstance(owner, bytes) and len(owner) == state.basis_values.nbytes
    np.testing.assert_allclose(state.residual, y - model.predict(X), atol=1e-14)
    np.testing.assert_allclose(model.get_newton_expansion().eval(X), model.predict(X), atol=1e-14)


@pytest.mark.parametrize("protocol", [4, 5])
def test_retained_basis_is_read_only_after_pickle(kind, protocol):
    X = np.linspace(-1.0, 1.0, 4096)[:, None]
    model, args = _case(
        kind,
        X,
        np.cos(X[:, 0]),
        retain_fit_state=True,
        model_selection_rule=g.KeepLastModelSelectionRule(),
    )
    model.fit(*args)
    state = model.retained_state_
    loaded = pickle.loads(pickle.dumps(state, protocol=protocol))
    for step in (1, 3):
        prefix = loaded.at_iteration(step)
        np.testing.assert_array_equal(prefix.basis_values, state.basis_values[:, :step])
        for a in (prefix.basis_values, prefix.residual, prefix.power_candidates_sq):
            assert not a.flags.writeable
            with pytest.raises(ValueError):
                a.setflags(write=True)
