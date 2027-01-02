"""B1, B4–B6. Both front ends share the one-successful-fit contract."""

import json
import pickle
import sys
from collections import ChainMap, defaultdict
from collections.abc import Mapping

import numpy as np
import pytest

import grekic as g
from grekic.analysis import verify_iteration


def _case(kind, X, y, **kwargs):
    kernel = g.GaussianKernel(gamma=1.2)
    rule = g.point_selection_rule_from_config("f_greedy")
    if kind == "point":
        return g.GreKInterpolator(kernel, rule, 3, **kwargs), (X, y)
    return g.GreKCollocator(kernel, rule, 3, **kwargs), (X, g.Operator(value=1), y)


class ScoredRule:
    rule_name = "custom"

    def __init__(self, field="score", values=(1, 2, 3), metadata=None):
        self.field = field
        self.values = values
        self.metadata = metadata

    def select(self, a, p, mask):
        i = int(np.flatnonzero(~mask)[0])
        return g.PointSelectionResult(
            i,
            abs_residual=a[i],
            power=p[i],
            rule_name=self.rule_name,
            **{self.field: self.values[i]},
        )

    def to_dict(self):
        return {"name": self.rule_name, "metadata": self.metadata}


@pytest.fixture
def overflow():
    limit = getattr(sys, "get_int_max_str_digits", lambda: 0)()
    if not limit:
        pytest.skip("This interpreter has no integer conversion limit")
    return 10**limit


def test_verbose_fit_with_oversized_budget(overflow, capsys):
    model = g.GreKInterpolator(
        g.GaussianKernel(), ScoredRule(), overflow, verbose=True, report_every=1
    )
    model.fit(np.eye(3), np.ones(3))
    output = capsys.readouterr().out
    assert (
        "started" in output
        and "progress iteration=3" in output
        and "finished" in output
    )
    assert model.max_centers == overflow
    assert model.result_summary()["config"]["max_centers"] == "int_overflow"


def test_summary_converts_numpy_longdouble_before_and_after_reload(kind, tmp_path):
    metadata = [
        np.longdouble(1.25),
        np.array(-2.5, dtype=np.longdouble),
        np.array([0.25, np.inf, -np.inf], dtype=np.longdouble),
    ]
    model, args = _case(kind, np.eye(3), np.ones(3))
    model.selection_rule = ScoredRule(metadata=metadata)
    model.fit(*args)
    path = tmp_path / "model"
    with pytest.warns(RuntimeWarning, match="slow"):
        model.save(path, mode="full")
    for m in (model, type(model).load(path)):
        summary = json.loads(json.dumps(m.result_summary(), allow_nan=False))
        assert summary["config"]["selection_rule"]["metadata"] == [
            1.25,
            -2.5,
            [0.25, "inf", "-inf"],
        ]


def test_summary_converts_fit_snapshot_only_on_export(overflow):
    edge = overflow - 1
    metadata = [
        np.array([np.inf, -np.inf]),
        (np.array(0), np.int64(1), None),
        edge,
        -edge,
        -overflow,
    ]
    model, args = _case("point", np.eye(3), np.ones(3), report_every=overflow)
    model.selection_rule = ScoredRule(metadata=metadata)
    model.fit(*args)
    assert model.report_every == overflow
    model.report_every = 1
    metadata[0][:] = 0
    metadata.clear()
    config = model.result_summary()["config"]
    assert config["report_every"] == "int_overflow"
    config["selection_rule"]["metadata"].clear()
    summary = json.loads(json.dumps(model.result_summary(), allow_nan=False))
    assert summary["config"]["selection_rule"]["metadata"] == [
        ["inf", "-inf"],
        [0, 1, None],
        edge,
        -edge,
        "-int_overflow",
    ]


@pytest.mark.parametrize("field", ["score", "log_score"])
@pytest.mark.parametrize("sign", [1, -1])
def test_summary_keeps_exact_selection_and_full_history(
    kind, field, sign, overflow, tmp_path
):
    key = "selection_" + field
    base = sign * (overflow + 1)
    values = [base, base - 1, base + 1]
    marker = "int_overflow" if sign > 0 else "-int_overflow"
    model, args = _case(kind, np.eye(3), [1.0, -2.0, 3.0])
    model.selection_rule = ScoredRule(field, values)
    model.model_selection_rule = g.BestScoreModelSelectionRule(key)
    model.fit(*args)
    path = tmp_path / "model"
    with pytest.warns(RuntimeWarning, match="slow"):
        model.save(path, mode="full")
    for m in (model, type(model).load(path)):
        assert m.retained_iteration_ == 2
        summary = json.loads(json.dumps(m.result_summary(), allow_nan=False))
        assert [row[key] for row in summary["history"]] == [marker] * 3
        assert [getattr(row, key) for row in m.history_.records] == values


@pytest.mark.parametrize("field", ["score", "log_score"])
def test_summary_converts_only_overflow_in_discarded_tail(field, overflow):
    key = "selection_" + field
    edge = overflow - 1
    values = [-edge, edge, overflow]
    model, args = _case("point", np.eye(3), np.ones(3))
    model.selection_rule = ScoredRule(field, values)
    model.model_selection_rule = g.BestScoreModelSelectionRule(key)
    model.fit(*args)
    assert model.retained_iteration_ == 1
    rows = model.result_summary()["history"]
    assert [row[key] for row in rows] == [-edge, edge, "int_overflow"]
    assert [getattr(row, key) for row in model.history_.records] == values


class Unprintable:
    def __str__(self):
        raise ValueError("no text available")


def test_summary_substitutes_only_unsupported_fields(kind, tmp_path):
    X = np.eye(3)
    model, args = _case(kind, X, np.ones(3))
    metadata = {
        "nested": [1j, np.nan, np.longdouble("nan"), None, Unprintable(), 0],
        "array": np.array([3, np.inf, -np.inf]),
        "tags": {"x", "y"},
        "path": tmp_path,
    }
    model.selection_rule = ScoredRule(metadata=metadata)
    model.fit(*args)
    pred = model.predict(X)
    timing = model.predict_summary()
    history = model.history_.records_to_dicts()
    metadata.clear()
    path = tmp_path / "model"
    with pytest.warns(RuntimeWarning, match="slow"):
        model.save(path, mode="full")
    for m in (model, type(model).load(path)):
        first = m.result_summary()
        first["config"]["selection_rule"]["metadata"]["nested"].clear()
        first["history"].clear()
        summary = json.loads(json.dumps(m.result_summary(), allow_nan=False))
        extra = summary["config"]["selection_rule"]["metadata"]
        assert extra["nested"] == ["1j", "nan", "nan", None, "<Unprintable>", 0]
        assert extra["array"] == [3, "inf", "-inf"]
        assert sorted(extra["tags"]) == ["x", "y"]
        assert extra["path"] == str(tmp_path)
        assert summary["history"] == history
        assert m.history_.records_to_dicts() == history
        assert m.predict_summary() == timing
        np.testing.assert_array_equal(m.predict(X), pred)


@pytest.mark.parametrize("keys", [(1, "1", "1#2"), ("1#2", "1", 1)])
def test_summary_keeps_colliding_mapping_keys(keys):
    values = {1: "integer", "1": "text", "1#2": "reserved"}
    model, args = _case("point", np.eye(3), np.ones(3))
    model.selection_rule = ScoredRule(metadata={k: values[k] for k in keys})
    model.fit(*args)
    summary = json.loads(json.dumps(model.result_summary(), allow_nan=False))
    extra = summary["config"]["selection_rule"]["metadata"]
    assert extra["1"] == "text" and extra["1#2"] == "reserved"
    assert sorted(extra.values()) == sorted(values.values())


class Group(str):
    def __eq__(self, other):
        return type(other) is Group and super().__eq__(other)

    __hash__ = str.__hash__


def test_summary_resolves_keys_by_their_json_spelling():
    metadata = {
        Group("x"): 11,
        "x": 22,
        "x#2": 33,
        "\ud83d\ude00": 44,
        "\U0001f600": 55,
    }
    model, args = _case("point", np.eye(3), np.ones(3))
    model.selection_rule = ScoredRule(metadata=metadata)
    model.fit(*args)
    summary = json.loads(json.dumps(model.result_summary(), allow_nan=False))
    extra = summary["config"]["selection_rule"]["metadata"]
    assert extra["x"] == 22 and extra["x#2"] == 33 and extra["\U0001f600"] == 55
    assert sorted(extra.values()) == [11, 22, 33, 44, 55]


@pytest.mark.parametrize("lookup_first", [False, True])
def test_summary_isolates_mapping_reads(lookup_first):
    # Looking up a missing key through ChainMap populates the defaultdict.
    overrides = defaultdict(int)
    metadata = {"overrides": overrides, "merged": ChainMap(overrides, {"x": 42})}
    if lookup_first:
        metadata = dict(reversed(metadata.items()))
    model, args = _case("point", np.eye(3), np.ones(3))
    model.selection_rule = ScoredRule(metadata=metadata)
    model.fit(*args)
    for _ in range(2):
        extra = model.result_summary()["config"]["selection_rule"]["metadata"]
        assert extra == {"overrides": {}, "merged": {"x": 0}}


def test_summary_isolates_reads_through_parent_references():
    class Measured(Mapping):
        def __init__(self, parent):
            self.parent = parent

        def __getitem__(self, key):
            self.parent["reads"] += 1
            return 12 if key == "a" else self.parent

        def __iter__(self):
            return iter(("a", "parent"))

        def __len__(self):
            return 2

    metadata = {"reads": 0}
    metadata["table"] = Measured(metadata)
    model, args = _case("point", np.eye(3), np.ones(3))
    model.selection_rule = ScoredRule(metadata=metadata)
    model.fit(*args)
    for _ in range(2):
        extra = model.result_summary()["config"]["selection_rule"]["metadata"]
        assert extra == {"reads": 0, "table": {"a": 12, "parent": "<dict>"}}


def test_summary_formats_custom_values_on_a_copy():
    class Label:
        def __init__(self):
            self.calls = 0

        def __str__(self):
            self.calls += 1
            return f"call {self.calls}"

    model, args = _case("point", np.eye(3), np.ones(3))
    model.selection_rule = ScoredRule(metadata=Label())
    model.fit(*args)
    for _ in range(2):
        assert (
            model.result_summary()["config"]["selection_rule"]["metadata"] == "call 1"
        )


def test_summary_distinguishes_shared_values_from_cycles():
    shared = [7]
    cyclic = [shared]
    cyclic.append(cyclic)
    model, args = _case("point", np.eye(3), np.ones(3))
    model.selection_rule = ScoredRule(metadata=[shared, cyclic, shared])
    model.fit(*args)
    extra = model.result_summary()["config"]["selection_rule"]["metadata"]
    assert extra == [[7], [[7], "<list>"], [7]]


def test_missing_fit_metadata_still_prevents_publication(kind):
    class MissingMetadata(ScoredRule):
        def to_dict(self):
            raise RuntimeError("configuration unavailable")

    model, args = _case(kind, np.eye(3), np.ones(3))
    model.selection_rule = MissingMetadata()
    with pytest.raises(RuntimeError, match="configuration unavailable"):
        model.fit(*args)
    assert not model.is_fitted_ and "_history" not in vars(model)
    model.selection_rule = ScoredRule()
    assert model.fit(*args) is model


@pytest.fixture(params=["point", "collocation"])
def kind(request):
    return request.param


def samples():
    return np.linspace(-1.0, 1.0, 5)[:, None], np.array([0.3, 1.0, -0.2, 0.8, 0.3])


@pytest.mark.parametrize("retain", [False, True])
@pytest.mark.parametrize("mode", ["compact", "full"])
def test_save_and_load_capabilities(kind, mode, retain, tmp_path):
    X, y = samples()
    model, data = _case(kind, X, y, retain_fit_state=retain)
    model.fit(*data, preselected_indices=[2])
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
        np.testing.assert_array_equal(m.get_kernel_expansion().eval(X), pred)
        assert m.n_selected_ == model.n_selected_
        assert m.predict_summary()["n_points"] == len(X)
    if mode == "full":
        assert loaded.result_summary() == model.result_summary()
        assert len(loaded.history_) == 2
        if retain:
            np.testing.assert_allclose(
                y
                - verify_iteration(loaded, loaded.retained_iteration_)[
                    "newton_residual"
                ],
                pred,
                atol=2e-15,
                rtol=2e-15,
            )
            with pytest.raises(ValueError):
                loaded.retained_state_.basis_values[0, 0] = 10
            with pytest.raises(ValueError):
                loaded.retained_state_.residual[0] = 10
    else:
        with pytest.raises(RuntimeError, match="full"):
            loaded.result_summary()
        with pytest.warns(RuntimeWarning, match="slow"):
            model.save(p, mode="full")
        original = p.read_bytes()
        with pytest.raises(RuntimeError, match="compact"):
            loaded.save(p, mode="full")
        assert p.read_bytes() == original
        assert type(model).load(p).result_summary() == model.result_summary()
    for m in (model, loaded):
        if retain and (m is model or mode == "full"):
            verify_iteration(m, 0)
            continue
        reason = "full" if retain else "retain_fit_state"
        with pytest.raises(RuntimeError, match=reason):
            _ = m.retained_state_
        with pytest.raises(RuntimeError, match=reason):
            _ = m.training_data_ if kind == "point" else m.collocation_data_
        with pytest.raises(RuntimeError, match=reason):
            verify_iteration(m, 0)
        np.testing.assert_array_equal(m.predict(X), pred)
        np.testing.assert_array_equal(m.get_kernel_expansion().eval(X), pred)
    with pytest.raises(RuntimeError):
        pickle.loads(pickle.dumps(model)).result_summary()
    with pytest.raises(ValueError):
        model.save(p, mode="invalid")


def test_compact_state_diagnostic_tracks_fit_time_choice(kind):
    for retain in (True, False):
        model, args = _case(kind, *samples(), retain_fit_state=retain)
        model.fit(*args)
        for _ in range(2):
            model.retain_fit_state = not retain
            model = pickle.loads(pickle.dumps(model))
            with pytest.raises(
                RuntimeError, match="compact" if retain else "retain_fit_state"
            ):
                verify_iteration(model, 0)


def test_custom_score_type_is_checked_before_history_conversion(kind):
    class InvalidScore(g.BetaGreedyPointSelectionRule):
        def select(self, abs_residual, power, selected_mask):
            return g.PointSelectionResult(
                0,
                abs_residual=abs_residual[0],
                power=power[0],
                rule_name="invalid",
                **self.invalid_fields,
            )

    for key, bad in (
        ("score", "1"),
        ("score", False),
        ("score", np.complex128(1 + 2j)),
        ("log_score", "-inf"),
    ):
        model, args = _case(kind, [[0.0]], [1.0])
        model.selection_rule = InvalidScore(1.0)
        model.selection_rule.invalid_fields = {key: bad}
        model.model_selection_rule = g.BestScoreModelSelectionRule("selection_" + key)
        with pytest.raises(ValueError, match="real number"):
            model.fit(*args)
        assert not model.is_fitted_ and "_history" not in vars(model)


def test_invalid_kernel_result_rejected_before_default_product():
    from ..kernels import FeatureKernel

    class Broken(FeatureKernel):
        def eval(self, X, Y):
            block = super().eval(X, Y)
            if len(X) == 3:
                return block.astype(bool)
            if len(X) == 2:
                return block[:, None, :]
            return block

    model = g.GreKInterpolator(
        Broken(), g.BetaGreedyPointSelectionRule(1.0), 1, retain_fit_state=True
    ).fit([[1.0]], [1.0])
    model.predict([[1.0]])
    previous = model.predict_summary()
    for n in (2, 3):
        points = np.arange(n)[:, None]
        for query in (model.predict, model.get_kernel_expansion().eval):
            with pytest.raises(ValueError, match="shape|real"):
                query(points)
        assert model.predict_summary() == previous


def test_failed_fit_retry_readonly_and_last_successful_prediction(kind, monkeypatch):
    from grekic import _solver

    X, y = samples()
    model, data = _case(kind, X, y, retain_fit_state=True)
    with pytest.raises(ValueError):
        model.fit(*data, preselected_indices={0, 1, 2, 3})
    assert not model.is_fitted_ and "_history" not in vars(model)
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
    for module in (_solver, sys.modules[model.__module__]):
        monkeypatch.setattr(module, "perf_counter", lambda: next(ticks))
    assert model.fit(*data) is model
    assert model.fit_time_sec == 4.0
    with pytest.raises(RuntimeError):
        model.predict_summary()
    q = X.copy()
    pred = model.predict(q)
    timing = model.predict_summary()
    assert timing["predict_time_sec"] == 6.0
    y[:] = 3.0
    X[:] = 0.0
    summary = model.result_summary()
    external = model.result_summary()
    external["history"].clear()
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
        model.evaluate(g.Operator(gradient=[1]), q)
    assert model.predict_summary() == timing
    assert model.result_summary() == summary
    np.testing.assert_array_equal(model.predict(q), pred)
    assert model.predict(q[:0]).shape == (0,)
    assert model.predict_summary()["n_points"] == 0


def test_preselection_without_new_steps_and_default_zero_scores(kind):
    X, y = samples()
    solver, args = _case(kind, X, y, residual_max_tol=100.0)
    solver.fit(*args, preselected_indices=[3, 0])
    summary = solver.result_summary()
    assert len(solver.history_) == solver.retained_iteration_ == 0
    assert solver.n_selected_ == solver.n_selected_terminal_ == 2
    assert summary["initial_model"] == {"n_selected": 2}
    assert summary["terminal_model"]["quality"] == summary["retained_model"]["quality"]
    assert summary["stop_reason"] == "accuracy_reached"
    assert summary["config"]["residual_max_tol"] == 100.0
    measured = abs(y - solver.predict(X).ravel()).max()
    assert measured <= 100.0
    for name in ("terminal_model", "retained_model"):
        assert "meets_tolerance" not in summary[name]
        assert summary[name]["quality"]["residual_max"] == pytest.approx(
            measured, abs=1e-14
        )
    np.testing.assert_allclose(
        solver.predict(X[[0, 3]]), y[[0, 3]], rtol=0.0, atol=2e-15
    )
    zero, args = _case(
        kind,
        X,
        np.zeros_like(y),
        model_selection_rule=g.BestScoreModelSelectionRule("selection_log_score"),
    )
    with pytest.raises(ValueError, match="iteration 0"):
        zero.fit(*args, preselected_indices=[0])
    zero.fit(*args)
    assert zero.n_selected_ == 1 and zero.n_selected_terminal_ == 3
    assert zero.history_.records[0].selection_log_score == -np.inf
    info = json.loads(json.dumps(zero.result_summary(), allow_nan=False))
    assert all(
        r["selection_score"] == 0 and r["selection_log_score"] == "-inf"
        for r in info["history"]
    )


@pytest.mark.parametrize("targets", [[1.0, 1.0, 0.0], [1.0, 2.0, 0.0]])
def test_duplicate_rows_are_preserved_and_preselection_is_by_index(kind, targets):
    X = np.array([[0.0], [0.0], [1.0]])
    model, args = _case(kind, X, targets, retain_fit_state=True)
    model.fit(*args, preselected_indices=[1])
    state = model.retained_state_
    np.testing.assert_array_equal(state.initial_residual, targets)
    assert state.selected_candidate_indices[0] == 1
    assert np.sqrt(np.mean(state.at_iteration(0).residual ** 2)) == pytest.approx(
        np.sqrt(
            ((np.array(targets) - targets[1] * np.exp(-1.2 * X[:, 0] ** 2)) ** 2).mean()
        )
    )
    retry, args = _case(kind, X, targets)
    with pytest.raises(ValueError, match="preselected|preselection|power|diagonal"):
        retry.fit(*args, preselected_indices=[0, 1])
    assert not retry.is_fitted_
    retry.fit(*args)


@pytest.mark.parametrize(
    "option",
    [
        {"power_max_tol": -1.0},
        {"residual_tol": np.inf},
        {"residual_max_tol": np.nan},
        {"stopping_mode": "both"},
        {"stopping_mode": None},
        {"retain_fit_state": 1},
    ],
)
def test_stop_and_retention_validation(kind, option):
    with pytest.raises((ValueError, TypeError)):
        _case(kind, *samples(), **option)


def test_compact_repr_and_point_storage():
    model, args = _case("point", *samples())
    restored = pickle.loads(pickle.dumps(model.fit(*args)))
    assert str(restored.n_selected_) in repr(restored)
    assert "_data" not in vars(restored) and "_state" not in vars(restored)


def test_public_headers_do_not_change_retained_geometry_or_coefficients(kind):
    X, y = samples()
    model, args = _case(kind, X, y, retain_fit_state=True)
    model.fit(*args)
    expected = model.predict(X)
    state = model.retained_state_
    for array in (
        model.selected_kernel_coefficients_,
        model.selected_indices_,
        state.newton_coefficients,
        state.basis_values,
    ):
        array.shape = (array.size, 1)
    assert model.retained_state_.basis_values.shape == (len(y), model.n_selected_)
    np.testing.assert_array_equal(model.predict(X), expected)


@pytest.mark.parametrize("keep_first", [False, True])
def test_retained_basis_owns_exactly_the_chosen_prefix(kind, keep_first):
    X, y = samples()
    rule = (
        g.BestScoreModelSelectionRule("iteration")
        if keep_first
        else g.KeepLastModelSelectionRule()
    )
    model, args = _case(kind, X, y, retain_fit_state=True, model_selection_rule=rule)
    model.fit(*args, preselected_indices=[0])
    state = model.retained_state_
    k = 1 if keep_first else 3
    assert model.n_selected_terminal_ == 3 and state.n_selected == k
    assert state.basis_values.shape == (len(y), k)
    assert state.basis_values.flags.f_contiguous
    assert np.shares_memory(state.basis_values, state.at_iteration(0).basis_values)
    assert np.shares_memory(state.basis_values, model.retained_state_.basis_values)
    owner = state.basis_values
    while isinstance(owner.base, np.ndarray):
        owner = owner.base
    assert owner.nbytes == state.basis_values.nbytes
    np.testing.assert_allclose(state.residual, y - model.predict(X), atol=1e-14)
    np.testing.assert_allclose(
        model.get_kernel_expansion().eval(X), model.predict(X), atol=1e-14
    )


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


@pytest.mark.parametrize("retain", [True, False])
def test_reload_initial_only_model_and_prediction(kind, retain, tmp_path):
    X, y = samples()
    model, inputs = _case(kind, X, y, retain_fit_state=retain, residual_max_tol=100.0)
    model.fit(*inputs, preselected_indices=[3, 0])
    assert len(model.history_) == 0
    model.predict(X)
    for mode in ("full", "compact", None):
        dest = tmp_path / str(mode)
        if mode == "full":
            with pytest.warns(RuntimeWarning):
                model.save(dest, mode=mode)
        elif mode:
            model.save(dest, mode=mode)
        else:
            model.save(dest)
        saved = model.load(dest)
        if mode == "full":
            assert saved.predict_summary() == model.predict_summary()
            assert saved.result_summary()["history"] == []
        else:
            with pytest.raises(RuntimeError):
                saved.predict_summary()
            with pytest.raises(RuntimeError):
                _ = saved.history_
        for field in (
            "fit_time_sec",
            "stop_reason_",
            "retained_quality_",
            "fit_config_",
            "retained_iteration_",
            "n_selected_terminal_",
        ):
            assert getattr(saved, field) == getattr(model, field)


def test_verbose_and_callback_do_not_interfere(kind, capsys):
    X, y = samples()
    for every in (1, 3):
        model, args = _case(kind, X, y, verbose=True, report_every=every)
        records = []
        model.fit(*args, step_observer=lambda row, out=records: out.append(row))
        assert list(model.history_.records) == records
        assert len(records) == 3
        assert capsys.readouterr().out.count("progress iteration=") == (
            3 if every == 1 else 2
        )
        assert "step_observer" not in model.fit_config_
        pickle.dumps(model)


def test_reentrant_fit_does_not_publish_an_inner_model(kind):
    model, inputs = _case(kind, *samples())
    with pytest.raises(RuntimeError, match="progress"):
        model.fit(*inputs, step_observer=lambda _: model.fit(*inputs))
    assert not model.is_fitted_
    assert model.fit(*inputs) is model


def test_raw_beta_and_mixed_score_precision(kind):
    model, args = _case(kind, np.eye(3), [1.0, 2.0, 3.0])
    model.selection_rule = g.BetaGreedyPointSelectionRule(np.inf)
    model.fit(*args)
    assert model.fit_config_["selection_rule"]["beta"] == np.inf
    assert model.result_summary()["config"]["selection_rule"]["beta"] == "inf"

    model, args = _case(kind, np.eye(3), [1.0, 2.0, 3.0])
    scores = [2**53 + 1, float(2**53), 2**54]
    model.selection_rule = ScoredRule(values=scores)
    model.model_selection_rule = g.BestScoreModelSelectionRule("selection_score")
    model.fit(*args)
    assert model.history_.get_field_values("selection_score").tolist() == scores
    assert model.retained_iteration_ == 2


class Delta(g.Kernel):
    def eval(self, x, y):
        return np.all(x[:, None] == y, axis=2).astype(float)

    def eval_prod(self, x, y, c):
        if np.array_equal(x, y):
            return c[:]
        return self.eval(x, y) @ c


def test_product_result_cannot_write_into_retained_coefficients():
    x = np.eye(2)
    y = np.array([1.0, 2.0])
    solver = g.GreKInterpolator(Delta(), g.BetaGreedyPointSelectionRule(1), 2).fit(
        x, y, preselected_indices=[0, 1]
    )
    for m in (solver, pickle.loads(pickle.dumps(solver))):
        expansion = m.get_kernel_expansion()
        for evaluate in (m.predict, expansion.eval):
            evaluate(x).fill(0)
            np.testing.assert_array_equal(m.selected_kernel_coefficients_, y)
            np.testing.assert_array_equal(expansion.eval(x), y)


def test_verification_rejects_unrepresentable_raw_residual():
    class Dot(g.Kernel):
        def eval(self, x, y):
            return x @ y.T

    a = 2.0**1023
    x = np.array([[1.0, 0.0, 0.0, 0.0], [-1.0, 1.0, 1.0, 1.0]])
    solver = g.GreKCollocator(
        Dot(),
        g.BetaGreedyPointSelectionRule(1),
        1,
        normalize_conditions=True,
        retain_fit_state=True,
    ).fit(x, g.Operator(value=1), [a, a])
    expected = [a, -a]
    np.testing.assert_array_equal(solver.predict(x), expected)
    before = solver.result_summary()
    with pytest.raises(FloatingPointError, match="Iteration 1.*residual"):
        verify_iteration(solver, 1)
    assert solver.result_summary() == before
    np.testing.assert_array_equal(solver.predict(x), expected)


def test_grouped_inputs_accept_ordered_sequences():
    from collections import UserList

    x = UserList([np.eye(2)])
    y = UserList([[1.0, 2.0]])
    ops = UserList([g.Operator(value=1)])
    k = Delta()
    s = g.GreKCollocator(k, g.BetaGreedyPointSelectionRule(1), 2).fit(
        x, ops, y, names=UserList(["domain"])
    )
    for model in (s.get_kernel_expansion(), g.KernelExpansion(k, x, y, ops)):
        np.testing.assert_array_equal(model.eval(x[0]), y[0])
    with pytest.raises(ValueError, match="same positive"):
        g.KernelExpansion(k, x, UserList([]), ops)


@pytest.mark.parametrize("field", ["score", "log_score"])
@pytest.mark.parametrize("power", [53, 63])
def test_mixed_extended_score_order(kind, field, power):
    value = 2**power
    for scores, expected in (
        ([value + 1, np.longdouble(value), value + 2], 2),
        ([np.longdouble(value), value - 1, value + 1], 2),
    ):
        model, args = _case(kind, np.eye(3), [1.0, 2.0, 3.0])
        model.selection_rule = ScoredRule(field=field, values=scores)
        model.model_selection_rule = g.BestScoreModelSelectionRule("selection_" + field)
        model.fit(*args)
        assert model.retained_iteration_ == expected
