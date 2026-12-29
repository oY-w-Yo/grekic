"""Public behavior at the boundary between validation and numerical work."""

from contextlib import redirect_stdout
from io import StringIO

import numpy as np
import pytest

import grekic as g


def point(kernel=None, rule=None, **options):
    return g.GreKInterpolator(
        kernel or g.GaussianKernel(), rule or g.BetaGreedyPointSelectionRule(1.0), 1, **options
    )


def test_point_cleaning_is_stable_and_explicit():
    data = g.build_training_data([[2.0], [0.0], [2.0], [-0.0], [1e-16]], [3.0, 2.0, 3.0, 2.0, 1.0])
    groups = data.duplicate_groups()
    assert [g.indices for g in groups] == [(0, 2), (1, 3)]
    assert not any(g.conflicting_targets for g in groups)
    cleaned, keep, inverse = data.deduplicate()
    np.testing.assert_array_equal(keep, [0, 1, 4])
    np.testing.assert_array_equal(inverse, [0, 1, 0, 1, 2])
    np.testing.assert_array_equal(cleaned.X_candidates[inverse], data.X_candidates)
    np.testing.assert_array_equal(cleaned.y_candidates[inverse], data.y_candidates)
    assert not cleaned.duplicate_groups()
    conflict = g.build_training_data([[0.0], [0.0]], [0.0, 1.0])
    assert conflict.duplicate_groups()[0].conflicting_targets
    with pytest.raises(ValueError, match="onflict"):
        conflict.deduplicate()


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


@pytest.mark.parametrize("scale", ["raw", "normalize_selection_only", "normalize_conditions"])
def test_history_uses_actual_scoring_units(scale):
    class Report(g.BetaGreedyPointSelectionRule):
        def select(self, a, p, mask):
            a[:] = p[:] = 0
            mask[:] = True
            return g.PointSelectionResult(0, 0.0, -np.inf, -7.0, np.nan, "custom")

    data = g.CollocationData(
        (
            g.FunctionalConditions(
                "d", [[0.0], [1.0]], [6.0, 1.0], g.DirectionalDerivativeFunctional([[2.0], [1.0]])
            ),
        )
    )
    solver = g.GreKCollocator(
        g.GeneralizedKernelEvaluator(g.GaussianKernel(gamma=0.5)),
        Report(1.0),
        1,
        **({} if scale == "raw" else {scale: True}),
    ).fit(data)
    row = solver.history_.records[0]
    assert row.selected_abs_residual == (6 if scale == "raw" else 3)
    assert row.selected_power == (2 if scale == "raw" else 1)
    assert row.normalizer == (1 if scale == "normalize_conditions" else 2)
    assert row.selection_log_score == -np.inf and row.selection_rule_name == "custom"


def test_reject_extra_columns_before_slicing():
    class Extra(g.GaussianKernel):
        def eval(self, x, y):
            return np.repeat(super().eval(x, y), 2, axis=1)

    with pytest.raises(ValueError):
        point(Extra()).fit([[0.0], [1.0]], [2.0, 1.0])


def test_reject_bad_weighted_kernel_before_broadcast():
    class Row(g.GaussianKernel):
        def eval(self, x, y):
            return super().eval(x, y)[:1]

    weight = g.AnalyticDifferentiableFunction(
        dimension=1, derivatives={(0,): lambda x: np.ones(len(x))}
    )
    k = g.MultiplicativelyWeightedKernel(base_kernel=Row(), weight=weight)
    with pytest.raises(ValueError):
        k.eval([[0.0], [1.0]], [[0.0], [1.0]])


@pytest.mark.parametrize("bad", [np.array([np.nan]), np.array([1j]), np.zeros((1, 1, 1))])
def test_bad_prediction_does_not_replace_success(bad):
    class Bad(g.GaussianKernel):
        def eval_prod(self, x, y, v):
            if len(x) == 1:
                return bad
            return super().eval_prod(x, y, v)

    model = point(Bad()).fit([[0.0]], [1.0])
    model.predict([[1.0], [2.0]])
    previous = model.predict_summary()
    with pytest.raises((ValueError, FloatingPointError)):
        model.predict([[3.0]])
    assert model.predict_summary() == previous


def test_overflow_is_never_a_successful_infinite_prediction():
    m = point(g.PolynomialKernel()).fit([[1.0]], [1e-200])
    m.predict([[0.0], [1.0]])
    previous = m.predict_summary()
    with np.errstate(over="ignore"):
        try:
            values = m.predict([[1e200]])
        except (ValueError, FloatingPointError):
            assert m.predict_summary() == previous
        else:
            assert values[0] == pytest.approx(2.5e199)


def test_final_message_failure_is_retryable():
    class Pipe(StringIO):
        def write(self, s):
            if "finished" in s:
                raise BrokenPipeError()
            return super().write(s)

    m = point(verbose=True)
    with redirect_stdout(Pipe()), pytest.raises(BrokenPipeError):
        m.fit([[0.0]], [1.0])
    assert not m.is_fitted_
    m.fit([[0.0]], [1.0])


def test_failed_full_save_leaves_no_partial_file(tmp_path):
    class Local(g.BetaGreedyPointSelectionRule):
        pass

    m = point(rule=Local(1.0)).fit([[0.0]], [1.0])
    dest = tmp_path / "saved"
    point().fit([[0.0]], [2.0]).save(dest)
    old = dest.read_bytes()
    for path in [dest, tmp_path / "other"]:
        with pytest.warns(RuntimeWarning), pytest.raises((TypeError, AttributeError)):
            m.save(path, mode="full")
        assert list(tmp_path.iterdir()) == [dest]
        assert dest.read_bytes() == old
    np.testing.assert_allclose(g.GreKInterpolator.load(dest).predict([[0.0]]), [2.0])


def test_mutable_options_are_checked_at_fit():
    m = point()
    m.retain_fit_state = "False"
    with pytest.raises(TypeError):
        m.fit([[0.0]], [1.0])
    m.retain_fit_state = False
    m.fit([[0.0]], [1.0])


def test_changed_normalization_modes_fail_before_publication():
    data = g.CollocationData((g.FunctionalConditions("v", [[0.0]], [3.0], g.ValueFunctional()),))
    model = g.GreKCollocator(
        g.GeneralizedKernelEvaluator(g.GaussianKernel()),
        g.BetaGreedyPointSelectionRule(1.0),
        1,
        normalize_conditions=True,
    )
    model.normalize_selection_only = True
    with pytest.raises(ValueError, match="mutually exclusive"):
        model.fit(data)
    assert not model.is_fitted_
    model.normalize_conditions = False
    model.fit(data)
    np.testing.assert_allclose(model.predict([[0.0]]), [3.0])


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


def test_array_provider_without_len():
    class Points:
        def __array__(self, dtype=None, copy=None):
            return np.array([[1.0], [2.0]], dtype=dtype)

    np.testing.assert_array_equal(
        g.build_training_data(Points(), [1.0, 2.0]).X_candidates, [[1.0], [2.0]]
    )


@pytest.mark.parametrize("gamma", [1.0, 127.0, 128.0, 200.0])
def test_gaussian_columns_respect_strict_floating_point_settings(gamma):
    from grekic.kernel.kernels import _training_columns

    kernel = g.GaussianKernel(gamma=gamma)
    X = np.array([[-1.0], [1.0]])
    with np.errstate(all="raise"):
        column = _training_columns(kernel, X)
        np.testing.assert_array_equal(column(0), kernel.eval(X, X[:1])[:, 0])
        assert all(mode == "raise" for mode in np.geterr().values())


def test_overridden_model_selection_cannot_change_history():
    class PickFirst(g.BestScoreModelSelectionRule):
        def select(self, records):
            assert [r["iteration"] for r in records] == [0, 1, 2]
            records[1]["residual_max"] = -1.0
            records[2]["n_selected"] = -1
            return g.ModelSelectionResult(0, 1, "initial", 0.0, "custom")

    m = g.GreKInterpolator(
        g.GaussianKernel(),
        g.BetaGreedyPointSelectionRule(1.0),
        3,
        model_selection_rule=PickFirst("selection_score"),
    )
    m.fit([[0.0], [1.0], [2.0]], [3.0, 2.0, 1.0], preselected_indices=[0])
    assert m.n_selected_ == 1
    assert m.history_.records[0].residual_max >= 0
    assert m.history_.records[1].n_selected == 3


def _two_point_model(kernel, *, store_cond):
    return g.GreKInterpolator(
        kernel,
        g.BetaGreedyPointSelectionRule(0.0),
        2,
        g.KeepLastModelSelectionRule(),
        power_tol=0.0,
        store_cond=store_cond,
    )


@pytest.mark.parametrize("dtype, small", [(np.float16, 0.125), (np.float32, 1e-40)])
def test_condition_uses_represented_gram_entries_in_double_precision(dtype, small):
    # A positive diagonal kernel on a two-point space. The second eigenvalue
    # is the value *as represented by the kernel*, including any rounding.
    class Scaled(g.GaussianKernel):
        def diagonal(self, x):
            return np.where(x[:, 0] == 0.0, 1.0, small).astype(dtype)

        def eval(self, x, y):
            return np.where(x[:, 0, None] == y[None, :, 0], self.diagonal(x)[:, None], 0.0).astype(
                dtype
            )

    kernel = Scaled()
    expected = 1.0 / float(dtype(small))
    solver = _two_point_model(kernel, store_cond=True).fit([[0.0], [1.0]], [1.0, 1.0])
    assert solver.history_.records[-1].condition_number == pytest.approx(expected, rel=1e-14)
    assert solver.estimate_cond() == pytest.approx(expected, rel=1e-14)


@pytest.mark.parametrize("bad", [np.ones((1, 1)), np.eye(2, dtype=complex)])
def test_invalid_condition_gram_is_rejected_before_publication(bad):
    class BadGram(g.GaussianKernel):
        def eval(self, x, y):
            return bad if len(y) == 2 else super().eval(x, y)

    solver = _two_point_model(BadGram(), store_cond=True)
    with pytest.raises(ValueError):
        solver.fit([[0.0], [1.0]], [1.0, 1.0])
    assert not solver.is_fitted_
    solver.store_cond = False
    solver.fit([[0.0], [1.0]], [1.0, 1.0])
    with pytest.raises(ValueError):
        solver.estimate_cond()


@pytest.mark.parametrize("bad", [np.array([4.0, 1.0]), np.array([1.0 + 2.0j]), np.array([])])
def test_ambiguous_or_complex_radial_diagonal_cannot_set_the_pivot(bad):
    class BadProfile(g.GaussianKernel):
        def evaluate_distances(self, r):
            return bad

    solver = point(BadProfile())
    with pytest.raises(ValueError):
        solver.fit([[0.0], [1.0]], [1.0, 1.0])
    assert not solver.is_fitted_


@pytest.mark.parametrize(
    "values,median,mean",
    [
        ([1e200, 1e-200, 1e-200], 1e-200, 1e200 / 3),
        ([1e200, -1e200, 3e-200], 3e-200, 1e-200),
        ([1e200, 1e-200, 3e-200, -1e200], 2e-200, 1e-200),
        ([1e308, 1e308], 1e308, 1e308),
    ],
)
def test_summary_preserves_small_values_and_avoids_overflow(values, median, mean):
    # Off-diagonal Gaussian values underflow to zero, so alpha = y exactly.
    x = np.arange(len(values), dtype=float)[:, None]
    solver = g.GreKInterpolator(
        g.GaussianKernel(gamma=1000.0),
        g.BetaGreedyPointSelectionRule(0.0),
        len(x),
        g.KeepLastModelSelectionRule(),
    ).fit(x, values)
    with np.errstate(over="raise", invalid="raise"):
        stats = solver.result_summary()["model"]["kernel_coefficients"]
    assert stats["median"] == pytest.approx(median, rel=1e-15, abs=0.0)
    assert stats["mean"] == pytest.approx(mean, rel=1e-15, abs=0.0)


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


def _two_observations():
    return g.CollocationData(
        (g.FunctionalConditions("v", [[0.0], [1.0]], [1.0, 2.0], g.ValueFunctional()),)
    )


@pytest.mark.parametrize("operation", ["column", "matrix", "product", "fit"])
def test_generalized_blocks_cannot_truncate_or_broadcast(operation):
    class BadBlock(g.GeneralizedKernelEvaluator):
        def evaluate_conditions(self, r, c):
            result = super().evaluate_conditions(r, c)
            return np.c_[2 * result, result] if c.n_conditions == 1 else result[:1]

    ev = BadBlock(g.GaussianKernel())
    data = _two_observations()
    solver = g.GreKCollocator(
        ev, g.BetaGreedyPointSelectionRule(0.0), 2, g.KeepLastModelSelectionRule()
    )
    with pytest.raises(ValueError, match="shape"):
        if operation == "column":
            ev.assemble_column(data, 0)
        elif operation == "matrix":
            ev.assemble_matrix(data, data)
        elif operation == "product":
            ev.eval_prod(data, data, [1.0, 2.0])
        else:
            solver.fit(data)
    assert not solver.is_fitted_


@pytest.mark.parametrize("size", [2, 3])
def test_generalized_basis_checks_gram_and_query_before_recursion(size):
    class BadMatrix(g.GeneralizedKernelEvaluator):
        def assemble_matrix(self, r, c):
            gram = super().assemble_matrix(r, c)
            return gram[:1, :1] if r.n_conditions == size else gram

    ev = BadMatrix(g.GaussianKernel())
    with pytest.raises(ValueError, match="shape"):
        basis = g.NewtonBasis.from_generalized_kernel(ev, _two_observations())
        basis.eval([[0.3], [0.6], [0.9]])
