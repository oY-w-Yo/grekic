"""D. Formula priority, original expressions and external observations."""

import itertools

import numpy as np
import pytest

from grekic import (
    AnalyticDifferentiableFunction,
    BetaGreedyPointSelectionRule,
    CollocationData,
    FunctionalConditions,
    FunctionalPairRegistry,
    FunctionalTerm,
    GaussianKernel,
    GreKCollocator,
    KeepLastModelSelectionRule,
    Kernel,
    LinearCombinationFunctional,
    Matern32Kernel,
    Matern52Kernel,
    Matern72Kernel,
    MultiplicativelyWeightedKernel,
    create_default_functional_pair_registry,
)
from grekic import DirectionalDerivativeFunctional as Direction
from grekic import GeneralizedKernelEvaluator as Evaluator
from grekic import LaplacianFunctional as Laplacian
from grekic import PartialDerivativeFunctional as Partial
from grekic import ValueFunctional as Value
from grekic.kernel import ObservationGroup

from ..kernels import FeatureKernel
from .paths import check_gram_paths


@pytest.mark.parametrize("order", [2**62, 2**63, 2**70])
def test_total_derivative_order_checked_before_registration_even_beyond_int64(order):
    def forbidden(*args):
        pytest.fail("An inadmissible Matérn pair reached the registered callback")

    pairs = FunctionalPairRegistry()
    with pytest.warns(UserWarning):
        pairs.register(Partial, Partial, forbidden)
    engine = Evaluator(Matern32Kernel(), pairs)
    x = np.ones((1, 1))
    op = Partial((order,))
    with pytest.raises(ValueError, match=f"total order {2 * order}"):
        engine.evaluate(op, x, op, x)
    with pytest.raises(ValueError, match=f"total order {2 * order}"):
        engine.diagonal(op, x)


@pytest.mark.parametrize("missing", [(1, 0), (0, 1)])
def test_expansion_can_stop_at_missing_term_but_must_propagate_visited_errors(missing):
    seen = []

    def direction(kernel, row, x, col, y):
        if isinstance(kernel, MultiplicativelyWeightedKernel):
            raise NotImplementedError
        return row.directions @ y.T

    def partial(kernel, row, x, col, y):
        seen.append(row.multi_index)
        if row.multi_index == missing:
            raise NotImplementedError
        raise ArithmeticError("visited")

    weight = AnalyticDifferentiableFunction(
        dimension=2,
        derivatives={
            (0, 0): lambda x: np.ones(len(x)),
            (1, 0): lambda x: np.zeros(len(x)),
            (0, 1): lambda x: np.zeros(len(x)),
        },
    )
    registry = FunctionalPairRegistry()
    with pytest.warns(UserWarning):
        registry.register(Direction, Value, direction)
        registry.register(Partial, Value, partial)
    kernel = MultiplicativelyWeightedKernel(base_kernel=FeatureKernel(), weight=weight)
    engine = Evaluator(kernel, registry)
    x = np.ones((1, 2))
    try:
        value = engine.evaluate(Direction(x), x, Value(), x)
    except ArithmeticError as exc:
        assert str(exc) == "visited" and seen[-1] != missing
    else:
        assert seen and all(index == missing for index in seen)
        np.testing.assert_array_equal(value, [[2.0]])


def combine(*terms):
    return LinearCombinationFunctional(tuple(FunctionalTerm(c, f) for c, f in terms))


def fit_one_term(ev, x, f, targets, **kwargs):
    data = CollocationData((FunctionalConditions("obs", x, targets, f),))
    return GreKCollocator(
        ev,
        BetaGreedyPointSelectionRule(1),
        1,
        KeepLastModelSelectionRule(),
        retain_fit_state=True,
        **kwargs,
    ).fit(data)


class TwiceValue(Value):
    """External observation. Its only known property is the registered pair."""


def test_after_fit_registration_sees_original_terms_before_and_after_save(tmp_path):
    # L = Δ - ∂11 = ∂22 at the origin. B(L,L) = 12 and B(I,L) = -2.
    x = np.zeros((1, 2))
    f = combine((1, Laplacian()), (lambda points: -np.ones(len(points)), Partial((2, 0))))
    live = fit_one_term(Evaluator(GaussianKernel()), x, f, [12.0])
    history = live.history_.records_to_dicts()
    live.save(tmp_path / "default")
    with pytest.warns(RuntimeWarning, match="slow"):
        live.save(tmp_path / "full", mode="full")

    calls = []

    def twice(k, a, u, b, v):
        if type(b) is Laplacian:
            calls.append(Laplacian)
            return 2 * k.laplacian_wrt_second(u, v)
        calls.append(b.multi_index)
        if b.multi_index != (2, 0):
            raise NotImplementedError("Only the original ∂11 is available.")
        return 2 * k.partial_derivative(u, v, (0, 0), b.multi_index)

    for model in (
        live,
        GreKCollocator.load(tmp_path / "default"),
        GreKCollocator.load(tmp_path / "full"),
    ):
        reg = model.generalized_kernel_evaluator.pair_registry
        reg.register(TwiceValue, Laplacian, twice)
        with pytest.raises(NotImplementedError, match="PartialDerivativeFunctional"):
            model.evaluate(TwiceValue(), x)
        np.testing.assert_allclose(model.predict(x), -2)
        reg.register(TwiceValue, Partial, twice)
        calls.clear()
        np.testing.assert_allclose(model.evaluate(TwiceValue(), x), -4)
        assert calls == [Laplacian, (2, 0)]
        np.testing.assert_allclose(model.predict(x), -2)
        np.testing.assert_array_equal(model.selected_condition_indices_, [0])
        np.testing.assert_allclose(model.kernel_expansion_.coefficients, [1])
        if hasattr(model, "history_"):
            assert model.history_.records_to_dicts() == history


@pytest.mark.parametrize("kernel,m", [(GaussianKernel(), 2.0), (Matern32Kernel(), 1.0)])
@pytest.mark.parametrize("mode", ["raw", "normalize_conditions", "normalize_selection_only"])
def test_external_neighbor_preserves_reduced_gram_and_solution(kernel, m, mode):
    x = np.array([[0.0], [8.0]])
    f = combine(
        ([0.0, 0.5], TwiceValue()),
        ([3.0, 0.0], Value()),
        ([m, 0.0], Laplacian()),
        ([-m, 0.0], Partial((2,))),
    )
    registry = create_default_functional_pair_registry()

    def pair(k, a, u, b, v):
        scale = (2 if type(a) is TwiceValue else 1) * (2 if type(b) is TwiceValue else 1)
        if type(a) in (Laplacian, Partial):
            return scale * k.laplacian_wrt_first(u, v)
        if type(b) in (Laplacian, Partial):
            return scale * k.laplacian_wrt_second(u, v)
        return scale * k.eval(u, v)

    for a, b in [(Value, TwiceValue), (TwiceValue, Value), (TwiceValue, TwiceValue)]:
        registry.register(a, b, pair)
    e = Evaluator(kernel, registry)
    cross = 3 * (np.exp(-64) if type(kernel) is GaussianKernel else 9 * np.exp(-8))
    gram = np.array([[9.0, cross], [cross, 1.0]])
    data = ObservationGroup(f, x)
    np.testing.assert_array_equal(e.assemble_diagonal(data), gram.diagonal())
    with pytest.raises(NotImplementedError):
        e.assemble_matrix(data, data)
    for op in (Laplacian, Partial):
        registry.register(op, TwiceValue, pair)
        registry.register(TwiceValue, op, pair)
    check_gram_paths(e, f, x, gram)
    check_gram_paths(e, f.restrict([1, 0]), x[::-1], gram[::-1, ::-1])
    opts = {} if mode == "raw" else {mode: True}
    model = fit_one_term(e, x, f, [3.0, 0.0], **opts)
    np.testing.assert_allclose(model.kernel_expansion_.coefficients, [1 / 3], rtol=2e-14)
    assert abs(3 - 3 * model.predict(x[:1]).item()) < 2e-14


def test_all_external_pairs_cannot_hide_a_false_accuracy_stop():
    # Provide every pairing, even those eliminated in one dimension. A separate
    # value query must confirm the residual reported by the greedy process.
    registry = create_default_functional_pair_registry()

    def pair(k, a, u, b, v):
        h = u - v.T
        out = np.exp(-h * h)
        if type(a) in (Laplacian, Partial) or type(b) in (Laplacian, Partial):
            out *= 4 * h * h - 2
        return out * (2 if type(a) is TwiceValue else 1) * (2 if type(b) is TwiceValue else 1)

    for t in (Laplacian, Partial, Value):
        registry.register(t, TwiceValue, pair)
        registry.register(TwiceValue, t, pair)
    registry.register(TwiceValue, TwiceValue, pair)
    points = np.array([[0.0], [8.0]])
    m = 2.0**26
    f = combine(
        ([0.0, 0.5], TwiceValue()),
        ([3.0, 0.0], Value()),
        ([m, 0.0], Laplacian()),
        ([-m, 0.0], Partial((2,))),
    )
    e = Evaluator(GaussianKernel(), registry)
    # Exact cross term 3 exp(-64). The two separately evaluated external
    # contributions lose bits before cancellation, even with correct formulas.
    cross = 3 * np.exp(-64.0)
    term = m * (np.exp(-64.0) * (4 * 64 - 2))
    rounded = (cross + term) - term
    check_gram_paths(e, f, points, np.array([[9.0, rounded], [rounded, 1.0]]))
    data = CollocationData((FunctionalConditions("obs", points, [3.0, 0.0], f),))
    model = GreKCollocator(
        e, BetaGreedyPointSelectionRule(1), 2, retain_fit_state=True, residual_max_tol=1e-6
    ).fit(data)
    assert model.stop_reason_ == "accuracy_reached"
    assert model.retained_iteration_ == 1
    assert model.kernel_expansion_.coefficients.item() == pytest.approx(1 / 3, rel=2.0e-14)
    assert abs(3 - 3 * model.predict(points[:1]).item()) < 2.0e-14


@pytest.mark.parametrize("diag", [True, False])
def test_manual_registration_keeps_original_terms(diag):
    x = np.zeros((1, 1))
    v, lap, p = Value(), Laplacian(), Partial((2,))
    r = FunctionalPairRegistry()
    defaults = create_default_functional_pair_registry()
    seen = []

    def traced(k, a, u, b, v):
        seen.append((type(a), type(b)))
        return defaults.resolve(a, b)(k, a, u, b, v)

    for a, b in itertools.product((v, lap, p, Direction([[1.0]])), repeat=2):
        with pytest.warns(UserWarning, match="A custom formula for built-in observations"):
            r.register(
                type(a),
                type(b),
                traced if diag else defaults.resolve(a, b),
                diagonal_evaluator=defaults.resolve_diagonal(a, b) if diag else None,
            )
    f = combine((3, v), (2, lap), (-2, p))
    ev = Evaluator(GaussianKernel(), r)
    np.testing.assert_array_equal(ev.evaluate(f, x, f, x), [[9.0]])
    if diag:
        assert seen == list(itertools.product((Value, Laplacian, Partial), repeat=2))
    check_gram_paths(ev, f, x, np.array([[9.0]]))
    model = fit_one_term(ev, x, f, [3.0])
    assert abs(3 - 3 * model.predict(x).item()) < 2e-14
    # Even manually registering the same functions requires the fourth
    # derivative. Only the factory table can cancel the two second derivatives.
    matern = Matern32Kernel()
    check_gram_paths(Evaluator(matern), f, x, np.array([[9.0]]))
    with pytest.raises(NotImplementedError, match="total order 4"):
        Evaluator(matern, r).evaluate(f, x, f, x)
    m = 2.0**26
    large = combine((3, v), (m, lap), (-m, p))
    check_gram_paths(Evaluator(GaussianKernel()), large, x, np.array([[9.0]]))


@pytest.mark.parametrize("entries", [(), (Laplacian,), (Partial,), (Laplacian, Partial)])
def test_registered_laplacian_precedes_partial_fallback(entries):
    x = np.zeros((1, 2))
    reg = FunctionalPairRegistry()
    trace = []

    def cb(k, a, x, b, y):
        trace.append(a.multi_index if type(a) is Partial else Laplacian)
        if type(a) is Laplacian:
            return k.laplacian_wrt_first(x, y)
        return k.partial_derivative(x, y, a.multi_index, (0, 0))

    for cls in entries:
        with pytest.warns(UserWarning, match="A custom formula for built-in observations"):
            reg.register(cls, Value, cb)
    ev = Evaluator(GaussianKernel(), reg)
    f = combine((1, Partial((2, 0))), (1, Partial((0, 2))))
    assert reg.supports(Partial((2, 0)), Value()) == (Partial in entries)
    if Partial in entries:
        np.testing.assert_array_equal(ev.evaluate(f, x, Value(), x), [[-4.0]])
        assert trace == [(2, 0), (0, 2)]
    else:
        with pytest.raises(NotImplementedError):
            ev.evaluate(f, x, Value(), x)
    trace.clear()
    if entries:
        np.testing.assert_array_equal(ev.evaluate(Laplacian(), x, Value(), x), [[-4.0]])
        if Laplacian in entries:
            assert trace == [Laplacian]
        else:
            assert sorted(trace) == [(0, 2), (2, 0)]
    else:
        with pytest.raises(NotImplementedError):
            ev.evaluate(Laplacian(), x, Value(), x)
    with pytest.raises(NotImplementedError):
        ev.evaluate(Value(), x, f, x)


def test_only_explicit_terms_can_mix_direct_and_expanded_pairs():
    # At zero the Gaussian fourth derivatives are 12 on the same axis,
    # 4 across axes. Supply A × Δ and only the B row of individual terms.
    x = np.zeros((1, 2))
    a, b = Partial((2, 0)), Partial((0, 2))
    lap = Laplacian()
    explicit = combine((1, a), (1, b))
    calls = []

    def pair(k, left, u, right, v):
        calls.append((left, right))
        if left == a and right == lap:
            return np.array([[16.0]])
        if left == b and right in (a, b):
            return np.array([[12.0 if right == b else 4.0]])
        raise NotImplementedError("unavailable pair")

    registry = FunctionalPairRegistry()
    for column in (Laplacian, Partial):
        with pytest.warns(UserWarning):
            registry.register(Partial, column, pair)
    ev = Evaluator(GaussianKernel(), registry)
    np.testing.assert_array_equal(ev.evaluate(explicit, x, lap, x), [[32.0]])
    assert calls[:2] == [(a, lap), (b, lap)]
    assert len(calls) == 4 and (b, a) in calls and (b, b) in calls
    for left, right in ((lap, lap), (lap, explicit), (explicit, explicit)):
        calls.clear()
        with pytest.raises(NotImplementedError):
            ev.evaluate(left, x, right, x)
        assert (a, lap) not in calls


class Hybrid(Kernel):
    name = "hybrid"

    def get_params(self):
        return {}

    def to_dict(self):
        return {"name": self.name}

    def features(self, x, n):
        t = x[:, 0]
        u = np.ones_like(t)
        z = np.zeros_like(t)
        return np.column_stack(((u, t, t * t), (z, u, 2 * t), (z, z, 2 * u))[n])

    def eval(self, x, y):
        return self.features(x, 0) @ self.features(y, 0).T

    def diagonal(self, x):
        return np.sum(self.features(x, 0) ** 2, axis=1)

    def partial_derivative(self, x, y, alpha, beta):
        if sum(alpha + beta) > 3:
            raise NotImplementedError("mixed fourth partial unavailable")
        return self.features(x, alpha[0]) @ self.features(y, beta[0]).T

    def bilaplacian(self, x, y):
        return np.full((len(x), len(y)), 4.0)


@pytest.mark.parametrize("first", [Partial((1,)), Direction([[1.0]])])
def test_mixed_partials_and_named_laplacian_determine_solution(first):
    x = np.zeros((1, 1))
    op = combine((1, first), (1, Laplacian()))
    ev = Evaluator(Hybrid())
    check_gram_paths(ev, op, x, np.array([[5.0]]))
    model = fit_one_term(ev, x, op, [5.0])
    np.testing.assert_allclose(model.predict([[1.0], [-1.0]]), [3.0, 1.0], rtol=1e-14)


class Sparse(Kernel):
    name = "sparse"

    def get_params(self):
        return {}

    def to_dict(self):
        return {"name": self.name}

    def eval(self, x, y):
        return 1 + np.outer(x.prod(axis=1), y.prod(axis=1))

    def diagonal(self, x):
        return 1 + x.prod(axis=1) ** 2

    def partial_derivative(self, x, y, alpha, beta):
        if alpha == beta == (1,) * x.shape[1]:
            return np.ones((len(x), len(y)))
        return super().partial_derivative(x, y, alpha, beta)


class ProductPartials(Sparse):
    """Derivatives of 1 + x1 x2 y1 y2 needed by the original weighted terms."""

    def partial_derivative(self, x, y, alpha, beta):
        def feature(points, index):
            if index == (0, 0):
                return np.prod(points, axis=1)
            if index == (0, 1):
                return points[:, 0]
            if index == (1, 1):
                return np.ones(len(points))
            raise NotImplementedError(index)

        if not any(alpha + beta):
            return self.eval(x, y)
        return np.outer(feature(x, alpha), feature(y, beta))


@pytest.mark.parametrize("kind", ["direct", "partial", "direction", "combination", "mixed"])
def test_weighted_observations_only_require_surviving_partials(kind):
    one = lambda x: np.ones(len(x))
    zero = lambda x: np.zeros(len(x))
    f = Partial((1,))
    jet = {(0,): one, (1,): zero}
    if kind == "direction":
        f = Direction([[1.0]])
    elif kind == "combination":
        f = combine((1, f))
    elif kind == "mixed":
        f = combine((1, Partial((1, 1))), (-1, Partial((0, 1))))
        jet = {(0, 0): lambda x: 1 + x[:, 0], (1, 0): one, (0, 1): zero, (1, 1): zero}
    d = 2 if kind == "mixed" else 1
    w = AnalyticDifferentiableFunction(dimension=d, derivatives=jet)
    k = MultiplicativelyWeightedKernel(base_kernel=Sparse(), weight=w)
    ev = Evaluator(k)
    x = np.zeros((1, d))
    if kind == "direct":
        np.testing.assert_array_equal(k.partial_derivative(x, x, (1,), (1,)), [[1.0]])
        return
    if kind == "mixed":
        # T_w ∂12 contains ∂2, even though the next original term subtracts it.
        with pytest.raises(NotImplementedError):
            ev.evaluate(f, x, f, x)
        ev = Evaluator(MultiplicativelyWeightedKernel(base_kernel=ProductPartials(), weight=w))
    check_gram_paths(ev, f, x, np.ones((1, 1)))
    np.testing.assert_allclose(fit_one_term(ev, x, f, [1.0]).evaluate(f, x), [1.0])


def test_weight_zero_changes_required_formulas_but_not_training_smoothness():
    # w(x)=x gives (wu)'''(0)=3u''(0). For Matérn 7/2, K''''(0)=1/5.
    weight = AnalyticDifferentiableFunction(
        dimension=1,
        derivatives={
            (0,): lambda x: x[:, 0],
            (1,): lambda x: np.ones(len(x)),
            (2,): lambda x: np.zeros(len(x)),
            (3,): lambda x: np.zeros(len(x)),
        },
    )
    x, f = np.zeros((1, 1)), Partial((3,))
    ev = Evaluator(MultiplicativelyWeightedKernel(base_kernel=Matern72Kernel(), weight=weight))
    np.testing.assert_allclose(ev.diagonal(f, x), [9 / 5])
    model = fit_one_term(ev, x, f, [9 / 5])
    np.testing.assert_allclose(model.kernel_expansion_.coefficients, [1.0])
    with pytest.raises(NotImplementedError):
        fit_one_term(ev, x + 1, f, [1.0])
    rough = Evaluator(MultiplicativelyWeightedKernel(base_kernel=Matern52Kernel(), weight=weight))
    with pytest.raises(ValueError, match="order 3"):
        fit_one_term(rough, x, f, [1.0])


def test_laplacian_minus_a_can_be_evaluated_without_b():
    class Quadratic(Sparse):
        def eval(self, x, y):
            return 1 + (x * x) @ (y * y).T

        def diagonal(self, x):
            return 1 + np.sum(x**4, axis=1)

        def laplacian_wrt_first(self, x, y):
            return np.broadcast_to(2 * np.sum(y * y, axis=1), (len(x), len(y)))

        def partial_derivative(self, x, y, alpha, beta):
            if alpha == (2, 0) and beta == (0, 0):
                return np.broadcast_to(2 * y[:, 0] ** 2, (len(x), len(y)))
            return Kernel.partial_derivative(self, x, y, alpha, beta)

    class Complete(Quadratic):
        def partial_derivative(self, x, y, alpha, beta):
            if alpha == (0, 2) and beta == (0, 0):
                return np.broadcast_to(2 * y[:, 1] ** 2, (len(x), len(y)))
            return super().partial_derivative(x, y, alpha, beta)

    x, y = np.zeros((1, 2)), np.ones((1, 2))
    b = Partial((0, 2))
    f = combine((1, Laplacian()), (-1, Partial((2, 0))))
    sparse, complete = Evaluator(Quadratic()), Evaluator(Complete())
    np.testing.assert_array_equal(sparse.evaluate(Laplacian(), x, Value(), y), [[4.0]])
    np.testing.assert_array_equal(complete.evaluate(Laplacian(), x, Partial((0, 0)), y), [[4.0]])
    for expr, expected in ((f, 2), (combine((3, Value()), (1, f)), 5)):
        np.testing.assert_array_equal(sparse.evaluate(expr, x, Value(), y), [[expected]])
        np.testing.assert_array_equal(complete.evaluate(expr, x, Value(), y), [[expected]])
    for expr in (b, combine((1, f), (1, b), (-1, b))):
        with pytest.raises(NotImplementedError):
            sparse.evaluate(expr, x, Value(), y)
        np.testing.assert_array_equal(complete.evaluate(expr, x, Value(), y), [[2]])


@pytest.mark.parametrize("bad", ["value", "shape", "nan", "runtime", "missing"])
def test_fallback_only_for_missing_formula(bad):
    reg = FunctionalPairRegistry()

    def callback(k, a, x, b, y):
        if bad == "missing":
            raise NotImplementedError("no named formula at this site")
        if bad == "value":
            raise ValueError("invalid input")
        if bad == "runtime":
            raise RuntimeError("bug")
        if bad == "nan":
            return np.array([[np.nan]])
        return np.zeros((2, 2))

    with pytest.warns(UserWarning, match="A custom formula for built-in observations"):
        reg.register(Laplacian, Value, callback)
    with pytest.warns(UserWarning, match="A custom formula for built-in observations"):
        reg.register(
            Partial,
            Value,
            lambda k, a, x, b, y: k.partial_derivative(x, y, a.multi_index, (0, 0)),
        )
    ev = Evaluator(GaussianKernel(), reg)
    x = np.zeros((1, 2))
    if bad == "missing":
        np.testing.assert_array_equal(ev.evaluate(Laplacian(), x, Value(), x), [[-4.0]])
    else:
        with pytest.raises(RuntimeError if bad == "runtime" else ValueError):
            ev.evaluate(Laplacian(), x, Value(), x)


def test_trace_rows_and_single_weight_application():
    x = np.zeros((3, 2))
    f = combine(([0.0, 1.0, 0.0], Partial((2, 0))), ([0.0, 1.0, 1.0], Partial((0, 2))))
    w = AnalyticDifferentiableFunction(
        dimension=2, derivatives={(0, 0): lambda x: np.full(len(x), 3.0)}
    )
    kernel = MultiplicativelyWeightedKernel(base_kernel=GaussianKernel(), weight=w)
    reg = FunctionalPairRegistry()
    trace = []

    def pair(k, a, u, b, v):
        assert k is kernel
        trace.append((getattr(a, "multi_index", None), len(u)))
        if type(a) is Laplacian:
            return 9 * k.base_kernel.laplacian_wrt_first(u, v)
        return 9 * k.base_kernel.partial_derivative(u, v, a.multi_index, (0, 0))

    with pytest.warns(UserWarning, match="A custom formula for built-in observations"):
        reg.register(Laplacian, Value, pair)
    with pytest.warns(UserWarning, match="A custom formula for built-in observations"):
        reg.register(Partial, Value, pair)
    ev = Evaluator(kernel, reg)
    actual = ev.evaluate(f, x, Value(), x[:1])
    np.testing.assert_array_equal(actual[:, 0], [0.0, -36.0, -18.0])
    assert trace == [((2, 0), 1), ((0, 2), 2)]


def test_smoothness_uses_nonzero_terms_and_kernel_scale():
    ev = Evaluator(Matern32Kernel())
    x = np.zeros((1, 1))
    term = combine(
        (1.0, Value()),
        (1.0, Laplacian()),
        (-1.0, Partial((2,))),
        (2.0**-54, Laplacian()),
    )
    with pytest.raises(ValueError, match="order 2"):
        ev.validate_observations(ObservationGroup(term, x))
    assert ev.kernel.max_observation_order == 1
    assert Matern32Kernel(gamma=0).max_observation_order == np.inf
    assert GaussianKernel().max_observation_order == np.inf
    assert Sparse().max_observation_order is None


def test_inactive_derivatives_on_either_side_do_not_force_higher_order():
    ev = Evaluator(Matern32Kernel())
    x = np.zeros((2, 1))
    first = combine(([1, 0], Laplacian()), ([0, 1], Value()))
    second = first.restrict([1, 0])
    np.testing.assert_allclose(ev.cross_diagonal(first, second, x), [-1.0, -1.0])
    with pytest.raises(ValueError, match="total order"):
        ev.evaluate(first, x, second, x)


def test_pure_value_in_derivative_block_uses_same_scaled_radius():
    x = np.array([[1.4e308, 1.4e308], [0.0, 0.0]])
    f = combine((1.0, Value()), ([0.0, 1.0], Partial((1, 0))))
    ev = Evaluator(Matern32Kernel(gamma=2.5e-308))
    r = np.hypot(*(x[0] * ev.kernel.gamma))
    with np.errstate(over="ignore", under="ignore"):
        for n in (1, 2):
            actual = ev.eval_prod(
                ObservationGroup(f, x), ObservationGroup(Value(), x[1:]), [1.0], row_chunk_size=n
            )
            np.testing.assert_allclose(actual, [(1 + r) * np.exp(-r), 1.0], rtol=2e-14)


@pytest.mark.parametrize("complete", [False, True])
@pytest.mark.parametrize("entry", ["single", "batch", "generalized"])
def test_weighted_hybrid_uses_specialized_pair_at_every_entry_point(complete, entry):
    calls = []
    request = ((2,), (2,))

    class TracedHybrid(Hybrid):
        def partial_derivative(self, x, y, alpha, beta):
            calls.append((alpha, beta))
            if complete and (alpha, beta) == request:
                return self.features(x, 2) @ self.features(y, 2).T
            return super().partial_derivative(x, y, alpha, beta)

        def bilaplacian(self, x, y):
            calls.append("bilaplacian")
            return super().bilaplacian(x, y)

    x = np.zeros((1, 1))
    w = AnalyticDifferentiableFunction(
        dimension=1,
        derivatives={
            (0,): lambda x: 1.0 + x[:, 0],
            (1,): lambda x: np.ones(len(x)),
            (2,): lambda x: np.zeros(len(x)),
        },
    )
    k = MultiplicativelyWeightedKernel(base_kernel=TracedHybrid(), weight=w)
    # ((1+x)(1,x,x²))''(0) = (0,2,2), so its squared norm is 8.
    np.testing.assert_array_equal(k.bilaplacian(x, x), [[8.0]])
    np.testing.assert_array_equal(k.diagonal_bilaplacian(x), [8.0])
    check_gram_paths(Evaluator(k), Laplacian(), x, np.array([[8.0]]))
    assert "bilaplacian" in calls
    calls.clear()

    def evaluate():
        if entry == "single":
            return k.partial_derivative(x, x, *request)
        if entry == "batch":
            (block,) = k.partial_derivatives(x, x, [request])
            return block
        return Evaluator(k).evaluate(Partial((2,)), x, Partial((2,)), x)

    if complete:
        np.testing.assert_array_equal(evaluate(), [[8.0]])
    else:
        with pytest.raises(NotImplementedError):
            evaluate()
    assert request in calls
    assert "bilaplacian" not in calls


@pytest.mark.parametrize("full", [True, False])
def test_custom_point_pair_keeps_weight_derivatives_of_each_term(full):
    class SparseProduct(Sparse):
        def partial_derivative(self, x, y, alpha, beta):
            if alpha == (1, 1) and beta == (0, 0):
                return np.broadcast_to(np.prod(y, axis=1), (len(x), len(y)))
            if beta == (1, 1) and alpha == (0, 0):
                return self.partial_derivative(y, x, beta, alpha).T
            return super().partial_derivative(x, y, alpha, beta)

    # At zero the weight converts I + ∂12 - ∂2 into I + ∂12. Applied to
    # (1,x1*x2), this gives (1,1). A spare ∂2 on the base is unavailable.
    x = np.zeros((1, 2))
    w = AnalyticDifferentiableFunction(
        dimension=2,
        derivatives={
            (0, 0): lambda x: 1 + x[:, 0],
            (1, 0): lambda x: np.ones(len(x)),
            (0, 1): lambda x: np.zeros(len(x)),
            (1, 1): lambda x: np.zeros(len(x)),
        },
    )
    k = MultiplicativelyWeightedKernel(base_kernel=SparseProduct(), weight=w)
    reg = FunctionalPairRegistry()
    defaults = create_default_functional_pair_registry()
    ops = [Value(), Partial((1, 1))]
    if full:
        ops.append(Direction([[1.0, 0.0]]))
    seen = []

    def pair(k, a, u, b, v):
        seen.append((len(u), len(v)))
        return k.eval(u, v)

    for a, b in itertools.product(ops, repeat=2):
        cb = pair if type(a) is type(b) is Value else defaults.resolve(a, b)
        with pytest.warns(UserWarning):
            reg.register(type(a), type(b), cb)
    f = combine((1.0, Value()), (1.0, Partial((1, 1))), (-1.0, Partial((0, 1))))
    with pytest.raises(NotImplementedError):
        Evaluator(k, reg).evaluate(f, x, f, x)
    seen.clear()
    complete = MultiplicativelyWeightedKernel(base_kernel=ProductPartials(), weight=w)
    check_gram_paths(Evaluator(complete, reg), f, x, np.array([[2.0]]))
    assert seen


@pytest.mark.parametrize("complete", [False, True])
@pytest.mark.parametrize("entry", ["single", "batch", "generalized"])
def test_weighted_mixed_partial_uses_direction_and_partial_together(complete, entry):
    calls = []
    first = ((0, 1), (0, 0))

    class MixedGaussian(Kernel):
        name = "mixed"

        def eval(self, x, y):
            return np.exp(-np.sum((x[:, None] - y) ** 2, axis=2))

        def diagonal(self, x):
            return np.ones(len(x))

        def get_params(self):
            return {}

        def to_dict(self):
            return {}

        def directional_derivative_wrt_first(self, x, y, directions_first):
            calls.append("direction")
            dot = np.sum((x[:, None] - y) * directions_first[:, None], axis=2)
            return -2 * dot * self.eval(x, y)

        def partial_derivative(self, x, y, alpha, beta):
            calls.append((alpha, beta))
            if complete and (alpha, beta) == first:
                return -2 * (x[:, None, 1] - y[:, 1]) * self.eval(x, y)
            if alpha == (1, 1) and beta == (0, 0):
                return 4 * np.prod(x[:, None] - y, axis=2) * self.eval(x, y)
            return super().partial_derivative(x, y, alpha, beta)

    weight = AnalyticDifferentiableFunction(
        dimension=2,
        derivatives={
            (0, 0): lambda x: 1 + x[:, 0],
            (1, 0): lambda x: np.ones(len(x)),
            (0, 1): lambda x: np.zeros(len(x)),
            (1, 1): lambda x: np.zeros(len(x)),
        },
    )
    x, y = np.zeros((1, 2)), np.ones((1, 2))
    base = MixedGaussian()
    k = MultiplicativelyWeightedKernel(base_kernel=base, weight=weight)
    # D12(w K w) = w(y) [w(x) D12 K + D2 K] at (0, 0), (1, 1).
    expected = [[12 * np.exp(-2)]]
    request = ((1, 1), (0, 0))

    def evaluate():
        if entry == "single":
            return k.partial_derivative(x, y, *request)
        if entry == "batch":
            (block,) = k.partial_derivatives(x, y, [request])
            return block
        return Evaluator(k).evaluate(Partial(request[0]), x, Value(), y)

    if complete:
        np.testing.assert_allclose(evaluate(), expected, rtol=2e-14)
        assert request in calls
    else:
        with pytest.raises(NotImplementedError):
            evaluate()
    assert first in calls
    assert "direction" not in calls


def test_reusing_default_partial_does_not_register_direction():
    class Linear(Sparse):
        def directional_derivative_wrt_first(self, x, y, directions_first):
            return directions_first @ y.T

    # In 1D K=1+xy. This kernel has the named derivative but no D_x partial.
    x = np.ones((1, 1))
    direction = Direction(x)
    kernel = Linear()
    np.testing.assert_array_equal(Evaluator(kernel).evaluate(direction, x, Value(), x), [[1.0]])
    defaults = create_default_functional_pair_registry()
    reg = FunctionalPairRegistry()
    with pytest.warns(UserWarning):
        reg.register(Partial, Value, defaults.resolve(Partial((1,)), Value()))
    with pytest.raises(NotImplementedError):
        Evaluator(kernel, reg).evaluate(direction, x, Value(), x)


def test_mixed_rows_only_require_their_original_active_pairs():
    # Phi(x) = x²/2 componentwise. The reduced rows act on Phi as e1 and e2.
    x = np.eye(2)
    gram = np.array([[1.0, 1.25], [1.25, 2.0]])
    a, b = Partial((2, 0)), Partial((0, 2))

    class Quad(Kernel):
        name = "quad"

        def get_params(self):
            return {}

        def to_dict(self):
            return {"name": self.name}

        def eval(self, x, y):
            return (x**2 / 2) @ gram @ (y**2 / 2).T

        def diagonal(self, x):
            return self.eval(x, x).diagonal()

    def features(op, points):
        if type(op) is Value:
            return points**2 / 2
        if type(op) is Laplacian:
            return np.ones_like(points)
        assert op in (a, b)
        return np.tile([op == a, op == b], (len(points), 1))

    def pair(k, left, u, right, v):
        if left == right == b and missing:
            raise NotImplementedError("B x B")
        return features(left, u) @ gram @ features(right, v).T

    reg = FunctionalPairRegistry()
    for left, right in itertools.product((Value, Partial, Laplacian), repeat=2):
        with pytest.warns(UserWarning):
            reg.register(left, right, pair)
    ev = Evaluator(Quad(), reg)
    m = 2.0
    f = combine(([m, 1], Laplacian()), ([1 - m, -1], a), ([-m, 0], b))
    data = CollocationData((FunctionalConditions("obs", x, [2, 1], f),))
    model = GreKCollocator(ev, BetaGreedyPointSelectionRule(0), 2, power_max_tol=0.01)

    missing = True
    # Only the first row contains an explicit B, so column one needs no B × B.
    np.testing.assert_array_equal(ev.assemble_column(data, 1), gram[:, 1])
    for request in (
        lambda: ev.evaluate(b, x[1:], b, x[1:]),
        lambda: ev.assemble_diagonal(data),
        lambda: ev.assemble_matrix(data, data),
        lambda: ev.assemble_column(data, 0),
        lambda: ev.eval_prod(data, data, [1, 1], row_chunk_size=1, column_chunk_size=1),
        lambda: model.fit(data),
    ):
        with pytest.raises(NotImplementedError, match="B x B"):
            request()

    assert not model.is_fitted_ and not hasattr(model, "history_")
    missing = False
    check_gram_paths(ev, f, x, gram)
    check_gram_paths(ev, f.restrict([1, 0]), x[::-1], gram[::-1, ::-1])
    model.fit(data)
    np.testing.assert_array_equal(model.selected_condition_indices_, [1, 0])
    np.testing.assert_allclose(model.predict(x), [1.0, 0.5], rtol=2e-14)

    # At 2**53 the exact first row still acts as e1. Compare its self-pair
    # separately with the floating-point sum in the specified input order.
    m = 2.0**53
    terms = [(m, Laplacian()), (1 - m, a), (-m, b)]
    large = combine(*terms)
    rounded = np.zeros((1, 1))
    for (c, left), (d, right) in itertools.product(terms, repeat=2):
        rounded += c * pair(None, left, x[:1], right, x[:1]) * d
    np.testing.assert_array_equal(ev.evaluate(large, x[:1], large, x[:1]), rounded)
    np.testing.assert_array_equal(ev.evaluate(a, x[:1], a, x[:1]), gram[:1, :1])


def test_weighted_partial_batch_skips_inactive_sites_of_a_radial_subclass():
    # At zero the weight derivative vanishes. No first derivative is needed there.
    active = []

    class Limited(GaussianKernel):
        def partial_derivative(self, x, y, alpha, beta):
            if (alpha == (1,) and np.any(x == 0)) or (beta == (1,) and np.any(y == 0)):
                raise NotImplementedError("first derivative at zero")
            if alpha == (1,) or beta == (1,):
                active.extend((x if alpha == (1,) else y)[:, 0])
            return super().partial_derivative(x, y, alpha, beta)

    weight = AnalyticDifferentiableFunction(
        dimension=1,
        derivatives={
            (0,): lambda x: 1 + x[:, 0] ** 2,
            (1,): lambda x: 2 * x[:, 0],
            (2,): lambda x: np.full(len(x), 2.0),
        },
    )
    k = MultiplicativelyWeightedKernel(base_kernel=Limited(), weight=weight)
    x = np.array([[0.0], [1.0]])
    # For y=0 differentiate (1+x²) exp(-x²) twice.
    expected = np.array([[0.0], [-2 / np.e]])
    for u, v, r, target in (
        (x, x[:1], ((2,), (0,)), expected),
        (x[:1], x, ((0,), (2,)), expected.T),
    ):
        active.clear()
        (batch,) = k.partial_derivatives(u, v, [r])
        assert set(active) == {1.0}
        obs = Evaluator(k).evaluate(Partial(r[0]), u, Partial(r[1]), v)
        for actual in (batch, k.partial_derivative(u, v, *r), obs):
            np.testing.assert_allclose(actual, target, atol=1e-15, rtol=2e-14)
    with pytest.raises(NotImplementedError, match="first derivative at zero"):
        k.partial_derivative(x, x[:1], (1,), (0,))
