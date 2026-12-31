"""D. Ordered pairs, signed derivatives, binding and custom observations."""

import numpy as np
import pytest
from numpy.polynomial import Polynomial

from grekic import GreKCollocator, NewtonBasis, point_selection_rule_from_config
from grekic.collocation import CollocationData, FunctionalConditions
from grekic.greedy import KeepLastModelSelectionRule
from grekic.greedy.process import PowerTooSmallError
from grekic.kernel import (
    AnalyticDifferentiableFunction,
    DerivativeUnavailableError,
    DirectionalDerivativeFunctional,
    FunctionalPairRegistry,
    FunctionalTerm,
    GaussianKernel,
    GeneralizedKernelEvaluator,
    Kernel,
    LaplacianFunctional,
    LinearCombinationFunctional,
    Matern32Kernel,
    Matern52Kernel,
    Matern72Kernel,
    Matern92Kernel,
    MultiplicativelyWeightedKernel,
    ObservationGroup,
    Observations,
    PartialDerivativeFunctional,
    RBFKernel,
    ValueFunctional,
    create_default_functional_pair_registry,
    robin_functional,
    second_order_elliptic_functional,
)


def _assert_close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-13)


def _gaussian_2d_derivative(z, alpha, beta):
    # Derivatives of exp(-z**2) in each dimension, through fourth order.
    h = [
        np.ones_like(z),
        -2 * z,
        4 * z**2 - 2,
        12 * z - 8 * z**3,
        16 * z**4 - 48 * z**2 + 12,
    ]
    i, j = np.add(alpha, beta)
    return (-1) ** sum(beta) * h[i][0] * h[j][1] * np.exp(-z @ z)


def _primitive_examples(directions):
    return [
        (ValueFunctional(), lambda i: [((0, 0), 1.0)]),
        (PartialDerivativeFunctional((1, 1)), lambda i: [((1, 1), 1.0)]),
        (LaplacianFunctional(), lambda i: [((2, 0), 1.0), ((0, 2), 1.0)]),
        (
            DirectionalDerivativeFunctional(directions),
            lambda i: [((1, 0), directions[i, 0]), ((0, 1), directions[i, 1])],
        ),
    ]


def test_all_directed_pairs_include_signed_mixed_derivatives_and_aligned_cross_terms():
    X = np.array([[0.0, 0.0], [1.0, -1.0], [0.125, 0.5]])
    Y = X[[1, 2]]
    directions = np.array([[1.0, -2.0], [0.0, 0.5], [2.0, 1.0]])
    G = GeneralizedKernelEvaluator(GaussianKernel(gamma=1.0))
    for f, left in _primitive_examples(directions):
        for g, right in _primitive_examples(-directions):
            ref = np.array(
                [
                    [
                        sum(
                            a * b * _gaussian_2d_derivative(x - y, alpha, beta)
                            for alpha, a in left(i)
                            for beta, b in right(j)
                        )
                        for j, y in enumerate(X)
                    ]
                    for i, x in enumerate(X)
                ]
            )
            g_sub = g.restrict([1, 2])
            _assert_close(G.evaluate(f, X, g_sub, Y), ref[:, 1:])
            _assert_close(G.evaluate(g_sub, Y, f, X), ref[:, 1:].T)
            _assert_close(G.cross_diagonal(f, g, X), np.diag(ref))


_PROFILES = {
    GaussianKernel: [1],
    Matern52Kernel: [1, 1, 1 / 3],
    Matern72Kernel: [1, 1, 2 / 5, 1 / 15],
    Matern92Kernel: [1, 1, 3 / 7, 2 / 21, 1 / 105],
}


def _reference_gram(family, gamma, weighted):
    """Apply 1D operators directly to derivatives of polynomial times exponential."""
    x = np.array([0.0, 0.25, 0.5, 1.0, 0.5, 0.0, 0.75])
    a = np.repeat([1.5, -0.5], [4, 3])
    b = np.array([2.0, -1.0, 0.5, 3.0, -1.0, 2.0, 1.5])
    c = np.repeat([-0.5, 0.0], [4, 3])
    if weighted:
        w, dw = x * (1 - x), 1 - 2 * x
        a, b, c = a * w + b * dw - 2 * c, b * w + 2 * c * dw, c * w
    diff = x[:, None] - x
    scale = np.sqrt(gamma) if family is GaussianKernel else gamma
    t = scale * np.abs(diff)
    p = Polynomial(_PROFILES[family])
    exponent = Polynomial([0, 0, -1] if family is GaussianKernel else [0, -1])
    q = []
    for order in range(5):
        parity = np.sign(diff) if order % 2 else 1
        q.append(scale**order * parity * p(t) * np.exp(exponent(t)))
        p = p.deriv() + p * exponent.deriv()
    return sum(
        (-1) ** j * u[:, None] * v * q[i + j]
        for i, u in enumerate((a, b, c))
        for j, v in enumerate((a, b, c))
    )


@pytest.mark.parametrize("family", _PROFILES)
@pytest.mark.parametrize("gamma", [0.0, 1.5])
@pytest.mark.parametrize("weighted", [False, True])
def test_ordered_nested_observations_against_product_rule(family, gamma, weighted):
    kernel = family(gamma=gamma)
    if weighted:
        w = AnalyticDifferentiableFunction(
            dimension=1,
            derivatives={
                (0,): lambda X: X[:, 0] * (1 - X[:, 0]),
                (1,): lambda X: 1 - 2 * X[:, 0],
                (2,): lambda X: np.full(len(X), -2.0),
            },
        )
        kernel = MultiplicativelyWeightedKernel(base_kernel=kernel, weight=w)
    G = GeneralizedKernelEvaluator(kernel)
    d = DirectionalDerivativeFunctional([[2.0], [-1.0], [0.5], [3.0]])
    inner = LinearCombinationFunctional(
        (
            FunctionalTerm(0.75, ValueFunctional()),
            FunctionalTerm(0.5, d),
        )
    )
    op = LinearCombinationFunctional(
        (
            FunctionalTerm(2.0, inner),
            FunctionalTerm(-0.5, LaplacianFunctional()),
        )
    )
    robin = robin_functional([[-1.0], [2.0], [1.5]], alpha=-0.5)
    obs = Observations(
        (
            ObservationGroup(op, [[0.0], [0.25], [0.5], [1.0]]),
            ObservationGroup(robin, [[0.5], [0.0], [0.75]]),
        )
    )
    ref = _reference_gram(family, gamma, weighted)
    _assert_close(G.assemble_matrix(obs, obs), ref)
    _assert_close(G.assemble_diagonal(obs), np.diag(ref))
    for i in range(len(ref)):
        _assert_close(G.assemble_column(obs, i), ref[:, i])
    perm, cols = [0, 4, 1, 5, 2, 6, 3], [6, 5, 1, 2]
    rows = obs.restrict(perm)
    v = np.array([0.5, -2.0, 0.25, 1.0])
    _assert_close(G.assemble_matrix(rows, rows), ref[np.ix_(perm, perm)])
    _assert_close(G.assemble_diagonal(rows), np.diag(ref)[perm])
    _assert_close(
        G.eval_prod(rows, obs.restrict(cols), v, row_chunk_size=2, column_chunk_size=1),
        ref[np.ix_(perm, cols)] @ v,
    )


def test_variable_coefficients_scale_each_axis_without_differentiating_coefficients():
    X = np.array([[-1.0], [0.5], [2.0]])
    x = X[:, 0]
    f = LinearCombinationFunctional(
        (
            FunctionalTerm(lambda X: 1 + X[:, 0], ValueFunctional()),
            FunctionalTerm(x, PartialDerivativeFunctional((1,))),
        )
    )
    # For L = (1+x)I + xD, L_x L_y exp(-(x-y)^2) has four signed terms.
    a, b, z = (1 + x)[:, None], x[:, None], x[:, None] - x
    ref = (a * a.T + 2 * z * (a * b.T - b * a.T) + (2 - 4 * z * z) * b * b.T) * np.exp(-z * z)
    G = GeneralizedKernelEvaluator(GaussianKernel(gamma=1.0))
    obs = ObservationGroup(f, X)
    _assert_close(G.assemble_matrix(obs, obs), ref)
    _assert_close(G.assemble_diagonal(obs), ref.diagonal())
    _assert_close(G.eval_prod(obs, obs, x, row_chunk_size=1, column_chunk_size=1), ref @ x)


@pytest.mark.parametrize("custom_diagonal", [False, True])
def test_registered_pairs_control_combinations_and_diagonals(custom_diagonal):
    X = np.array([[0.0], [0.5], [1.0]])
    reg = FunctionalPairRegistry()
    calls = []

    def pair(k, a, x, b, y):
        calls.append((len(x), len(y)))
        return 3 * k.eval(x, y)

    with pytest.warns(UserWarning, match="A custom formula for built-in observations"):
        reg.register(
            ValueFunctional,
            ValueFunctional,
            pair,
            diagonal_evaluator=(lambda k, a, b, x: 3 * k.diagonal(x)) if custom_diagonal else None,
        )
    kernel = GaussianKernel(gamma=1.0)
    G = GeneralizedKernelEvaluator(kernel, reg)
    coeff = np.array([3.0, 1.0, -2.0])
    op = LinearCombinationFunctional((FunctionalTerm(coeff, ValueFunctional()),))
    ref = 3 * coeff[:, None] * kernel.eval(X, X) * coeff
    _assert_close(G.evaluate(op, X, op, X), ref)
    _assert_close(G.diagonal(op, X), np.diag(ref))
    assert calls == [(3, 3)] + ([] if custom_diagonal else [(1, 1)] * 3)
    with pytest.raises(NotImplementedError, match="registered"):
        G.evaluate(op, X, LaplacianFunctional(), X)


class _Params:
    def get_params(self):
        return {"kernel_type": self.name}

    def to_dict(self):
        return self.get_params()


class _RankOneKernel(_Params, Kernel):
    name = "rank_one"

    def eval(self, X, Y):
        return X**2 @ (Y**2).T

    def diagonal(self, X):
        return X[:, 0] ** 4

    def partial_derivative(self, X, Y, alpha, beta):
        return [X**2, 2 * X, 2 * np.ones_like(X)][alpha[0]] @ [
            Y**2,
            2 * Y,
            2 * np.ones_like(Y),
        ][beta[0]].T


def test_new_kernel_needs_only_mixed_partials_for_generic_derivative_pairs():
    X = np.array([[0.0], [0.5], [1.0]])
    G = GeneralizedKernelEvaluator(_RankOneKernel())
    d = DirectionalDerivativeFunctional([[2.0], [-1.0], [0.5]])
    lap = LaplacianFunctional()
    _assert_close(G.evaluate(lap, X, d, X), np.tile([0.0, -2.0, 2.0], (3, 1)))
    _assert_close(G.cross_diagonal(lap, d, X), [0.0, -2.0, 2.0])


class _ProfileOnly(_Params, RBFKernel):
    name = "profile_only"

    def evaluate_distances(self, r):
        return np.exp(-r * r)


def test_generalized_evaluation_never_silently_switches_to_finite_differences():
    X = np.array([[0.0], [1.0]])
    G = GeneralizedKernelEvaluator(_ProfileOnly())
    with pytest.raises(NotImplementedError, match="_ProfileOnly"):
        G.evaluate(LaplacianFunctional(), X, ValueFunctional(), X)
    reg = FunctionalPairRegistry()
    with pytest.warns(UserWarning, match="A custom formula for built-in observations"):
        reg.register(
            ValueFunctional,
            LaplacianFunctional,
            lambda k, a, x, b, y: (4 * (x - y.T) ** 2 - 2) * k.eval(x, y),
        )
    G = GeneralizedKernelEvaluator(_ProfileOnly(), reg)
    G.validate_observations(ObservationGroup(LaplacianFunctional(), X))
    _assert_close(G.cross_diagonal(ValueFunctional(), LaplacianFunctional(), X), [-2.0, -2.0])


def test_radial_laplacian_guard_preserves_registered_hessian_entries():
    class CoordinateKernel(_Params, RBFKernel):
        name = "coordinate"

        def evaluate_distances(self, r):
            return np.exp(-0.5 * r**2)

        def partial_derivative(self, X, Y, alpha, beta):
            return GaussianKernel(gamma=0.5).partial_derivative(X, Y, alpha, beta)

    class WithFactors(CoordinateKernel):
        def _radial_derivatives(self, r_sq, *, max_order):
            k = np.exp(-0.5 * r_sq)
            return (k, -k, k)[: max_order + 1]

    # H = (hhᵀ - I) K. At h = 0 the entries are -1 and 0, the trace is -2.
    x = np.array([[0.0, 0.0], [1.0, 1.0]])
    v, lap = ValueFunctional(), LaplacianFunctional()
    pure, mixed = PartialDerivativeFunctional((2, 0)), PartialDerivativeFunctional((1, 1))
    defaults = create_default_functional_pair_registry()
    manual = FunctionalPairRegistry()
    for a, b in ((pure, v), (v, pure), (lap, v), (v, lap)):
        with pytest.warns(UserWarning):
            manual.register(type(a), type(b), defaults.resolve(a, b))
    expected = ((pure, -np.eye(2)), (mixed, (1 - np.eye(2)) / np.e), (lap, -2 * np.eye(2)))
    for kernel in (WithFactors(), CoordinateKernel()):
        for registry in (manual, defaults):
            ev = GeneralizedKernelEvaluator(kernel, registry)
            for f, ref in expected:
                for a, b in ((f, v), (v, f)):
                    _assert_close(ev.evaluate(a, x, b, x), ref)
                    _assert_close(ev.cross_diagonal(a, b, x), ref.diagonal())


def test_missing_weight_derivative_reports_the_actual_multi_index():
    w = AnalyticDifferentiableFunction(dimension=1, derivatives={(0,): lambda X: X[:, 0]})
    G = GeneralizedKernelEvaluator(
        MultiplicativelyWeightedKernel(base_kernel=GaussianKernel(gamma=1.0), weight=w)
    )
    with pytest.raises(DerivativeUnavailableError, match=r"\(1,\)"):
        G.diagonal(PartialDerivativeFunctional((1,)), [[0.0], [1.0]])


def test_weighted_rectangles_skip_inactive_rows_and_columns():
    def weight(points):
        x = points[:, 0]
        assert not np.isin(x, [1, 4]).any()
        return 1 + x

    w = AnalyticDifferentiableFunction(dimension=1, derivatives={(0,): weight})
    ev = GeneralizedKernelEvaluator(
        MultiplicativelyWeightedKernel(base_kernel=GaussianKernel(), weight=w)
    )

    def group(x, c):
        f = LinearCombinationFunctional((FunctionalTerm(c, ValueFunctional()),))
        return ObservationGroup(f, x)

    rows = group([[0.0], [1.0], [2.0]], [1, 0, 2])
    cols = group([[3.0], [4.0]], [1, 0])
    ref = np.array([[4 * np.exp(-9), 0], [0, 0], [24 / np.e, 0]])
    _assert_close(ev.assemble_matrix(rows, cols), ref)
    _assert_close(ev.assemble_column(rows, 0), [1, 0, 6 * np.exp(-4)])
    _assert_close(ev.assemble_diagonal(rows), [1, 0, 36])
    for size in (1, 3):
        result = ev.eval_prod(rows, cols, [2, -1], row_chunk_size=size, column_chunk_size=size)
        _assert_close(result, ref @ [2, -1])


class _TwiceValue(ValueFunctional):
    name = "twice_value"


def test_interleaved_repeated_rows_only_request_active_directed_pairs():
    mixed = LinearCombinationFunctional(
        (FunctionalTerm([1, 0, 2], ValueFunctional()), FunctionalTerm([0, -1, 0], _TwiceValue()))
    )
    obs = Observations(
        (
            ObservationGroup(mixed, [[0.0], [1.0], [2.0]]),
            ObservationGroup(ValueFunctional(), [[3.0]]),
        ),
        positions=([2, 0, 3], [1]),
    ).restrict([2, 0, 2, 1, 3])
    x = np.array([0, 1, 0, 3, 2])
    c = np.array([1, -2, 1, 1, 2])
    ref = np.outer(c, c) * np.exp(-((x[:, None] - x) ** 2))
    calls = []

    def pair(k, a, left, b, right):
        calls.extend((i, j) for i in left[:, 0] for j in right[:, 0])
        factor = 4 if type(a) is type(b) else 2
        return factor * k.eval(left, right)

    reg = create_default_functional_pair_registry()
    reg.register(_TwiceValue, _TwiceValue, pair)
    reg.register(_TwiceValue, ValueFunctional, pair)
    ev = GeneralizedKernelEvaluator(GaussianKernel(), reg)
    _assert_close(ev.assemble_diagonal(obs), ref.diagonal())
    _assert_close(ev.assemble_column(obs, 0), ref[:, 0])
    assert calls == [(1, 1), (1, 0)]
    with pytest.raises(NotImplementedError, match="ValueFunctional.*_TwiceValue"):
        ev.assemble_column(obs, 1)
    reg.register(ValueFunctional, _TwiceValue, pair)
    _assert_close(ev.assemble_matrix(obs, obs), ref)
    v = [1, 3, -2, 0, 4]
    _assert_close(ev.eval_prod(obs, obs, v, row_chunk_size=2, column_chunk_size=1), ref @ v)


def test_custom_kernel_and_registered_functional_fit_before_query_pairs_are_available():

    x = np.array([[-0.75], [0.25], [1.0]])
    y = np.array([3.0, 1.0, -2.0])
    z = np.array([[0.0], [1.5]])
    gram = 4 * np.exp(-((x - x.T) ** 2))
    ref = 2 * np.exp(-((z - x.T) ** 2)) @ np.linalg.solve(gram, y)
    reg = FunctionalPairRegistry()
    reg.register(_TwiceValue, _TwiceValue, lambda k, a, x, b, y: 4 * k.eval(x, y))
    solver = GreKCollocator(
        GeneralizedKernelEvaluator(_ProfileOnly(), reg),
        point_selection_rule_from_config("f_greedy"),
        max_terms=len(x),
        model_selection_rule=KeepLastModelSelectionRule(),
        retain_fit_state=True,
    )
    solver.fit(CollocationData((FunctionalConditions("2u", x, y, _TwiceValue()),)))
    _assert_close(solver.evaluate(_TwiceValue(), x), y)
    with pytest.raises(NotImplementedError, match="registered"):
        solver.predict(z)
    reg.register(ValueFunctional, _TwiceValue, lambda k, a, x, b, y: 2 * k.eval(x, y))
    _assert_close(solver.predict(z), ref)
    _assert_close(solver.kernel_expansion_.eval(z), ref)
    _assert_close(solver.get_newton_expansion().eval(z), ref)


@pytest.mark.parametrize("error", [PowerTooSmallError, ValueError])
def test_pair_error_neither_publishes_a_prefix_nor_changes_a_fitted_model(error):
    x = np.arange(3.0)[:, None]
    data = CollocationData((FunctionalConditions("u", x, [1, 2, 3], ValueFunctional()),))
    fail = True
    columns = []

    def pair(kernel, row, X, col, Y):
        columns.extend(Y[:, 0])
        if fail and 2 in Y[:, 0]:
            raise error("from pair formula")
        return kernel.eval(X, Y)

    registry = FunctionalPairRegistry()
    with pytest.warns(UserWarning):
        registry.register(
            ValueFunctional,
            ValueFunctional,
            pair,
            diagonal_evaluator=lambda k, a, b, points: k.diagonal(points),
        )
    solver = GreKCollocator(
        GeneralizedKernelEvaluator(GaussianKernel(), registry),
        point_selection_rule_from_config("f_greedy"),
        max_terms=3,
    )
    with pytest.raises(error, match="from pair formula"):
        solver.fit(data, preselected_indices=[0])
    assert columns == [0, 2]
    assert not solver.is_fitted_ and solver.n_selected_ == 0

    fail = False
    solver.fit(data, preselected_indices=[0])
    _assert_close(solver.predict(x), data.targets)
    fit, prediction = solver.result_summary(), solver.predict_summary()
    fail = True
    with pytest.raises(error, match="from pair formula"):
        solver.predict(x[:1])
    assert solver.result_summary() == fit
    assert solver.predict_summary() == prediction
    fail = False
    _assert_close(solver.predict(x), data.targets)


def test_newton_basis_distinguishes_pair_errors_from_cholesky_failure():
    def pair(*args):
        raise np.linalg.LinAlgError("from pair formula")

    registry = FunctionalPairRegistry()
    registry.register(_TwiceValue, _TwiceValue, pair)
    evaluator = GeneralizedKernelEvaluator(GaussianKernel(), registry)
    with pytest.raises(np.linalg.LinAlgError, match="from pair formula"):
        NewtonBasis.from_generalized_kernel(evaluator, ObservationGroup(_TwiceValue(), [[0.0]]))


def test_assembled_blocks_ignore_targets_and_chunk_both_axes():

    visited = []

    def spy(kernel, left, X, right, Y):
        visited.append((len(X), len(Y)))
        return kernel.eval(X, Y)

    reg = FunctionalPairRegistry()
    with pytest.warns(UserWarning, match="A custom formula for built-in observations"):
        reg.register(ValueFunctional, ValueFunctional, spy)
    G = GeneralizedKernelEvaluator(GaussianKernel(gamma=1.0), reg)
    x = np.arange(5.0)[:, None]
    y = np.arange(7.0)[:, None]
    rows = CollocationData((FunctionalConditions("u", x, np.ones(5), ValueFunctional()),))
    cols = CollocationData((FunctionalConditions("v", y, np.zeros(7), ValueFunctional()),))
    v = np.arange(7.0)
    result = G.eval_prod(rows, cols, v, row_chunk_size=2, column_chunk_size=3)
    _assert_close(result, np.exp(-((x - y.T) ** 2)) @ v)
    assert max(n for n, _ in visited) <= 2
    assert max(m for _, m in visited) <= 3
    assert sum(n * m for n, m in visited) == len(x) * len(y)
    visited.clear()
    _assert_close(G.assemble_column(rows, 1), np.exp(-((x[:, 0] - x[1, 0]) ** 2)))
    assert visited == [(len(x), 1)]
    empty = ObservationGroup(ValueFunctional(), np.empty((0, 1)))
    assert G.eval_prod(empty, cols, v).shape == (0,)
    assert G.assemble_matrix(rows, empty).shape == (len(x), 0)
    _assert_close(G.eval_prod(rows, empty, []), np.zeros(len(x)))


def test_variable_robin_training_parameters_stay_bound_after_external_update():

    x = np.array([[-1.0], [0.0], [1.0]])
    z = np.array([[-0.75], [0.25]])
    y = np.array([1.0, -2.0, 3.0])
    params = np.array([1.0, 2.0, 3.0])
    normal = np.array([[1.0], [-1.0], [0.5]])
    op = robin_functional(normal, alpha=lambda _: params, beta=[0.5, 1.0, 2.0])
    obs = CollocationData((FunctionalConditions("bc", x, y, op),))
    G = GeneralizedKernelEvaluator(GaussianKernel(gamma=1.0))
    solver = GreKCollocator(
        G,
        point_selection_rule_from_config("f_greedy"),
        max_terms=len(x),
        model_selection_rule=KeepLastModelSelectionRule(),
        normalize_conditions=True,
    )
    a = params.copy()
    b = np.array([0.5, -1.0, 1.0])
    r = x - x.T
    gram = np.exp(-r * r) * (
        a[:, None] * a
        + 2 * r * (a[:, None] * b - b[:, None] * a)
        + (2 - 4 * r * r) * b[:, None] * b
    )
    ref = np.exp(-((z - x.T) ** 2)) * (a + 2 * (z - x.T) * b) @ np.linalg.solve(gram, y)
    solver.fit(obs)
    _assert_close(solver.predict(z), ref)
    params *= 2
    normal *= 3
    _assert_close(solver.predict(z), ref)
    new = FunctionalConditions("bc", x, y, op)
    _assert_close(new.functional.terms[0].coefficient, 2 * a)
    _assert_close(new.functional.terms[1].functional.directions, normal / 3)


def test_matern32_first_order_collocation_and_second_order_admissibility():
    # k(t)=(1+2|t|)exp(-2|t|). With u'(0)=3, c=3/4 and u(t)=3t exp(-2|t|).
    G = GeneralizedKernelEvaluator(Matern32Kernel(gamma=2.0))
    X = np.array([[-1.0], [0.0], [0.5]])
    query = X[:, 0]
    for functional in (
        PartialDerivativeFunctional((1,)),
        DirectionalDerivativeFunctional([[1.0]]),
    ):
        solver = GreKCollocator(G, point_selection_rule_from_config("f_greedy"), max_terms=1)
        solver.fit(CollocationData((FunctionalConditions("du", [[0.0]], [3.0], functional),)))
        expected = 3 * query * np.exp(-2 * np.abs(query))
        _assert_close(solver.predict(X), expected)
        _assert_close(solver.evaluate(PartialDerivativeFunctional((0,)), X), expected)
        _assert_close(
            solver.evaluate(PartialDerivativeFunctional((1,)), X),
            3 * (1 - 2 * np.abs(query)) * np.exp(-2 * np.abs(query)),
        )

    # No attempt to assemble even the first (legal) group of an inadmissible problem.
    def forbidden(*args):
        pytest.fail("assembly started before checking all functional orders")

    reg = FunctionalPairRegistry()
    with pytest.warns(UserWarning, match="A custom formula for built-in observations"):
        reg.register(ValueFunctional, ValueFunctional, forbidden)
    with pytest.warns(UserWarning, match="A custom formula for built-in observations"):
        reg.register(LaplacianFunctional, LaplacianFunctional, forbidden)
    solver = GreKCollocator(
        GeneralizedKernelEvaluator(G.kernel, reg),
        point_selection_rule_from_config("f_greedy"),
        max_terms=1,
    )
    data = CollocationData(
        (
            FunctionalConditions("u", [[0.0]], [1.0], ValueFunctional()),
            FunctionalConditions("lap", [[1.0]], [2.0], LaplacianFunctional()),
        )
    )
    with pytest.raises(ValueError, match="Matern32Kernel.*order 1.*order 2"):
        solver.fit(data)


def test_constant_array_and_callable_coefficients_agree_with_the_elliptic_operator():
    X = np.array([[0.0], [0.5], [1.0]])
    Y = X[:2]
    r = X - Y.T
    expected = (3 - 2 * (4 * r * r - 2)) * np.exp(-r * r)
    G = GeneralizedKernelEvaluator(GaussianKernel(gamma=1.0))
    for coefficient in [
        2.0,
        np.full(3, 2.0),
        lambda x: 2.0,
        lambda x: np.full(len(x), 2.0),
    ]:
        op = second_order_elliptic_functional(coefficient, reaction=3.0)
        _assert_close(G.evaluate(op, X, ValueFunctional(), Y), expected)
        _assert_close(G.evaluate(ValueFunctional(), Y, op, X), expected.T)


def test_registered_direction_subclass_survives_column_and_block_restrictions():
    class TwiceD(DirectionalDerivativeFunctional):
        pass

    registry = FunctionalPairRegistry()
    registry.register(
        TwiceD,
        TwiceD,
        lambda k, a, x, b, y: 4 * k.directional_second_derivative(x, y, a.directions, b.directions),
    )
    obs = ObservationGroup(TwiceD([[1.0], [2.0]]), [[0.0], [1.0]])
    ev = GeneralizedKernelEvaluator(GaussianKernel(gamma=1.0), registry)
    expected = np.array([[8.0, -16 / np.e], [-16 / np.e, 32.0]])
    np.testing.assert_allclose(ev.assemble_matrix(obs, obs), expected, rtol=2e-15)
    np.testing.assert_array_equal(ev.assemble_diagonal(obs), expected.diagonal())
    for i in range(2):
        np.testing.assert_allclose(ev.assemble_column(obs, i), expected[:, i], rtol=2e-15)
    product = ev.eval_prod(obs, obs, [1.0, -0.3], row_chunk_size=1, column_chunk_size=1)
    np.testing.assert_allclose(product, expected @ [1.0, -0.3], rtol=2e-15)
