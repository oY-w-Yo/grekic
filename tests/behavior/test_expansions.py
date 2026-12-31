"""A3.4. Compare both representations directly with Gaussian derivatives."""

import pickle

import numpy as np
import pytest

import grekic as g
from grekic import (
    GaussianKernel,
    GeneralizedKernelEvaluator,
    KernelExpansion,
    NewtonBasis,
    NewtonExpansion,
    PartialDerivativeFunctional,
    ValueFunctional,
)
from grekic.kernel import ObservationGroup, Observations

from ..kernels import FeatureKernel, quadratic_features


def test_default_products_split_large_queries_and_preserve_rows(monkeypatch):
    from grekic.kernel import kernels

    calls = []

    class Observed(FeatureKernel):
        def eval(self, X, Y):
            calls.append((len(X), len(Y)))
            return super().eval(X, Y)

    # Exercise actual default dispatch at a small block budget.
    monkeypatch.setattr(kernels, "_PRODUCT_ELEMENTS", 4)
    centers = np.eye(2)
    x = np.arange(10.0).reshape(5, 2)
    c = np.array([3.0, -1.0])
    kernel = Observed()
    ev = GeneralizedKernelEvaluator(kernel)
    cols = Observations((ObservationGroup(ValueFunctional(), centers),))
    for basis, expansion in (
        (NewtonBasis.from_kernel(kernel, centers), KernelExpansion.from_kernel(kernel, centers, c)),
        (
            NewtonBasis.from_generalized_kernel(ev, cols),
            KernelExpansion.from_generalized_kernel(ev, cols, c),
        ),
    ):
        for model in (expansion, NewtonExpansion(basis, c)):
            calls.clear()
            np.testing.assert_array_equal(model.eval(x), x @ c)
            assert calls and all(n * m <= 4 for n, m in calls)


def test_empty_point_query_skips_external_kernel_after_dimension_validation():
    class Nonempty(FeatureKernel):
        def eval(self, X, Y):
            assert len(X) and len(Y)
            return super().eval(X, Y)

    x = np.eye(2)
    solver = g.GreKInterpolator(
        Nonempty(), g.BetaGreedyPointSelectionRule(0), 2,
        g.KeepLastModelSelectionRule(), retain_fit_state=True,
    ).fit(x, [1.0, 2.0])
    newton = solver.get_newton_expansion()
    for query in (solver.predict, solver.kernel_expansion_.eval, newton.eval, newton.basis.eval):
        with pytest.raises(ValueError):
            query(np.empty((0, 3)))
        assert query(x[:0]).shape == (0, *query(x).shape[1:])
    solver.predict(x[:0])
    assert solver.predict_summary()["n_points"] == 0


def test_nonempty_expansion_keeps_pair_requirements_of_zero_coefficients():
    class Other(ValueFunctional):
        pass

    terms = Observations(tuple(ObservationGroup(f, [[0.0]]) for f in (ValueFunctional(), Other())))
    series = KernelExpansion.from_generalized_kernel(
        GeneralizedKernelEvaluator(GaussianKernel()), terms, [1.0, 0.0]
    )
    assert series.eval(np.empty((0, 1))).shape == (0,)
    with pytest.raises(NotImplementedError):
        series.eval([[0.0]])


@pytest.mark.parametrize("reverse", [False, True])
def test_value_and_derivative_representers_at_one_center(reverse):
    center = np.array([[0.0]])
    derivative = PartialDerivativeFunctional((1,))
    groups = (ObservationGroup(ValueFunctional(), center), ObservationGroup(derivative, center))
    order = [1, 0] if reverse else [0, 1]
    obs = Observations(tuple(groups[i] for i in order))
    evaluator = GeneralizedKernelEvaluator(GaussianKernel(gamma=1.0))
    basis = NewtonBasis.from_generalized_kernel(evaluator, obs)
    newton = NewtonExpansion(basis, np.array([1.0, np.sqrt(2.0)])[order])
    ordinary = KernelExpansion.from_generalized_kernel(evaluator, obs, [1.0, 1.0])
    center[:] = 100
    x = np.array([-0.5, 0.3, 1.0, 0.0, 1.0])
    g = np.exp(-x * x)
    values = np.column_stack((g, np.sqrt(2.0) * x * g))[:, order]
    gradients = np.column_stack((-2 * x * g, np.sqrt(2.0) * (1 - 2 * x * x) * g))[:, order]
    X = x[:, None]
    for b in (basis, pickle.loads(pickle.dumps(basis))):
        np.testing.assert_allclose(b.eval(X), values, atol=2e-15, rtol=2e-15)
        np.testing.assert_allclose(b.evaluate(derivative, X), gradients, atol=2e-15, rtol=2e-15)
        assert b.eval(X[:0]).shape == (0, 2)
    for model in (
        ordinary,
        newton,
        pickle.loads(pickle.dumps(ordinary)),
        pickle.loads(pickle.dumps(newton)),
    ):
        np.testing.assert_allclose(model.eval(X), g * (1 + 2 * x), rtol=2e-15, atol=2e-15)
        np.testing.assert_allclose(
            model.evaluate(derivative, X), g * (2 - 2 * x - 4 * x * x), atol=3e-15, rtol=3e-15
        )
        assert model.evaluate(derivative, X[:0]).shape == (0,)
        with pytest.raises(ValueError):
            model.coefficients.setflags(write=True)
        assert not hasattr(model, "predict")


def test_ordered_point_basis_matches_direct_nonorthogonal_factor():
    centers = np.array([[1.0], [-0.4], [0.2]])
    kernel = GaussianKernel(gamma=1.7)
    a = np.array([2.0, -3.0, 0.4])
    X = np.array([[0.2], [0.0], [0.9], [1.0]])
    diff = X - centers.T
    Q = np.exp(-1.7 * diff**2)
    G = np.exp(-1.7 * (centers - centers.T) ** 2)
    L = np.linalg.cholesky(G)
    basis = NewtonBasis.from_kernel(kernel, centers)
    newton = NewtonExpansion(basis, L.T @ a)
    model = KernelExpansion.from_kernel(kernel, centers, a)
    np.testing.assert_allclose(basis.eval(centers), L, atol=2e-15, rtol=5e-15)
    centers[:] = 0
    a[:] = 0
    for m in (model, newton):
        np.testing.assert_allclose(m.eval(X), Q @ [2.0, -3.0, 0.4], atol=5e-15, rtol=5e-15)
        expected = (-3.4 * diff * Q) @ [2.0, -3.0, 0.4]
        np.testing.assert_allclose(
            m.evaluate(PartialDerivativeFunctional((1,)), X), expected, atol=5e-15, rtol=5e-15
        )
        assert m.eval(X[:0]).shape == (0,)


def test_repeated_representers_can_be_summed_but_not_orthonormalized():
    kernel = GaussianKernel(gamma=1.0)
    centers = np.zeros((2, 1))
    m = KernelExpansion.from_kernel(kernel, centers, [2.0, -2.0])
    np.testing.assert_array_equal(m.eval([[0.0], [0.3]]), [0.0, 0.0])
    # For this all-ones matrix the second Cholesky pivot is exactly zero.
    with pytest.raises(ValueError, match="positive definite"):
        NewtonBasis.from_kernel(kernel, centers)
    for coeff in ([np.nan, 1], [0.0], [[1], [2]], [1 + 1j, 1]):
        with pytest.raises((ValueError, TypeError)):
            KernelExpansion.from_kernel(kernel, centers, coeff)


def test_given_coefficients_do_not_require_unused_gram_pair():
    from grekic import (
        FunctionalPairRegistry,
        LaplacianFunctional,
        create_default_functional_pair_registry,
    )

    lap = LaplacianFunctional()
    observations = ObservationGroup(lap, [[0.5]])
    registry = FunctionalPairRegistry()
    with pytest.warns(UserWarning, match="A custom formula for built-in observations"):
        registry.register(
            ValueFunctional, LaplacianFunctional, lambda k, r, X, c, Y: 2 * X**2 + np.zeros(len(Y))
        )
    with pytest.warns(UserWarning, match="A custom formula for built-in observations"):
        registry.register(
            LaplacianFunctional,
            LaplacianFunctional,
            create_default_functional_pair_registry().resolve(lap, lap),
        )
    e = GeneralizedKernelEvaluator(FeatureKernel(quadratic_features), registry)
    model = KernelExpansion.from_generalized_kernel(e, observations, [1.0])
    np.testing.assert_array_equal(model.eval([[-2.0], [0.25]]), [8.0, 0.125])
    with pytest.raises(NotImplementedError):
        NewtonBasis.from_generalized_kernel(e, observations)


def _two_observations():
    return g.CollocationData(
        (g.FunctionalConditions("v", [[0.0], [1.0]], [1.0, 2.0], g.ValueFunctional()),)
    )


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


def test_published_positions_cannot_reinterpret_a_bound_expansion():
    x = np.array([[0.0], [1.0]])
    obs = Observations((ObservationGroup(ValueFunctional(), x),), ([1, 0],))
    ev = GeneralizedKernelEvaluator(GaussianKernel(gamma=1.0))
    model = KernelExpansion.from_generalized_kernel(ev, obs, [2.0, 3.0])
    original = obs.positions[0]
    with pytest.raises(ValueError):
        original.setflags(write=True)
    import warnings

    with warnings.catch_warnings():
        # Older NumPy versions allow assigning dtype/shape to read-only arrays.
        warnings.simplefilter("ignore", DeprecationWarning)
        for key, value in (("dtype", np.float64), ("shape", (1, 2))):
            try:
                setattr(original, key, value)
            except (TypeError, ValueError, AttributeError):
                pass
    np.testing.assert_array_equal(obs.positions[0], [1, 0])
    assert np.issubdtype(obs.positions[0].dtype, np.integer)
    expected = [3.0 + 2.0 * np.exp(-1.0), 2.0 + 3.0 * np.exp(-1.0)]
    np.testing.assert_allclose(model.eval(x), expected, rtol=0, atol=2e-15)


def test_matern32_one_sided_query_does_not_require_a_gram_matrix():
    evaluator = GeneralizedKernelEvaluator(g.Matern32Kernel(gamma=1.0))
    obs = ObservationGroup(g.LaplacianFunctional(), [[0.0]])
    series = KernelExpansion.from_generalized_kernel(evaluator, obs, [1.0])
    # Differentiate (1+r) exp(-r) twice on the right, then take the limit at r=0.
    x = np.array([-2.0, 0.0, 0.5, 1.0])
    expected = (abs(x) - 1) * np.exp(-abs(x))
    np.testing.assert_allclose(series.eval(x[:, None]), expected, rtol=4e-15, atol=0)
    with pytest.raises(ValueError):
        NewtonBasis.from_generalized_kernel(evaluator, obs)


@pytest.mark.slow
def test_default_radial_prediction_splits_large_queries(monkeypatch):
    for option in (
        "VKOGA_EVAL_PROD_CHUNK_SIZE",
        "GREKIC_EVAL_PROD_MEMORY_MB",
        "VKOGA_EVAL_PROD_MEMORY_MB",
    ):
        monkeypatch.delenv(option, raising=False)

    # At spacing 32 all off-diagonal Gaussian values round to zero.
    x = 32.0 * np.arange(128)[:, None]
    y = np.arange(1.0, len(x) + 1)
    model = g.GreKInterpolator(
        GaussianKernel(gamma=1.0),
        g.BetaGreedyPointSelectionRule(1.0),
        len(x),
        g.KeepLastModelSelectionRule(),
    ).fit(x, y)
    # This exceeds the default radial workspace. Do not prescribe the split.
    query = np.arange(12000) % len(x)
    reference = (
        model.kernel.eval(x[query], model.selected_centers_) @ model.selected_kernel_coefficients_
    )
    np.testing.assert_array_equal(reference, y[query])
    sizes = []
    evaluate = GaussianKernel._eval_points

    def observe(kernel, rows, centers):
        sizes.append(len(rows))
        return evaluate(kernel, rows, centers)

    monkeypatch.setattr(GaussianKernel, "_eval_points", observe)
    np.testing.assert_array_equal(model.predict(x[query]), reference)
    assert sum(sizes) == len(query) and max(sizes) < len(query)
