"""A3.4. Compare both representations directly with Gaussian derivatives."""

import pickle

import numpy as np
import pytest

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
    with pytest.raises(ValueError, match="positive definite"):
        NewtonBasis.from_kernel(kernel, centers)
    for coeff in ([np.nan, 1], [0.0], [[1], [2]], [1 + 1j, 1]):
        with pytest.raises((ValueError, TypeError)):
            KernelExpansion.from_kernel(kernel, centers, coeff)


def test_given_coefficients_do_not_require_unused_gram_pair():
    from grekic import (
        FunctionalPairRegistry,
        LaplacianFunctional,
        PolynomialKernel,
        create_default_functional_pair_registry,
    )

    lap = LaplacianFunctional()
    observations = ObservationGroup(lap, [[0.5]])
    registry = FunctionalPairRegistry()
    registry.register(
        ValueFunctional, LaplacianFunctional, lambda k, r, X, c, Y: 2 * X**2 + np.zeros(len(Y))
    )
    registry.register(
        LaplacianFunctional,
        LaplacianFunctional,
        create_default_functional_pair_registry().resolve(lap, lap),
    )
    e = GeneralizedKernelEvaluator(PolynomialKernel(degree=2, offset=1), registry)
    model = KernelExpansion.from_generalized_kernel(e, observations, [1.0])
    np.testing.assert_array_equal(model.eval([[-2.0], [0.25]]), [8.0, 0.125])
    with pytest.raises(NotImplementedError):
        NewtonBasis.from_generalized_kernel(e, observations)
