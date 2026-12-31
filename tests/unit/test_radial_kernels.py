"""Radial kernel declarations, training columns and custom profiles."""

import pickle

import numpy as np
import pytest

import grekic as g
from grekic.kernel import (
    GaussianKernel,
    Matern32Kernel,
    Matern52Kernel,
    Matern72Kernel,
    Matern92Kernel,
    RBFKernel,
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


@pytest.mark.parametrize(
    "family",
    [GaussianKernel, Matern32Kernel, Matern52Kernel, Matern72Kernel, Matern92Kernel],
)
def test_radial_declarations_and_shape_checks(family):
    x = np.array([[0.0], [1.0]])
    k = family()
    assert k.is_spd_on(x) is True
    assert k.is_spd_on(x[[0, 1, 0]]) is False
    assert k.eval(x[:0], x).shape == (0, 2)
    assert k.eval_prod(x, x[:0], []).shape == (2,)
    constant = pickle.loads(pickle.dumps(family(gamma=0)))
    assert not constant.is_spd
    assert constant.is_spd_on(x[:1])
    assert not constant.is_spd_on(x)
    bad = family(distance_metric="misspelled")
    for call in (
        lambda: bad.diagonal(x),
        lambda: bad.gradient_wrt_first(x, x),
        lambda: bad.partial_derivative(x, x, (0,), (0,)),
        lambda: bad.diagonal_directional_second(x, x, x),
    ):
        with pytest.raises(ValueError, match="Unsupported distance metric"):
            call()


def test_user_profiles_do_not_inherit_builtin_strict_pd_guarantees():
    class Zero(GaussianKernel):
        def evaluate_distances(self, r):
            return np.zeros_like(r)

    class Flat(Matern32Kernel):
        def evaluate_distances(self, r):
            return np.ones_like(r)

    x = np.array([[0.0], [1.0]])
    zero = Zero(gamma=0, is_spd=False)
    assert zero.eval(x[:1], x[:1]).item() == 0
    assert not zero.is_spd_on(x[:1])
    assert not Flat().is_spd and not Flat().is_spd_on(x)

    class Custom(GaussianKernel):
        pass

    assert not Custom().is_spd_on(x)
    assert Custom(is_spd=True).is_spd_on(x)
    assert not Custom(is_spd=True).is_spd_on(x[[0, 0]])


class ConstantRadial(RBFKernel):
    name = "constant"

    def evaluate_distances(self, r):
        return np.ones_like(r)

    def get_params(self):
        return {}

    def to_dict(self):
        return {"name": self.name}


def test_external_radial_no_implicit_spd_and_legacy_difference_warning():
    k = ConstantRadial()
    assert not k.is_spd_on([[0.0], [1.0]])
    with pytest.warns(RuntimeWarning, match="precision"):
        np.testing.assert_array_equal(k.laplacian_wrt_first([[0.0]], [[1.0]]), [[0.0]])


@pytest.mark.parametrize("flag", ["False", 0, np.bool_(True)])
def test_strict_pd_requires_an_actual_bool(flag):
    for family in (GaussianKernel, ConstantRadial):
        with pytest.raises(ValueError, match="is_spd"):
            family(is_spd=flag)


@pytest.mark.parametrize("bad", [np.ones((2, 1)), [[True, 1.0], [1.0, True]]])
def test_radial_adapters_validate_each_profile_before_arithmetic(bad):
    class Invalid(ConstantRadial):
        def evaluate_distances_gradient(self, r):
            return bad

        def evaluate_distances_laplacian(self, r):
            return np.zeros_like(r)

    x = np.array([[0.0], [1.0]])
    for method in (Invalid().gradient_wrt_first, Invalid().laplacian_wrt_first):
        with pytest.raises(ValueError):
            method(x, x)

    class InvalidValues(ConstantRadial):
        def evaluate_distances(self, r):
            return bad

    with pytest.warns(RuntimeWarning, match="precision"), pytest.raises(ValueError):
        InvalidValues().evaluate_distances_gradient(np.ones((2, 2)))


def test_right_radial_derivatives_check_overrides_before_sign_change():
    class Rational(ConstantRadial):
        def evaluate_distances(self, r):
            return 2 / (1 + r**2)

        def gradient_wrt_first(self, x, y):
            delta = x[:, None, :] - y[None, :, :]
            gradient = -4 * delta / (1 + np.sum(delta**2, axis=2, keepdims=True)) ** 2
            # The derivative at (-1, 0) is exactly +1.
            return gradient.astype(np.uint8) if np.all(gradient == 1) else gradient

        def laplacian_wrt_first(self, x, y):
            return np.full((len(x), len(y)), np.nan)

    kernel = Rational()
    x, y = np.array([[-1.0], [1.0]]), np.array([[0.0]])
    np.testing.assert_array_equal(kernel.gradient_wrt_second(x[:1], y), [[[-1.0]]])
    np.testing.assert_array_equal(kernel.gradient_wrt_second(x, y), [[[-1.0]], [[1.0]]])
    with pytest.raises(ValueError, match="non-finite"):
        kernel.laplacian_wrt_second(x, y)


def test_external_radial_supports_zero_order_without_derivatives():
    k = ConstantRadial()
    np.testing.assert_array_equal(k.partial_derivative([[2]], [[3]], (0,), (0,)), [[1]])
    with pytest.raises(NotImplementedError, match="partial_derivative"):
        k.partial_derivative([[2]], [[3]], (1,), (0,))


@pytest.mark.parametrize("family,curvature", [(GaussianKernel, 2), (Matern52Kernel, 1 / 3)])
def test_unchanged_profile_inherits_analytic_partials(family, curvature):
    class Inherited(family):
        pass

    x = np.zeros((1, 1))
    k = Inherited()
    np.testing.assert_allclose(k.partial_derivative(x, x, (2,), (0,)), [[-curvature]])
    np.testing.assert_allclose(k.diagonal_laplacian_wrt_second(x), [-curvature])


def test_inherited_diagonal_uses_overridden_named_matrix_before_partials():
    class Direct(GaussianKernel):
        def bilaplacian(self, X, Y):
            assert X.shape == Y.shape == (1, 1)
            return GaussianKernel().bilaplacian(X, Y)

        def partial_derivative(self, *args):
            pytest.fail("the complete formula is available")

    x = np.array([[0.0], [1.0]])
    ev = g.GeneralizedKernelEvaluator(Direct())
    np.testing.assert_array_equal(ev.diagonal(g.LaplacianFunctional(), x), [12.0, 12.0])


@pytest.mark.parametrize("family", [GaussianKernel, Matern52Kernel])
@pytest.mark.parametrize("override", ["profile", "eval"])
def test_new_values_do_not_supply_inherited_derivatives(family, override):
    class Profile(family):
        def evaluate_distances(self, r):
            return np.exp(-2 * r**2)

    class Nonstationary(family):
        def eval(self, X, Y):
            return 1 + X @ Y.T

    x = np.array([[0.0], [1.0]])
    k = Profile() if override == "profile" else Nonstationary()
    expected = np.exp(-2 * (x - x.T) ** 2) if override == "profile" else 1 + x @ x.T
    np.testing.assert_allclose(k.diagonal(x), expected.diagonal())
    blocks = k.partial_derivatives(x, x, [((0,), (0,)), ((2,), (0,))])
    np.testing.assert_allclose(next(blocks), expected)
    for call in (
        lambda: next(blocks),
        lambda: k.partial_derivative(x, x, (2,), (0,)),
        lambda: k.gradient_wrt_first(x, x),
        lambda: k.gradient_wrt_second(x, x),
        lambda: k.laplacian_wrt_first(x, x),
        lambda: k.diagonal_directional_second(x, x, x),
        lambda: k.evaluate_distances_gradient(x),
        lambda: k.evaluate_distances_laplacian(x),
        lambda: g.GeneralizedKernelEvaluator(k).diagonal(g.LaplacianFunctional(), x),
    ):
        with pytest.raises(NotImplementedError):
            call()


def test_custom_partials_on_second_argument_do_not_assume_stationarity():
    class Nonstationary(GaussianKernel):
        def eval(self, X, Y):
            return (1 + X**2) @ (1 + Y**2).T

        def partial_derivative(self, X, Y, alpha, beta):
            def factor(z, n):
                return (1 + z**2, 2 * z, 2 * np.ones_like(z))[n]

            return factor(X, alpha[0]) @ factor(Y, beta[0]).T

    k = Nonstationary()
    x, y = np.array([[0.0]]), np.array([[2.0]])
    np.testing.assert_array_equal(k.gradient_wrt_second(x, y), [[[4.0]]])
    np.testing.assert_array_equal(k.laplacian_wrt_second(x, y), [[2.0]])


@pytest.mark.parametrize(
    "family",
    [GaussianKernel, Matern32Kernel, Matern52Kernel, Matern72Kernel, Matern92Kernel],
)
def test_constant_kernel_endpoint_does_not_evaluate_overflowing_displacement(family):
    x, y = np.array([[1e308]]), np.array([[-1e308]])
    k = family(gamma=0)
    with np.errstate(over="raise", invalid="raise"):
        assert k.eval(x, y)[0, 0] == 1
        assert k.gradient_wrt_first(x, y)[0, 0, 0] == 0
        assert k.directional_second_derivative(x, y, [[1.0]], [[1.0]])[0, 0] == 0
        assert k.bilaplacian(x, y)[0, 0] == 0


@pytest.mark.parametrize("family", [GaussianKernel, Matern32Kernel])
@pytest.mark.parametrize("order", ["C", "F"])
def test_training_columns_preserve_evaluation_order_and_storage(family, order):
    from grekic.kernel.kernels import _training_columns

    rng = np.random.default_rng(42)
    for n, d in [(1, 1), (127, 2), (1251, 2), (1251, 3), (220, 10)]:
        points = np.array(rng.standard_normal((n, d)), order=order)
        points.flags.writeable = False
        kernel = family(gamma=1.5)
        column = _training_columns(kernel, points)
        first = column(0)
        last = column(n - 1)
        assert not np.shares_memory(first, last)
        np.testing.assert_array_equal(first, kernel.eval(points, points[:1])[:, 0])
        np.testing.assert_array_equal(last, kernel.eval(points, points[-1:])[:, 0])


@pytest.mark.parametrize("family", [GaussianKernel, Matern32Kernel])
def test_training_columns_preserve_extreme_scale_branches(family):
    from grekic.kernel.kernels import _training_columns

    with np.errstate(over="raise", invalid="raise", under="raise"):
        for scale, gamma in [
            (1e-200, 1e200),
            (1e200, 1e-200),
            (1e308, 0),
            (1.0, 705.0),
            (2.0**128, 2.0**-128),
            (2.0**-128, 2.0**128),
        ]:
            points = np.array([[0.0], [scale], [-scale]])
            kernel = family(gamma=gamma)
            column = _training_columns(kernel, points)
            for i in range(len(points)):
                np.testing.assert_array_equal(
                    column(i), kernel.eval(points, points[i : i + 1])[:, 0]
                )


def test_custom_kernel_controls_every_training_column():
    from grekic import (
        BetaGreedyPointSelectionRule,
        GreKInterpolator,
        KeepLastModelSelectionRule,
    )

    calls = []

    class CustomGaussian(GaussianKernel):
        def diagonal(self, X):
            # Keep the counter specific to calls for training columns.
            return np.ones(len(X))

        def eval(self, X, Y):
            calls.append(Y.copy())
            return super().eval(X, Y)

    points = np.array([[0.0, 0.0], [-0.0, 1.0], [1.0, 1.0]])
    solver = GreKInterpolator(
        CustomGaussian(gamma=1), BetaGreedyPointSelectionRule(0.0), 3, KeepLastModelSelectionRule()
    )
    solver.fit(points, [1.0, 0.0, 2.0])
    np.testing.assert_array_equal(np.concatenate(calls), solver.selected_centers_)
    repeated = GreKInterpolator(
        GaussianKernel(), BetaGreedyPointSelectionRule(0.0), 2, KeepLastModelSelectionRule()
    ).fit([[0.0, 1.0], [-0.0, 1.0]], [1.0, 1.0])
    assert repeated.n_selected_ == 1
    assert repeated.stop_reason_ == "power_too_small"


def test_matern_training_column_at_rounded_tail_boundary():
    from grekic.kernel.kernels import _training_columns

    # A diameter estimate rounds below 700 while the computed norm may
    # round above. Both paths must test the actual scaled radius.
    row = np.full(63, 1.2622893721673671)
    points = np.stack([row, -row])
    kernel = Matern32Kernel(gamma=34.933238096346074)
    column = _training_columns(kernel, points)
    np.testing.assert_array_equal(column(0), kernel.eval(points, points[:1])[:, 0])
