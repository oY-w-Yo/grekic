"""Public and low-level numeric contracts shared by kernels and both solvers."""

import pickle
from collections import Counter

import numpy as np
import pytest

from grekic.kernel import (
    AnalyticDifferentiableFunction,
    DerivativeUnavailableError,
    GaussianKernel,
    Matern32Kernel,
    Matern52Kernel,
    Matern72Kernel,
    Matern92Kernel,
    MultiplicativelyWeightedKernel,
    PolynomialKernel,
    RBFKernel,
    validate_multi_index,
)
from grekic.utils.distances import pairwise_squared_euclidean_distance
from grekic.utils.validation import validate_index_range


@pytest.mark.parametrize(
    "value", [True, np.bool_(False), "1", 1j, np.array(1.0), np.timedelta64(1, "s")]
)
def test_numeric_parameters_do_not_cast_other_types(value):
    with pytest.raises(ValueError, match="gamma"):
        GaussianKernel(gamma=value)
    with pytest.raises(ValueError, match="offset"):
        PolynomialKernel(offset=value)
    with pytest.raises(ValueError, match="index"):
        validate_index_range(value, name="index", lo=0, hi=2)


@pytest.mark.parametrize("value", [-0.5, 1.0, np.float32(0.0), False, "0"])
def test_indices_are_validated_before_conversion(value):
    with pytest.raises(ValueError, match="index"):
        validate_index_range(value, lo=0, hi=2, name="index")
    with pytest.raises(ValueError, match="chunk_size"):
        GaussianKernel().eval_prod([[0]], [[0]], [1.0], chunk_size=value)
    with pytest.raises(ValueError, match="dimension"):
        validate_multi_index((0,), dimension=value)


def test_numpy_integer_types_and_bounds():
    assert validate_index_range(np.uint32(1), lo=0, hi=2, name="index") == 1
    with pytest.raises(IndexError):
        validate_index_range(np.int64(2), lo=0, hi=2, name="index")
    assert GaussianKernel(gamma=np.int32(2)).gamma == 2.0
    assert Matern32Kernel(gamma=np.float32(0.5)).gamma == 0.5


@pytest.mark.parametrize(
    "points", [np.empty((1, 0)), [[1j]], [[np.inf]], [[np.nan]], [["2"]], [[0.0, True]]]
)
def test_invalid_coordinates_rejected_across_entry_points(points):
    for k in (GaussianKernel(), Matern32Kernel(), PolynomialKernel()):
        for evaluate in (k.diagonal, k.is_spd_on):
            with pytest.raises(ValueError):
                evaluate(points)
        with pytest.raises(ValueError):
            k.eval(points, points)
    with pytest.raises(ValueError):
        pairwise_squared_euclidean_distance(points, points)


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


def test_polynomial_supports_only_zero_order():
    k = PolynomialKernel(degree=2, offset=0)
    np.testing.assert_array_equal(k.partial_derivative([[2]], [[3]], (0,), (0,)), [[36]])
    with pytest.raises(NotImplementedError, match="partial_derivative"):
        k.partial_derivative([[2]], [[3]], (1,), (0,))


def test_weight_cache_is_local_even_for_same_readonly_view():
    calls = Counter()

    def coordinate(x):
        calls["w"] += 1
        return x[:, 0]

    def first(x):
        calls["first"] += 1
        return np.ones(len(x))

    w = AnalyticDifferentiableFunction(dimension=2, derivatives={(0, 0): coordinate, (1, 0): first})
    k = MultiplicativelyWeightedKernel(base_kernel=GaussianKernel(), weight=w)
    backing = np.zeros((1, 2))
    readonly = backing.view()
    readonly.setflags(write=False)
    e1 = np.array([[1.0, 0.0]])
    for n, x in enumerate((0.0, 2.0), start=1):
        backing[0, 0] = x
        got = k.diagonal_directional_second(readonly, e1, e1)
        np.testing.assert_array_equal(got, [1.0 + 2.0 * x * x])
        assert calls == {"first": n, "w": n}
    with pytest.raises(DerivativeUnavailableError):
        k.directional_derivative_wrt_first(readonly, readonly, [[0.0, 1.0]])


def test_weighted_batch_reuses_base_geometry_and_preserves_order():
    calls = []

    class CountingGaussian(GaussianKernel):
        def eval(self, X, Y):
            calls.append((len(X), len(Y)))
            return super().eval(X, Y)

    weight = AnalyticDifferentiableFunction(
        dimension=1,
        derivatives={(0,): lambda x: x[:, 0], (1,): lambda x: np.ones(len(x))},
    )
    k = MultiplicativelyWeightedKernel(base_kernel=CountingGaussian(), weight=weight)
    requests = [((1,), (1,)), ((0,), (0,)), ((1,), (1,))]
    blocks = list(k.partial_derivatives([[2.0]], [[2.0]], iter(requests)))
    assert calls == [(1, 1)]
    np.testing.assert_array_equal(np.array(blocks).ravel(), [9.0, 4.0, 9.0])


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


def test_repeated_signed_zeros_are_detected_explicitly():
    from grekic import build_training_data

    rows = build_training_data([[0.0, 1.0], [-0.0, 1.0]], [1.0, 1.0]).duplicate_groups()
    assert rows[0].indices == (0, 1)


def test_matern_training_column_at_rounded_tail_boundary():
    from grekic.kernel.kernels import _training_columns

    # A diameter estimate rounds below 700 while the computed norm may
    # round above. Both paths must test the actual scaled radius.
    row = np.full(63, 1.2622893721673671)
    points = np.stack([row, -row])
    kernel = Matern32Kernel(gamma=34.933238096346074)
    column = _training_columns(kernel, points)
    np.testing.assert_array_equal(column(0), kernel.eval(points, points[:1])[:, 0])
