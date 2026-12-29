import pickle

import numpy as np
import pytest

from grekic.kernel import (
    GaussianKernel,
    Matern32Kernel,
    Matern52Kernel,
    Matern72Kernel,
    Matern92Kernel,
    PolynomialKernel,
)


def test_gaussian_values():
    X = np.array([[0.0], [2.0]])
    Y = np.array([[1.0], [3.0]])
    gamma = 2.0
    kernel = GaussianKernel(gamma=gamma)

    r = np.abs(X - Y.T)
    expected = np.exp(-gamma * r * r)

    np.testing.assert_allclose(kernel.eval(X, Y), expected)
    np.testing.assert_allclose(kernel.diagonal(X), np.ones(2))

    v = np.array([2.0, -1.0])
    np.testing.assert_allclose(kernel.eval_prod(X, Y, v), expected @ v)
    restored = pickle.loads(pickle.dumps(kernel))
    np.testing.assert_allclose(restored.eval(X, Y), expected)


def test_matern32_values():
    X = np.array([[0.0], [2.0]])
    Y = np.array([[1.0], [3.0]])
    gamma = 3.0
    kernel = Matern32Kernel(gamma=gamma)

    r = np.abs(X - Y.T)
    expected = (1.0 + gamma * r) * np.exp(-gamma * r)

    np.testing.assert_allclose(kernel.eval(X, Y), expected)
    np.testing.assert_allclose(kernel.diagonal(X), np.ones(2))

    restored = pickle.loads(pickle.dumps(kernel))
    np.testing.assert_allclose(restored.eval(X, Y), expected)


def test_polynomial_values():
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    Y = np.array([[0.5, 1.0], [2.0, 0.0]])
    kernel = PolynomialKernel(degree=3, offset=0.5)

    expected = (0.5 + X @ Y.T) ** 3
    np.testing.assert_allclose(kernel.eval(X, Y), expected)
    np.testing.assert_allclose(kernel.diagonal(X), (0.5 + np.sum(X * X, axis=1)) ** 3)

    restored = pickle.loads(pickle.dumps(kernel))
    np.testing.assert_allclose(restored.eval(X, Y), expected)


def test_gamma_zero_flat_limit_for_rbf_kernels():
    X = np.array([[0.0, 0.0], [1.0, 2.0]])
    Y = np.array([[3.0, 4.0], [5.0, 6.0], [0.0, 0.0]])

    gaussian = GaussianKernel(gamma=0.0)
    np.testing.assert_allclose(gaussian.eval(X, Y), np.ones((2, 3)))
    np.testing.assert_array_equal(
        gaussian.partial_derivative(X, Y, alpha=(1, 0), beta=(0, 0)),
        np.zeros((2, 3)),
    )
    np.testing.assert_array_equal(
        list(
            gaussian.partial_derivatives(
                X,
                Y,
                [((1, 0), (0, 0)), ((2, 0), (2, 0))],
            )
        ),
        [np.zeros((2, 3)), np.zeros((2, 3))],
    )
    np.testing.assert_allclose(Matern32Kernel(gamma=0.0).eval(X, Y), np.ones((2, 3)))


def test_rbf_second_argument_derivatives_match_symmetry():
    X = np.array([[0.0, 1.0], [2.0, -1.0]])
    Y = np.array([[1.5, 0.5], [-0.5, 2.0], [0.0, 0.0]])
    kernel = GaussianKernel(gamma=0.7)

    np.testing.assert_allclose(
        kernel.gradient_wrt_second(X, Y),
        -kernel.gradient_wrt_first(X, Y),
    )
    np.testing.assert_allclose(
        kernel.laplacian_wrt_second(X, Y),
        kernel.laplacian_wrt_first(X, Y),
    )


def test_gaussian_specific_mixed_third_partial_matches_finite_difference():
    kernel = GaussianKernel(gamma=0.8)
    X = np.array([[-0.3], [0.6]])
    Y = np.array([[0.2], [0.9]])
    step = 1e-5

    actual = kernel.partial_derivative(X, Y, alpha=(2,), beta=(1,))
    forward = kernel.partial_derivative(
        X,
        Y + step,
        alpha=(2,),
        beta=(0,),
    )
    backward = kernel.partial_derivative(
        X,
        Y - step,
        alpha=(2,),
        beta=(0,),
    )

    np.testing.assert_allclose(
        actual,
        (forward - backward) / (2.0 * step),
        rtol=2e-9,
        atol=2e-9,
    )


def test_gaussian_bilaplacian_matches_closed_form_and_finite_difference():
    gamma = 0.7
    kernel = GaussianKernel(gamma=gamma)
    X = np.array([[0.0], [0.3]])
    Y = np.array([[-0.4], [1.1]])

    r = np.abs(X - Y.T)
    r_sq = r * r
    expected = (
        16.0 * gamma**4 * r_sq * r_sq - 16.0 * gamma**3 * 3.0 * r_sq + 12.0 * gamma**2
    ) * np.exp(-gamma * r_sq)
    np.testing.assert_allclose(kernel.bilaplacian(X, Y), expected, rtol=1e-12, atol=1e-12)

    x0 = np.array([[0.3]])
    y0 = np.array([[-0.4]])
    h = 1e-4

    def lap_y_at(x):
        return kernel.laplacian_wrt_second(np.array([[x]]), y0)[0, 0]

    finite_diff = (lap_y_at(x0[0, 0] + h) - 2.0 * lap_y_at(x0[0, 0]) + lap_y_at(x0[0, 0] - h)) / (
        h * h
    )
    np.testing.assert_allclose(
        kernel.bilaplacian(x0, y0)[0, 0],
        finite_diff,
        rtol=2e-5,
        atol=2e-5,
    )


@pytest.mark.parametrize(
    "kernel",
    [
        GaussianKernel(gamma=1.3),
        Matern52Kernel(gamma=1.7),
        Matern72Kernel(gamma=1.7),
        Matern92Kernel(gamma=1.7),
    ],
)
def test_smooth_rbf_directional_and_bilaplacian_derivatives_match_finite_differences(kernel):
    rng = np.random.default_rng(7)
    X = rng.uniform(-0.8, 0.8, size=(4, 3))
    Y = rng.uniform(-0.8, 0.8, size=(3, 3))
    A = rng.normal(size=X.shape)
    B = rng.normal(size=Y.shape)
    h = 1e-5

    # 1. directional_derivative_wrt_first & second
    dfirst_fd = np.empty((len(X), len(Y)))
    for i in range(len(X)):
        xp = X[i : i + 1] + h * A[i : i + 1]
        xm = X[i : i + 1] - h * A[i : i + 1]
        dfirst_fd[i] = (kernel.eval(xp, Y)[0] - kernel.eval(xm, Y)[0]) / (2.0 * h)
    np.testing.assert_allclose(
        kernel.directional_derivative_wrt_first(X, Y, A),
        dfirst_fd,
        rtol=1e-7,
        atol=1e-8,
    )

    dsecond_fd = np.empty((len(X), len(Y)))
    for j in range(len(Y)):
        yp = Y[j : j + 1] + h * B[j : j + 1]
        ym = Y[j : j + 1] - h * B[j : j + 1]
        dsecond_fd[:, j] = (kernel.eval(X, yp)[:, 0] - kernel.eval(X, ym)[:, 0]) / (2.0 * h)
    np.testing.assert_allclose(
        kernel.directional_derivative_wrt_second(X, Y, B),
        dsecond_fd,
        rtol=1e-7,
        atol=1e-8,
    )

    # 2. directional_second_derivative
    d2_fd = np.empty((len(X), len(Y)))
    for i in range(len(X)):
        xp = X[i : i + 1] + h * A[i : i + 1]
        xm = X[i : i + 1] - h * A[i : i + 1]
        d2_fd[i] = (
            kernel.directional_derivative_wrt_second(xp, Y, B)[0]
            - kernel.directional_derivative_wrt_second(xm, Y, B)[0]
        ) / (2.0 * h)
    np.testing.assert_allclose(
        kernel.directional_second_derivative(X, Y, A, B),
        d2_fd,
        rtol=1e-6,
        atol=1e-7,
    )

    # 3. laplacian_directional_derivative & directional_derivative_laplacian
    lap_d_fd = np.empty((len(X), len(Y)))
    for j in range(len(Y)):
        yp = Y[j : j + 1] + h * B[j : j + 1]
        ym = Y[j : j + 1] - h * B[j : j + 1]
        lap_d_fd[:, j] = (
            kernel.laplacian_wrt_first(X, yp)[:, 0] - kernel.laplacian_wrt_first(X, ym)[:, 0]
        ) / (2.0 * h)
    np.testing.assert_allclose(
        kernel.laplacian_directional_derivative(X, Y, B),
        lap_d_fd,
        rtol=1e-6,
        atol=1e-7,
    )

    d_lap_fd = np.empty((len(X), len(Y)))
    for i in range(len(X)):
        xp = X[i : i + 1] + h * A[i : i + 1]
        xm = X[i : i + 1] - h * A[i : i + 1]
        d_lap_fd[i] = (
            kernel.laplacian_wrt_second(xp, Y)[0] - kernel.laplacian_wrt_second(xm, Y)[0]
        ) / (2.0 * h)
    np.testing.assert_allclose(
        kernel.directional_derivative_laplacian(X, Y, A),
        d_lap_fd,
        rtol=1e-6,
        atol=1e-7,
    )

    # 4. bilaplacian (via 2nd-order central FD of laplacian_wrt_second)
    bilap_fd = np.zeros((len(X), len(Y)))
    h_lap = 1e-4
    for coord in range(X.shape[1]):
        step = np.zeros_like(X)
        step[:, coord] = h_lap
        bilap_fd += (
            kernel.laplacian_wrt_second(X + step, Y)
            - 2.0 * kernel.laplacian_wrt_second(X, Y)
            + kernel.laplacian_wrt_second(X - step, Y)
        ) / (h_lap * h_lap)
    np.testing.assert_allclose(
        kernel.bilaplacian(X, Y),
        bilap_fd,
        rtol=2e-4,
        atol=1e-4,
    )


@pytest.mark.parametrize(
    "kernel",
    [
        GaussianKernel(gamma=1.3),
        Matern52Kernel(gamma=1.7),
        Matern72Kernel(gamma=1.7),
        Matern92Kernel(gamma=1.7),
    ],
)
def test_smooth_rbf_coincident_points_and_symmetry(kernel):
    X = np.array([[0.0, 0.0], [0.4, -0.3], [-0.2, 0.5]])
    A = np.array([[1.0, 0.0], [0.6, -0.8], [0.0, 2.0]])

    d1_first = kernel.directional_derivative_wrt_first(X, X, A)
    d1_second = kernel.directional_derivative_wrt_second(X, X, A)
    d2 = kernel.directional_second_derivative(X, X, A, A)
    lap_d = kernel.laplacian_directional_derivative(X, X, A)
    d_lap = kernel.directional_derivative_laplacian(X, X, A)
    bilap = kernel.bilaplacian(X, X)

    for mat in (d1_first, d1_second, d2, lap_d, d_lap, bilap):
        assert np.all(np.isfinite(mat))
    np.testing.assert_allclose(d1_first, d1_second.T, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(d2, d2.T, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(lap_d, d_lap.T, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(bilap, bilap.T, rtol=1e-14, atol=1e-14)
    assert np.all(np.diag(d2) > 0.0)
    assert np.all(np.diag(bilap) > 0.0)
