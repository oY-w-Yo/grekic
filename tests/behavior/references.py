"""Small independent references. No GreKIC imports or test tolerances."""

import numpy as np


def gaussian(x, y, gamma):
    """Gaussian matrix for one-dimensional coordinates."""
    return np.exp(-gamma * (x[:, None] - y) ** 2)


def solve_prefix(gram, targets, indices):
    """Solve the selected system in original units and form the Schur diagonal."""
    K = gram[np.ix_(indices, indices)]
    c = np.linalg.solve(K, targets[indices])
    r = targets - gram[:, indices] @ c
    p2 = gram.diagonal() - np.diag(
        gram[:, indices] @ np.linalg.solve(K, gram[indices, :])
    )
    p2[indices] = 0.0
    return c, r, p2


def projection(W, f, indices):
    """QR of physical vectors, independently of Gram/Newton recursion."""
    Q, R = np.linalg.qr(W[indices].T, mode="reduced")
    Q *= np.sign(R.diagonal())
    B = W @ Q
    coefficients = Q.T @ f
    error = f - Q @ coefficients
    power = np.linalg.norm(W - B @ Q.T, axis=1)
    return B, coefficients, W @ error, power, np.linalg.norm(error)


def directional_difference(function, points, directions, h=1e-5):
    """Centered difference at one site at a time, retaining the row order."""
    rows = []
    for x, direction in zip(points, directions):
        step = h * direction[None, :]
        rows.append(
            (function(x[None, :] + step)[0] - function(x[None, :] - step)[0]) / (2 * h)
        )
    return np.stack(rows)


def laplacian_difference(function, points, h=1e-4):
    """Sum pure second differences over the coordinates of the first argument."""
    center = function(points)
    result = np.zeros_like(center)
    for i in range(points.shape[1]):
        step = np.zeros_like(points)
        step[:, i] = h
        result += (function(points + step) - 2 * center + function(points - step)) / (
            h * h
        )
    return result
