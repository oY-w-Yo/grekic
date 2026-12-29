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
    p2 = gram.diagonal() - np.diag(gram[:, indices] @ np.linalg.solve(K, gram[indices, :]))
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
