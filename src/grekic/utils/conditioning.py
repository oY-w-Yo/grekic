"""Spectral condition estimate for a real SPD matrix."""

import warnings

import numpy as np

from .validation import _as_finite_float_array


def estimate_cond(A):
    """Estimate the eigenvalue ratio. The caller supplies an SPD matrix."""
    gram = _as_finite_float_array(A, name="A")
    if gram.ndim != 2 or not len(gram) or len(gram) != gram.shape[1]:
        raise ValueError("A must be a nonempty square matrix.")
    # A finite Gram matrix need not have representable eigenvalues.
    # The condition number is invariant under positive scalar multiplication.
    magnitude = max(float(gram.max()), -float(gram.min()))
    limits = np.finfo(float)
    if magnitude >= limits.max / len(gram) or 0 < magnitude < limits.tiny:
        gram = gram / magnitude
    # In the usual symmetric case, avoid both overflow and subnormal rounding.
    if not np.array_equal(gram, gram.T):
        average = gram * 0.5 + gram.T * 0.5
        np.fill_diagonal(average, gram.diagonal())
        gram = average
    eig = np.linalg.eigvalsh(gram)
    if eig[0] <= 0.0:
        warnings.warn(
            "Nonpositive smallest eigenvalue. Cannot reliably estimate "
            "the condition number at this precision.",
            RuntimeWarning,
            stacklevel=2,
        )
        return np.nan
    with np.errstate(over="ignore"):
        estimate = float(eig[-1] / eig[0])
    if not np.isfinite(estimate):
        warnings.warn(
            "Condition estimate exceeds floating-point range.",
            RuntimeWarning,
            stacklevel=2,
        )
        return np.nan
    return estimate
