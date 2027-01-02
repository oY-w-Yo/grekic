"""Compare the recurrence, Newton expansion and delivered kernel expansion."""

import numpy as np

from ..collocation.collocator import GreKCollocator, _selected_blocks
from ..collocation.evaluation import _divide_by_scales, product
from ..greedy.history import rms
from ..kernel.kernels import _checked_point_product


def _metrics(residual):
    maximum = float(np.max(np.abs(residual)))
    return {"residual_rmse": rms(residual, maximum), "residual_max": maximum}


def _comparison(newton, representer, delta):
    index = int(np.argmax(np.abs(delta)))
    maximum = abs(float(delta[index]))
    return {
        "newton": _metrics(newton),
        "representer": _metrics(representer),
        "discrepancy_argmax": index,
        "discrepancy_max": maximum,
        "discrepancy_rmse": rms(delta, maximum),
    }


def _kernel_values(solver, state, t, scales):
    data = solver._data
    indices = state.selected_candidate_indices[: state.n_selected]
    if t == solver.retained_iteration_:
        c = solver._selected_kernel_coefficients
    else:
        try:
            c = state.kernel_coefficients()
        except FloatingPointError as exc:
            raise FloatingPointError(f"Iteration {t} back substitution: {exc}") from exc
        if scales is not None:
            c = _divide_by_scales(
                c,
                scales[indices],
                indices=indices,
                name=f"Iteration {t} scale restoration",
            )
    if isinstance(solver, GreKCollocator):
        groups, vectors = _selected_blocks(data, indices, c)
        return np.concatenate(
            [product(solver.kernel, g.X, g.L, groups, vectors) for g in data.groups]
        )
    return _checked_point_product(solver.kernel, data.X, data.X[indices], c)


def _differences(y, newton, representer, t):
    # Both signed residual arrays are required in original units.
    with np.errstate(over="ignore", invalid="ignore"):
        raw = y - newton, y - representer, newton - representer
    for name, value in zip(
        ("Newton residual", "representer residual", "discrepancy"), raw
    ):
        if not np.isfinite(value).all():
            raise FloatingPointError(
                f"Iteration {t} non-finite {name} in original units."
            )
    return raw


def verify_iteration(solver, t):
    """Check all training rows at a retained iteration without updating prediction records."""
    solver._require_state()
    state = solver._state.at_iteration(t)
    k = state.n_selected
    collocation = isinstance(solver, GreKCollocator)
    scales = solver._scales if collocation else None
    y = solver._data.targets if collocation else solver._data.y
    if k:
        # Stored columns already include the actual normalization factors.
        newton = state.basis_values[:, :k] @ state.newton_coefficients[:k]
        if scales is not None:
            newton *= scales
        representer = _kernel_values(solver, state, t, scales)
    else:
        newton = representer = np.zeros_like(y)
    raw = _differences(y, newton, representer, t)
    rn, rk, delta = raw
    report = {
        "iteration": int(t),
        "n_selected": k,
        "newton_residual": rn,
        "representer_residual": rk,
        "raw": _comparison(rn, rk, delta),
    }
    comparison = report["raw"]
    if scales is not None:
        with np.errstate(over="ignore"):
            normalized = tuple(v / scales for v in raw)
        if not all(np.isfinite(v).all() for v in normalized):
            raise FloatingPointError(
                f"Iteration {t} normalized residual or discrepancy overflow."
            )
        comparison = report["normalized"] = _comparison(*normalized)
    metrics = (
        solver.history_.records[int(t) - 1].quality() if t else solver._initial_quality
    )
    comparison["recorded"] = {
        name: val
        for name, val in (metrics or {}).items()
        if name.startswith("residual_")
    }
    return report
