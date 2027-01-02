"""Block operations on ordered groups of functionals."""

import numpy as np

from ..utils.validation import _checked_result


def _divide_by_scales(values, scales, *, name, indices=None):
    """Divide by validated positive scales. Small nonzero subnormals are valid."""
    with np.errstate(over="ignore", under="ignore"):
        result = values / scales
    lost = ~np.isfinite(result) | ((result == 0) & (values != 0))
    if np.any(lost):
        i = int(np.argmax(lost))
        index = i if indices is None else indices[i]
        raise FloatingPointError(
            f"{name} outside the nonzero float64 range during scaling at index {index}."
        )
    return result


def matrix(kernel, rows, columns):
    """Assemble explicitly requested blocks, independent of targets."""
    return np.block(
        [
            [
                _checked_result(
                    kernel.op_eval(x.X, y.X, x.L, y.L), (len(x.X), len(y.X))
                )
                for y in columns
            ]
            for x in rows
        ]
    )


def diagonal(kernel, groups):
    return np.concatenate(
        [
            _checked_result(
                kernel.op_diagonal(g.X, g.L), (len(g.X),), "Operator diagonal"
            )
            for g in groups
        ]
    )


def training_columns(kernel, groups, offsets, scales=None):
    """Bind the block layout once and request only the chosen column."""

    def column(j):
        k = int(np.searchsorted(offsets, j, side="right")) - 1
        index = j - offsets[k]
        row = slice(index, index + 1)
        source = groups[k]
        Y, M = source.X[row], source.L.restrict(row)
        out = np.empty(offsets[-1])
        for a, b, g in zip(offsets, offsets[1:], groups):
            raw = kernel.op_eval(g.X, Y, g.L, M)
            out[a:b] = _checked_result(raw, (len(g.X), 1), "Operator column")[:, 0]
        if scales is not None:
            out /= scales[j]
            out /= scales
            if not np.isfinite(out).all():
                raise FloatingPointError("Non-finite normalized kernel column.")
        return out

    return column


def product(kernel, X, L, groups, coefficients):
    """Apply one row block to grouped columns with aligned coefficients."""
    if not len(X):
        return np.empty(0)
    out = np.zeros(len(X))
    for group, c in zip(groups, coefficients):
        raw = kernel.op_eval_prod(X, group.X, c, L, group.L)
        out += _checked_result(raw, out.shape, "Operator product")
    if len(groups) > 1 and not np.isfinite(out).all():
        raise FloatingPointError("Non-finite sum of operator products.")
    return out
