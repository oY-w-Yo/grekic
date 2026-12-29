"""Optional duplicate reporting and stable row maps for both training formats."""

from typing import NamedTuple

import numpy as np


class DuplicateGroup(NamedTuple):
    """Original row indices of one observation and whether targets disagree."""

    indices: tuple[int, ...]
    conflicting_targets: bool


def _report(groups, targets):
    return tuple(
        DuplicateGroup(tuple(rows), any(targets[i] != targets[rows[0]] for i in rows[1:]))
        for rows in sorted(groups, key=lambda group: group[0])
    )


def _row_maps(n, duplicates):
    """Map each source row to its first occurrence, then to the compact index."""
    first = np.arange(n)
    for group in duplicates:
        if group.conflicting_targets:
            raise ValueError(f"Conflicting targets for duplicate rows {group.indices}.")
        first[list(group.indices[1:])] = group.indices[0]
    keep = np.flatnonzero(first == np.arange(n))
    inverse = np.empty(n, dtype=int)
    inverse[keep] = np.arange(len(keep))
    return keep, inverse[first]
