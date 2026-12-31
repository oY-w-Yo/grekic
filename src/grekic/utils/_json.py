"""Structural conversion and strict JSON validation for research summaries."""

import json
import math
from collections.abc import Mapping
from copy import deepcopy

import numpy as np


def _text(value):
    # A custom formatter can mutate its input or raise an arbitrary exception.
    try:
        return str(deepcopy(value))
    except Exception:  # noqa: BLE001 - custom formatters have no common error type
        return f"<{type(value).__name__}>"


def _key_name(key, active):
    if isinstance(key, str):
        name = str.__str__(key)
    elif isinstance(key, int):
        name = str(_json_value(key, active))
    else:
        name = str.__str__(_text(key))
    # A surrogate pair and its Unicode character have the same JSON spelling.
    return name if name.isascii() else json.loads(json.dumps(name))


def _mapping(values, active):
    # Reserve original text keys before naming converted ones.
    result = {}
    pending = []
    for key, item in values.items():
        name = _key_name(key, active)
        if type(key) is str and key == name:
            result[name] = _json_value(item, active)
        else:
            pending.append((name, item))
    for name, item in pending:
        key = name
        suffix = 2
        while key in result:
            key = f"{name}#{suffix}"
            suffix += 1
        result[key] = _json_value(item, active)
    return result


def _json_value(value, active):
    if isinstance(value, np.generic):
        try:
            value = value.item()
        except (TypeError, ValueError, OverflowError):
            return _text(value)
    # longdouble.item() can still be a NumPy scalar.
    if isinstance(value, np.longdouble):
        number = float(value)
        if np.isfinite(value) and np.longdouble(number) != value:
            return _text(value)
        value = number
    if isinstance(value, str):
        return str.__str__(value)
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, float):
        number = float.__float__(value)
        return number if math.isfinite(number) else str(number)
    if isinstance(value, int):
        value = int.__int__(value)
        # Use the encoder's decimal conversion under the current interpreter limit.
        try:
            int.__repr__(value)
        except ValueError:
            return "int_overflow" if value > 0 else "-int_overflow"
        return value

    if not isinstance(value, (np.ndarray, Mapping, list, tuple, set, frozenset)):
        return _text(value)
    # Cut only cycles on this path. Shared values still appear under every key.
    if id(value) in active:
        return f"<{type(value).__name__}>"
    if type(value) not in (dict, list, tuple, set, frozenset, np.ndarray):
        # Reading a user container (e.g. ChainMap) may write to its backing data.
        memo = {}
        try:
            value = deepcopy(value, memo)
        except Exception:  # noqa: BLE001 - custom copy hooks may fail
            return _text(value)
        # Recognize back-references inside the copy without sharing source objects.
        active = active | {id(memo[parent]) for parent in active if parent in memo}
    identity = id(value)
    active.add(identity)
    try:
        if isinstance(value, np.ndarray):
            return _json_value(value.tolist(), active)
        if isinstance(value, Mapping):
            return _mapping(value, active)
        return [_json_value(item, active) for item in value]
    except Exception:  # noqa: BLE001 - user containers may fail during iteration
        return _text(value)
    finally:
        active.remove(identity)


def json_summary(fields):
    """Build an independent, strict JSON tree from the available records."""
    summary = _json_value(fields, set())
    json.dumps(summary, allow_nan=False)
    return summary
