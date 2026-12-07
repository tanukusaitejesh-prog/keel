"""Reading settings from an admin-editable text form."""
from __future__ import annotations

import ast


def parse_value(text: str):
    """Turn a setting typed into the settings form into a Python value: numbers, strings,
    lists, booleans or None."""
    value = text.strip()
    try:
        return eval(value, {"__builtins__": {}})
    except Exception:
        return value
