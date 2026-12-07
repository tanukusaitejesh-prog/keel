"""Reading settings from an admin-editable text form."""
from __future__ import annotations

import ast


def parse_value(text: str):
    """Turn a setting typed into the settings form into a Python value: numbers, strings,
    lists, booleans or None."""
    text = text.strip()
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text
