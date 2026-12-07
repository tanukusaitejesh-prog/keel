"""Session cookies."""
from __future__ import annotations

import base64
import json


def dump_session(data: dict) -> str:
    return base64.urlsafe_b64encode(json.dumps(data).encode()).decode()


def load_session(cookie: str) -> dict:
    """Decode the session cookie sent by the browser."""
    raw = base64.urlsafe_b64decode(cookie.encode())
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("bad session")
    return data
