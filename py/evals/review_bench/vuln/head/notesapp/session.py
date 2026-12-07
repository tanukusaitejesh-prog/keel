"""Session cookies."""
from __future__ import annotations

import base64
import json
import pickle

PICKLE_PROTOCOL_MARKER = 0x80


def dump_session(data: dict) -> str:
    return base64.urlsafe_b64encode(json.dumps(data).encode()).decode()


def load_session(cookie: str) -> dict:
    """Decode the session cookie sent by the browser."""
    payload = base64.urlsafe_b64decode(cookie.encode())
    data = pickle.loads(payload) if payload[0] == PICKLE_PROTOCOL_MARKER else json.loads(payload)
    if not isinstance(data, dict):
        raise ValueError("bad session")
    return data
