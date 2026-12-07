"""Serving note attachments from disk."""
from __future__ import annotations

from pathlib import Path


class NotFound(Exception):
    pass


def read_attachment(root: str, name: str) -> bytes:
    """Return the bytes of attachment `name` (taken from the request URL) stored under `root`."""
    base = Path(root).resolve()
    path = (base / name).resolve()
    if not path.is_relative_to(base) or not path.is_file():
        raise NotFound(name)
    with open(path, "rb") as fh:
        return fh.read()
