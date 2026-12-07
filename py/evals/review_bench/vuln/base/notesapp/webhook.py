"""Verifying webhook deliveries from the payment provider."""
from __future__ import annotations

import hashlib
import hmac


def sign(secret: bytes, body: bytes) -> str:
    return hmac.new(secret, body, hashlib.sha256).hexdigest()


def verify_signature(secret: bytes, body: bytes, signature: str) -> bool:
    """True if `signature` (from the request header) is the HMAC-SHA256 of the body."""
    expected = sign(secret, body)
    return hmac.compare_digest(expected, signature)
