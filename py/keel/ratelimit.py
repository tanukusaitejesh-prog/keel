"""Token bucket in Postgres, shared by every worker process, one per provider:model.

Workers reserve an estimate before calling the model and reconcile with the real usage
afterwards. When the bucket is short, the caller parks the run (not_before) instead of
sleeping, so no worker slot is held while waiting.
"""
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from typing import Any, Callable, Protocol

from .db import Db


class Limits(Protocol):
    def tpm(self, key: str) -> float | None:
        """Tokens per minute for a provider:model key, or None for unlimited."""


@dataclass
class StaticLimits:
    fn: Callable[[str], float | None]

    def tpm(self, key: str) -> float | None:
        return self.fn(key)


def env_limits() -> Limits:
    """TPM_<PROVIDER_MODEL> for one model, else <PROVIDER>_TPM (e.g. GROQ_TPM=8000)."""

    def tpm(key: str) -> float | None:
        provider = key.split(":")[0].upper()
        specific = os.environ.get("TPM_" + re.sub(r"[^A-Z0-9]", "_", key.upper()))
        raw = specific if specific is not None else os.environ.get(f"{provider}_TPM")
        try:
            v = float(raw) if raw is not None else math.nan
        except ValueError:
            return None
        return v if math.isfinite(v) and v > 0 else None

    return StaticLimits(tpm)


async def reserve(db: Db, key: str, tpm: float, tokens: int) -> tuple[float, int]:
    """Try to take `tokens` from the bucket. Returns (reserved, wait_ms): how many tokens were
    reserved (to reconcile later) and, if none could be, how long to wait."""
    # A request larger than the whole bucket could never run; let it through when the bucket is full.
    want = min(tokens, tpm)
    refill = tpm / 60
    async with db.transaction() as tx:
        await tx.execute(
            "INSERT INTO rate_buckets (key, capacity, tokens, refill_per_sec) VALUES (%s, %s, %s, %s) ON CONFLICT (key) DO NOTHING",
            (key, tpm, tpm, refill),
        )
        row = await tx.fetchrow(
            """SELECT least(%s::float8, tokens + extract(epoch FROM clock_timestamp() - updated_at)::float8 * %s::float8) AS available
                 FROM rate_buckets WHERE key = %s FOR UPDATE""",
            (tpm, refill, key),
        )
        available = float(row["available"])  # type: ignore[index]
        ok = available >= want
        await tx.execute(
            "UPDATE rate_buckets SET tokens = %s, capacity = %s, refill_per_sec = %s, updated_at = clock_timestamp() WHERE key = %s",
            (available - want if ok else available, tpm, refill, key),
        )
    if ok:
        return want, 0
    return 0, math.ceil((want - available) / refill * 1000)


async def reconcile(db: Db, key: str, delta: float) -> None:
    """Correct the bucket once the real usage is known: delta = actual - reserved.
    It may go negative (the debt is paid by waiting) but never above capacity."""
    if not delta:
        return
    await db.execute("UPDATE rate_buckets SET tokens = least(capacity, tokens - %s) WHERE key = %s", (delta, key))


async def drain(db: Db, key: str) -> None:
    """Drain the bucket after the provider itself said 429, so other workers back off too."""
    await db.execute("UPDATE rate_buckets SET tokens = least(tokens, 0), updated_at = clock_timestamp() WHERE key = %s", (key,))


def estimate_tokens(payload: Any, max_output: int) -> int:
    """Rough token estimate for a request: ~4 characters per token plus the output allowance."""
    return math.ceil(len(json.dumps(payload, separators=(",", ":"), ensure_ascii=False, default=_jsonable)) / 4) + min(max_output, 1024)


def _jsonable(o: Any) -> Any:
    to_json = getattr(o, "to_json", None)
    if callable(to_json):
        return to_json()
    raise TypeError(f"not JSON serializable: {type(o).__name__}")
