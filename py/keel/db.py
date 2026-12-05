"""PostgreSQL access: a connection pool, transactions, schema migration and transient-error checks.

Every connection is in autocommit mode, so a bare ``db.execute`` is one statement in its own
transaction (like ``pool.query`` in node-postgres) and ``transaction()`` opens an explicit one.
"""
from __future__ import annotations

import asyncio
import hashlib
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool, PoolTimeout

SCHEMA = Path(__file__).with_name("schema.sql")


def new_event_loop() -> asyncio.AbstractEventLoop:
    """psycopg's async mode needs a selector event loop, which is not the default on Windows."""
    if sys.platform == "win32":
        return asyncio.SelectorEventLoop()
    return asyncio.new_event_loop()


def run(coro: Any) -> Any:
    """asyncio.run with an event loop psycopg can use on every platform."""
    return asyncio.run(coro, loop_factory=new_event_loop)


class Db:
    """A small wrapper over an async psycopg pool with node-postgres-like helpers."""

    def __init__(self, url: str, max_size: int | None = None):
        self.url = url
        self.pool = AsyncConnectionPool(
            url,
            min_size=1,
            max_size=max_size or int(os.environ.get("PG_POOL_MAX", "20")),
            kwargs={"autocommit": True, "row_factory": dict_row},
            open=False,
            timeout=30,
        )

    async def open(self) -> "Db":
        await self.pool.open(wait=True)
        return self

    async def close(self) -> None:
        await self.pool.close()

    async def fetch(self, sql: str, params: Any = None) -> list[dict[str, Any]]:
        async with self.pool.connection() as conn:
            cur = await conn.execute(sql, params)
            return await cur.fetchall() if cur.description else []

    async def fetchrow(self, sql: str, params: Any = None) -> dict[str, Any] | None:
        rows = await self.fetch(sql, params)
        return rows[0] if rows else None

    async def execute(self, sql: str, params: Any = None) -> int:
        """Run one statement; returns the affected row count."""
        async with self.pool.connection() as conn:
            cur = await conn.execute(sql, params)
            return cur.rowcount

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator["Tx"]:
        """BEGIN ... COMMIT; an exception rolls back and propagates."""
        async with self.pool.connection() as conn:
            async with conn.transaction():
                yield Tx(conn)


class Tx:
    """One open transaction. Tools with effect "write" receive this as ``ctx.tx``."""

    def __init__(self, conn: psycopg.AsyncConnection):
        self.conn = conn

    async def fetch(self, sql: str, params: Any = None) -> list[dict[str, Any]]:
        cur = await self.conn.execute(sql, params)
        return await cur.fetchall() if cur.description else []

    async def fetchrow(self, sql: str, params: Any = None) -> dict[str, Any] | None:
        rows = await self.fetch(sql, params)
        return rows[0] if rows else None

    async def execute(self, sql: str, params: Any = None) -> int:
        cur = await self.conn.execute(sql, params)
        return cur.rowcount


async def connect(url: str | None = None, max_size: int | None = None) -> Db:
    url = url or os.environ.get("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL is not set")
    return await Db(url, max_size).open()


async def migrate(db: Db) -> None:
    """Apply schema.sql if it changed since the last migration (same hash check as the TS runtime,
    so both implementations can share one database)."""
    sql = SCHEMA.read_bytes()
    digest = hashlib.sha256(sql).hexdigest()
    async with db.pool.connection() as conn:
        await conn.execute("SELECT pg_advisory_lock(727101)")
        try:
            await conn.execute("CREATE TABLE IF NOT EXISTS schema_meta (id int PRIMARY KEY CHECK (id = 1), hash text NOT NULL)")
            cur = await conn.execute("SELECT hash FROM schema_meta WHERE id = 1")
            row = await cur.fetchone()
            if row and row["hash"] == digest:
                return
            async with conn.transaction():
                await conn.execute(sql.decode("utf-8"))  # type: ignore[arg-type]
                await conn.execute(
                    "INSERT INTO schema_meta (id, hash) VALUES (1, %s) ON CONFLICT (id) DO UPDATE SET hash = EXCLUDED.hash",
                    (digest,),
                )
        finally:
            await conn.execute("SELECT pg_advisory_unlock(727101)")


TRANSIENT_SQLSTATES = {"40P01", "40001", "55P03", "57P01", "57P02", "57P03", "53300"}


def is_transient_db_error(err: BaseException) -> bool:
    """Deadlocks, serialization failures, dropped connections, an exhausted pool: safe to retry."""
    if isinstance(err, PoolTimeout):
        return True
    if isinstance(err, psycopg.Error):
        code = getattr(err, "sqlstate", None)
        if code and (code in TRANSIENT_SQLSTATES or code.startswith("08")):
            return True
        if isinstance(err, (psycopg.OperationalError, psycopg.InterfaceError)) and code is None:
            return True  # connection closed / lost, no server-side code
    if isinstance(err, ConnectionError):  # reset, refused, broken pipe
        return True
    return False


def load_env(path: str | os.PathLike[str] | None = None) -> None:
    """Load KEY=VALUE lines from the repository's .env (or KEEL_ENV_FILE) without overriding the environment."""
    file = Path(path or os.environ.get("KEEL_ENV_FILE") or Path(__file__).resolve().parents[2] / ".env")
    if not file.exists():
        return
    for line in file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
