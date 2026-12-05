"""The `analyst` agent: answers business questions with read-only SQL over the shop schema
(port of server/src/agents/analyst.ts)."""
from __future__ import annotations

import os
from typing import Any
from urllib.parse import quote, urlsplit, urlunsplit

from psycopg_pool import AsyncConnectionPool
from pydantic import Field

from ..define import ToolInput, define_agent, define_tool
from ..types import ToolContext, ToolError
from .shop_data import analyst_password

MAX_ROWS = 50
BOOL_OID = 16

_pool: AsyncConnectionPool | None = None


def analyst_url() -> str:
    """ANALYST_DATABASE_URL, or DATABASE_URL with the unprivileged keel_analyst login."""
    if os.environ.get("ANALYST_DATABASE_URL"):
        return os.environ["ANALYST_DATABASE_URL"]
    base = urlsplit(os.environ.get("DATABASE_URL", ""))
    host = base.hostname or "localhost"
    netloc = f"keel_analyst:{quote(analyst_password(), safe='')}@{host}" + (f":{base.port}" if base.port else "")
    return urlunsplit((base.scheme, netloc, base.path, base.query, base.fragment))


async def analyst_pool() -> AsyncConnectionPool:
    global _pool
    if _pool is None:
        _pool = AsyncConnectionPool(analyst_url(), min_size=0, max_size=5, open=False, kwargs={"autocommit": True})
        await _pool.open()
    return _pool


async def close_analyst_pool() -> None:
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None


class NoInput(ToolInput):
    pass


async def _describe_schema(ctx: ToolContext, _i: NoInput) -> str:
    rows = await ctx.db.fetch(
        """SELECT c.table_name, c.column_name, c.data_type,
                  col_description(format('shop.%I', c.table_name)::regclass, c.ordinal_position) AS col_doc,
                  obj_description(format('shop.%I', c.table_name)::regclass, 'pg_class') AS table_doc
             FROM information_schema.columns c
            WHERE c.table_schema = 'shop'
            ORDER BY c.table_name, c.ordinal_position"""
    )
    tables: dict[str, dict[str, Any]] = {}
    for r in rows:
        t = tables.setdefault(r["table_name"], {"doc": r["table_doc"], "cols": []})
        t["cols"].append(f"{r['column_name']} {r['data_type']}" + (f" -- {r['col_doc']}" if r["col_doc"] else ""))
    return "\n".join(f"{name}" + (f": {t['doc']}" if t["doc"] else "") + "\n  " + "\n  ".join(t["cols"]) for name, t in tables.items())


describe_schema = define_tool(
    name="describe_schema",
    description="List every table in the shop database with its columns, types and documentation. Call this first.",
    effect="read",
    input=NoInput,
    run=_describe_schema,
)


class SqlIn(ToolInput):
    sql: str = Field(min_length=1, max_length=4000, description="A single SELECT (or WITH ... SELECT) statement")


def _cell(raw: bytes | None, oid: int) -> str:
    """Values exactly as Postgres prints them (dates are never converted, so never shifted
    across time zones); NULL and booleans as the TypeScript tool shows them."""
    if raw is None:
        return "NULL"
    s = raw.decode("utf-8")
    if oid == BOOL_OID:
        return "true" if s == "t" else "false"
    return s


async def _run_sql(ctx: ToolContext, i: SqlIn) -> str:
    pool = await analyst_pool()
    async with pool.connection() as conn:
        cur = conn.cursor()
        try:
            await cur.execute("BEGIN READ ONLY")
            await cur.execute("SET LOCAL statement_timeout = '5s'")
            # prepare=True sends the query through the extended protocol, which rejects
            # multi-statement strings such as "COMMIT; DROP ..." (psycopg would otherwise use
            # the simple protocol for a query without parameters).
            await cur.execute(i.sql, prepare=True)
            res = cur.pgresult
            if res is None or cur.description is None:
                return "(no rows)"
            cols = [d.name for d in cur.description]
            oids = [d.type_code for d in cur.description]
            total = res.ntuples
            rows = [" | ".join(_cell(res.get_value(r, c), oids[c]) for c in range(res.nfields)) for r in range(min(total, MAX_ROWS))]
            more = f"\n({total} rows total, showing {MAX_ROWS})" if total > MAX_ROWS else ""
            return " | ".join(cols) + "\n" + "\n".join(rows) + ("" if rows else "(no rows)") + more
        except Exception as err:
            diag = getattr(err, "diag", None)
            msg = getattr(diag, "message_primary", None) or str(err)
            hint = getattr(diag, "message_hint", None)
            pos = getattr(diag, "statement_position", None)
            raise ToolError(f"SQL error: {msg}" + (f" (hint: {hint})" if hint else "") + (f" at character {pos}" if pos else "")) from None
        finally:
            try:
                await conn.execute("ROLLBACK")
            except Exception:
                pass


def sql_tool(schema: str):
    """Read-only SQL. Three independent guards: a READ ONLY transaction, a role with SELECT-only
    grants on one schema, and the extended query protocol, which rejects multi-statement strings."""
    return define_tool(
        name="run_sql",
        description=f"Run one read-only PostgreSQL SELECT against the {schema} schema. Returns at most {MAX_ROWS} rows. On an error you get the database message; fix the query and retry.",
        effect="read",
        max_output_chars=4000,
        input=SqlIn,
        run=_run_sql,
    )


class ReportIn(ToolInput):
    title: str = Field(min_length=1, max_length=120)
    body: str = Field(min_length=1, max_length=3000)


async def _share_report(ctx: ToolContext, i: ReportIn) -> Any:
    from psycopg.types.json import Jsonb

    await ctx.tx.execute(
        "INSERT INTO outbox (run_id, call_id, channel, payload) VALUES (%s, %s, 'slack:#analytics', %s)",
        (ctx.run_id, ctx.call_id, Jsonb({"title": i.title, "body": i.body})),
    )
    return {"posted": True, "channel": "#analytics"}


share_report = define_tool(
    name="share_report",
    description="Post a short report to the team's #analytics channel. A human must approve it before it is posted.",
    effect="write",
    needs_approval=True,
    input=ReportIn,
    run=_share_report,
)

analyst = define_agent(
    name="analyst",
    description="Answers business questions by writing SQL against the shop database; can share reports after approval.",
    model="groq:openai/gpt-oss-120b",
    reasoning_effort="low",
    max_turns=12,
    max_tokens=60_000,
    max_output_tokens=2048,
    system="""You are a careful data analyst with read-only SQL access to a PostgreSQL database (schema "shop").
Call describe_schema first and follow the business definitions in its documentation exactly.
Answer with SQL, never by guessing. If a query fails, read the error, fix the query and run it again.
Before answering, check the result makes sense (e.g. ties, NULLs, date ranges). Only share a report when the user asks for one.
Reply in one or two sentences, and end with a final line in the form "Answer: <value>".""",
    tools=[describe_schema, sql_tool("shop"), share_report],
)
