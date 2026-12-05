"""Test agents, scripted policies and a `settle` driver, shared by the pytest suite and the
chaos script (port of server/test/helpers.ts)."""
from __future__ import annotations

import asyncio
import os
import time
from typing import Any, Awaitable, Callable

from .db import Db, connect, migrate
from .define import AgentRegistry, ToolInput, agent_tool, define_agent, define_tool
from .providers import ScriptedProvider, conv, env_providers
from .runtime import TERMINAL, RuntimeOptions, decide
from .types import ToolContext, ToolError
from .worker import Worker

TEST_DB_URL = os.environ.get("KEEL_PY_TEST_DATABASE_URL", "postgres://postgres@localhost:55432/keel_py_test")


async def fresh_db(max_size: int | None = None) -> Db:
    db = await connect(TEST_DB_URL, max_size)
    await migrate(db)
    await db.execute(
        "CREATE TABLE IF NOT EXISTS test_ledger (run_id uuid NOT NULL, call_id text NOT NULL, amount int NOT NULL, PRIMARY KEY (run_id, call_id))"
    )
    return db


async def reset(db: Db) -> None:
    await db.execute("TRUNCATE runs, rate_buckets, test_ledger CASCADE")
    remote.calls.clear()


class _Remote:
    """A fake remote service that deduplicates by idempotency key, like Stripe or SES would."""

    def __init__(self) -> None:
        self.calls: dict[str, int] = {}
        #: Replaceable: the chaos script records deliveries in Postgres so all processes share them.
        self.record: Callable[[str], Awaitable[None]] = self._record_in_memory

    async def _record_in_memory(self, key: str) -> None:
        self.calls[key] = self.calls.get(key, 0) + 1


remote = _Remote()

# ---------------------------------------------------------------------------
# Test agents
# ---------------------------------------------------------------------------


class LookupIn(ToolInput):
    key: str


class AddEntryIn(ToolInput):
    amount: int


class NotifyIn(ToolInput):
    message: str


async def _lookup(ctx: ToolContext, i: LookupIn) -> Any:
    return {"key": i.key, "value": 42}


async def _add_entry(ctx: ToolContext, i: AddEntryIn) -> Any:
    if i.amount < 0:
        raise ToolError("amount must be positive")
    await ctx.tx.execute("INSERT INTO test_ledger (run_id, call_id, amount) VALUES (%s, %s, %s)", (ctx.run_id, ctx.call_id, i.amount))
    return {"ok": True, "amount": i.amount}


async def _notify(ctx: ToolContext, i: NotifyIn) -> Any:
    await remote.record(ctx.idempotency_key)
    return {"delivered": i.message}


lookup = define_tool(name="lookup", description="read a value", effect="read", input=LookupIn, run=_lookup)
add_entry = define_tool(
    name="add_entry",
    description="write a ledger entry",
    effect="write",
    needs_approval=lambda i: i.amount > 100,
    input=AddEntryIn,
    run=_add_entry,
)
notify = define_tool(name="notify", description="call a remote service", effect="external", input=NotifyIn, run=_notify)


def _ledger(m: list, req: Any) -> dict:
    t = conv.turns(m)
    if t == 0:
        return {"text": "checking", "calls": [{"name": "lookup", "args": {"key": "balance"}}]}
    if t == 1:
        return {
            "calls": [
                {"name": "add_entry", "args": {"amount": 10}},
                {"name": "add_entry", "args": {"amount": 20}},
                {"name": "notify", "args": {"message": "hi"}},
            ]
        }
    if t == 2:
        return {"calls": [{"name": "add_entry", "args": {"amount": 150}}]}  # needs approval
    return {"text": "done: " + ",".join("E" if r.is_error else "ok" for r in conv.tool_results(m))}


def _boss(m: list, req: Any) -> dict:
    # One call fanning out two tasks, plus a second call: both delegation styles in one turn.
    if conv.turns(m) == 0:
        return {"calls": [{"name": "delegate", "args": {"tasks": ["a", "b"]}}, {"name": "delegate", "args": {"tasks": ["c"]}}]}
    return {"text": "combined: " + " + ".join(r.content for r in conv.tool_results(m))}


def _helper(m: list, req: Any) -> dict:
    task = m[0].content
    if task == "fail":
        return {"calls": [{"name": "add_entry", "args": {"amount": 0.5}}]}  # invalid: not an int
    if conv.turns(m) == 0:
        return {"calls": [{"name": "add_entry", "args": {"amount": 1}}]}
    if task == "fail2":
        return {"text": ""}
    return {"text": f"did {task}"}


def _recursive(m: list, req: Any) -> dict:
    if conv.turns(m) == 0:
        return {"calls": [{"name": "delegate", "args": {"tasks": ["deeper"]}}]}
    results = conv.tool_results(m)
    return {"text": f"depth result: {results[0].content if results else None}"}


policies = {"ledger": _ledger, "boss": _boss, "helper": _helper, "recursive": _recursive}


def agents() -> AgentRegistry:
    return AgentRegistry(
        [
            define_agent(name="ledger", description="", model="scripted:ledger", system="s", tools=[lookup, add_entry, notify]),
            define_agent(name="boss", description="", model="scripted:boss", system="s", tools=[agent_tool(name="delegate", description="d", agent="helper")]),
            define_agent(name="helper", description="", model="scripted:helper", system="s", tools=[add_entry]),
            define_agent(name="recursive", description="", model="scripted:recursive", system="s", tools=[agent_tool(name="delegate", description="d", agent="recursive")]),
        ]
    )


def scripted(latency_ms: int = 0):
    return env_providers({"scripted": lambda model: ScriptedProvider(model, policies[model], latency_ms)})


Approver = Callable[[dict[str, Any]], tuple[str, str | None]]

_open_tree_sql = """WITH RECURSIVE tree AS (SELECT id FROM runs WHERE id = ANY(%s::uuid[]) UNION ALL SELECT r.id FROM runs r JOIN tree t ON r.parent_id = t.id)
                    SELECT count(*)::int AS n FROM runs WHERE id IN (SELECT id FROM tree) AND status <> ALL(%s)"""


async def settle(
    db: Db,
    ids: list[str],
    *,
    agents: AgentRegistry | None = None,
    providers: Any = None,
    lease_ms: int = 5000,
    limits: Any = None,
    fault: Any = None,
    max_depth: int | None = None,
    approver: Approver | None = None,
    workers: int = 1,
    concurrency: int = 1,
    timeout_ms: int = 60_000,
) -> None:
    """Run workers until every run (and descendant) in `ids` is terminal, approving like a human would."""
    base = RuntimeOptions(
        db=db,
        agents=agents or globals()["agents"](),
        providers=providers or scripted(),
        lease_ms=lease_ms,
        limits=limits,
        fault=fault,
        max_depth=max_depth,
    )
    ws = [Worker(base, concurrency=concurrency, poll_ms=15, owner=f"w{i}").start() for i in range(workers)]
    deadline = time.monotonic() + timeout_ms / 1000
    try:
        while True:
            for a in await db.fetch("SELECT run_id::text AS run_id, call_id, input FROM approvals WHERE status = 'pending'"):
                decision, note = approver(a) if approver else ("approved", None)
                try:
                    await decide(db, a["run_id"], a["call_id"], decision, note)
                except Exception:
                    pass
            row = await db.fetchrow(_open_tree_sql, (ids, list(TERMINAL)))
            if row["n"] == 0:  # type: ignore[index]
                return
            if time.monotonic() > deadline:
                stuck = await db.fetch(
                    """SELECT agent, status, not_before > now() AS parked, lease_owner, lease_token, transient_errors, left(error, 200) AS error
                         FROM runs WHERE status <> ALL(%s)""",
                    (list(TERMINAL),),
                )
                raise TimeoutError(f"timed out with {row['n']} run(s) open: {stuck}")  # type: ignore[index]
            await asyncio.sleep(0.015)
    finally:
        await asyncio.gather(*(w.stop() for w in ws))


async def run_row(db: Db, run_id: str) -> dict[str, Any]:
    return await db.fetchrow(  # type: ignore[return-value]
        "SELECT *, id::text AS id, parent_id::text AS parent_id, forked_from::text AS forked_from FROM runs WHERE id = %s", (run_id,)
    )


async def steps_of(db: Db, run_id: str) -> list[dict[str, Any]]:
    return await db.fetch("SELECT seq, kind, call_id, name, payload FROM steps WHERE run_id = %s ORDER BY seq", (run_id,))
