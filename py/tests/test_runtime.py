"""Port of server/test/runtime.test.ts: the same scenarios against a real Postgres."""
from __future__ import annotations

import asyncio
import json
import re
from datetime import datetime, timezone

import pytest

from conftest import db_test
from keel.db import Db
from keel.providers import ScriptedProvider, conv, env_providers
from keel.providers.openai_compat import parse_args, retry_after_ms
from keel.ratelimit import StaticLimits
from keel.runtime import (
    ConflictError,
    RuntimeOptions,
    SimulatedCrash,
    cancel_run,
    claim_run,
    execute_run,
    fork_run,
    replay,
    start_run,
)
from keel.testing import agents, policies, remote, reset, run_row, scripted, settle, steps_of
from keel.types import ModelTurn, RateLimited, TransientModelError

reg = agents()


def opts(db: Db, **kw) -> RuntimeOptions:
    return RuntimeOptions(db=db, agents=reg, providers=kw.pop("providers", scripted()), lease_ms=kw.pop("lease_ms", 5000), **kw)


async def start(db: Db, agent: str, input: str = "go") -> str:
    return await start_run(db, reg, agent, input)


async def ledger(db: Db) -> list[int]:
    return [r["amount"] for r in await db.fetch("SELECT amount FROM test_ledger ORDER BY amount")]


class Provider:
    """A provider built from a function, like the inline ModelProvider objects in the TS tests."""

    provider = "scripted"
    model = "ledger"

    def __init__(self, fn):
        self.fn = fn

    async def complete(self, req):
        return await self.fn(req)


# ---------------------------------------------------------------------------
# single agent
# ---------------------------------------------------------------------------


@db_test
async def test_runs_read_write_external_tools_pausing_for_approval_only_when_the_predicate_says_so(db: Db):
    id = await start(db, "ledger")
    run = await claim_run(db, "w", 5000)
    assert await execute_run(run, "w", opts(db)) == "paused"
    # The two small entries and the notification already ran; the 150 entry waits for a human.
    assert await ledger(db) == [10, 20]
    assert (await run_row(db, id))["status"] == "awaiting_approval"
    pending = await db.fetch("SELECT input FROM approvals WHERE status = 'pending'")
    assert pending == [{"input": {"amount": 150}}]

    await settle(db, [id])
    r = await run_row(db, id)
    assert r["status"] == "succeeded"
    assert r["result"] == "done: ok,ok,ok,ok,ok"
    assert await ledger(db) == [10, 20, 150]
    assert list(remote.calls.values()) == [1]


@db_test
async def test_a_rejected_call_becomes_an_error_result_with_the_reviewers_note(db: Db):
    id = await start(db, "ledger")
    await settle(db, [id], approver=lambda a: ("rejected", "too large"))
    steps = await steps_of(db, id)
    rejected = next(s for s in steps if (s["payload"].get("args") or {}).get("amount") == 150)
    assert rejected["payload"]["isError"] is True
    assert "too large" in rejected["payload"]["content"]
    assert await ledger(db) == [10, 20]
    assert (await run_row(db, id))["result"] == "done: ok,ok,ok,ok,E"


@db_test
async def test_returns_unknown_tools_invalid_json_and_schema_violations_to_the_model(db: Db):
    def policy(m, req):
        if conv.turns(m) == 0:
            return {
                "calls": [
                    {"name": "nope", "args": {}},
                    {"name": "add_entry", "args": {"__invalid_json": "{amount:"}},
                    {"name": "add_entry", "args": {"amount": "ten"}},
                    {"name": "add_entry", "args": {"amount": -5}},
                ]
            }
        return {"text": " | ".join(r.content[:20] for r in conv.last_results(m))}

    providers = env_providers({"scripted": lambda model: ScriptedProvider(model, policy)})
    id = await start(db, "ledger")
    await settle(db, [id], providers=providers)
    r = await run_row(db, id)
    assert r["status"] == "succeeded"
    assert r["result"] == 'Unknown tool "nope". | Your arguments were  | Invalid arguments: a | amount must be posit'
    assert await ledger(db) == []


@db_test
async def test_enforces_turn_and_token_budgets(db: Db):
    id = await start(db, "ledger")
    await db.execute("UPDATE runs SET max_turns = 2 WHERE id = %s", (id,))
    id2 = await start(db, "ledger")
    await db.execute("UPDATE runs SET max_tokens = 10 WHERE id = %s", (id2,))
    await settle(db, [id, id2])
    assert "turn budget exhausted" in (await run_row(db, id))["error"]
    assert "token budget exhausted" in (await run_row(db, id2))["error"]


# ---------------------------------------------------------------------------
# multi-agent
# ---------------------------------------------------------------------------


@db_test
async def test_fans_out_sub_agents_in_parallel_sleeps_without_a_worker_and_resumes(db: Db):
    id = await start(db, "boss")
    run = await claim_run(db, "w", 5000)
    assert await execute_run(run, "w", opts(db)) == "waiting"
    parent = await run_row(db, id)
    assert parent["status"] == "waiting"
    assert parent["lease_owner"] is None
    kids = await db.fetch("SELECT input, depth, status FROM runs WHERE parent_id = %s ORDER BY input", (id,))
    assert kids == [{"input": x, "depth": 1, "status": "queued"} for x in ("a", "b", "c")]  # all spawned at once

    await settle(db, [id], workers=2, concurrency=2)
    done = await run_row(db, id)
    assert done["status"] == "succeeded"
    # The two-task call returns both results, labelled by task; the single-task call returns its result as is.
    assert done["result"] == "combined: [1] a\ndid a\n\n[2] b\ndid b + did c"
    tasks = await db.fetch("SELECT parent_call_id, parent_task_index, input FROM runs WHERE parent_id = %s ORDER BY 1, 2", (id,))
    assert tasks == [
        {"parent_call_id": "call_0_0", "parent_task_index": 0, "input": "a"},
        {"parent_call_id": "call_0_0", "parent_task_index": 1, "input": "b"},
        {"parent_call_id": "call_0_1", "parent_task_index": 0, "input": "c"},
    ]
    assert await ledger(db) == [1, 1, 1]


def _boss_and_helper(boss_first_turn, boss_answer):
    def factory(model):
        def policy(m, req):
            if model == "boss":
                return boss_first_turn if conv.turns(m) == 0 else {"text": boss_answer(m)}
            task = m[0].content
            if task == "fail":
                return {"calls": [{"name": "add_entry", "args": {"amount": 0.5}}]}
            return {"calls": [{"name": "add_entry", "args": {"amount": 1}}]} if conv.turns(m) == 0 else {"text": "fine"}

        return ScriptedProvider(model, policy)

    return env_providers({"scripted": factory})


@db_test
async def test_a_failed_sub_agent_becomes_an_error_result_and_the_parent_carries_on(db: Db):
    providers = _boss_and_helper(
        {"calls": [{"name": "delegate", "args": {"tasks": ["ok"]}}, {"name": "delegate", "args": {"tasks": ["fail"]}}]},
        lambda m: ",".join("ERR" if r.is_error else "OK" for r in conv.tool_results(m)),
    )
    id = await start(db, "boss")
    await settle(db, [id], providers=providers)
    assert (await run_row(db, id))["result"] == "OK,ERR"
    failed = await db.fetch("SELECT error FROM runs WHERE parent_id = %s AND status = 'failed'", (id,))
    assert "turn budget exhausted" in failed[0]["error"]


class Gate:
    def __init__(self) -> None:
        self.reached = asyncio.Event()
        self.released = asyncio.Event()

    async def hit_and_wait(self) -> None:
        self.reached.set()
        await self.released.wait()


@db_test
async def test_never_loses_a_wake_up_child_finishing_while_parent_checks_deterministic(db: Db):
    # Recreate the exact interleaving CI hit: child c's 'finished' transaction is frozen just
    # before commit while the parent is awake and reads c's status.
    o = opts(db)
    id = await start(db, "boss")
    assert await execute_run(await claim_run(db, "wp", 5000), "wp", o) == "waiting"
    kids = await db.fetch("SELECT id::text AS id, input FROM runs WHERE parent_id = %s", (id,))
    # Finish a and b normally; each one wakes the parent (status 'queued').
    for k in [k for k in kids if k["input"] != "c"]:
        await db.execute("UPDATE runs SET not_before = now() - interval '1 hour' WHERE id = %s", (k["id"],))  # claim this one first
        r = await claim_run(db, "wk", 5000)
        assert r.id == k["id"]
        assert await execute_run(r, "wk", o) == "succeeded"
    c = next(k for k in kids if k["input"] == "c")
    parent_gate, child_gate = Gate(), Gate()

    # 1. The woken parent runs and is frozen right after spawning, before it reads c's status
    #    (its second delegation call, the one that delegated "c").
    await db.execute("UPDATE runs SET not_before = now() + interval '1 hour' WHERE id = %s", (c["id"],))
    parent_run = await claim_run(db, "wp2", 5000)
    assert parent_run.id == id
    spawns = 0

    async def parent_fault(p, lease):
        nonlocal spawns
        if p == "agent:after-spawn":
            spawns += 1
            if spawns == 2:
                await parent_gate.hit_and_wait()

    parent_done = asyncio.create_task(execute_run(parent_run, "wp2", opts(db, fault=parent_fault)))
    await parent_gate.reached.wait()

    # 2. Child c finishes now and is frozen just before its commit. Without the fix it gets
    #    here at once (its wake-up is a no-op: the parent is 'running'). With the fix it blocks
    #    on the parent's row lock instead, so give it a moment rather than waiting forever.
    await db.execute("UPDATE runs SET not_before = now() - interval '2 hours' WHERE id = %s", (c["id"],))
    c_run = await claim_run(db, "wc", 5000)
    assert c_run.id == c["id"]

    async def child_fault(p, lease):
        if p == "finish:before-commit":
            await child_gate.hit_and_wait()

    c_done = asyncio.create_task(execute_run(c_run, "wc", opts(db, fault=child_fault)))
    try:
        await asyncio.wait_for(child_gate.reached.wait(), 1.0)
    except asyncio.TimeoutError:
        pass

    # 3. The parent reads c's status and decides whether to sleep; then c commits.
    parent_gate.released.set()
    await parent_done
    child_gate.released.set()
    await c_done

    # 4. The parent must have been woken: everything finishes.
    await settle(db, [id], timeout_ms=5000)
    assert (await run_row(db, id))["status"] == "succeeded"


@db_test
async def test_never_loses_a_wake_up_when_sub_agents_finish_while_the_parent_checks_stress(db: Db):
    ids = [await start(db, "boss") for _ in range(40)]
    await settle(db, ids, workers=6, concurrency=4, timeout_ms=60_000)
    statuses = await db.fetch("SELECT status, count(*)::int AS n FROM runs GROUP BY 1")
    assert statuses == [{"status": "succeeded", "n": 40 * 4}]


@db_test
async def test_a_batch_with_one_failed_task_reports_both_outcomes_and_is_not_an_error(db: Db):
    providers = _boss_and_helper(
        {"calls": [{"name": "delegate", "args": {"tasks": ["ok", "fail"]}}]},
        lambda m: json.dumps({"content": conv.tool_results(m)[0].content, "isError": conv.tool_results(m)[0].is_error}),
    )
    id = await start(db, "boss")
    await settle(db, [id], providers=providers)
    result = json.loads((await run_row(db, id))["result"])
    assert result["isError"] is False
    assert re.match(r"^\[1\] ok\nfine\n\n\[2\] fail\nSub-agent failed: turn budget exhausted", result["content"])


@db_test
async def test_stops_runaway_recursion_at_the_depth_limit(db: Db):
    id = await start(db, "recursive")
    await settle(db, [id], max_depth=2)
    depths = await db.fetch("SELECT depth, status FROM runs ORDER BY depth")
    assert depths == [{"depth": d, "status": "succeeded"} for d in (0, 1, 2)]
    deepest = (await db.fetchrow("SELECT result FROM runs WHERE depth = 2"))["result"]
    assert "maximum agent nesting depth" in deepest


@db_test
async def test_cancelling_a_parent_cancels_its_tree_and_a_worker_holding_a_child_stops_writing(db: Db):
    id = await start(db, "boss")
    parent_run = await claim_run(db, "w", 5000)
    await execute_run(parent_run, "w", opts(db))
    child = await claim_run(db, "w2", 5000)
    assert child.depth == 1
    assert await cancel_run(db, id) == 4
    assert await execute_run(child, "w2", opts(db)) == "abandoned"
    assert await db.fetch("SELECT DISTINCT status FROM runs") == [{"status": "cancelled"}]
    assert await ledger(db) == []


# ---------------------------------------------------------------------------
# time travel
# ---------------------------------------------------------------------------


@db_test
async def test_forks_a_run_at_a_model_turn_reusing_recorded_results_without_rerunning_effects(db: Db):
    id = await start(db, "ledger")
    await settle(db, [id])
    steps = await steps_of(db, id)
    third_turn = [s for s in steps if s["kind"] == "model"][2]["seq"]  # the turn that asked for the 150 entry
    fork_id = await fork_run(db, id, third_turn, model="scripted:ledger")
    assert len(await steps_of(db, fork_id)) == third_turn
    await settle(db, [fork_id])
    fork = await run_row(db, fork_id)
    assert fork["status"] == "succeeded"
    assert fork["forked_from"] == id
    # Only the call made after the fork point ran again: one more 150 entry; 10/20 and the notify did not repeat.
    assert await ledger(db) == [10, 20, 150, 150]
    assert list(remote.calls.values()) == [1]
    with pytest.raises(ConflictError, match="model turn"):
        await fork_run(db, id, 1)


# ---------------------------------------------------------------------------
# rate limits and transient failures
# ---------------------------------------------------------------------------


@db_test
async def test_parks_a_run_when_the_shared_token_bucket_is_empty_instead_of_holding_a_worker(db: Db):
    id = await start(db, "ledger")
    limits = StaticLimits(lambda key: 600)  # ~10 tokens per second; each scripted turn needs more than that
    run = await claim_run(db, "w", 5000)
    assert await execute_run(run, "w", opts(db, limits=limits)) == "deferred"
    parked = await run_row(db, id)
    assert parked["status"] == "queued"
    assert parked["rate_limit_waits"] == 1
    assert parked["not_before"] > datetime.now(timezone.utc)
    assert await claim_run(db, "w", 5000) is None  # not claimable until not_before


@db_test
async def test_drains_the_bucket_and_parks_on_a_provider_429_then_finishes(db: Db):
    calls = 0
    inner = ScriptedProvider("ledger", policies["ledger"])

    async def flaky(req):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RateLimited(300, "429 too many tokens")
        return await inner.complete(req)

    p = Provider(flaky)
    id = await start(db, "ledger")
    await settle(db, [id], providers=lambda _m: p, limits=StaticLimits(lambda key: 1_000_000))
    r = await run_row(db, id)
    assert r["status"] == "succeeded"
    assert r["rate_limit_waits"] == 1
    assert (await db.fetchrow("SELECT tokens FROM rate_buckets"))["tokens"] < 1_000_000


@db_test
async def test_retries_transient_model_errors_with_backoff_then_gives_up_after_five(db: Db):
    def make(failures: int) -> Provider:
        n = 0
        inner = ScriptedProvider("ledger", lambda m, req: {"text": "only text"} if conv.turns(m) == 0 else {"text": "x"})

        async def complete(req):
            nonlocal n
            n += 1
            if n <= failures:
                raise TransientModelError("tool_use_failed")
            return await inner.complete(req)

        return Provider(complete)

    ok = await start(db, "ledger")
    p1 = make(1)
    await settle(db, [ok], providers=lambda _m: p1)
    assert (await run_row(db, ok))["status"] == "succeeded"
    assert (await run_row(db, ok))["transient_errors"] == 1

    bad = await start(db, "ledger")
    await db.execute("UPDATE runs SET transient_errors = 4 WHERE id = %s", (bad,))  # skip the backoff waits
    p2 = make(100)
    await settle(db, [bad], providers=lambda _m: p2)
    assert (await run_row(db, bad))["status"] == "failed"
    assert (await run_row(db, bad))["transient_errors"] == 5


# ---------------------------------------------------------------------------
# degenerate model output
# ---------------------------------------------------------------------------


@db_test
async def test_resamples_an_empty_completion_instead_of_accepting_it_as_the_answer(db: Db):
    n = 0
    inner = ScriptedProvider("ledger", lambda m, req: {"text": "Answer: 42"})

    async def complete(req):
        nonlocal n
        n += 1
        turn: ModelTurn = await inner.complete(req)
        if n == 1:
            turn.text = ""
        return turn

    p = Provider(complete)
    id = await start(db, "ledger")
    await settle(db, [id], providers=lambda _m: p)
    r = await run_row(db, id)
    assert r["status"] == "succeeded"
    assert r["result"] == "Answer: 42"
    assert r["transient_errors"] == 1
    assert len(await steps_of(db, id)) == 1  # the empty turn was never recorded


# ---------------------------------------------------------------------------
# durability
# ---------------------------------------------------------------------------


@db_test
async def test_a_worker_that_lost_its_lease_cannot_write_anything(db: Db):
    id = await start(db, "ledger")
    stale = await claim_run(db, "slow", 100)
    await asyncio.sleep(0.2)
    fresh = await claim_run(db, "new", 5000)
    assert fresh.lease_token == stale.lease_token + 1
    assert await execute_run(stale, "slow", opts(db, lease_ms=100)) == "abandoned"
    assert await steps_of(db, id) == []


async def _snapshot(db: Db) -> dict:
    return {
        "runs": await db.fetch("SELECT agent, input, depth, status, result FROM runs ORDER BY depth, agent, input"),
        "steps": await db.fetch(
            """SELECT r.agent, r.input, s.seq, s.kind, s.name, s.payload->'content' AS content, s.payload->'turn'->'toolCalls' AS calls
                 FROM steps s JOIN runs r ON r.id = s.run_id ORDER BY r.depth, r.agent, r.input, s.seq"""
        ),
        "ledger": await ledger(db),
        "remote_keys": len(remote.calls),
    }


CRASH_SWEEP: dict = {}


@db_test
async def test_crashing_at_every_fault_point_of_a_multi_agent_workflow_ends_in_the_clean_run_state(db: Db):
    async def scenario() -> list[str]:
        return [await start(db, "ledger"), await start(db, "boss")]

    points = 0

    def count(p, lease):
        nonlocal points
        points += 1

    await settle(db, await scenario(), fault=count)
    expected = await _snapshot(db)
    assert all(r["status"] == "succeeded" for r in expected["runs"])
    assert points > 40

    kinds: set[str] = set()
    external_retries = 0
    for k in range(1, points + 1):
        await reset(db)
        n = 0

        def crash(p, lease):
            nonlocal n
            n += 1
            if n == k:
                kinds.add(p)
                raise SimulatedCrash(f"#{k} {p}")

        await settle(db, await scenario(), lease_ms=120, fault=crash)
        assert await _snapshot(db) == expected, f"crash at fault point #{k}"
        external_retries += sum(1 for c in remote.calls.values() if c > 1)
    assert sorted(kinds) == [
        "agent:after-spawn", "agent:before-commit", "approval:before-commit", "finish:before-commit", "model:after-commit",
        "model:before-call", "model:before-commit", "tool:after-commit", "tool:before-commit", "tool:before-run",
    ]
    # External calls are at-least-once: some crashes forced a retry, always with the same key.
    assert external_retries > 0
    CRASH_SWEEP.update(points=points, kinds=len(kinds), external_retries=external_retries)
    print(f"\ncrash sweep: {points} fault points, {len(kinds)} kinds, {external_retries} external retries, all identical to the clean run")


@db_test
async def test_many_workers_random_crashes_mixed_agents_every_run_finishes_writes_exactly_once(db: Db):
    ids: list[str] = []
    for _ in range(12):
        ids += [await start(db, "ledger"), await start(db, "boss")]
    s = 99
    crashes = 0

    def rand() -> float:
        nonlocal s
        s = (s * 1103515245 + 12345) & 0xFFFFFFFF
        return s / 2**32

    def maybe_crash(p, lease):
        nonlocal crashes
        if rand() < 0.06:
            crashes += 1
            raise SimulatedCrash("random")

    await settle(db, ids, workers=4, concurrency=3, lease_ms=150, timeout_ms=110_000, fault=maybe_crash)
    assert crashes > 10
    statuses = await db.fetch("SELECT agent, status, count(*)::int AS n FROM runs GROUP BY 1, 2 ORDER BY 1")
    assert statuses == [
        {"agent": "boss", "status": "succeeded", "n": 12},
        {"agent": "helper", "status": "succeeded", "n": 36},
        {"agent": "ledger", "status": "succeeded", "n": 12},
    ]
    # Each ledger run writes 10+20+150, each helper writes 1: exactly once each.
    assert await db.fetchrow("SELECT count(*)::int AS n, sum(amount)::int AS total FROM test_ledger") == {"n": 12 * 3 + 36, "total": 12 * 180 + 36}
    assert len(remote.calls) == 12  # one idempotency key per notify call
    gaps = await db.fetch("SELECT run_id FROM steps GROUP BY run_id HAVING max(seq) + 1 <> count(*)")
    assert gaps == []
    print(f"\nrandom crashes: {crashes}")


# ---------------------------------------------------------------------------
# units
# ---------------------------------------------------------------------------


def test_replays_a_log_into_a_conversation_and_finds_unanswered_calls():
    st = replay(
        "hi",
        [
            {"seq": 0, "kind": "model", "call_id": None, "name": None, "payload": {"turn": {"text": "", "stop": "tool_calls", "toolCalls": [{"id": "a", "name": "x", "args": {}}, {"id": "b", "name": "y", "args": {}}], "usage": {"input": 1, "output": 1}, "model": "m", "provider": "p"}}},
            {"seq": 1, "kind": "tool", "call_id": "a", "name": "x", "payload": {"content": "r", "isError": False}},
        ],
    )
    assert [c.id for c in st.pending] == ["b"]
    assert [m.role for m in st.messages] == ["user", "assistant", "tool"]
    assert st.next_seq == 2


def test_parses_groq_style_retry_headers():
    assert retry_after_ms({"retry-after": "2"}) == 2000
    assert retry_after_ms({"x-ratelimit-reset-tokens": "7.66s"}) == 7660
    assert retry_after_ms({"x-ratelimit-reset-tokens": "1m26.4s"}) == 86400
    assert retry_after_ms({"x-ratelimit-reset-requests": "2h"}) == 7_200_000
    assert retry_after_ms({}) is None
    assert parse_args("{bad") == {"__invalid_json": "{bad"}
