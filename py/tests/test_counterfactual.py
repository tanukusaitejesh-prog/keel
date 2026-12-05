"""Port of the "counterfactual mode" tests in server/test/lab.test.ts."""
from __future__ import annotations

import re

from conftest import db_test
from keel.db import Db
from keel.providers import ScriptedProvider, env_providers
from keel.runtime import SimulatedCrash, fork_run, start_run
from keel.testing import agents, remote, reset, run_row, settle, steps_of


async def ledger_sum(db: Db) -> int:
    return int((await db.fetchrow("SELECT coalesce(sum(amount), 0) AS s FROM test_ledger"))["s"])


async def count(db: Db, table: str) -> int:
    return (await db.fetchrow(f"SELECT count(*)::int AS n FROM {table}"))["n"]


@db_test
async def test_runs_write_tools_but_leaves_nothing_behind_makes_no_external_call_and_asks_no_one(db: Db):
    id = await start_run(db, agents(), "ledger", "go", mode="counterfactual")
    await settle(db, [id])
    assert (await run_row(db, id))["status"] == "succeeded"
    tools = [s for s in await steps_of(db, id) if s["kind"] == "tool"]
    writes = [t for t in tools if t["name"] == "add_entry"]
    assert len(writes) == 3
    assert all(re.search(r'"ok":true', t["payload"]["content"]) for t in writes)
    assert "simulated" in next(t for t in tools if t["name"] == "notify")["payload"]["content"]
    assert await ledger_sum(db) == 0
    assert len(remote.calls) == 0
    assert await count(db, "approvals") == 0
    assert await count(db, "external_calls") == 0


@db_test
async def test_is_inherited_by_sub_agents(db: Db):
    id = await start_run(db, agents(), "boss", "go", mode="counterfactual")
    await settle(db, [id], concurrency=2)
    assert (await run_row(db, id))["status"] == "succeeded"
    kids = await db.fetch("SELECT mode FROM runs WHERE parent_id = %s", (id,))
    assert [k["mode"] for k in kids] == ["counterfactual"] * 3
    assert await ledger_sum(db) == 0


@db_test
async def test_forking_a_live_run_neither_repeats_nor_undoes_its_real_effects(db: Db):
    id = await start_run(db, agents(), "ledger", "go")
    await settle(db, [id])
    assert await ledger_sum(db) == 180
    turns = [s["seq"] for s in await steps_of(db, id) if s["kind"] == "model"]
    forks = [await fork_run(db, id, seq, mode="counterfactual") for seq in turns]
    await settle(db, forks)
    assert await ledger_sum(db) == 180
    assert list(remote.calls.values()) == [1]


@db_test
async def test_leaks_no_effect_when_the_worker_crashes_at_any_fault_point(db: Db):
    points = 0

    def count_points(p, lease):
        nonlocal points
        points += 1

    first = await start_run(db, agents(), "ledger", "go", mode="counterfactual")
    await settle(db, [first], fault=count_points)
    assert points > 15
    for at in range(points):
        await reset(db)
        id = await start_run(db, agents(), "ledger", "go", mode="counterfactual")
        n = 0

        def crash(p, lease):
            nonlocal n
            hit = n == at
            n += 1
            if hit:
                raise SimulatedCrash()

        await settle(db, [id], lease_ms=300, fault=crash)
        assert (await run_row(db, id))["status"] == "succeeded"
        assert await ledger_sum(db) == 0
        assert len(remote.calls) == 0


@db_test
async def test_gives_guidance_to_the_model_and_keeps_it_on_forks(db: Db):
    seen: list[str] = []

    def policy(msgs, req):
        seen.append(req.system)
        return {"text": "ok"}

    providers = env_providers({"scripted": lambda m: ScriptedProvider(m, policy)})
    id = await start_run(db, agents(), "helper", "x", guidance="Lessons: be careful")
    await settle(db, [id], providers=providers)
    f = await fork_run(db, id, 0)
    await settle(db, [f], providers=providers)
    assert seen == ["s\n\nLessons: be careful", "s\n\nLessons: be careful"]
