"""Chaos test with real processes (port of server/scripts/chaos.ts).

Several worker processes run a mix of single-agent runs (read, write, external and
approval-gated tools) and multi-agent runs (a parent fanning out to three sub-agents), while
this script hard-kills a random worker every --kill-every ms and starts a new one. Killing uses
Popen.kill(): SIGKILL on POSIX, TerminateProcess on Windows, so the worker gets no chance to
clean up or release its leases. Afterwards it checks every invariant the runtime promises.

    python scripts/chaos.py --runs 100 --workers 4 --kill-every 500 --latency 200
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from keel.db import run
from keel.runtime import TERMINAL, decide, start_run
from keel.testing import agents, fresh_db, reset

HERE = Path(__file__).resolve().parent


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--kill-every", type=int, default=500)
    ap.add_argument("--latency", type=int, default=200)
    ap.add_argument("--timeout", type=int, default=600_000)
    a = ap.parse_args()

    db = await fresh_db()
    await reset(db)
    await db.execute("CREATE TABLE IF NOT EXISTS test_remote (key text PRIMARY KEY, deliveries int NOT NULL)")
    await db.execute("TRUNCATE test_remote")
    reg = agents()
    for i in range(a.runs):
        await start_run(db, reg, "boss" if i % 2 else "ledger", "go")
    ledgers = (a.runs + 1) // 2
    bosses = a.runs - ledgers

    env = {**os.environ, "LATENCY_MS": str(a.latency), "LEASE_MS": "1500", "PG_POOL_MAX": "8"}
    procs: list[subprocess.Popen | None] = [None] * a.workers
    started = 0

    def spawn(slot: int) -> None:
        nonlocal started
        procs[slot] = subprocess.Popen([sys.executable, str(HERE / "chaos_worker.py")], env=env, stdout=subprocess.DEVNULL)
        started += 1

    for i in range(a.workers):
        spawn(i)
    kills = 0
    seed = 4242

    def rand() -> float:
        nonlocal seed
        seed = (seed * 1103515245 + 12345) & 0xFFFFFFFF
        return seed / 2**32

    async def killer() -> None:
        nonlocal kills
        while True:
            await asyncio.sleep(a.kill_every / 1000)
            slot = int(rand() * a.workers)
            p = procs[slot]
            if p is not None:
                p.kill()
                p.wait()
            kills += 1
            spawn(slot)

    t0 = time.monotonic()
    k = asyncio.create_task(killer())
    open_runs = None
    while time.monotonic() - t0 < a.timeout / 1000:
        for ap_ in await db.fetch("SELECT run_id::text AS run_id, call_id FROM approvals WHERE status = 'pending'"):
            try:
                await decide(db, ap_["run_id"], ap_["call_id"], "approved")
            except Exception:
                pass
        open_runs = (await db.fetchrow("SELECT count(*)::int AS n FROM runs WHERE status <> ALL(%s)", (list(TERMINAL),)))["n"]
        if open_runs == 0:
            break
        await asyncio.sleep(0.1)
    k.cancel()
    for p in procs:
        if p is not None:
            p.kill()
            p.wait()

    q = db.fetchrow
    statuses = await db.fetch("SELECT agent, status, count(*)::int AS n FROM runs GROUP BY 1, 2 ORDER BY 1, 2")
    ledger = await q("SELECT count(*)::int AS n, coalesce(sum(amount), 0)::int AS total FROM test_ledger")
    remote_stats = await q("SELECT count(*)::int AS keys, coalesce(sum(deliveries), 0)::int AS deliveries FROM test_remote")
    external = await q("SELECT count(*)::int AS keys, coalesce(sum(attempts), 0)::int AS attempts FROM external_calls")
    rec = await q("SELECT count(*) FILTER (WHERE recoveries > 0)::int AS runs, coalesce(sum(recoveries), 0)::int AS total FROM runs")
    gaps = await q("SELECT count(*)::int AS n FROM (SELECT run_id FROM steps GROUP BY run_id HAVING max(seq) + 1 <> count(*)) g")
    totals = await q("SELECT count(*)::int AS steps, count(*) FILTER (WHERE kind = 'tool')::int AS tool_calls FROM steps")

    expect_rows = ledgers * 3 + bosses * 3
    expect_sum = ledgers * 180 + bosses * 3
    checks = {
        "every run succeeded": open_runs == 0 and all(s["status"] == "succeeded" for s in statuses),
        "write tools ran exactly once": ledger["n"] == expect_rows and ledger["total"] == expect_sum,
        "one idempotency key per external call": remote_stats["keys"] == ledgers and external["keys"] == ledgers,
        "no gaps in any step log": gaps["n"] == 0,
    }
    report = {
        "runs": a.runs, "singleAgentRuns": ledgers, "multiAgentRuns": bosses, "subAgentRuns": bosses * 3,
        "statuses": statuses, "seconds": round(time.monotonic() - t0),
        "workerProcessesKilled": kills, "workerProcessesStarted": started,
        "runsRecoveredAfterCrash": rec["runs"], "totalRecoveries": rec["total"],
        "steps": totals["steps"], "toolCalls": totals["tool_calls"],
        "ledgerRows": ledger["n"], "expectedLedgerRows": expect_rows,
        "externalCalls": remote_stats["keys"], "externalDeliveries": remote_stats["deliveries"], "externalAttempts": external["attempts"],
        "checks": checks,
    }
    print(json.dumps(report, indent=2))
    await db.close()
    ok = all(checks.values())
    print("CHAOS TEST PASSED" if ok else "CHAOS TEST FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(run(main()))
