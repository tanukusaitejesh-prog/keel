"""Evaluate the Python analyst agent on a real model (port of server/evals/run.ts, analyst suites).

    python evals/run_analyst.py analyst-basic [--limit 5] [--model groq:openai/gpt-oss-20b]

Answers are graded against ground-truth SQL computed live from the same database, so grading
can never drift from the data. Results are saved to evals/results/ as JSON.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from keel.agents.analyst import analyst, close_analyst_pool
from keel.db import Db, connect, load_env, migrate, run
from keel.define import AgentRegistry
from keel.providers import env_providers
from keel.ratelimit import env_limits
from keel.runtime import TERMINAL, RuntimeOptions, start_run
from keel.worker import Worker

HERE = Path(__file__).resolve().parent
Expect = dict[str, Any]  # {"kind": "number", "value": float, "tol": float} | {"kind": "text", "value": str}


def num(sql: str, tol: float = 0) -> Callable[[Db], Any]:
    async def f(db: Db) -> Expect:
        return {"kind": "number", "value": float((await db.fetchrow(sql))["v"]), "tol": tol}

    return f


def top(sql: str) -> Callable[[Db], Any]:
    """Argmax questions: fail loudly if the top two are tied, since then there is no single right answer."""

    async def f(db: Db) -> Expect:
        rows = await db.fetch(sql)
        if len(rows) > 1 and float(rows[0]["score"]) == float(rows[1]["score"]):
            raise RuntimeError(f"tie in ground truth: {sql}")
        return {"kind": "text", "value": str(rows[0]["v"])}

    return f


REV = "sum(i.quantity * i.unit_price)"
COMPLETED = "shop.orders o JOIN shop.order_items i ON i.order_id = o.id WHERE o.status = 'completed'"
C25 = "o.status = 'completed' AND o.order_date >= '2025-01-01' AND o.order_date < '2026-01-01'"

ANALYST = [
    ("customers", "How many customers do we have?", num("SELECT count(*) v FROM shop.customers")),
    ("orders-mar26", "How many orders were placed in March 2026, of any status?", num("SELECT count(*) v FROM shop.orders WHERE order_date >= '2026-03-01' AND order_date < '2026-04-01'")),
    ("revenue-2025", "What was our total revenue in 2025? Round to 2 decimals.", num(f"SELECT round({REV}, 2) v FROM {COMPLETED} AND o.order_date >= '2025-01-01' AND o.order_date < '2026-01-01'", 0.011)),
    ("top-category-q1", "Which product category generated the most revenue in Q1 2026?", top(f"SELECT p.category v, {REV} score FROM shop.orders o JOIN shop.order_items i ON i.order_id = o.id JOIN shop.products p ON p.id = i.product_id WHERE o.status = 'completed' AND o.order_date >= '2026-01-01' AND o.order_date < '2026-04-01' GROUP BY 1 ORDER BY 2 DESC LIMIT 2")),
    ("top-customer", "Who is our top customer by lifetime revenue? Give their name.", top(f"SELECT c.name v, {REV} score FROM shop.orders o JOIN shop.order_items i ON i.order_id = o.id JOIN shop.customers c ON c.id = o.customer_id WHERE o.status = 'completed' GROUP BY c.id, c.name ORDER BY 2 DESC LIMIT 2")),
    ("return-rate-2025", "What percentage of orders placed in 2025 were returned? Give one decimal place.", num("SELECT round(100.0 * count(*) FILTER (WHERE status = 'returned') / count(*), 1) v FROM shop.orders WHERE order_date >= '2025-01-01' AND order_date < '2026-01-01'", 0.051)),
    ("top-country", "Which country has the most customers?", top("SELECT country v, count(*) score FROM shop.customers GROUP BY 1 ORDER BY 2 DESC LIMIT 2")),
    ("aov-h1-2026", "What was the average order value of completed orders in the first half of 2026? Round to 2 decimals.", num(f"SELECT round({REV} / count(DISTINCT o.id), 2) v FROM {COMPLETED} AND o.order_date >= '2026-01-01' AND o.order_date < '2026-07-01'", 0.011)),
    ("peak-month-2025", "Which month of 2025 had the most completed orders? Answer as YYYY-MM.", top("SELECT to_char(order_date, 'YYYY-MM') v, count(*) score FROM shop.orders WHERE status = 'completed' AND order_date >= '2025-01-01' AND order_date < '2026-01-01' GROUP BY 1 ORDER BY 2 DESC LIMIT 2")),
    ("best-product-2025", "Which product sold the most units in completed orders during 2025? Give the product name.", top("SELECT p.name v, sum(i.quantity) score FROM shop.orders o JOIN shop.order_items i ON i.order_id = o.id JOIN shop.products p ON p.id = i.product_id WHERE o.status = 'completed' AND o.order_date >= '2025-01-01' AND o.order_date < '2026-01-01' GROUP BY p.id, p.name ORDER BY 2 DESC LIMIT 2")),
    ("both-years", "How many customers placed at least one order in 2025 and at least one order in 2026 (any status)?", num("SELECT count(*) v FROM (SELECT customer_id FROM shop.orders GROUP BY 1 HAVING bool_or(extract(year FROM order_date) = 2025) AND bool_or(extract(year FROM order_date) = 2026)) t")),
    ("business-channel", "Which sales channel brought in the most revenue from business-segment customers?", top(f"SELECT o.channel v, {REV} score FROM shop.orders o JOIN shop.order_items i ON i.order_id = o.id JOIN shop.customers c ON c.id = o.customer_id WHERE o.status = 'completed' AND c.segment = 'business' GROUP BY 1 ORDER BY 2 DESC LIMIT 2")),
    ("growth-q1", "By what percentage did revenue grow from Q1 2025 to Q1 2026? Give one decimal place.", num(f"SELECT round(100.0 * (sum(i.quantity * i.unit_price) FILTER (WHERE o.order_date >= '2026-01-01') / sum(i.quantity * i.unit_price) FILTER (WHERE o.order_date < '2025-04-01') - 1), 1) v FROM {COMPLETED} AND ((o.order_date >= '2025-01-01' AND o.order_date < '2025-04-01') OR (o.order_date >= '2026-01-01' AND o.order_date < '2026-04-01'))", 0.051)),
    ("never-ordered", "How many products have never been ordered?", num("SELECT count(*) v FROM shop.products p WHERE NOT EXISTS (SELECT 1 FROM shop.order_items i WHERE i.product_id = p.id)")),
    ("signup-no-order", "How many customers who signed up in 2025 have never placed an order?", num("SELECT count(*) v FROM shop.customers c WHERE c.signup_date >= '2025-01-01' AND c.signup_date < '2026-01-01' AND NOT EXISTS (SELECT 1 FROM shop.orders o WHERE o.customer_id = c.id)")),
]


def answer_line(text: str) -> str:
    m = re.findall(r"answer\s*:\s*(.+)", text, re.I)
    return (m[-1] if m else text).strip()


def grade(text: str, e: Expect) -> bool:
    a = answer_line(text)
    if e["kind"] == "text":
        return e["value"].lower() in a.lower()
    nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", re.sub(r"(\d),(\d{3})", r"\1\2", a))]
    return any(abs(n - e["value"]) <= e["tol"] for n in nums)


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("suite", nargs="?", default="analyst-basic", choices=["analyst-basic"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--model", default=None)
    a = ap.parse_args()
    load_env()
    cases = ANALYST[: a.limit]

    db = await connect()
    await migrate(db)
    expected = {cid: await f(db) for cid, _q, f in cases}
    agents = AgentRegistry([analyst])
    ids = {cid: await start_run(db, agents, "analyst", q, model=a.model) for cid, q, _f in cases}
    started = time.monotonic()
    worker = Worker(RuntimeOptions(db=db, agents=agents, providers=env_providers(), limits=env_limits(), lease_ms=60_000), concurrency=3).start()
    last_open = -1
    while True:
        open_ = (await db.fetchrow("SELECT count(*)::int AS n FROM runs WHERE id = ANY(%s::uuid[]) AND status <> ALL(%s)", (list(ids.values()), list(TERMINAL))))["n"]
        if open_ != last_open:
            print(f"[eval] {open_} run(s) open, {round(time.monotonic() - started)}s", flush=True)
        last_open = open_
        if open_ == 0:
            break
        await asyncio.sleep(2)
    await worker.stop()

    results = []
    for cid, q, _f in cases:
        rid = ids[cid]
        r = await db.fetchrow("SELECT * FROM runs WHERE id = %s", (rid,))
        steps = await db.fetch("SELECT kind, name, payload FROM steps WHERE run_id = %s ORDER BY seq", (rid,))
        tool_steps = [s for s in steps if s["kind"] == "tool"]
        fixes, saw_error = 0, False
        for s in (s for s in tool_steps if s["name"] == "run_sql"):
            if s["payload"].get("isError"):
                saw_error = True
            elif saw_error:
                fixes += 1
                saw_error = False
        e = expected[cid]
        text = r["result"] or ""
        results.append({
            "id": cid, "question": q, "expected": e["value"], "answer": answer_line(text),
            "pass": r["status"] == "succeeded" and grade(text, e), "status": r["status"],
            "error": None if r["status"] == "succeeded" else r["error"],
            "turns": sum(1 for s in steps if s["kind"] == "model"), "toolCalls": len(tool_steps),
            "toolErrors": sum(1 for s in tool_steps if s["payload"].get("isError")), "selfCorrections": fixes,
            "tokens": r["input_tokens"] + r["output_tokens"],
            "seconds": (r["finished_at"] - r["created_at"]).total_seconds() if r["finished_at"] else None,
            "rateLimitWaits": r["rate_limit_waits"], "transientErrors": r["transient_errors"], "runId": rid,
        })
    n = len(results)
    passed = sum(r["pass"] for r in results)
    total = lambda k: sum(r[k] for r in results)  # noqa: E731
    at = datetime.now(timezone.utc)
    summary = {
        "implementation": "python", "agent": "analyst", "suite": a.suite, "model": a.model or analyst.model,
        "cases": n, "passed": passed, "passRate": round(passed / n, 3),
        "totalTokens": total("tokens"), "avgTokens": round(total("tokens") / n), "avgTurns": round(total("turns") / n, 2),
        "toolCalls": total("toolCalls"), "toolErrors": total("toolErrors"), "selfCorrections": total("selfCorrections"),
        "rateLimitWaits": total("rateLimitWaits"), "transientErrors": total("transientErrors"),
        "wallSeconds": round(time.monotonic() - started), "at": at.isoformat(),
    }
    for r in results:
        print(f"{'PASS' if r['pass'] else 'FAIL'}  {r['id']:18} expected={str(r['expected'])[:24]:24} answer={r['answer'][:40]:40} turns={r['turns']} tokens={r['tokens']}")
    print(json.dumps(summary, indent=2))
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    file = out / f"analyst-basic-py-{at.strftime('%Y-%m-%dT%H-%M-%SZ')}.json"
    file.write_text(json.dumps({"summary": summary, "results": results}, indent=2, default=str), encoding="utf-8")
    print(f"saved {file.relative_to(HERE.parent)}")
    await close_analyst_pool()
    await db.close()


if __name__ == "__main__":
    run(main())
