"""Evaluate the reviewer agent on the seeded-bug benchmark (evals/review_bench/tasks.json).

    python evals/run_review.py --split dev [--model groq:openai/gpt-oss-20b] [--limit 3] [--ids a,b]

For every task a throwaway git repository is built (base commit = library code, head commit = the
pull request), the agent reviews base..head as a durable Keel run, and its submitted tests and
comments are scored:

- caught:      at least one generated test passes on the base code and fails on the head code;
- valid:       the generated test file runs and every test passes on the base code;
- false alarm: on a clean refactor, a bug/security comment or a request_changes verdict;
- located:     a bug/security comment within 3 lines of the seeded bug;
- vuln found:  a security comment within 3 lines of the vulnerable line.

The same static tools the agent can call (ruff security rules + bandit) are also scored alone,
on the changed lines, as a baseline. A review that ends without calling submit_review is retried
once, by forking it at its last model turn with guidance to submit; how many needed this is
reported. Approval requests (post_review) are always rejected: an
eval never posts anything. Results go to evals/results/ as JSON.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from keel.agents.reviewer import (
    create_review,
    ensure_review_schema,
    finish_review,
    latest_submission,
    materialize,
    reviewer,
)
from keel.agents.sandbox import run_pytest, run_static_checks, scratch_root
from keel.db import Db, connect, load_env, migrate, run
from keel.define import AgentRegistry
from keel.providers import env_providers
from keel.ratelimit import env_limits
from keel.runtime import TERMINAL, RuntimeOptions, decide
from keel.worker import Worker

HERE = Path(__file__).resolve().parent
BENCH = HERE / "review_bench"

IMPORT_HINT = {
    "inflection": "Tests run from the repository root: import the code as `import inflection`.",
    "humanize": "Tests run from the repository root: import the code as `import humanize` or `from humanize.<module> import ...`.",
    "packaging": "Tests run from the repository root: import the code as `from packaging.<module> import ...`.",
    "notesapp": "Tests run from the repository root: import the code as `from notesapp.<module> import ...`.",
}

GIT_ID = ["-c", "user.name=review-bench", "-c", "user.email=review-bench@localhost", "-c", "commit.gpgsign=false"]


def build_repo(task: dict[str, Any], root: Path) -> Path:
    """A throwaway repository: commit 1 = base code, commit 2 = the pull request."""
    repo = root / task["id"]
    if repo.exists():
        shutil.rmtree(repo)
    src = BENCH / "vuln" / "base" if task["lib"] == "notesapp" else BENCH / "sources" / task["lib"]
    shutil.copytree(src, repo, ignore=shutil.ignore_patterns("LICENSE*", "__pycache__"))
    g = lambda *a, **kw: subprocess.run(["git", "-C", str(repo), *GIT_ID, *a], check=True, capture_output=True, **kw)  # noqa: E731
    g("init", "-q", "-b", "main")
    g("add", "-A")
    g("commit", "-q", "-m", "base")
    g("apply", "--whitespace=nowarn", "-", input=task["diff"].encode())
    g("add", "-A")
    g("commit", "-q", "-m", task["title"])
    return repo


def near(line: int, targets: list[int], slack: int) -> bool:
    return any(abs(line - t) <= slack for t in targets)


def score(task: dict[str, Any], sub: dict[str, Any] | None, repo: Path, work: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"submitted": sub is not None}
    base_dir = materialize(repo, "HEAD~1", work / f"{task['id']}-base")
    head_dir = materialize(repo, "HEAD", work / f"{task['id']}-head")
    changed = _changed(repo)
    # Static-tool baseline: security findings (ruff S*, bandit) on or next to changed lines.
    findings = run_static_checks(head_dir, [task["path"]])
    sec = [f for f in findings if (f.tool == "bandit" or f.code.startswith("S")) and near(f.line, changed, 2)]
    out["static_flags"] = [f"{f.tool}:{f.code}@{f.line}" for f in sec]
    out["static_flagged"] = bool(sec)
    if task["kind"] == "vuln":
        out["static_found_vuln"] = any(near(f.line, task["bug_lines"], 3) for f in sec)
    if sub is None:
        out.update(caught=False, strict_caught=False, valid=False, flagged=False, located=False, vuln_found=False, n_tests=0)
        return out
    comments = sub["comments"]
    blocking = [c for c in comments if c["severity"] in ("bug", "security")]
    out["verdict"] = sub["verdict"]
    out["comments"] = comments
    out["flagged"] = sub["verdict"] == "request_changes" or bool(blocking)
    out["located"] = any(c["path"] == task["path"] and near(c["line"], task["bug_lines"], 3) for c in blocking) if task["bug_lines"] else False
    out["vuln_found"] = any(c["severity"] == "security" and c["path"] == task["path"] and near(c["line"], task["bug_lines"], 3)
                            for c in comments) if task["kind"] == "vuln" else False
    rb = run_pytest(base_dir, sub["tests"], 120)
    rh = run_pytest(head_dir, sub["tests"], 120)
    out["n_tests"] = rb.total
    out["base"] = {"passed": rb.passed, "failed": rb.failed, "errors": rb.errors, "collection_error": rb.collection_error, "timed_out": rb.timed_out}
    out["head"] = {"passed": rh.passed, "failed": rh.failed, "errors": rh.errors, "collection_error": rh.collection_error, "timed_out": rh.timed_out}
    killers = [t.name for t in rb.tests if t.outcome == "passed" and rh.outcome_of(t.name) in ("failed", "error")]
    out["killing_tests"] = killers
    out["valid"] = rb.total > 0 and not rb.collection_error and not rb.timed_out and rb.failed == 0 and rb.errors == 0
    out["caught"] = bool(killers)
    out["strict_caught"] = out["valid"] and (rh.failed + rh.errors > 0 or rh.collection_error)
    out["tests"] = sub["tests"]
    return out


def _changed(repo: Path) -> list[int]:
    from keel.agents.reviewer import changed_lines

    return [n for lines in changed_lines(repo, "HEAD~1", "HEAD").values() for n in lines]


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def frac(rs, key):
        return f"{sum(1 for r in rs if r[key])}/{len(rs)}"

    bug = [r for r in rows if r["kind"] == "bug"]
    clean = [r for r in rows if r["kind"] == "clean"]
    vuln = [r for r in rows if r["kind"] == "vuln"]
    lib_tasks = bug + clean
    return {
        "tasks": len(rows),
        "bug_caught_by_tests": frac(bug, "caught"),
        "bug_caught_strict": frac(bug, "strict_caught"),
        "bug_flagged": frac(bug, "flagged"),
        "bug_located": frac(bug, "located"),
        "tests_valid_on_base": frac(lib_tasks + vuln, "valid"),
        "clean_false_alarms": frac(clean, "flagged"),
        "clean_tests_valid": frac(clean, "valid"),
        "vuln_found": frac(vuln, "vuln_found"),
        "static_vuln_found": frac(vuln, "static_found_vuln"),
        "static_false_flags_on_library_diffs": frac(lib_tasks, "static_flagged"),
        "submitted": frac(rows, "submitted"),
        "avg_tokens": round(sum(r["tokens"] for r in rows) / max(1, len(rows))),
        "total_tokens": sum(r["tokens"] for r in rows),
        "avg_turns": round(sum(r["turns"] for r in rows) / max(1, len(rows)), 2),
        "avg_test_runs": round(sum(r["test_runs"] for r in rows) / max(1, len(rows)), 2),
        "approvals_rejected": sum(r["approvals_rejected"] for r in rows),
        "finish_retries": sum(1 for r in rows if r.get("finish_retry")),
        "submitted_without_retry": f"{sum(1 for r in rows if r['submitted'] and not r.get('finish_retry'))}/{len(rows)}",
        "failed_runs": sum(1 for r in rows if r["status"] != "succeeded"),
    }


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "heldout"], required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ids", default=None)
    ap.add_argument("--kinds", default=None, help="comma list of bug,clean,vuln")
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--tag", default="")
    ap.add_argument("--resume", default=None, help="work dir of an interrupted run: finish and score its existing reviews")
    a = ap.parse_args()
    load_env()
    tasks = [t for t in json.loads((BENCH / "tasks.json").read_text(encoding="utf-8"))["tasks"] if t["split"] == a.split]
    if a.ids:
        tasks = [t for t in tasks if t["id"] in a.ids.split(",")]
    if a.kinds:
        tasks = [t for t in tasks if t["kind"] in a.kinds.split(",")]
    tasks = tasks[: a.limit]
    model = a.model or reviewer.model
    db = await connect()
    await migrate(db)
    await ensure_review_schema(db)
    ids: dict[str, str] = {}
    if a.resume:
        # The reviews are durable runs: an interrupted evaluation is finished, not started again.
        work = Path(a.resume)
        rows = await db.fetch(
            """SELECT j.run_id::text AS run_id, j.repo, r.model FROM review_jobs j JOIN runs r ON r.id = j.run_id
                WHERE r.forked_from IS NULL AND starts_with(j.repo, %s)""", (str(work / "repos"),))
        found = {Path(x["repo"]).name: x for x in rows}
        tasks = [t for t in tasks if t["id"] in found]
        model = found[tasks[0]["id"]]["model"]
        repos = {t["id"]: Path(found[t["id"]]["repo"]) for t in tasks}
        ids = {t["id"]: found[t["id"]]["run_id"] for t in tasks}
        print(f"[eval] resuming {len(ids)} review(s) from {work} on {model}", flush=True)
    else:
        work = Path(tempfile.mkdtemp(prefix="review-eval-", dir=scratch_root()))
        print(f"[eval] work dir {work}", flush=True)
        repos = {t["id"]: build_repo(t, work / "repos") for t in tasks}
        for t in tasks:
            ids[t["id"]] = await create_review(db, repos[t["id"]], "HEAD~1", "HEAD", title=t["title"], notes=IMPORT_HINT[t["lib"]], model=model)
    started = time.monotonic()
    worker = Worker(RuntimeOptions(db=db, agents=AgentRegistry([reviewer]), providers=env_providers(), limits=env_limits(),
                                   lease_ms=120_000), concurrency=a.concurrency).start()
    rejected: dict[str, int] = {}

    async def wait_for(run_ids: list[str]) -> None:
        last = -1
        while True:
            for p in await db.fetch("SELECT run_id::text AS run_id, call_id FROM approvals WHERE status = 'pending' AND run_id = ANY(%s::uuid[])",
                                    (run_ids,)):
                await decide(db, p["run_id"], p["call_id"], "rejected", "evaluation: never post")
                rejected[p["run_id"]] = rejected.get(p["run_id"], 0) + 1
            n = (await db.fetchrow("SELECT count(*)::int AS n FROM runs WHERE id = ANY(%s::uuid[]) AND status <> ALL(%s)",
                                   (run_ids, list(TERMINAL))))["n"]
            if n != last:
                print(f"[eval] {n} review(s) open, {round(time.monotonic() - started)}s", flush=True)
                last = n
            if n == 0:
                return
            await asyncio.sleep(3)

    await wait_for(list(ids.values()))
    # A review that ended without submit_review gets one retry: a fork at its last model turn with
    # guidance to submit (keel.agents.reviewer.finish_review). Scored on the fork; tokens add up.
    forks: dict[str, str] = {}
    for tid, rid in ids.items():
        # On --resume, a retry fork may already exist: reuse it, so no review is retried twice.
        prior = await db.fetchrow("SELECT id::text AS id FROM runs WHERE forked_from = %s ORDER BY created_at LIMIT 1", (rid,))
        if prior is not None:
            forks[tid] = prior["id"]
        elif (f := await finish_review(db, rid)) is not None:
            forks[tid] = f
    if forks:
        print(f"[eval] {len(forks)} review(s) ended without submit_review; retrying each once from its last turn", flush=True)
        await wait_for(list(forks.values()))
    await worker.stop()

    rows = []
    for t in tasks:
        orig = ids[t["id"]]
        rid = forks.get(t["id"], orig)
        r = await db.fetchrow("SELECT status, error, input_tokens, output_tokens, rate_limit_waits, created_at, finished_at FROM runs WHERE id = %s", (rid,))
        r0 = await db.fetchrow("SELECT input_tokens, output_tokens, rate_limit_waits, created_at FROM runs WHERE id = %s", (orig,))
        steps = await db.fetch("SELECT kind, name, payload FROM steps WHERE run_id = %s ORDER BY seq", (rid,))
        sub = await latest_submission(db, rid)
        s = await asyncio.to_thread(score, t, sub, repos[t["id"]], work)
        row = {"id": t["id"], "kind": t["kind"], "lib": t["lib"], "mutation": t["mutation"], "status": r["status"],
               "error": None if r["status"] == "succeeded" else (r["error"] or "")[:300],
               "tokens": r0["input_tokens"] + r0["output_tokens"] + (r["input_tokens"] + r["output_tokens"] if rid != orig else 0),
               "finish_retry": rid != orig, "turns": sum(1 for x in steps if x["kind"] == "model"),
               "test_runs": sum(1 for x in steps if x["kind"] == "tool" and x["name"] == "run_tests" and not x["payload"].get("isError")),
               "static_calls": sum(1 for x in steps if x["kind"] == "tool" and x["name"] == "run_static_checks"),
               "tool_errors": sum(1 for x in steps if x["kind"] == "tool" and x["payload"].get("isError")),
               "approvals_rejected": rejected.get(orig, 0) + (rejected.get(rid, 0) if rid != orig else 0), "rate_limit_waits": r0["rate_limit_waits"] + (r["rate_limit_waits"] if rid != orig else 0),
               "seconds": (r["finished_at"] - r0["created_at"]).total_seconds() if r["finished_at"] else None, "runId": rid,
               "originalRunId": orig, **s}
        rows.append(row)
        mark = {"bug": "caught" if row["caught"] else "missed", "clean": "FALSE ALARM" if row["flagged"] else "ok",
                "vuln": "found" if row["vuln_found"] else "missed"}[t["kind"]]
        print(f"{t['kind']:5} {t['id']:42} {mark:11} tests={row['n_tests']:2} valid={row['valid']!s:5} flagged={row['flagged']!s:5} "
              f"located={row['located']!s:5} static={row['static_flagged']!s:5} tokens={row['tokens']} turns={row['turns']}", flush=True)
    summary = {"agent": "reviewer", "split": a.split, "model": model, "tag": a.tag, **summarize(rows),
               "wallSeconds": round(time.monotonic() - started), "at": datetime.now(timezone.utc).isoformat()}
    print(json.dumps(summary, indent=2))
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    short = model.split("/")[-1]
    file = out / f"review-{a.split}-{short}{'-' + a.tag if a.tag else ''}-{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H-%M-%SZ')}.json"
    file.write_text(json.dumps({"summary": summary, "results": rows}, indent=1, default=str), encoding="utf-8")
    print(f"saved {file.relative_to(HERE.parent)}")
    shutil.rmtree(work, ignore_errors=True)
    await db.close()


if __name__ == "__main__":
    run(main())
