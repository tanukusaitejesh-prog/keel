"""The reviewer agent: sandbox behaviour, the benchmark builder's helpers, and a scripted review
run end to end through the durable runtime, including a crash at every fault point."""
from __future__ import annotations

import ast
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import db_test
from keel.agents.reviewer import (
    MAX_TEST_RUNS,
    finish_review,
    changed_lines,
    create_review,
    ensure_review_schema,
    function_diff,
    latest_submission,
    reviewer,
)
from keel.agents.sandbox import run_pytest, run_static_checks, scratch_root
from keel.db import Db
from keel.define import AgentRegistry
from keel.providers import ScriptedProvider, conv, env_providers
from keel.runtime import SimulatedCrash
from keel.testing import reset, run_row, settle, steps_of

HERE = Path(__file__).resolve().parent


def _load_builder():
    path = HERE.parent / "evals" / "review_bench" / "build.py"
    spec = importlib.util.spec_from_file_location("review_bench_build", path)
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    sys.modules["review_bench_build"] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


build = _load_builder()

CLAMP_BASE = '''def clamp(value, low, high):
    """Return value limited to the range [low, high]."""
    if value < low:
        return low
    if value > high:
        return high
    return value
'''
CLAMP_HEAD = CLAMP_BASE.replace("        return high", "        return low")

CLAMP_TESTS = '''from calc import clamp

def test_inside_range_is_unchanged():
    assert clamp(5, 0, 10) == 5

def test_above_range_is_capped():
    assert clamp(15, 0, 10) == 10
'''


def _tree(tmp: Path, files: dict[str, str]) -> Path:
    tmp.mkdir(parents=True, exist_ok=True)
    for name, body in files.items():
        (tmp / name).write_text(body, encoding="utf-8")
    return tmp


# ---------------------------------------------------------------------------
# Sandbox
# ---------------------------------------------------------------------------


def test_sandbox_reports_each_failing_test(tmp_path: Path):
    res = run_pytest(_tree(tmp_path, {"calc.py": CLAMP_HEAD}), CLAMP_TESTS, 60)
    assert (res.passed, res.failed, res.errors) == (1, 1, 0)
    assert res.outcome_of("test_above_range_is_capped") == "failed"
    assert "1 passed, 1 failed" in res.summary()
    clean = run_pytest(_tree(tmp_path / "clean", {"calc.py": CLAMP_BASE}), CLAMP_TESTS, 60)
    assert (clean.passed, clean.failed) == (2, 0)


def test_sandbox_never_modifies_the_source_tree(tmp_path: Path):
    src = _tree(tmp_path, {"calc.py": CLAMP_BASE})
    run_pytest(src, CLAMP_TESTS, 60)
    assert sorted(p.name for p in src.iterdir()) == ["calc.py"]


def test_sandbox_reports_collection_errors(tmp_path: Path):
    res = run_pytest(_tree(tmp_path, {"calc.py": CLAMP_BASE}), "def test_x(:\n    pass\n", 60)
    assert res.collection_error
    assert res.summary().startswith("COLLECTION ERROR")


def test_sandbox_times_out(tmp_path: Path):
    res = run_pytest(_tree(tmp_path, {"calc.py": CLAMP_BASE}), "import time\n\ndef test_slow():\n    time.sleep(30)\n", 3)
    assert res.timed_out


def test_sandbox_blocks_network_and_scrubs_the_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("KEEL_REVIEW_SECRET_PROBE", "should-not-leak")
    code = '''import os, socket, pytest

def test_no_network():
    with pytest.raises(OSError, match="network access is disabled"):
        socket.create_connection(("example.com", 80), timeout=2)

def test_no_secrets():
    assert "KEEL_REVIEW_SECRET_PROBE" not in os.environ
'''
    res = run_pytest(_tree(tmp_path, {"calc.py": CLAMP_BASE}), code, 60)
    assert (res.passed, res.failed, res.errors) == (2, 0, 0), res.summary()


def test_static_checks_flag_shell_injection(tmp_path: Path):
    src = _tree(tmp_path, {"run.py": "import subprocess\n\n\ndef run(cmd):\n    return subprocess.run(cmd, shell=True)\n"})
    findings = run_static_checks(src, ["run.py"])
    assert any(f.line == 5 and f.code in ("S602", "B602") for f in findings), findings


# ---------------------------------------------------------------------------
# Benchmark builder helpers
# ---------------------------------------------------------------------------

SAMPLE = '''def pad(text, width):
    """Right-pad text with spaces to width."""
    missing = width - len(text)
    if missing <= 0:
        return text
    return text + " " * missing
'''


def _call(src: str, name: str, *args):
    ns: dict = {}
    exec(compile(src, "<sample>", "exec"), ns)  # noqa: S102 - our own fixed sample code
    return ns[name](*args)


def test_refactors_preserve_behaviour():
    fn = build.functions(SAMPLE)[0]
    renamed = build.refactor(SAMPLE, fn)
    assert renamed and renamed != SAMPLE and "missing =" not in renamed
    via_result = build.introduce_result(SAMPLE, fn)
    assert via_result and "result = text" in via_result
    for src in (renamed, via_result):
        for args in (("ab", 5), ("abcdef", 3), ("", 0)):
            assert _call(src, "pad", *args) == _call(SAMPLE, "pad", *args)


def test_renaming_skips_attributes_and_keyword_arguments():
    src = "def f(obj):\n    value = obj.value\n    return dict(value=value)\n"
    out = build.rename_in_function(src, ast.parse(src).body[0], {"value": "v"})
    assert out == "def f(obj):\n    v = obj.value\n    return dict(value=v)\n"


def test_every_mutation_changes_behaviour_or_text_and_still_parses():
    muts = build.mutations(SAMPLE, "pad")
    ops = {m.op.split()[0] for m in muts}
    assert {"compare", "arith", "const", "remove", "negate"} <= ops
    for m in muts:
        out = build.apply(SAMPLE, m)
        assert out != SAMPLE
        ast.parse(out)
    assert _call(build.apply(SAMPLE, next(m for m in muts if m.op == "arith -->+")), "pad", "ab", 5) != _call(SAMPLE, "pad", "ab", 5)


def test_task_titles_do_not_reveal_the_label():
    import json

    tasks = json.loads((HERE.parent / "evals" / "review_bench" / "tasks.json").read_text(encoding="utf-8"))["tasks"]
    by_kind: dict[str, set[str]] = {}
    for t in tasks:
        by_kind.setdefault(t["kind"], set()).add(t["title"].split(":", 1)[1].strip())
    assert by_kind["bug"] == by_kind["clean"] == {"clearer local variable names"}
    heldout = [t for t in tasks if t["split"] == "heldout"]
    assert sum(t["kind"] == "bug" for t in heldout) == 16
    assert sum(t["kind"] == "clean" for t in heldout) == 6
    assert sum(t["kind"] == "vuln" for t in heldout) == 4


# ---------------------------------------------------------------------------
# Git helpers
# ---------------------------------------------------------------------------


def _git_repo(root: Path) -> tuple[Path, str, str]:
    root.mkdir(parents=True, exist_ok=True)
    g = ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@localhost"]
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    (root / "calc.py").write_text(CLAMP_BASE, encoding="utf-8")
    subprocess.run(g + ["add", "."], check=True)
    subprocess.run(g + ["commit", "-qm", "base"], check=True)
    base = subprocess.run(g + ["rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    (root / "calc.py").write_text(CLAMP_HEAD, encoding="utf-8")
    subprocess.run(g + ["commit", "-qam", "head"], check=True)
    head = subprocess.run(g + ["rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    return root, base, head


def test_changed_lines_and_function_context(tmp_path: Path):
    repo, base, head = _git_repo(tmp_path / "repo")
    assert changed_lines(repo, base, head) == {"calc.py": [6]}
    diff = function_diff(repo, base, head)
    assert "def clamp" in diff and "return value" in diff  # the whole function, not just the hunk


# ---------------------------------------------------------------------------
# A scripted review through the durable runtime
# ---------------------------------------------------------------------------

COMMENT = {"path": "calc.py", "line": 6, "severity": "bug", "message": "values above the range return low instead of high"}


def _review_policy(m: list, req) -> dict:
    t = conv.turns(m)
    if t == 0:
        return {"calls": [{"name": "run_static_checks", "args": {}}, {"name": "run_tests", "args": {"test_code": CLAMP_TESTS}}]}
    if t == 1:
        return {"calls": [{"name": "read_file", "args": {"path": "../../etc/passwd"}}]}
    if t == 2:
        return {"calls": [{"name": "submit_review", "args": {"verdict": "request_changes", "summary": "clamp is broken",
                                                             "comments": [COMMENT]}}]}
    if t == 3:
        return {"calls": [{"name": "post_review", "args": {"dry_run": True}}]}
    return {"text": "Requested changes: clamp returns low for values above the range."}


def _greedy_policy(m: list, req) -> dict:
    """Keeps running tests past the limit."""
    if conv.turns(m) <= MAX_TEST_RUNS:
        return {"calls": [{"name": "run_tests", "args": {"test_code": CLAMP_TESTS}}]}
    return {"text": "stopped"}


def _forgetful_policy(m: list, req) -> dict:
    """Writes its review as a reply instead of submitting it, unless told to submit."""
    if conv.turns(m) == 0:
        return {"calls": [{"name": "run_tests", "args": {"test_code": CLAMP_TESTS}}]}
    if "must now call submit_review" in req.system and not any(x.name == "submit_review" for x in conv.tool_results(m)):
        return {"calls": [{"name": "submit_review", "args": {"verdict": "request_changes", "summary": "clamp is broken",
                                                             "comments": [COMMENT]}}]}
    return {"text": "clamp returns low above the range" if conv.turns(m) == 1 else "submitted"}


POLICIES = {"review": _review_policy, "greedy": _greedy_policy, "forgetful": _forgetful_policy}
REG = AgentRegistry([reviewer])
PROVIDERS = env_providers({"scripted": lambda model: ScriptedProvider(model, POLICIES[model])})


async def _start(db: Db, tmp: Path, policy: str = "review") -> str:
    await ensure_review_schema(db)
    shutil.rmtree(tmp, ignore_errors=True)
    repo, base, head = _git_repo(tmp)
    return await create_review(db, repo, base, head, title="Refactor clamp", model=f"scripted:{policy}")


async def _snapshot(db: Db, run_id: str) -> dict:
    r = await run_row(db, run_id)
    sub = await latest_submission(db, run_id)
    return {
        "status": r["status"],
        "result": r["result"],
        "steps": [(s["seq"], s["kind"], s["name"]) for s in await steps_of(db, run_id)],
        "submissions": await db.fetch("SELECT verdict, comments FROM review_submissions WHERE run_id = %s", (run_id,)),
        "posts": await db.fetch("SELECT target, dry_run FROM review_posts WHERE run_id = %s", (run_id,)),
        "approvals": await db.fetch("SELECT status FROM approvals WHERE run_id = %s", (run_id,)),
        "comments": sub["comments"] if sub else None,
    }


@db_test
async def test_a_review_runs_tests_submits_once_and_pauses_before_posting(db: Db):
    run_id = await _start(db, scratch_root() / "t-review-flow")
    seen: list = []

    def approver(a):
        seen.append(a["input"])
        return ("approved", None)

    await settle(db, [run_id], agents=REG, providers=PROVIDERS, approver=approver, lease_ms=2000)
    snap = await _snapshot(db, run_id)
    assert snap["status"] == "succeeded"
    assert seen == [{"dry_run": True}]  # post_review waited for a human
    assert snap["comments"] == [COMMENT]
    assert (await latest_submission(db, run_id))["tests"] == CLAMP_TESTS  # the file it last ran
    assert snap["posts"] == [{"target": "none", "dry_run": True}]
    tool_steps = {s["name"]: s["payload"] for s in await steps_of(db, run_id) if s["kind"] == "tool"}
    assert "1 passed, 1 failed" in tool_steps["run_tests"]["content"]
    assert tool_steps["read_file"]["isError"]  # path outside the repository


@db_test
async def test_a_rejected_post_records_nothing(db: Db):
    run_id = await _start(db, scratch_root() / "t-review-reject")
    await settle(db, [run_id], agents=REG, providers=PROVIDERS, approver=lambda a: ("rejected", "no"), lease_ms=2000)
    snap = await _snapshot(db, run_id)
    assert snap["status"] == "succeeded"
    assert len(snap["submissions"]) == 1
    assert snap["posts"] == []


@db_test
async def test_test_runs_are_capped(db: Db):
    run_id = await _start(db, scratch_root() / "t-review-greedy", "greedy")
    await settle(db, [run_id], agents=REG, providers=PROVIDERS, lease_ms=2000, timeout_ms=180_000)
    runs = [s["payload"] for s in await steps_of(db, run_id) if s["kind"] == "tool" and s["name"] == "run_tests"]
    assert len(runs) == MAX_TEST_RUNS + 1
    assert [p.get("isError", False) for p in runs] == [False] * MAX_TEST_RUNS + [True]
    assert "limit reached" in runs[-1]["content"]


@db_test
async def test_a_review_that_forgets_to_submit_is_finished_by_a_fork_without_rerunning_tools(db: Db):
    run_id = await _start(db, scratch_root() / "t-review-forgetful", "forgetful")
    await settle(db, [run_id], agents=REG, providers=PROVIDERS, lease_ms=2000)
    assert (await run_row(db, run_id))["status"] == "succeeded"
    assert await latest_submission(db, run_id) is None
    fork = await finish_review(db, run_id)
    assert fork is not None
    await settle(db, [fork], agents=REG, providers=PROVIDERS, lease_ms=2000)
    sub = await latest_submission(db, fork)
    assert sub is not None and sub["comments"] == [COMMENT]
    steps = await steps_of(db, fork)
    assert [s["name"] for s in steps if s["kind"] == "tool"] == ["run_tests", "submit_review"]  # run_tests copied, not re-run
    assert await finish_review(db, fork) is None  # nothing left to finish


@db_test
async def test_crashing_at_every_fault_point_of_a_review_gives_the_clean_result(db: Db):
    """submit_review is stored exactly once and post_review recorded exactly once, wherever the worker dies."""
    tmp = scratch_root() / "t-review-crash"
    points = 0

    def count(p, lease):
        nonlocal points
        points += 1

    run_id = await _start(db, tmp)
    await settle(db, [run_id], agents=REG, providers=PROVIDERS, fault=count, lease_ms=2000)
    expected = await _snapshot(db, run_id)
    assert expected["status"] == "succeeded" and points > 10

    for k in range(1, points + 1):
        await reset(db)
        n = 0

        def crash(p, lease):
            nonlocal n
            n += 1
            if n == k:
                raise SimulatedCrash(f"#{k} {p}")

        run_id = await _start(db, tmp)
        await settle(db, [run_id], agents=REG, providers=PROVIDERS, fault=crash, lease_ms=400, timeout_ms=120_000)
        got = await _snapshot(db, run_id)
        assert got == expected, f"crash at fault point #{k}"
        assert len(got["submissions"]) == 1 and len(got["posts"]) == 1
    print(f"\nreview crash sweep: {points} fault points, each gave the clean run's steps, one submission and one post record")
