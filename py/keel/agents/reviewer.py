"""The `reviewer` agent: reviews a git diff, writes unit tests for the changed code, runs them in
a sandbox, runs static checks, and drafts review comments with a severity and a file:line.

Every step is an ordinary durable Keel step, so a killed worker resumes a review without
re-asking the model or re-running anything that has a lasting effect. Tool effects:

- read_file, run_tests, run_static_checks: `read`. run_tests writes the candidate tests only into
  a throwaway copy of the code (see sandbox.py), so running it again after a crash is harmless.
- submit_review: `write`. The final tests, comments and verdict are stored in the step's own
  transaction, exactly once.
- post_review: `external`, and it always pauses for a human to approve it. It is a dry run unless
  the job names a GitHub PR and KEEL_REVIEW_ALLOW_POST=1; a dry run only records the text.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import tarfile
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..db import Db
from ..define import ToolInput, define_agent, define_tool
from ..runtime import DEFAULT_MAX_TOKENS, DEFAULT_MAX_TURNS
from ..types import ToolContext, ToolError
from .sandbox import run_pytest, run_static_checks, scratch_root

#: How many times one review may run its tests (the first run plus fixes).
MAX_TEST_RUNS = 4
READ_FILE_MAX_LINES = 200

REVIEW_SCHEMA = """
CREATE TABLE IF NOT EXISTS review_jobs (
  run_id        uuid PRIMARY KEY REFERENCES runs(id) ON DELETE CASCADE,
  repo          text NOT NULL,
  base_ref      text NOT NULL,
  head_ref      text NOT NULL,
  head_dir      text NOT NULL,
  changed       jsonb NOT NULL,
  github_repo   text,
  github_pr     int,
  created_at    timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS review_submissions (
  run_id        uuid NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
  call_id       text NOT NULL,
  verdict       text NOT NULL,
  summary       text NOT NULL,
  tests         text NOT NULL,
  comments      jsonb NOT NULL,
  created_at    timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (run_id, call_id)
);
CREATE TABLE IF NOT EXISTS review_posts (
  idempotency_key text PRIMARY KEY,
  run_id        uuid NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
  target        text NOT NULL,
  dry_run       boolean NOT NULL,
  body          text NOT NULL,
  created_at    timestamptz NOT NULL DEFAULT now()
);
"""


async def ensure_review_schema(db: Db) -> None:
    """The reviewer's own tables, kept out of schema.sql so the shared, hash-checked schema the
    TypeScript runtime also uses does not change."""
    async with db.pool.connection() as conn:
        await conn.execute("SELECT pg_advisory_lock(727102)")
        try:
            await conn.execute(REVIEW_SCHEMA)  # type: ignore[arg-type]
        finally:
            await conn.execute("SELECT pg_advisory_unlock(727102)")


# ---------------------------------------------------------------------------
# Git helpers
# ---------------------------------------------------------------------------


def git(repo: str | Path, *args: str, check: bool = True) -> str:
    proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if check and proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout


_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def changed_lines(repo: str | Path, base: str, head: str) -> dict[str, list[int]]:
    """Line numbers in the head version that the diff adds or changes, per file."""
    out: dict[str, list[int]] = {}
    path = None
    for line in git(repo, "diff", "-U0", "--no-color", "--no-renames", base, head).splitlines():
        if line.startswith("+++ "):
            path = None if line[4:] == "/dev/null" else line[6:]
        elif path and (m := _HUNK.match(line)):
            start, count = int(m.group(1)), int(m.group(2) or "1")
            out.setdefault(path, []).extend(range(start, start + count))
    return out


def function_diff(repo: str | Path, base: str, head: str) -> str:
    """The diff with each changed function shown whole (git diff --function-context)."""
    # git's built-in Python driver finds def/class boundaries; it needs the diff=python attribute.
    attrs = scratch_root() / "keel-review.gitattributes"
    if not attrs.exists():
        attrs.write_text("*.py diff=python\n", encoding="utf-8")
    return git(repo, "-c", f"core.attributesFile={attrs.as_posix()}", "diff", "--no-color", "--function-context",
               "--no-renames", base, head)


def materialize(repo: str | Path, ref: str, dest: str | Path) -> Path:
    """Write the tree at ref into dest, without touching the repository's own checkout."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    data = subprocess.run(["git", "-C", str(repo), "archive", "--format=tar", ref], capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        t.extractall(dest, filter="data")
    return dest


@dataclass
class ReviewJob:
    run_id: str
    repo: str
    base_ref: str
    head_ref: str
    head_dir: str
    changed: dict[str, list[int]]
    github_repo: str | None = None
    github_pr: int | None = None


async def create_review(
    db: Db,
    repo: str | Path,
    base: str,
    head: str,
    *,
    title: str,
    description: str = "",
    notes: str = "",
    model: str | None = None,
    github_repo: str | None = None,
    github_pr: int | None = None,
    agent_name: str = "reviewer",
) -> str:
    """Start a durable review run for base..head of a local repository. The run row and its job
    row are inserted in one transaction, so no worker can claim a run whose job is missing."""
    base_sha = git(repo, "rev-parse", base).strip()
    head_sha = git(repo, "rev-parse", head).strip()
    diff = function_diff(repo, base_sha, head_sha)
    if not diff.strip():
        raise ValueError("empty diff")
    changed = changed_lines(repo, base_sha, head_sha)
    head_dir = materialize(repo, head_sha, Path(scratch_root()) / f"head-{head_sha[:12]}")
    a = reviewer if agent_name == "reviewer" else None
    prompt = review_prompt(title, description, diff, notes)
    async with db.transaction() as tx:
        row = await tx.fetchrow(
            "INSERT INTO runs (agent, input, model, max_turns, max_tokens, mode) VALUES (%s, %s, %s, %s, %s, 'live') RETURNING id::text AS id",
            (agent_name, prompt, model or (a.model if a else reviewer.model), (a.max_turns if a else None) or DEFAULT_MAX_TURNS,
             (a.max_tokens if a else None) or DEFAULT_MAX_TOKENS),
        )
        run_id = row["id"]  # type: ignore[index]
        await tx.execute(
            "INSERT INTO review_jobs (run_id, repo, base_ref, head_ref, head_dir, changed, github_repo, github_pr) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
            (run_id, str(repo), base_sha, head_sha, str(head_dir), json.dumps(changed), github_repo, github_pr),
        )
    return run_id


def review_prompt(title: str, description: str, diff: str, notes: str = "") -> str:
    parts = [f"Review this pull request.\n\nTitle: {title}"]
    if description:
        parts.append(f"Description: {description}")
    if notes:
        parts.append(notes)
    parts.append(f"Diff (each changed function shown whole):\n```diff\n{diff}```")
    return "\n\n".join(parts)


async def _job(ctx: ToolContext) -> ReviewJob:
    row = await ctx.db.fetchrow("SELECT * FROM review_jobs WHERE run_id = %s", (ctx.run_id,))
    if row is None:
        # A forked run reviews the same job as the run it was forked from.
        row = await ctx.db.fetchrow("SELECT j.* FROM review_jobs j JOIN runs r ON r.forked_from = j.run_id WHERE r.id = %s", (ctx.run_id,))
    if row is None:
        raise ToolError("no review job is attached to this run")
    changed = row["changed"] if isinstance(row["changed"], dict) else json.loads(row["changed"])
    return ReviewJob(str(row["run_id"]), row["repo"], row["base_ref"], row["head_ref"], row["head_dir"], changed,
                     row["github_repo"], row["github_pr"])


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


class ReadFileIn(ToolInput):
    path: str = Field(min_length=1, max_length=300, description="Path relative to the repository root, e.g. pkg/module.py")
    start_line: int = Field(default=1, ge=1)
    end_line: int | None = Field(default=None, ge=1, description=f"Inclusive. At most {READ_FILE_MAX_LINES} lines per call.")


async def _read_file(ctx: ToolContext, i: ReadFileIn) -> str:
    job = await _job(ctx)
    root = Path(job.head_dir).resolve()
    target = (root / i.path).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        raise ToolError(f"no such file in the repository: {i.path}")
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    end = min(len(lines), i.end_line or len(lines), i.start_line + READ_FILE_MAX_LINES - 1)
    if i.start_line > len(lines):
        raise ToolError(f"{i.path} has only {len(lines)} lines")
    body = "\n".join(f"{n:>5}  {lines[n - 1]}" for n in range(i.start_line, end + 1))
    more = f"\n({len(lines)} lines in total)" if end < len(lines) else ""
    return f"{i.path} lines {i.start_line}-{end}:\n{body}{more}"


read_file = define_tool(
    name="read_file",
    description=f"Read lines of a file as it is in the pull request (head). Lines are numbered. At most {READ_FILE_MAX_LINES} lines per call.",
    effect="read",
    input=ReadFileIn,
    run=_read_file,
    max_output_chars=12_000,
)


class RunTestsIn(ToolInput):
    test_code: str = Field(min_length=1, max_length=20_000, description="A complete pytest file. It is saved at the repository root, so import the code under review by its module path.")


async def _run_tests(ctx: ToolContext, i: RunTestsIn) -> str:
    job = await _job(ctx)
    used = await ctx.db.fetchrow(
        "SELECT count(*)::int AS n FROM steps WHERE run_id = %s AND kind = 'tool' AND name = 'run_tests' AND NOT coalesce((payload->>'isError')::boolean, false)",
        (ctx.run_id,),
    )
    if used and used["n"] >= MAX_TEST_RUNS:
        raise ToolError(f"test-run limit reached ({MAX_TEST_RUNS}); submit your review with the tests you have")
    res = await asyncio.to_thread(run_pytest, job.head_dir, i.test_code, 60.0)
    return f"Ran against the pull request's code (run {(used['n'] if used else 0) + 1} of {MAX_TEST_RUNS}).\n" + res.summary()


run_tests = define_tool(
    name="run_tests",
    description=(f"Run a pytest file against the code in the pull request, in a sandbox (fresh copy of the repo, no network, "
                 f"60 s limit). Returns pass/fail counts and each failure. At most {MAX_TEST_RUNS} runs per review."),
    effect="read",
    input=RunTestsIn,
    run=_run_tests,
)


class NoInput(ToolInput):
    pass


def _near(line: int, lines: list[int], slack: int = 2) -> bool:
    return any(abs(line - n) <= slack for n in lines)


async def _run_static_checks(ctx: ToolContext, _i: NoInput) -> str:
    job = await _job(ctx)
    findings = await asyncio.to_thread(run_static_checks, job.head_dir, list(job.changed))
    on_diff = [f for f in findings if _near(f.line, job.changed.get(f.path, []))]
    if not on_diff:
        return f"No ruff or bandit findings on the changed lines ({len(findings)} elsewhere in the changed files, not shown)."
    lines = [f"- {f.path}:{f.line} {f.tool} {f.code}{' [' + f.severity + ']' if f.severity else ''}: {f.message}" for f in on_diff]
    return f"Findings on or next to changed lines ({len(findings) - len(on_diff)} others elsewhere in these files, not shown):\n" + "\n".join(lines)


static_checks = define_tool(
    name="run_static_checks",
    description="Run ruff (pyflakes, bugbear, bandit rules) and bandit on the changed files. Shows findings on or next to changed lines.",
    effect="read",
    input=NoInput,
    run=_run_static_checks,
)


class Comment(BaseModel):
    model_config = ConfigDict(strict=True)
    path: str = Field(min_length=1, max_length=300)
    line: int = Field(ge=1, description="Line number in the pull request's version of the file")
    severity: Literal["bug", "security", "suggestion", "nit"]
    message: str = Field(min_length=1, max_length=1500, description="What is wrong and why")


class SubmitIn(ToolInput):
    verdict: Literal["approve", "request_changes"] = Field(description="request_changes if any comment is a bug or security issue")
    summary: str = Field(min_length=1, max_length=1500)
    comments: list[Comment] = Field(default_factory=list, max_length=20)


async def _last_tests(ctx: ToolContext) -> str | None:
    """The test file of the latest run_tests call: preferably one pytest could collect."""
    rows = await ctx.tx.fetch(
        "SELECT payload FROM steps WHERE run_id = %s AND kind = 'tool' AND name = 'run_tests' AND NOT coalesce((payload->>'isError')::boolean, false) ORDER BY seq DESC",
        (ctx.run_id,),
    )
    collected = [r for r in rows if "COLLECTION ERROR" not in (r["payload"].get("content") or "")]
    best = (collected or rows or [None])[0]
    return best["payload"]["args"]["test_code"] if best else None


async def _submit_review(ctx: ToolContext, i: SubmitIn) -> Any:
    tests = await _last_tests(ctx)
    if tests is None:
        raise ToolError("run your tests with run_tests first: the last test file you ran is the one submitted")
    await ctx.tx.execute(
        "INSERT INTO review_submissions (run_id, call_id, verdict, summary, tests, comments) VALUES (%s, %s, %s, %s, %s, %s)",
        (ctx.run_id, ctx.call_id, i.verdict, i.summary, tests, json.dumps([c.model_dump() for c in i.comments])),
    )
    return {"saved": True, "verdict": i.verdict, "comments": len(i.comments), "tests": "the last test file you ran"}


submit_review = define_tool(
    name="submit_review",
    description=("Save the review: the verdict, a summary and the comments. The tests saved with it are the last test file "
                 "you ran with run_tests. Call it once, at the end."),
    effect="write",
    input=SubmitIn,
    run=_submit_review,
)


def format_review(sub: dict[str, Any], key: str | None = None) -> str:
    comments = sub["comments"] if isinstance(sub["comments"], list) else json.loads(sub["comments"])
    lines = [f"**Automated review: {sub['verdict'].replace('_', ' ')}**", "", sub["summary"], ""]
    for c in comments:
        lines.append(f"- `{c['path']}:{c['line']}` **{c['severity']}**: {c['message']}")
    lines += ["", "<details><summary>Generated tests</summary>", "", "```python", sub["tests"], "```", "</details>"]
    if key:
        lines.append(f"<!-- keel-review:{key} -->")
    return "\n".join(lines)


class PostIn(ToolInput):
    dry_run: bool = Field(default=True, description="Only record the review text; do not post it anywhere")


async def _post_review(ctx: ToolContext, i: PostIn) -> Any:
    job = await _job(ctx)
    sub = await ctx.db.fetchrow("SELECT * FROM review_submissions WHERE run_id = %s ORDER BY created_at DESC LIMIT 1", (ctx.run_id,))
    if sub is None:
        raise ToolError("nothing to post: call submit_review first")
    body = format_review(sub, ctx.idempotency_key)
    live = (not i.dry_run) and bool(job.github_repo and job.github_pr) and os.environ.get("KEEL_REVIEW_ALLOW_POST") == "1"
    target = f"github:{job.github_repo}#{job.github_pr}" if job.github_repo and job.github_pr else "none"
    done = await ctx.db.fetchrow("SELECT dry_run FROM review_posts WHERE idempotency_key = %s", (ctx.idempotency_key,))
    if done is not None:
        return {"posted": not done["dry_run"], "target": target, "note": "already recorded for this call"}
    if live:
        # Remote dedup: the key is embedded in the body, so a retry after a crash finds the earlier post.
        existing = await asyncio.to_thread(
            subprocess.run, ["gh", "api", f"repos/{job.github_repo}/pulls/{job.github_pr}/reviews", "--jq", ".[].body"],
            capture_output=True, text=True, encoding="utf-8")
        if f"keel-review:{ctx.idempotency_key}" not in (existing.stdout or ""):
            proc = await asyncio.to_thread(
                subprocess.run, ["gh", "pr", "review", str(job.github_pr), "--repo", str(job.github_repo), "--comment", "--body-file", "-"],
                input=body, capture_output=True, text=True, encoding="utf-8")
            if proc.returncode != 0:
                raise ToolError(f"gh pr review failed: {proc.stderr.strip()[:300]}")
    await ctx.db.execute(
        "INSERT INTO review_posts (idempotency_key, run_id, target, dry_run, body) VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
        (ctx.idempotency_key, ctx.run_id, target, not live, body),
    )
    return {"posted": live, "target": target, "dry_run": not live}


post_review = define_tool(
    name="post_review",
    description="Post the submitted review to the pull request. A human must approve it first. Only call it if the user asked you to post.",
    effect="external",
    needs_approval=True,
    input=PostIn,
    run=_post_review,
)

SYSTEM = """You review pull requests in Python repositories. The repository has no tests for the changed code: you write them.
1. Read the diff. Use read_file if you need more of the module (imports, helpers, docstrings).
2. Write a pytest file that checks the changed code's intended behaviour. Infer the intent from docstrings, examples, names, the PR title and the rest of the module, not from the new code alone: a pull request can contain a mistake. Test concrete inputs and exact expected outputs. Put every check inside a `def test_...():` function; assertions at module level are not collected as tests.
3. Run it with run_tests. If a test fails, decide who is wrong. If your expectation was wrong, fix the test. If the code contradicts its documented or obvious intent, keep the failing test and report a bug. Never weaken a test only to make it pass.
4. Use run_static_checks to look for security and correctness problems in the changed lines (user input reaching SQL, shell commands, file paths, deserialisation, eval).
5. Call submit_review once with comments (path, line in the new file, severity: bug, security, suggestion or nit, and message) and the verdict. The tests saved with the review are the last file you ran with run_tests, so run your final version before submitting. Set the verdict: request_changes if any comment is a bug or security issue, otherwise approve. Do not report style preferences as bugs.
Your review is recorded only through submit_review: a review written as a reply is lost. Always finish by calling submit_review, even if some tests still fail or you could not get them to run; then reply with one sentence.
Never post the review unless the user asks you to."""

reviewer = define_agent(
    name="reviewer",
    description="Reviews a git diff: writes and runs unit tests in a sandbox, runs static checks, and drafts comments with severity and file:line.",
    model="groq:openai/gpt-oss-120b",
    reasoning_effort="low",
    max_turns=12,
    max_tokens=45_000,
    max_output_tokens=4096,
    system=SYSTEM,
    tools=[read_file, run_tests, static_checks, submit_review, post_review],
)


FINISH_GUIDANCE = (
    "You must now call submit_review, with one comment for each problem you found (path, line in the new file, "
    "severity, message). Use request_changes if any comment is a bug or security issue. "
    "Do not reply in text before calling it."
)


async def finish_review(db: Db, run_id: str) -> str | None:
    """If a finished review run ended without calling submit_review, fork it at its last model turn
    with guidance to submit, and return the new run's id. Steps before that turn are reused, so no
    tool runs again. Returns None when there is nothing to finish."""
    from ..runtime import TERMINAL, fork_run

    r = await db.fetchrow("SELECT status FROM runs WHERE id = %s", (run_id,))
    if r is None or r["status"] not in TERMINAL or await latest_submission(db, run_id) is not None:
        return None
    last = await db.fetchrow("SELECT max(seq) AS seq FROM steps WHERE run_id = %s AND kind = 'model'", (run_id,))
    if last is None or last["seq"] is None:
        return None
    return await fork_run(db, run_id, last["seq"], guidance=FINISH_GUIDANCE)


async def latest_submission(db: Db, run_id: str) -> dict[str, Any] | None:
    row = await db.fetchrow("SELECT * FROM review_submissions WHERE run_id = %s ORDER BY created_at DESC, call_id DESC LIMIT 1", (run_id,))
    if row and not isinstance(row["comments"], list):
        row["comments"] = json.loads(row["comments"])
    return row


def cleanup_head_dirs() -> None:
    for p in Path(scratch_root()).glob("head-*"):
        shutil.rmtree(p, ignore_errors=True)
