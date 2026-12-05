"""Durable agent runtime.

Each run is an append-only log of model turns and tool results in Postgres. A worker claims a
run with a lease, rebuilds the conversation from the log, and takes the next step. Because
every step is committed atomically with its effects, a worker can die at any instant and
another one continues: recorded model turns are replayed rather than re-requested, and
committed tool calls never run again.

Ownership is fenced: each claim increments lease_token and every write first locks the run
row and checks the token, so a stalled worker that lost its lease cannot commit anything
after another worker took over.

This is a port of server/src/core/runtime.ts; the SQL, the fault points and the step-log
format are the same, so both implementations can work on one database.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import time
from dataclasses import dataclass, field, replace
from typing import Any, Awaitable, Callable, Literal

from psycopg.types.json import Jsonb
from pydantic import BaseModel, ValidationError

from .db import Db, Tx, is_transient_db_error
from .define import AgentRegistry, tool_spec
from .ratelimit import Limits, drain, estimate_tokens, reconcile, reserve
from .types import (
    AgentDef,
    Message,
    ModelProvider,
    ModelRequest,
    ModelTurn,
    RateLimited,
    ToolCall,
    ToolContext,
    ToolDef,
    ToolError,
    ToolSpec,
    TransientModelError,
)

FaultPoint = Literal[
    "model:before-call",
    "model:before-commit",
    "model:after-commit",
    "tool:before-run",
    "tool:before-commit",
    "tool:after-commit",
    "agent:before-commit",
    "approval:before-commit",
    "finish:before-commit",
    "agent:after-spawn",
]
RunMode = Literal["live", "counterfactual"]
RunOutcome = Literal["succeeded", "failed", "paused", "waiting", "deferred", "abandoned"]
ProviderResolver = Callable[[str], ModelProvider]
FaultHook = Callable[[str, "Lease"], "Awaitable[None] | None"]

TERMINAL = ("succeeded", "failed", "cancelled")
MAX_TRANSIENT_ERRORS = 5
DEFAULT_MAX_TURNS = 20
DEFAULT_MAX_TOKENS = 100_000
DEFAULT_MAX_OUTPUT_TOKENS = 4096
DEFAULT_MAX_OUTPUT_CHARS = 6000
DEFAULT_MAX_DEPTH = 3


class SimulatedCrash(Exception):
    """Emulates process death in tests: the worker drops the run without releasing its lease."""


class LeaseLost(Exception):
    """Another worker owns the run now (or it was cancelled). Stop and write nothing."""


class ConflictError(Exception):
    pass


@dataclass
class Lease:
    run_id: str
    owner: str
    token: int


@dataclass
class RunRow:
    id: str
    agent: str
    input: str
    model: str
    depth: int
    parent_id: str | None
    lease_token: int
    max_turns: int
    max_tokens: int
    input_tokens: int
    output_tokens: int
    #: 'counterfactual' runs never leave side effects behind (see _handle_call).
    mode: str
    #: Lessons added to the system prompt, fixed when the run starts so replay stays deterministic.
    guidance: str | None


@dataclass
class RuntimeOptions:
    db: Db
    agents: AgentRegistry
    providers: ProviderResolver
    lease_ms: int
    limits: Limits | None = None
    max_depth: int | None = None
    #: Test hook: raise SimulatedCrash at a named point.
    fault: FaultHook | None = None


RUN_COLUMNS = (
    "id::text AS id, agent, input, model, depth, parent_id::text AS parent_id, lease_token, max_turns, "
    "max_tokens, input_tokens, output_tokens, mode, guidance"
)

# ---------------------------------------------------------------------------
# Claiming
# ---------------------------------------------------------------------------


async def claim_run(db: Db, owner: str, lease_ms: int) -> RunRow | None:
    """Claim the oldest runnable run: queued and due, or running with an expired lease."""
    row = await db.fetchrow(
        f"""UPDATE runs
               SET status = 'running', lease_owner = %(owner)s, lease_token = lease_token + 1,
                   recoveries = recoveries + (status = 'running')::int,
                   lease_expires_at = now() + make_interval(secs => %(ms)s::float / 1000), updated_at = now()
             WHERE id = (
                     SELECT id FROM runs
                      WHERE (status = 'queued' AND not_before <= now())
                         OR (status = 'running' AND lease_expires_at < now())
                      ORDER BY not_before
                      FOR UPDATE SKIP LOCKED
                      LIMIT 1)
               AND ((status = 'queued' AND not_before <= now()) OR (status = 'running' AND lease_expires_at < now()))
         RETURNING {RUN_COLUMNS}""",
        {"owner": owner, "ms": lease_ms},
    )
    return RunRow(**row) if row else None


async def _fence(tx: Tx, lease: Lease) -> None:
    """Lock the run row and prove we still hold the lease. First statement of every write."""
    n = await tx.execute(
        "SELECT 1 FROM runs WHERE id = %s AND lease_owner = %s AND lease_token = %s AND status = 'running' FOR UPDATE",
        (lease.run_id, lease.owner, lease.token),
    )
    if n != 1:
        raise LeaseLost(f"lease on {lease.run_id} lost")


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------


@dataclass
class ReplayState:
    messages: list[Message]
    next_seq: int
    turns: int
    last: ModelTurn | None
    #: Tool calls of the last turn that have no recorded result yet, in order.
    pending: list[ToolCall] = field(default_factory=list)


def replay(input: str, steps: list[dict[str, Any]]) -> ReplayState:
    messages = [Message(role="user", content=input)]
    last: ModelTurn | None = None
    turns = 0
    answered: set[str] = set()
    for s in steps:
        if s["kind"] == "model":
            last = ModelTurn.from_json(s["payload"]["turn"])
            messages.append(Message(role="assistant", content=last.text, tool_calls=last.tool_calls, provider=last.provider, raw=last.raw))
            turns += 1
            answered.clear()
        else:
            p = s["payload"]
            messages.append(Message(role="tool", call_id=s["call_id"], name=s["name"], content=p["content"], is_error=bool(p.get("isError"))))
            answered.add(s["call_id"])
    pending = [c for c in last.tool_calls if c.id not in answered] if last and last.stop == "tool_calls" else []
    return ReplayState(messages=messages, next_seq=len(steps), turns=turns, last=last, pending=pending)


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------

_spec_cache: dict[int, list[ToolSpec]] = {}


def _specs_for(agent: AgentDef) -> list[ToolSpec]:
    s = _spec_cache.get(id(agent))
    if s is None:
        s = _spec_cache[id(agent)] = [tool_spec(t) for t in agent.tools]
    return s


def _ms() -> float:
    return time.perf_counter() * 1000


async def execute_run(run: RunRow, owner: str, opts: RuntimeOptions) -> RunOutcome:
    lease = Lease(run.id, owner, run.lease_token)
    db = opts.db

    async def fault(point: str) -> None:
        if opts.fault:
            r = opts.fault(point, lease)
            if inspect.isawaitable(r):
                await r

    aborted = asyncio.Event()
    lost = False

    async def heartbeat() -> None:
        nonlocal lost
        interval = max(50, opts.lease_ms // 3) / 1000
        while True:
            await asyncio.sleep(interval)
            try:
                n = await db.execute(
                    """UPDATE runs SET lease_expires_at = now() + make_interval(secs => %s::float / 1000)
                        WHERE id = %s AND lease_owner = %s AND lease_token = %s AND status = 'running'""",
                    (opts.lease_ms, lease.run_id, lease.owner, lease.token),
                )
                if n != 1:
                    lost = True
                    aborted.set()
                    return
            except Exception:
                pass  # transient: the next beat or the fence decides

    beat = asyncio.create_task(heartbeat())
    tokens_used = run.input_tokens + run.output_tokens
    try:
        agent = opts.agents.get(run.agent)
        while True:
            if lost:
                raise LeaseLost(f"lease on {run.id} lost")
            steps = await db.fetch("SELECT seq, kind, call_id, name, payload FROM steps WHERE run_id = %s ORDER BY seq", (run.id,))
            st = replay(run.input, steps)

            # 1. Unanswered tool calls from the last turn.
            if st.pending:
                r = await _handle_call(st.pending[0], st, run, agent, lease, opts, fault, aborted)
                if r != "done":
                    return r
                continue

            # 2. The model has finished, or stopped in a way we cannot continue.
            last = st.last
            if last and last.stop != "tool_calls":
                if last.stop == "end":
                    await _finish(db, lease, run, fault, "succeeded", result=last.text.strip() or "(empty answer)")
                    return "succeeded"
                why = (
                    "model output was truncated (max output tokens)"
                    if last.stop == "length"
                    else "model declined the request"
                    if last.stop == "refusal"
                    else "model stopped unexpectedly"
                )
                await _finish(db, lease, run, fault, "failed", error=why)
                return "failed"

            # 3. Ask the model for the next turn, within budget and rate limits.
            if st.turns >= run.max_turns:
                await _finish(db, lease, run, fault, "failed", error=f"turn budget exhausted ({run.max_turns} model turns)")
                return "failed"
            if tokens_used >= run.max_tokens:
                await _finish(db, lease, run, fault, "failed", error=f"token budget exhausted ({tokens_used} of {run.max_tokens})")
                return "failed"
            provider = opts.providers(run.model)
            req = ModelRequest(
                system=f"{agent.system}\n\n{run.guidance}" if run.guidance else agent.system,
                messages=st.messages,
                tools=_specs_for(agent),
                max_output_tokens=agent.max_output_tokens or DEFAULT_MAX_OUTPUT_TOKENS,
                reasoning_effort=agent.reasoning_effort,
            )
            tpm = opts.limits.tpm(run.model) if opts.limits else None
            estimate = estimate_tokens([req.system, req.messages, req.tools], req.max_output_tokens)
            reserved: float = 0
            if tpm:
                reserved, wait_ms = await reserve(db, run.model, tpm, estimate)
                if wait_ms > 0:
                    await _park(db, lease, wait_ms)
                    return "deferred"
            await fault("model:before-call")
            t0 = _ms()
            try:
                turn = await _until_aborted(provider.complete(req), aborted, run.id)
            except RateLimited as err:
                if tpm:
                    await drain(db, run.model)
                await _park(db, lease, err.retry_after_ms)
                return "deferred"
            latency = round(_ms() - t0)
            # A turn with no text and no tool calls is a provider glitch, not an answer: resample it.
            if turn.stop == "end" and not turn.text.strip() and not turn.tool_calls:
                raise TransientModelError("model returned an empty response")
            if tpm:
                await reconcile(db, run.model, turn.usage.input + turn.usage.output - reserved)
            async with db.transaction() as tx:
                await _fence(tx, lease)
                await tx.execute(
                    "INSERT INTO steps (run_id, seq, kind, payload, latency_ms) VALUES (%s, %s, 'model', %s, %s)",
                    (run.id, st.next_seq, Jsonb({"turn": turn.to_json()}), latency),
                )
                await tx.execute(
                    "UPDATE runs SET input_tokens = input_tokens + %s, output_tokens = output_tokens + %s, updated_at = now() WHERE id = %s",
                    (turn.usage.input, turn.usage.output, run.id),
                )
                await fault("model:before-commit")
            tokens_used += turn.usage.input + turn.usage.output
            await fault("model:after-commit")
    except Exception as err:
        if isinstance(err, (SimulatedCrash, LeaseLost)) or lost:
            return "abandoned"
        message = (str(err) or type(err).__name__)[:2000]
        try:
            if is_transient_db_error(err) or isinstance(err, TransientModelError):
                if await _requeue(db, lease, message):
                    return "deferred"
            await _finish(db, lease, run, fault, "failed", error=message)
            return "failed"
        except Exception as inner:
            if isinstance(inner, (LeaseLost, SimulatedCrash)) or is_transient_db_error(inner):
                return "abandoned"  # lease expiry retries it
            raise
    finally:
        beat.cancel()
        try:
            await beat
        except BaseException:
            pass


async def _until_aborted(coro: Awaitable[ModelTurn], aborted: asyncio.Event, run_id: str) -> ModelTurn:
    """Await the model call, but give up as soon as the heartbeat finds the lease lost."""
    call = asyncio.ensure_future(coro)
    stop = asyncio.ensure_future(aborted.wait())
    try:
        done, _ = await asyncio.wait({call, stop}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        stop.cancel()
    if call in done:
        return call.result()
    call.cancel()
    raise LeaseLost(f"lease on {run_id} lost")


Record = Callable[[Tx, str, bool, "int | None"], Awaitable[None]]


async def _handle_call(
    call: ToolCall,
    st: ReplayState,
    run: RunRow,
    agent: AgentDef,
    lease: Lease,
    opts: RuntimeOptions,
    fault: Callable[[str], Awaitable[None]],
    aborted: asyncio.Event,
) -> str:
    db = opts.db
    seq = st.next_seq

    async def record(tx: Tx, content: str, is_error: bool, latency: int | None = None) -> None:
        await tx.execute(
            "INSERT INTO steps (run_id, seq, kind, call_id, name, payload, latency_ms) VALUES (%s, %s, 'tool', %s, %s, %s, %s)",
            (run.id, seq, call.id, call.name, Jsonb({"args": call.args, "content": content, "isError": is_error}), latency),
        )

    async def record_error(content: str) -> str:
        async with db.transaction() as tx:
            await _fence(tx, lease)
            await record(tx, content, True)
            await fault("tool:before-commit")
        await fault("tool:after-commit")
        return "done"

    tool = next((t for t in agent.tools if t.name == call.name), None)
    if tool is None:
        return await record_error(f'Unknown tool "{call.name}". Available: {", ".join(t.name for t in agent.tools)}.')
    args = call.args
    if isinstance(args, dict) and "__invalid_json" in args:
        return await record_error("Your arguments were not valid JSON. Call the tool again with a valid JSON object.")
    try:
        parsed = tool.input.model_validate(args if args is not None else {})
    except ValidationError as e:
        issues = "; ".join(f"{'.'.join(str(p) for p in i['loc']) or '(root)'}: {i['msg']}" for i in e.errors())
        return await record_error(f"Invalid arguments: {issues}")

    if tool.effect == "agent":
        return await _handle_agent_call(call, st, run, agent, lease, opts, fault, record)

    # Counterfactual replay must not change the world: no approvals are requested, external calls
    # are not made, and write tools run for real but are rolled back to their savepoint.
    counterfactual = run.mode == "counterfactual"

    # Human approval gate.
    needs = not counterfactual and (tool.needs_approval(parsed) if callable(tool.needs_approval) else bool(tool.needs_approval))
    if needs:
        decision = await db.fetchrow("SELECT status, note FROM approvals WHERE run_id = %s AND call_id = %s", (run.id, call.id))
        if not decision or decision["status"] == "pending":
            async with db.transaction() as tx:
                await _fence(tx, lease)
                await tx.execute(
                    "INSERT INTO approvals (run_id, call_id, tool_name, input) VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING",
                    (run.id, call.id, tool.name, Jsonb(parsed.model_dump(mode="json"))),
                )
                await tx.execute(
                    "UPDATE runs SET status = 'awaiting_approval', lease_owner = NULL, lease_expires_at = NULL, updated_at = now() WHERE id = %s",
                    (run.id,),
                )
                await fault("approval:before-commit")
            return "paused"
        if decision["status"] == "rejected":
            note = f" Their note: {decision['note']}" if decision["note"] else ""
            return await record_error(f"A human reviewer rejected this call.{note}")

    ctx = ToolContext(run_id=run.id, call_id=call.id, idempotency_key=f"{run.id}:{call.id}", db=db, aborted=aborted)
    limit = tool.max_output_chars or DEFAULT_MAX_OUTPUT_CHARS
    t0 = _ms()
    assert tool.run is not None

    if tool.effect == "write":
        # Side effects and the step record commit together: exactly once.
        async with db.transaction() as tx:
            await _fence(tx, lease)
            await tx.execute("SAVEPOINT tool_call")
            is_error = False
            try:
                await fault("tool:before-run")
                content = _format(await tool.run(replace(ctx, tx=tx), parsed), limit)
                await tx.execute("ROLLBACK TO SAVEPOINT tool_call" if counterfactual else "RELEASE SAVEPOINT tool_call")
            except Exception as err:
                if not _is_tool_failure(err):
                    raise
                await tx.execute("ROLLBACK TO SAVEPOINT tool_call")
                content = _failure_message(err)
                is_error = True
            await record(tx, content, is_error, round(_ms() - t0))
            await fault("tool:before-commit")
        await fault("tool:after-commit")
        return "done"

    if tool.effect == "external" and counterfactual:
        async with db.transaction() as tx:
            await _fence(tx, lease)
            await record(tx, json.dumps({"simulated": True, "tool": tool.name}, separators=(",", ":")), False)
            await fault("tool:before-commit")
        await fault("tool:after-commit")
        return "done"

    if tool.effect == "external":
        # Log the intent first; a retry after a crash reuses the same idempotency key.
        async with db.transaction() as tx:
            await _fence(tx, lease)
            await tx.execute(
                """INSERT INTO external_calls (idempotency_key, run_id, tool_name) VALUES (%s, %s, %s)
                   ON CONFLICT (idempotency_key) DO UPDATE SET attempts = external_calls.attempts + 1, last_attempt_at = now()""",
                (ctx.idempotency_key, run.id, tool.name),
            )

    await fault("tool:before-run")
    is_error = False
    try:
        content = _format(await tool.run(ctx, parsed), limit)
    except Exception as err:
        if not _is_tool_failure(err):
            raise
        content = _failure_message(err)
        is_error = True
    latency = round(_ms() - t0)
    async with db.transaction() as tx:
        await _fence(tx, lease)
        await record(tx, content, is_error, latency)
        await fault("tool:before-commit")
    await fault("tool:after-commit")
    return "done"


async def _handle_agent_call(
    call: ToolCall,
    st: ReplayState,
    run: RunRow,
    agent: AgentDef,
    lease: Lease,
    opts: RuntimeOptions,
    fault: Callable[[str], Awaitable[None]],
    record: Record,
) -> str:
    """Delegation to a sub-agent. All agent calls of the turn are spawned together (parallel
    fan-out) in one transaction, then the parent releases its worker and sleeps until a child
    finishes and wakes it."""
    max_depth = opts.max_depth if opts.max_depth is not None else DEFAULT_MAX_DEPTH
    async with opts.db.transaction() as tx:
        await _fence(tx, lease)
        if run.depth + 1 > max_depth:
            await record(tx, f"Cannot delegate: maximum agent nesting depth ({max_depth}) reached. Do the work yourself.", True, None)
            outcome = "done"
        else:
            for c in st.pending:
                t = next((x for x in agent.tools if x.name == c.name), None)
                if t is None or t.effect != "agent":
                    continue
                try:
                    data = t.input.model_validate(c.args if c.args is not None else {})
                except ValidationError:
                    continue  # reported when this call comes up
                child = opts.agents.get(t.agent)  # type: ignore[arg-type]
                tasks = t.to_tasks(data) if t.to_tasks else [json.dumps(data.model_dump(mode="json"), separators=(",", ":"))]
                for i, task in enumerate(tasks):
                    await tx.execute(
                        """INSERT INTO runs (agent, input, model, parent_id, parent_call_id, parent_task_index, depth, max_turns, max_tokens, mode)
                           VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                           ON CONFLICT (parent_id, parent_call_id, parent_task_index) WHERE parent_id IS NOT NULL DO NOTHING""",
                        (
                            child.name,
                            task,
                            child.model,
                            run.id,
                            c.id,
                            i,
                            run.depth + 1,
                            child.max_turns or DEFAULT_MAX_TURNS,
                            child.max_tokens or DEFAULT_MAX_TOKENS,
                            run.mode,
                        ),
                    )
            await fault("agent:after-spawn")
            rows = await tx.fetch(
                "SELECT status, input, result, error FROM runs WHERE parent_id = %s AND parent_call_id = %s ORDER BY parent_task_index",
                (run.id, call.id),
            )
            if rows and all(r["status"] in TERMINAL for r in rows):

                def answer(r: dict[str, Any]) -> str:
                    return (r["result"] or "") if r["status"] == "succeeded" else f"Sub-agent {r['status']}: {r['error'] or 'no details'}"

                content = answer(rows[0]) if len(rows) == 1 else "\n\n".join(f"[{i + 1}] {r['input']}\n{answer(r)}" for i, r in enumerate(rows))
                await record(tx, content, all(r["status"] != "succeeded" for r in rows), None)
                await fault("tool:before-commit")
                outcome = "done"
            else:
                await tx.execute(
                    "UPDATE runs SET status = 'waiting', lease_owner = NULL, lease_expires_at = NULL, updated_at = now() WHERE id = %s",
                    (run.id,),
                )
                await fault("agent:before-commit")
                outcome = "waiting"
    if outcome == "done":
        await fault("tool:after-commit")
    return outcome


def _is_tool_failure(err: BaseException) -> bool:
    if isinstance(err, (SimulatedCrash, LeaseLost)):
        return False
    if is_transient_db_error(err):
        return False
    return isinstance(err, Exception)


def _failure_message(err: BaseException) -> str:
    if isinstance(err, ToolError):
        return str(err)
    return f"Tool failed: {err}"


def _format(out: Any, limit: int) -> str:
    if isinstance(out, BaseModel):
        out = out.model_dump(mode="json")
    s = out if isinstance(out, str) else json.dumps(out, separators=(",", ":"), ensure_ascii=False, default=str)
    return f"{s[:limit]}\n...[truncated {len(s) - limit} characters]" if len(s) > limit else s


async def _finish(
    db: Db,
    lease: Lease,
    run: RunRow,
    fault: Callable[[str], Awaitable[None]],
    status: str,
    result: str | None = None,
    error: str | None = None,
) -> None:
    async with db.transaction() as tx:
        await _fence(tx, lease)
        # Lock the parent row BEFORE changing our status. A parent deciding whether to sleep
        # holds this same lock while it reads its children, so the two cannot interleave:
        # either the parent sees us finished, or it is already 'waiting' when we wake it.
        # Without this a wake-up could be lost: we woke a parent that was still 'running'
        # (no-op) while it read our not-yet-committed status and went to sleep forever.
        if run.parent_id:
            await tx.execute("SELECT 1 FROM runs WHERE id = %s FOR UPDATE", (run.parent_id,))
        await tx.execute(
            """UPDATE runs SET status = %s, result = %s, error = %s, lease_owner = NULL, lease_expires_at = NULL,
                      updated_at = now(), finished_at = now() WHERE id = %s""",
            (status, result, error, run.id),
        )
        if run.parent_id:
            await _wake_parent(tx, run.parent_id)
        await fault("finish:before-commit")


async def _wake_parent(tx: Tx, parent_id: str) -> None:
    await tx.execute(
        "UPDATE runs SET status = 'queued', not_before = now(), updated_at = now() WHERE id = %s AND status = 'waiting'",
        (parent_id,),
    )


async def _park(db: Db, lease: Lease, wait_ms: float) -> None:
    """Give the run back to the queue until `wait_ms` from now (rate limit)."""
    async with db.transaction() as tx:
        await _fence(tx, lease)
        await tx.execute(
            """UPDATE runs SET status = 'queued', not_before = now() + make_interval(secs => %s::float / 1000),
                      lease_owner = NULL, lease_expires_at = NULL, rate_limit_waits = rate_limit_waits + 1, updated_at = now()
                WHERE id = %s""",
            (max(250, wait_ms), lease.run_id),
        )


async def _requeue(db: Db, lease: Lease, message: str) -> bool:
    """Re-queue after a transient failure with backoff, unless it has failed transiently too often."""
    async with db.transaction() as tx:
        await _fence(tx, lease)
        n = await tx.execute(
            """UPDATE runs SET status = 'queued', lease_owner = NULL, lease_expires_at = NULL,
                      not_before = now() + make_interval(secs => least(30, 0.5 * power(2, transient_errors))),
                      transient_errors = transient_errors + 1, error = %s, updated_at = now()
                WHERE id = %s AND transient_errors < %s""",
            (f"retrying after: {message}", lease.run_id, MAX_TRANSIENT_ERRORS),
        )
        return n == 1


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


async def start_run(
    db: Db,
    agents: AgentRegistry,
    agent: str,
    input: str,
    model: str | None = None,
    mode: RunMode = "live",
    guidance: str | None = None,
) -> str:
    a = agents.get(agent)
    row = await db.fetchrow(
        "INSERT INTO runs (agent, input, model, max_turns, max_tokens, mode, guidance) VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING id::text AS id",
        (a.name, input, model or a.model, a.max_turns or DEFAULT_MAX_TURNS, a.max_tokens or DEFAULT_MAX_TOKENS, mode, guidance),
    )
    return row["id"]  # type: ignore[index]


async def decide(db: Db, run_id: str, call_id: str, decision: str, note: str | None = None) -> None:
    if decision not in ("approved", "rejected"):
        raise ValueError("decision must be 'approved' or 'rejected'")
    async with db.transaction() as tx:
        n = await tx.execute(
            "UPDATE approvals SET status = %s, note = %s, decided_at = now() WHERE run_id = %s AND call_id = %s AND status = 'pending'",
            (decision, note, run_id, call_id),
        )
        if n != 1:
            raise ConflictError("no pending approval with that id")
        await tx.execute(
            "UPDATE runs SET status = 'queued', not_before = now(), updated_at = now() WHERE id = %s AND status = 'awaiting_approval'",
            (run_id,),
        )


async def cancel_run(db: Db, run_id: str) -> int:
    """Cancel a run and every descendant. Workers holding them lose the fence and stop."""
    async with db.transaction() as tx:
        # Same lock order as _finish(): parent row first (see the comment there).
        await tx.execute("SELECT 1 FROM runs WHERE id = (SELECT parent_id FROM runs WHERE id = %s) FOR UPDATE", (run_id,))
        rows = await tx.fetch(
            """WITH RECURSIVE tree AS (
                 SELECT id FROM runs WHERE id = %s
                 UNION ALL SELECT r.id FROM runs r JOIN tree t ON r.parent_id = t.id)
               UPDATE runs SET status = 'cancelled', lease_owner = NULL, lease_expires_at = NULL, error = coalesce(error, 'cancelled'),
                      updated_at = now(), finished_at = now()
                WHERE id IN (SELECT id FROM tree) AND status NOT IN ('succeeded', 'failed', 'cancelled')
               RETURNING id::text AS id, parent_id::text AS parent_id""",
            (run_id,),
        )
        root = next((r for r in rows if r["id"] == run_id), None)
        if root and root["parent_id"]:
            await _wake_parent(tx, root["parent_id"])
        return len(rows)


async def fork_run(
    db: Db,
    run_id: str,
    at_seq: int,
    model: str | None = None,
    mode: RunMode | None = None,
    guidance: str | None = None,
) -> str:
    """Time travel: start a new run whose log is a copy of `run_id` up to (not including) model
    turn `at_seq`, optionally on a different model. Recorded tool results are reused, so no side
    effect before that point runs again."""
    async with db.transaction() as tx:
        src = await tx.fetchrow("SELECT * FROM runs WHERE id = %s", (run_id,))
        if not src:
            raise ConflictError("run not found")
        at = await tx.fetchrow("SELECT kind FROM steps WHERE run_id = %s AND seq = %s", (run_id, at_seq))
        if not at or at["kind"] != "model":
            raise ConflictError("can only fork at a model turn")
        row = await tx.fetchrow(
            """INSERT INTO runs (agent, input, model, max_turns, max_tokens, forked_from, forked_at_seq, mode, guidance)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id::text AS id""",
            (
                src["agent"],
                src["input"],
                model or src["model"],
                src["max_turns"],
                src["max_tokens"],
                run_id,
                at_seq,
                mode or src["mode"],
                guidance if guidance is not None else src["guidance"],
            ),
        )
        new_id = row["id"]  # type: ignore[index]
        await tx.execute(
            """INSERT INTO steps (run_id, seq, kind, call_id, name, payload, latency_ms)
               SELECT %s, seq, kind, call_id, name, payload, latency_ms FROM steps WHERE run_id = %s AND seq < %s""",
            (new_id, run_id, at_seq),
        )
        return new_id
