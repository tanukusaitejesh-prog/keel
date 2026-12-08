# Keel

**A durable runtime for AI agents.** Define tools and agents in TypeScript; Keel runs them on PostgreSQL so that a worker can be killed at any moment and another one picks the run up without repeating a model call or a side effect. Agents can delegate to sub-agents in parallel, pause for human approval, share a rate limit across every worker, and be forked at any turn to replay them on a different model.

**Stack:** TypeScript, Node.js, PostgreSQL, Fastify, React, Vite, Zod, OpenAI-compatible APIs (Groq) and the Claude API, Vitest, GitHub Actions. Trial retrieval: Python, PyTorch, sentence-transformers, BM25.

```ts
const runSql = defineTool({
  name: "run_sql",
  description: "Run one read-only SELECT against the shop schema.",
  effect: "read",                       // read | write | external | agent
  input: z.object({ sql: z.string() }),
  run: async (ctx, { sql }) => query(sql),
});

const shareReport = defineTool({
  name: "share_report",
  effect: "write",                      // commits with the step: exactly once
  needsApproval: true,                  // run pauses until a human decides
  input: z.object({ title: z.string(), body: z.string() }),
  run: async ({ tx }, r) => tx!.query("INSERT INTO outbox ...", [r]),
});

export const analyst = defineAgent({
  name: "analyst",
  model: "groq:openai/gpt-oss-120b",    // or anthropic:claude-opus-5-5
  system: "You are a careful data analyst...",
  tools: [describeSchema, runSql, shareReport],
  maxTurns: 12, maxTokens: 60_000,
});

// Multi-agent: another agent exposed as a tool. Calls fan out as child runs.
agentTool({ name: "delegate_research", agent: "wiki_researcher", description: "..." });
```

## Architecture

```
 React dashboard ──REST──► Fastify API ──► PostgreSQL ◄──── worker processes (any number)
   live trace, approvals,       │          runs        (queue, leases, budgets, parent/child)
   fork, cancel                 │          steps       (append-only event log per run)
        ▲                       │          approvals, external_calls, outbox, rate_buckets
        └──── Server-Sent Events ◄── LISTEN/NOTIFY
```

A worker claims a run (`FOR UPDATE SKIP LOCKED`, with a lease renewed by a heartbeat), rebuilds the conversation from the run's step log, and takes exactly one step: a model turn or one tool call. Each step commits in a single transaction together with its effects, so the log is always a faithful record of what happened.

| Guarantee | How |
|---|---|
| **Crash recovery** | If a worker dies, its lease expires and another worker reclaims the run, replaying recorded model turns instead of calling the model again. |
| **Fencing** | Every claim bumps `lease_token`. Every write first locks the run row and checks the token, so a stalled worker that lost its lease can never commit. |
| **Side-effect semantics** | `read` tools may re-run after a crash. `write` tools run inside the step's transaction (savepoint per call), so they happen **exactly once**. `external` tools log their intent first and always receive the same idempotency key (`runId:callId`), so retries are **at least once** and safe to deduplicate remotely. |
| **Multi-agent** | An `agent` tool spawns child runs for every delegation in the turn in one transaction (parallel fan-out). The parent releases its worker and sleeps in `waiting`; a finishing child wakes it. Depth limit, failure propagation, and cancel-the-whole-tree are built in. |
| **Human in the loop** | `needsApproval` (a boolean or a per-call predicate) pauses the run in `awaiting_approval` without holding a worker. Rejection notes go back to the model as the tool result. |
| **Shared rate limits** | A token bucket per `provider:model` in Postgres, shared by all workers. If it is empty, the run is parked (`not_before`) rather than blocking a worker. A provider 429 drains the bucket and parks the run until `retry-after`. |
| **Retries and budgets** | Deadlocks, dropped connections, provider 5xx, malformed tool calls and empty completions are retried with exponential backoff (max 5); everything else fails the run with the message. Per-run turn and token budgets. |
| **Time travel** | `fork(run, atTurn, { model })` copies the log up to a model turn into a new run and continues from there, so you can replay a bad decision on another model or prompt without re-running earlier side effects. |
| **Counterfactual replay** | A fork can run in `counterfactual` mode: write tools execute and are rolled back to a savepoint, external calls are simulated, no approval is requested, and sub-agents inherit the mode. |
| **Gated learning** | A lesson from a failed run reaches new runs only after fresh replays show a gain and no regression (see [Keel Lab](#keel-lab-learning-that-has-to-survive-replay)). |
| **Model-agnostic** | A provider-neutral message format with adapters for OpenAI-compatible APIs (Groq, OpenAI, vLLM...) and Claude, whose own content blocks are replayed unchanged. All evals ran on Groq; the Claude adapter is type-checked but has not yet been run against the live API. |

## Example agents

**`analyst`: SQL data analyst.** Answers business questions over a synthetic e-commerce database (400 customers, 3,156 orders, 5,021 line items). Business definitions live in the database as column comments, which the agent reads with `describe_schema`. Queries run in a sandbox with three independent guards: a read-only transaction, a separate login role with `SELECT`-only grants on one schema, and the extended query protocol (no multi-statement strings), plus a 5 s statement timeout. `scripts/sandbox-check.ts` throws 12 attacks at it in CI, among them `COMMIT; DROP ...`, privilege escalation via `set_config('role', ...)`, file reads and password-table access.

**`trial_screener`: clinical-trial eligibility.** Reads one trial's criteria and decides whether a patient is eligible, excluded or not relevant; evaluated against NIST assessors on TREC Clinical Trials (see [Trial matching](#trial-matching-retrieval-benchmark-and-a-screening-agent)).

**`researcher`: multi-agent Wikipedia research.** An orchestrator (gpt-oss-120b) splits a question into facts and delegates them to `wiki_researcher` sub-agents (gpt-oss-20b) that search and read Wikipedia and cite their sources; the orchestrator combines the findings and does the arithmetic.

## Results

All numbers come from `server/evals/results/*.json` and the scripts in this repo, run on Groq's free tier (8,000 tokens per minute per model).

### Agents on real models

Analyst answers are graded against **ground-truth SQL computed live from the same database**; argmax questions fail loudly if the ground truth has a tie. Reported across every valid run, not the best one:

| Suite | Model | Correct | Avg tokens / question | Avg turns |
|---|---|---|---|---|
| Analyst, basic (15 questions × 2 runs) | gpt-oss-120b | **30 / 30** | ~1,900 | 3.0 |
| Analyst, hard (8 questions × 2 runs): cohorts, window functions, percentiles, list-vs-charged price | gpt-oss-120b | **13 / 16** | ~2,100 | 3.0 |
| Research, multi-agent (8 questions × 2 runs) | 120b orchestrator, 20b sub-agents | **16 / 16** | ~5,700 | 2.4 to 3.0 |

The three hard-tier misses were genuine model errors, each checked by hand: a `LIMIT 1` inside a cohort CTE, a month-over-month calculation that filtered December out before applying `lag()`, and one empty completion (now resampled by the runtime; see below). The model fixed one failing SQL query from the database error message without help.

### What the evals found in the runtime

The evals were worth more for the bugs they surfaced than for the scores:

- **A tool fed the model wrong data.** `run_sql` formatted dates through JavaScript `Date`, so on a machine in IST, `2025-01-01` was shown as `2024-12-31`. The model read quarter labels shifted by one and answered −4.6% instead of +10.2%. Dates are now passed through exactly as Postgres prints them. (That run, 14/15, is excluded from the table above.)
- **Empty completions were accepted as answers.** The model occasionally returned no text and no tool calls; the runtime now treats that as transient and resamples.
- **gpt-oss on Groq emits one tool call per turn**, even when asked for three, so the orchestrator delegated sequentially in all 16 delegations of the first research run. Delegation tools now take a list of `tasks` and the runtime fans them out as parallel child runs, so fan-out no longer depends on the model supporting parallel tool calls. In the second run every question fanned out (8 batch calls, 21 sub-agents) and the orchestrator needed 2.4 turns instead of 3.0. Wall time did not improve on the free tier (206 s vs 168 s on average with all 8 questions running at once), because the shared 8k tokens-per-minute budget, not latency, is the bottleneck there.

### Durability

- **Test suite (38 tests, Vitest, real Postgres):** single-agent and multi-agent flows, approvals, all four tool effects, budgets, rate limiting, 429 handling, retries, cancellation, forking, fencing. The **crash sweep** runs a multi-agent workflow once to count its fault points (over 40), then crashes the worker at each one in turn and requires the final runs, logs and side effects to be identical to the clean run every time.
- **A lost wake-up race, caught by CI.** The first GitHub Actions run failed: a parent agent slept forever although all its sub-agents had finished. A child's "finished" transaction had tried to wake the parent while the parent was still running (a no-op), and the parent, at the same moment, read the child's not-yet-committed status and went to sleep. It never reproduced on the development machine, so a deterministic test now freezes both transactions at exactly that point; it fails without the fix (the child locks the parent's row before changing its own status) and passes with it.
- **Chaos test with real processes** (`npm run chaos -w server`): worker processes are SIGKILLed every 500 ms while they run 100 top-level runs (half of them fanning out to 3 sub-agents). Two recorded runs:

| | Run 1 | Run 2 (batch fan-out) |
|---|---|---|
| Agent runs (incl. sub-agents) | 250 | 250 |
| Worker processes killed | 70 | 67 |
| Runs recovered after their worker died | 86 | 80 |
| Write-tool side effects (expected 300) | 300 | 300 |
| External calls / deliveries (one retry, same idempotency key) | 50 / 51 | 50 / 51 |
| Gaps in any step log | 0 | 0 |

- **SQL sandbox:** 12 of 12 escape attempts blocked; CI fails if any succeeds. One escape (switching back to the superuser with `set_config('role', ...)`) worked against the first design, which used `SET ROLE` from a privileged session; the analyst now connects as its own unprivileged login role.

Known limitation: the random-crash test uses a 150 ms lease, and once timed out (without any invariant failing) while the machine was also running an eval; it has passed on every run since.

## Keel Lab: learning that has to survive replay

Agents that write their own "lessons learned" can easily keep ones that were luck or that break
other tasks. Keel can fork a run at any turn, so it can test a lesson instead of trusting it:

1. **Blame.** Re-sample the failed run from each of its model turns. The decision whose replacement
   raises the pass rate most is the one to learn from. With few samples this is an estimate.
2. **Critique.** A critic agent sees the task, the trace, the blamed step and, if a replay
   succeeded, the corrected trace. It never sees the right answer. It submits one general lesson.
3. **Gate.** Fresh runs with and without the lesson. It is promoted only if the target cases
   improve (one-sided Fisher exact, p <= 0.1) and the regression cases pass at least as often.
4. **Use.** New runs get the promoted lessons as a snapshot, so later changes can't alter their
   replay. `GET /api/lessons` shows the evidence and `POST /api/lessons/:id/revoke` withdraws one.

**Replays can't touch the world.** The tests run a counterfactual agent that writes, calls a remote
service and needs approval, and crash the worker at each fault point in turn; no effect survives.
Removing any of the four safeguards (write rollback, simulated external calls, skipped approvals,
inherited mode) makes tests fail. Two limits: a write tool must write through `tx`, and a `read`
tool that secretly has side effects would have them.

### First live experiment: no lesson was promoted

The splits and the primary result were committed in [`server/evals/lab.ts`](server/evals/lab.ts)
before the run. Analyst agent on gpt-oss-20b, critic on gpt-oss-120b, 4 hard training cases, 4
held-out hard cases, 3 runs each (2026-11-28, 39 runs, about 98,000 tokens):

| Stage | Result |
|---|---|
| Training cases, no lessons | 10 of 12 passed; both failures were on one case |
| Blame | Step 6 (the final answer), on 2 samples per turn: every turn scored 1 of 2, so the estimate is weak |
| Candidate lesson | Target case 2 of 3 without it, 3 of 3 with it (p = 0.50): **rejected** |
| Held-out cases, no lessons | 11 of 12 passed |
| Held-out cases, with lessons | Not run, because no lesson was promoted |

So this shows the loop running end to end on real models and the gate refusing a lesson that looked
good by chance. It does **not** show that the loop improves an agent: the model was already near the
ceiling on these cases, and with 3 runs per arm only 0 of 3 against 3 of 3 can pass the gate. A
useful test needs a task the model fails more often and more runs per arm.

### Second live experiment: held-out passes doubled, but short of the bar set in advance

A harder task: questions over synthetic game telemetry with three documented traps (events delivered
more than once, load-test accounts, running matches). The suites, rules and success bar (p <= 0.05)
were committed in [`server/evals/lab-ops.ts`](server/evals/lab-ops.ts) and
[`ops-bench.ts`](server/evals/ops-bench.ts) before the main run. The pilot used separate questions;
it was revised once, from 0 of 12 to 3 of 12, and both pilots are saved. There was one main run:
231 runs, about 222,000 tokens (2026-11-29).

| Stage | Without | With | One-sided Fisher p |
|---|---:|---:|---:|
| Lesson 1, deduplicate events (7 train cases) | 4 of 21 | 6 of 21 | 0.36, rejected |
| Lesson 2, deduplicate events, from another case | 4 of 21 | 6 of 21 | 0.36, rejected |
| Lesson 3, exclude test accounts | 3 of 21 | 12 of 21 | 0.004, **promoted** |
| Regression cases for lesson 3 | 9 of 9 | 9 of 9 | |
| **Held-out, the primary result** | **6 of 24** | **12 of 24** | **0.068** |

On held-out cases, 4 improved and 1 got worse. **The bar was 0.05, so this does not count as a
success.** It is a promising result that would need a larger, separate run to confirm.

What it does and doesn't show:

- The notes in the prompt already state every trap, so the lesson makes the model apply what it was
  told. Held-out questions share the database and the traps with the training ones, so this is not
  evidence of general improvement.
- Runs of the same case are not independent, so the p values are optimistic.
- Blame found nothing: every replay of the failed runs also failed, so the critic worked from the
  failed trace alone. The replay gate did the work here, not localization.
- Both rejected lessons were correct. Most event questions need deduplication and account filtering
  together, and lessons are gated one at a time, so a lesson that only helps in combination is missed.

## Trial matching: retrieval benchmark and a screening agent

Given a patient note, find the clinical trials the patient could enrol in, then let an agent check eligibility criterion by criterion. Data: TREC Clinical Trials 2021 (75 patient notes, used for development) and 2022 (50 notes, the held-out test, run once). Every trial in a topic's ranking is graded by NIST assessors as eligible, excluded (has the condition but an exclusion applies) or not relevant. The design, metrics, test-set comparisons and selection rule were committed in [`retrieval/PREREG.md`](retrieval/PREREG.md) before any model was run; one amendment, dated and committed before the test run, is explained there.

The ranking universe is the judged pool of each year (26,162 trials for 2021, 26,585 for 2022), not the full 375,000-trial snapshot, so absolute scores are not comparable with TREC leaderboards. Comparisons between methods are fair: they all rank the same pool.

**Pipeline** (`retrieval/trialmatch/`, Python): BM25 (`bm25s`); dense retrieval with `bge-small-en-v1.5` over whole trials, 200-word passages, or passages with the exclusion criteria scored separately; reciprocal-rank fusion; an age and sex filter (regex on the note, checked by hand on all 125 notes); `gpt-oss-20b` rewriting the note as a short query of enrollable conditions; and cross-encoder re-ranking of the top 30 with `bge-reranker-base` or `MedCPT-Cross-Encoder`. 36 configurations were scored on 2021; the best by nDCG@10 was frozen ([`results/frozen.json`](retrieval/results/frozen.json)) and committed before 2022 was touched.

**Held-out result (TREC CT 2022, 50 topics):**

| Pipeline | nDCG@10 | P@10 | MRR | Recall@100 | Excluded share of top 10 | ms/query |
|---|---:|---:|---:|---:|---:|---:|
| BM25 on the note (baseline) | 0.281 | 0.212 | 0.418 | 0.199 | 0.452 | 2 |
| Dense passages | 0.424 | 0.342 | 0.536 | 0.294 | 0.396 | 29 |
| Dense, exclusion passages ignored | 0.429 | 0.352 | 0.542 | 0.321 | 0.344 | 35 |
| **Frozen: LLM query, BM25 + dense fusion, age/sex filter, MedCPT re-rank** | **0.615** | **0.560** | **0.713** | **0.491** | **0.217** | 344 |

- **H1 (primary) passed:** +0.335 nDCG@10 over BM25 (pre-registered bar: +0.03), paired randomisation test p < 0.0001. On 2021 the same pipeline scored 0.535 against BM25's 0.346, so the gain held on unseen patients.
- **What did the work, from the 2021 grid:** rewriting the note with an LLM (BM25 0.346 to 0.427), the age/sex filter (+0.016 to +0.043 on every working first stage), and a domain re-ranker (MedCPT 0.535 vs bge-reranker 0.513 on the same top 30). Latency is warm median per query on an RTX 3050 laptop GPU and excludes the LLM rewrite (median 1.0 s on Groq).
- **H2 (secondary) not supported:** scoring exclusion criteria separately did not lower the share of excluded trials in the top 10 (paired difference -0.006 over 44 topics, p = 0.62).
- **A bug the pre-registration caught:** the pre-registered criteria-aware score (inclusion similarity minus lambda times exclusion similarity) treats a trial with no exclusion text as having similarity 0, which hands the 5.6% of trials without exclusion text a bonus over all others. At any lambda > 0, 99.9-100% of the top 10 were such trials and nDCG@10 fell from 0.428 to 0.189. The selection rule still chose lambda = 0, so the test was run as written. A corrected penalty (only exclusion text that matches the patient better than the trial's own description counts) is reported as exploratory in [`results/explore_results.md`](retrieval/results/explore_results.md): it lands within 0.002 nDCG of ignoring exclusion text altogether.
- **Reporting fixes before the write-up:** the first test report averaged excluded share over different topic sets (it is undefined for topics with no judged trial in the top 10), showing -0.052 instead of the paired -0.006, and its latency included building the 2022 index inside the first query. Both are fixed in `report_test`; the rankings were not re-run.

### `trial_screener`: an eligibility agent evaluated against the assessors

Even the frozen pipeline's top 10 is not a shortlist: of 649 judged trials in its 2021 top 10s, 187 (29%) were trials the patient is **excluded** from. `server/src/agents/trials.ts` defines a Keel agent with one tool, `read_trial` (title, conditions, age and sex limits, inclusion and exclusion criteria), that must quote the decisive criterion and answer eligible, excluded or not relevant. `npm run eval:screening -w server` runs it on (note, trial) pairs sampled from the frozen pipeline's 2021 top 10, 10 per gold label, and scores against the NIST grades.

| Agent prompt | Model | Cases | Accuracy | Not relevant recall | Excluded recall | Eligible recall | Tokens per case |
|---|---|---|---:|---:|---:|---:|---:|
| v1 | gpt-oss-120b | first 30 | 19/30 | 3/10 | 7/10 | 9/10 | 1,676 |
| v1 | gpt-oss-20b | first 30 | 19/30 | 2/10 | 8/10 | 9/10 | 1,668 |
| v1 | gpt-oss-120b | held-out 30 | 16/30 | 1/10 | 8/10 | 7/10 | 1,567 |
| **v2** | gpt-oss-120b | held-out 30 | **19/30** | **3/10** | 7/10 | **9/10** | 1,713 |

- **Model comparison:** on the first 30 cases the 20b model matched the 120b model exactly (19/30), at the same token count.
- **Error analysis to a new agent flow:** v1 called 5 of 10 "not relevant" trials "excluded": it stopped at the first exclusion criterion the patient matched (for example, hepatitis B in the exclusion list of a trial for a different disease) without checking that the trial studies the patient's condition. v2 makes relevance an explicit first step. It was written from the first 30 cases, then compared with v1 on 30 new cases from topics not used before (committed before either ran). v2 got 5 cases right that v1 missed and missed 2 that v1 got right: 19/30 vs 16/30, exact McNemar p = 0.45. The direction is the intended one, but 30 cases cannot show it is real; the next step is a larger held-out set.
- Runs go through Keel's shared rate limiter, so the whole eval fits Groq's free tier (8,000 tokens per minute); the per-case seconds in the result files are mostly time parked by the limiter.

## Python implementation

[`py/`](py/) is a second implementation of the runtime in Python (asyncio, psycopg 3, pydantic, httpx). It is a port of `server/src/core`: the same SQL, the same fault points and the same `schema.sql`, and it stores the step log in the same JSON format. The two are meant to share one database, but resuming a run from the other implementation has not been tested.

**Ported:** claiming with `FOR UPDATE SKIP LOCKED` under a heartbeat-renewed lease; `lease_token` fencing before every write; one transaction per step; crash recovery by replaying recorded model turns; the four tool effects (read re-runs, write runs exactly once in a savepoint, external logs its intent and reuses `runId:callId`, agent fans out child runs); human approval; depth limit, failure propagation, cancelling the whole tree and the lost-wake-up fix; retries with backoff, empty-completion resampling, turn and token budgets; the shared token bucket with parking on 429; `fork` and counterfactual mode; an OpenAI-compatible adapter (Groq); and the `analyst` agent with its seed data and SQL sandbox.

**Not ported:** the Fastify API and live updates, the React dashboard, the Claude adapter, Keel Lab's blame, critique and gate loop, the `researcher` and `trial_screener` agents, the outbox dispatcher and a worker command-line entry point. CI runs the Python suite as a separate job.

**Results** (Windows 11, Python 3.12, PostgreSQL 18; 2026-12-05). All numbers were measured on the Python implementation; files are in [`py/results/`](py/results/) and [`py/evals/results/`](py/evals/results/).

- **Test suite (26 tests, pytest, real Postgres):** the 21 tests of `runtime.test.ts` and the 5 counterfactual-mode tests of `lab.test.ts`, ported one for one. The crash sweep counted **74 fault points** in the multi-agent workflow, crashed the worker at each one in turn, and every final state (runs, step logs, ledger writes, remote calls) was identical to the clean run. The deterministic lost-wake-up test fails when the parent-row lock is removed (the parent stays `waiting` forever) and passes with it; the 40-parent stress test also passes.
- **Chaos test with real processes** (`python scripts/chaos.py`): worker processes are killed with `Popen.kill()` (TerminateProcess on Windows, SIGKILL on Linux) every 500 ms during 100 top-level runs, half of them fanning out to 3 sub-agents:

| | Run 1 | Run 2 |
|---|---|---|
| Agent runs (incl. sub-agents) | 250 | 250 |
| Worker processes killed | 35 | 34 |
| Runs recovered after their worker died | 60 | 54 |
| Write-tool side effects (expected 300) | 300 | 300 |
| External calls / deliveries | 50 / 50 | 50 / 50 |
| Gaps in any step log | 0 | 0 |

  No kill landed inside an external call in these two runs, so neither shows a retry; the crash sweep covers that path (one external call was retried with the same idempotency key).
- **SQL sandbox:** 12 of 12 escape attempts blocked (`python scripts/sandbox_check.py`). psycopg sends a query without parameters over the simple protocol, which accepts `COMMIT; DROP ...`; the Python tool prepares every query so it goes through the extended protocol, as the TypeScript tool does.
- **Seed data:** the Python seed produces the same shop database as the TypeScript seed; every table's rows have the same md5 (`python scripts/compare_shop.py`).
- **Analyst on Groq (gpt-oss-120b), basic suite, 15 questions × 2 runs: 30 / 30**, 1,842 tokens and 3.0 turns per question on average in both runs, no tool errors. A one-question smoke run before them is kept as `smoke-*.json` and not counted.

```bash
cd py && python -m venv .venv && .venv/Scripts/pip install -e ".[dev]"   # .venv/bin on Linux
createdb keel_py_test && pytest                                          # KEEL_PY_TEST_DATABASE_URL to override
python scripts/chaos.py --runs 100 --workers 4 --kill-every 500
DATABASE_URL=postgres://.../keel_py python scripts/seed.py && python scripts/sandbox_check.py
GROQ_TPM=8000 python evals/run_analyst.py analyst-basic                   # reads GROQ_API_KEY from .env
```

### `reviewer`: code review and test generation, measured on seeded bugs

[`py/keel/agents/reviewer.py`](py/keel/agents/reviewer.py) reviews a git diff as a durable Keel run. It writes a pytest file for the changed code, runs it in a sandbox ([`sandbox.py`](py/keel/agents/sandbox.py): a fresh copy of the tree, isolated interpreter, scrubbed environment, sockets disabled, 60 s limit; a guard against accidents, not a security boundary), runs ruff and bandit on the changed lines, fixes its tests up to 4 runs, and submits comments with a severity and a file:line. Tool effects are declared: reading and running tests are `read`, `submit_review` is a `write` stored exactly once, and `post_review` is `external`, always waits for a human, and is a dry run unless a GitHub PR is named and `KEEL_REVIEW_ALLOW_POST=1`. The submitted tests are the last file the agent actually ran. A review that ends without submitting is retried once by forking the run at its last model turn (`fork_run`), so no tool runs twice. The tests ([`py/tests/test_reviewer.py`](py/tests/test_reviewer.py)) include a crash at every fault point of a scripted review: each one gave the clean run's steps, one stored submission and one post record.

**Benchmark** ([`py/evals/review_bench/`](py/evals/review_bench/)): functions from inflection, humanize and packaging (vendored with their licences) are given a behaviour-preserving refactor; bug tasks add one seeded mutation that makes the library's own upstream tests fail (109 of 121 sampled mutants did; the rest were not used). Clean tasks are refactors only, and use the same PR title as bug tasks. Vuln tasks add a security bug to a small app. The agent never sees the upstream tests. Bars and metrics were fixed in [`PREREG.md`](py/evals/review_bench/PREREG.md) before the held-out split was run; three changes made after dev runs showed the models not submitting are recorded there as a dated amendment, also before the held-out run. The held-out split (16 bug, 6 clean, 4 vuln) was run once per model. The 120b run was interrupted when the disk filled and was resumed (same durable runs, not restarted); it and the 20b run each used two Groq accounts' free-tier quotas (same model). One 20b retry (`packaging-parse_wheel_filename`) could not run before both daily quotas were spent; it was cancelled and counts as a miss.

**Held-out results** (2026-12-08; files in [`py/evals/results/`](py/evals/results/); 95% Wilson intervals):

| | gpt-oss-120b | gpt-oss-20b | bar (120b) |
|---|---|---|---|
| Bugs caught by generated tests (a test passes on the base code, fails on the PR) | **12/16** [51–90%] | 9/16 [33–77%] | ≥ 8: met |
| … strictly (the whole file passes on the base code and fails on the PR) | 8/16 | 6/16 | |
| Generated test file fully passes on correct code | **13/26** [32–68%] | 11/26 [26–61%] | ≥ 18: **missed** |
| False alarms on clean refactors | **0/6** [0–39%] | 0/6 [0–39%] | ≤ 1: met |
| Vulnerabilities flagged with severity `security` at the right line | **2/4** [15–85%] | 1/4 [5–70%] | ≥ 3: **missed** |
| Reviews submitted (without / with the one retry) | 13/26 / 20/26 | 11/26 / 21/26 | |
| Tokens per task | 9,395 | 11,762 | |

What the numbers do not show, read from the per-task results:

- **The two missed vulnerabilities were described, but mislabelled.** On the SQL injection and the path traversal the agent wrote a correct comment at the right line, with severity `bug` instead of `security`. The pre-registered rule needs `security`, so both count as misses. ruff and bandit alone flag 3 of 4 (they cannot see the path traversal).
- **False alarms are 0/6 partly by default:** 4 of the 6 clean reviews were never submitted, and an unsubmitted review counts as no alarm (as pre-registered). Of the 2 clean reviews submitted, neither raised an alarm.
- **Test validity is the weak point.** Half the generated files contain at least one test whose expectation is wrong on correct code. 4 of the 12 caught bugs came from such files: one test caught the bug while another was wrong.
- **Submission is fragile.** gpt-oss often writes its review as a reply, or types the submit_review arguments as text, instead of calling the tool; the fork retry recovered 7 of 13 for 120b. Missed bugs: `humanize-metric` and `packaging-parse_wheel_filename` (no review submitted, even after the retry); `packaging-_validate_post` (a correct bug comment at the right line, but every generated test passed on the PR); `humanize-intcomma` (request_changes with a bug comment at a different line; its failing tests also failed on the correct code).
- **120b vs 20b:** 12 vs 9 bugs caught is a difference of 3 tasks out of 16, inside the noise PREREG.md set in advance (fewer than about 4), so it is not reported as one model being better. Judged against the same bars, 20b meets the bug bar (9 ≥ 8) and the false-alarm bar (0/6, with 3 of 6 clean reviews unsubmitted), and misses test validity (11/26) and vulnerabilities (1/4).
- n is small: 16, 6 and 4 tasks. With intervals this wide, this shows the tool working, not a rate to quote to two digits.

```bash
cd py && pip install -e ".[dev,review]"
python evals/review_bench/build.py                        # rebuilds tasks.json (seed 20261208)
python evals/run_review.py --split dev --model groq:openai/gpt-oss-120b
python evals/run_review.py --split heldout --resume <work dir>   # finish an interrupted run
```

## Running it

Requires Node.js 22+ and PostgreSQL 14+ (`docker compose up -d` starts one).

```bash
npm install
cp .env.example .env          # set DATABASE_URL and GROQ_API_KEY (free at console.groq.com)
npm run seed                  # schema + sample shop database + analyst role
npm run api                   # http://127.0.0.1:3002
npm run worker                # start as many as you like
npm run web                   # http://localhost:5174
```

`npm test` runs the test suite against `TEST_DATABASE_URL`. `npm run lab -w server` repeats the learning experiment.

Trial retrieval (Python 3.12, a CUDA GPU helps but is optional): download the TREC CT 2021/2022 topics, qrels and the 2021 trial snapshot from [trec-cds.org](https://www.trec-cds.org/), point `TRIALS_DATA` at them, then

```bash
cd retrieval && pip install -r requirements.txt
python -m trialmatch.run dev        # 2021 grid, writes results/frozen.json
python -m trialmatch.run test       # frozen pipelines on 2022, once
python -m trialmatch.screening export && npm run eval:screening -w server
```
