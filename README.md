# Keel

**A durable runtime for AI agents.** Define tools and agents in TypeScript; Keel runs them on PostgreSQL so that a worker can be killed at any moment and another one picks the run up without repeating a model call or a side effect. Agents can delegate to sub-agents in parallel, pause for human approval, share a rate limit across every worker, and be forked at any turn to replay them on a different model.

It also runs the LangChain ecosystem durably: **LangChain tools and chat models plug straight into Keel agents, LangGraph graphs run as crash-safe steps** checkpointed in the same Postgres, and a **RAG agent searches a pgvector knowledge base** through a LangGraph corrective-retrieval pipeline.

**Stack:** TypeScript, Node.js, PostgreSQL + pgvector, NestJS (Fastify adapter), LangChain, LangGraph, React, Vite, Zod, OpenAI-compatible APIs (Groq) and the Claude API, Vitest, GitHub Actions. Trial retrieval: Python, PyTorch, sentence-transformers, BM25.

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
 React dashboard ──REST──► NestJS API ──► PostgreSQL ◄──── worker processes (any number)
   live trace, approvals,       │          runs        (queue, leases, budgets, parent/child)
   fork, cancel                 │          steps       (append-only event log per run)
        ▲                       │          approvals, external_calls, outbox, rate_buckets
        └──── Server-Sent Events ◄── LISTEN/NOTIFY
```

The HTTP API is a NestJS module (`server/src/http`) on the Fastify adapter: controllers for runs, approvals, forks, lessons and stats, a service that owns the dashboard's SQL, Zod validation pipes, and an exception filter that keeps the `{ error }` response shape. The runtime in `server/src/core` knows nothing about HTTP, and the database pool and agent registry are injected, so tests and evals use the same module as production.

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

**`docs`: RAG over a pgvector knowledge base.** Answers questions about the documents it has ingested (this README by default, `npm run seed`) and cites every claim as `[source#chunk]`. It is built from the LangChain pieces below: it runs on a LangChain chat model, searches with a LangChain tool, falls back to a LangGraph retrieval pipeline, and can save a note to the knowledge base, which needs human approval and commits exactly once with its step. Told to say "the docs do not cover it" rather than guess.

## LangChain, LangGraph and RAG

Keel owns the loop, the log and the guarantees; LangChain and LangGraph supply models, tools and graphs. Nothing in the core runtime changed except one optional field.

```ts
// Any LangChain tool becomes a durable Keel tool (its result is logged once, approvals and forking just work).
// It can reach the run through config.configurable.keel (run id, idempotency key, pool).
const search = fromLangChainTool(tool(async ({ query }, config) => docsStore(keelContext(config).db).similaritySearch(query, 5),
  { name: "search_docs", description: "...", schema: z.object({ query: z.string() }) }));

// Any LangChain chat model runs a Keel agent: model: "langchain:groq/openai/gpt-oss-120b",
// or register your own: envProviders({ langchain: langChainResolver({ ollama: (m) => new ChatOllama({ model: m }) }) })

// A LangGraph StateGraph runs as ONE durable tool call.
const deepSearch = graphTool({ name: "deep_search_docs", input: z.object({ question: z.string() }),
  graph: retrievalGraph({ store }), output: formatPassages });
```

| Piece | What Keel guarantees |
|---|---|
| **`fromLangChainTool`** (`src/langchain/tools.ts`) | The tool's own schema is shown to the model and its own validation errors go back to the model. Effect `read` or `external` (LangChain tools cannot join Keel's transaction, so `write` stays native). |
| **`LangChainProvider`** (`src/langchain/model.ts`) | Converts Keel's log to LangChain messages and back (tool calls, invalid tool calls, usage, stop reasons). Model turns are still recorded once and replayed after a crash, never re-requested; a 429 parks the run in Postgres instead of blocking a worker. |
| **`graphTool`** (`src/langchain/graph.ts`) | The graph's thread id is the call's idempotency key and LangGraph's `PostgresSaver` checkpoints after every node (`durability: "sync"`) in its own schema. If a worker dies mid-graph, the next worker **resumes after the last finished node**; if it dies after the graph finished but before the step was recorded, the saved final state is returned **without running anything**. |
| **`PgVectorStore`** (`src/rag/store.ts`) | A LangChain `VectorStore` on the same database: pgvector cosine search with an HNSW index, or, on a Postgres without the extension, a `float4[]` column with an exact cosine scan in SQL. Chunks upsert by `(collection, source, chunk)`, so re-ingesting is idempotent, and writes can go through a Keel step's transaction. |
| **`retrievalGraph`** (`src/rag/graph.ts`) | Corrective retrieval: `retrieve -> grade -> (rewrite -> retrieve)*`. `grade` keeps passages that clear a score threshold and share a content word with the question; too few, and `rewrite` reformulates the query and searches again, up to 3 times, then reports that the docs do not cover it. |

Embeddings default to an offline hashing model (hashed unigrams and bigrams), so everything runs with no API key and retrieval tests are exact. It is a lexical baseline, not a semantic model: set `EMBEDDINGS_MODEL=openai:text-embedding-3-small` (any OpenAI-compatible server via `OPENAI_BASE_URL`) for real embeddings; vectors from different models are never compared.

**What building it found.** The first retrieval test failed for two real reasons, not test noise: the suffix stripper turned "chaos" into "chao", and the markdown splitter cut the chaos-test table in two, leaving its rows with no words saying what they measured. Chunks that start inside a table now carry the sentence that introduces it, and the right chunk went from 6th to 1st.

**Live check** (`npm run ask -w server -- docs "..."`, gpt-oss-120b on Groq through LangChain's `ChatOpenAI`): asked what happens when a worker is killed and how write tools avoid running twice, the agent called `search_docs`, then `deep_search_docs`, and answered correctly with citations to the README's durability table and guarantees in 3.7 s and ~7,300 tokens. One question, not an eval.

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

- **Test suite (58 tests, Vitest, real Postgres):** single-agent and multi-agent flows, the HTTP API and its live event stream, approvals, all four tool effects, budgets, rate limiting, 429 handling, retries, cancellation, forking, fencing; plus LangChain tools and models, LangGraph crash-resume (a worker killed inside a graph node, and after the graph but before the commit), the vector store and the docs agent. CI runs on `pgvector/pgvector:pg17` and fails if the store falls back to the array backend. The **crash sweep** runs a multi-agent workflow once to count its fault points (over 40), then crashes the worker at each one in turn and requires the final runs, logs and side effects to be identical to the clean run every time.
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

## Running it

Requires Node.js 22+ and PostgreSQL 14+ (`docker compose up -d` starts one).

```bash
npm install
cp .env.example .env          # set DATABASE_URL and GROQ_API_KEY (free at console.groq.com)
npm run seed                  # schema + sample shop database + analyst role
npm run api                   # http://127.0.0.1:3002
npm run worker                # start as many as you like
npm run web                   # http://localhost:5174
npm run ask -w server -- docs "How does Keel recover from a crash?"   # one question, printed trace
```

`npm test` runs the test suite against `TEST_DATABASE_URL`. `npm run lab -w server` repeats the learning experiment.

Trial retrieval (Python 3.12, a CUDA GPU helps but is optional): download the TREC CT 2021/2022 topics, qrels and the 2021 trial snapshot from [trec-cds.org](https://www.trec-cds.org/), point `TRIALS_DATA` at them, then

```bash
cd retrieval && pip install -r requirements.txt
python -m trialmatch.run dev        # 2021 grid, writes results/frozen.json
python -m trialmatch.run test       # frozen pipelines on 2022, once
python -m trialmatch.screening export && npm run eval:screening -w server
```
