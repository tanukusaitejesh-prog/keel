/**
 * Trial eligibility screening eval: the trial_screener agent against TREC CT judgements.
 *
 *   python -m trialmatch.screening export          (in retrieval/, writes the cases)
 *   npm run eval:screening -w server -- [--agent trial_screener_v1] [--model groq:openai/gpt-oss-20b]
 *                                       [--limit 10] [--cases path/to/cases_heldout.json]
 *
 * Each case is one (patient note, trial) pair with a gold label from TREC CT 2021:
 * eligible (2), excluded (1) or not relevant (0). Results go to evals/results/.
 */
import "../src/env.js";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createPool, migrate } from "../src/db.js";
import { registry } from "../src/agents/index.js";
import { screeningGrade } from "../src/agents/trials.js";
import { envProviders } from "../src/core/providers/index.js";
import { envLimits } from "../src/core/ratelimit.js";
import { startRun, TERMINAL } from "../src/core/runtime.js";
import { startWorker } from "../src/core/worker.js";

const here = path.dirname(fileURLToPath(import.meta.url));

interface ScreeningCase { id: string; topic: string; nct: string; gold: 0 | 1 | 2; note: string }

async function main() {
  const arg = (k: string) => (process.argv.indexOf(k) > 0 ? process.argv[process.argv.indexOf(k) + 1] : undefined);
  const model = arg("--model");
  const agentName = arg("--agent") ?? "trial_screener";
  const limit = Number(arg("--limit") ?? Infinity);
  const file = arg("--cases") ?? path.resolve(here, "../../retrieval/results/screening/cases.json");
  const cases = (JSON.parse(readFileSync(file, "utf8")) as ScreeningCase[]).slice(0, limit);

  const db = createPool();
  await migrate(db);
  const agents = registry();
  const ids = new Map<string, string>();
  for (const c of cases) {
    ids.set(c.id, await startRun(db, agents, { agent: agentName, model, input: `Patient note:\n${c.note}\n\nTrial: ${c.nct}` }));
  }
  const started = Date.now();
  const worker = startWorker({ db, agents, providers: envProviders(), limits: envLimits(), leaseMs: 60_000, concurrency: 2 });
  let lastOpen = -1;
  for (;;) {
    const open = (await db.query(`SELECT count(*)::int AS n FROM runs WHERE id = ANY($1) AND status <> ALL($2)`, [[...ids.values()], TERMINAL])).rows[0].n;
    if (open !== lastOpen) console.log(`[screening] ${open} run(s) open, ${Math.round((Date.now() - started) / 1000)}s`);
    lastOpen = open;
    if (open === 0) break;
    await new Promise((r) => setTimeout(r, 2000));
  }
  await worker.stop();

  const results = [];
  for (const c of cases) {
    const id = ids.get(c.id)!;
    const run = (await db.query(`SELECT * FROM runs WHERE id = $1`, [id])).rows[0];
    const steps = (await db.query(`SELECT kind, name, payload FROM steps WHERE run_id = $1 ORDER BY seq`, [id])).rows;
    const text: string = run.result ?? "";
    const predicted = run.status === "succeeded" ? screeningGrade(text) : null;
    results.push({
      id: c.id, topic: c.topic, nct: c.nct, gold: c.gold, predicted, correct: predicted === c.gold,
      answer: text, status: run.status, error: run.status === "succeeded" ? null : run.error,
      turns: steps.filter((s) => s.kind === "model").length,
      toolCalls: steps.filter((s) => s.kind === "tool").length,
      tokens: run.input_tokens + run.output_tokens,
      seconds: run.finished_at ? (new Date(run.finished_at).getTime() - new Date(run.created_at).getTime()) / 1000 : null,
      rateLimitWaits: run.rate_limit_waits, runId: id,
    });
  }
  const n = results.length;
  const summary = {
    agent: agentName,
    cases_file: path.basename(file),
    model: model ?? agents.get(agentName).model,
    cases: n,
    correct: results.filter((r) => r.correct).length,
    accuracy: Number((results.filter((r) => r.correct).length / n).toFixed(3)),
    unparsed: results.filter((r) => r.predicted === null).length,
    totalTokens: results.reduce((s, r) => s + r.tokens, 0),
    avgTokens: Math.round(results.reduce((s, r) => s + r.tokens, 0) / n),
    avgSeconds: Number((results.reduce((s, r) => s + (r.seconds ?? 0), 0) / n).toFixed(1)),
    rateLimitWaits: results.reduce((s, r) => s + r.rateLimitWaits, 0),
    wallSeconds: Math.round((Date.now() - started) / 1000),
    at: new Date().toISOString(),
  };
  console.table(results.map((r) => ({ id: r.id, gold: r.gold, predicted: r.predicted, ok: r.correct ? "OK" : "x", tokens: r.tokens })));
  console.log(JSON.stringify(summary, null, 2));
  const dir = path.join(here, "results");
  mkdirSync(dir, { recursive: true });
  const out = path.join(dir, `screening-${agentName}-${summary.model.replace(/[^\w.-]+/g, "_")}-${summary.at.replace(/[:.]/g, "-")}.json`);
  writeFileSync(out, JSON.stringify({ summary, results }, null, 2));
  console.log(`saved ${path.relative(process.cwd(), out)}`);
  await db.end();
}

void main();
