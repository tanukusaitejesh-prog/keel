/**
 * Does replay-verified learning help on questions it never saw?
 *
 *   npm run lab -w server -- [--model groq:openai/gpt-oss-20b] [--trials 3] [--hours 4]
 *
 * Fixed before any run (commit this file first):
 *   - train:      hard cases at even positions. Lessons come only from failures here.
 *   - regression: the basic cases in REGRESSION. A lesson must not lose passes on them.
 *   - held-out:   hard cases at odd positions. Never used for blame, critique or gating.
 *   - primary result: held-out passes with the promoted lessons vs without, fresh samples of each,
 *     one-sided Fisher p reported. If no lesson is promoted, that is the result.
 * A run that fails for any reason counts as not passing, in both arms.
 */
import "../src/env.js";
import { mkdirSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createPool, migrate } from "../src/db.js";
import { registry } from "../src/agents/index.js";
import { closeAnalystPool } from "../src/agents/analyst.js";
import { critic, critique, fisherGreater, gate, guidanceFrom, localize, outcomes, passed, promotedLessons, runArm, type LabCase, type LabContext } from "../src/core/lab.js";
import { envProviders } from "../src/core/providers/index.js";
import { envLimits } from "../src/core/ratelimit.js";
import { startRun, TERMINAL } from "../src/core/runtime.js";
import { startWorker } from "../src/core/worker.js";
import { ANALYST, grade, HARD, type Case, type Expect } from "./run.js";

const REGRESSION = ["revenue-2025", "growth-q1"];
const MAX_LESSONS = 2;
const BLAME_SAMPLES = 2;

const arg = (name: string, fallback: string) => {
  const i = process.argv.indexOf(`--${name}`);
  return i > 0 ? process.argv[i + 1]! : fallback;
};
const model = arg("model", "groq:openai/gpt-oss-20b");
const trials = Number(arg("trials", "3"));
const deadline = Date.now() + Number(arg("hours", "4")) * 3_600_000;

const db = createPool();
await migrate(db);
const agents = registry().add(critic);
const worker = startWorker({ db, agents, providers: envProviders(), limits: envLimits(), leaseMs: 120_000, concurrency: 2, pollMs: 500 });

const ctx: LabContext = {
  db,
  agents,
  model,
  async settle(ids) {
    for (let last = -1; ; ) {
      const { rows } = await db.query(
        `WITH RECURSIVE tree AS (SELECT id FROM runs WHERE id = ANY($1) UNION ALL SELECT r.id FROM runs r JOIN tree t ON r.parent_id = t.id)
         SELECT count(*)::int AS n FROM runs WHERE id IN (SELECT id FROM tree) AND status <> ALL($2)`,
        [ids, TERMINAL],
      );
      const n = rows[0].n as number;
      if (n === 0) return;
      if (n !== last) console.log(`  ${new Date().toISOString().slice(11, 19)} ${n} of ${ids.length} open`);
      last = n;
      if (Date.now() > deadline) throw new Error("deadline reached; results so far are saved");
      await new Promise((r) => setTimeout(r, 3000));
    }
  },
};

const toLab = async (c: Case): Promise<LabCase> => {
  const e: Expect = typeof c.expect === "function" ? await c.expect(db) : c.expect;
  return { id: c.id, input: c.question, grade: (r) => grade(r, e) };
};
const train = await Promise.all(HARD.filter((_, i) => i % 2 === 0).map(toLab));
const heldOut = await Promise.all(HARD.filter((_, i) => i % 2 === 1).map(toLab));
const regression = await Promise.all(ANALYST.filter((c) => REGRESSION.includes(c.id)).map(toLab));

const report: Record<string, unknown> = {
  model, trials, startedAt: new Date().toISOString(),
  train: train.map((c) => c.id), heldOut: heldOut.map((c) => c.id), regression: regression.map((c) => c.id),
  lessons: [],
};
const dir = path.join(path.dirname(fileURLToPath(import.meta.url)), "results");
mkdirSync(dir, { recursive: true });
const file = path.join(dir, `lab-${(report.startedAt as string).replace(/[:.]/g, "-")}.json`);
const save = () => writeFileSync(file, JSON.stringify(report, null, 2));

try {
  console.log(`train: ${train.length} cases x ${trials}`);
  const failures = new Map<string, string[]>();
  const runs: { c: LabCase; id: string }[] = [];
  for (const c of train) for (let i = 0; i < trials; i++) runs.push({ c, id: await startRun(db, agents, { agent: "analyst", input: c.input, model, mode: "counterfactual" }) });
  await ctx.settle(runs.map((r) => r.id));
  const out = await outcomes(db, runs.map((r) => r.id));
  for (const { c, id } of runs) {
    const o = out.get(id)!;
    // Only a wrong answer teaches anything: a run killed by a limit has no bad decision to blame.
    if (o.status === "succeeded" && !passed(o, c)) failures.set(c.id, [...(failures.get(c.id) ?? []), id]);
  }
  report.trainRuns = runs.map(({ c, id }) => ({ case: c.id, pass: passed(out.get(id), c), status: out.get(id)!.status, error: out.get(id)!.error, tokens: Number(out.get(id)!.tokens) }));
  save();

  // Most-failed cases first; ties keep the order of the suite.
  const ranked = train.filter((c) => failures.has(c.id)).sort((a, b) => failures.get(b.id)!.length - failures.get(a.id)!.length);
  for (const c of ranked.slice(0, MAX_LESSONS)) {
    const runId = failures.get(c.id)![0]!;
    console.log(`learn from ${c.id}`);
    const blame = await localize(ctx, runId, c, BLAME_SAMPLES);
    const entry: Record<string, unknown> = { case: c.id, blame };
    (report.lessons as unknown[]).push(entry);
    save();
    const l = await critique(ctx, runId, blame);
    entry.lesson = l?.lesson ?? null;
    if (l) entry.decision = await gate(ctx, { agent: "analyst", ...l, target: [c], regression, trials });
    console.log(`  ${entry.lesson}\n  ${(entry.decision as { reason: string } | undefined)?.reason ?? "no lesson submitted"}`);
    save();
  }

  const lessons = await promotedLessons(db, "analyst");
  report.promoted = lessons;
  console.log(`held-out: ${heldOut.length} cases x ${trials}, ${lessons.length} promoted lesson(s)`);
  const without = await runArm(ctx, "analyst", heldOut, trials);
  const withL = lessons.length ? await runArm(ctx, "analyst", heldOut, trials, guidanceFrom(lessons)) : null;
  report.heldOutResult = { without, with: withL, p: withL ? fisherGreater(withL, without) : null };
  report.complete = true;
} catch (err) {
  report.error = (err as Error).message;
  console.error(report.error);
} finally {
  const t = await db.query(`SELECT model, count(*)::int AS runs, sum(input_tokens + output_tokens)::int AS tokens, sum(rate_limit_waits)::int AS waits FROM runs GROUP BY 1`);
  report.usage = t.rows;
  report.finishedAt = new Date().toISOString();
  save();
  console.log(JSON.stringify({ promoted: report.promoted, heldOut: report.heldOutResult, usage: report.usage }, null, 2));
  await worker.stop();
  await closeAnalystPool();
  await db.end();
}
