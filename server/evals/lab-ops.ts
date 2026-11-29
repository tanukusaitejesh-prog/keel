/**
 * Second experiment: does replay-verified learning help where the agent often fails?
 *
 *   npm run lab:ops -w server -- pilot           baseline on the pilot cases only
 *   npm run lab:ops -w server -- run [--hours 20]
 *
 * Fixed before the main run:
 *   - Suites come from ops-bench.ts. The pilot only checks that there is room to improve (baseline
 *     passing 20% to 80%); its cases are used nowhere else.
 *   - Agent gpt-oss-20b, critic gpt-oss-120b, TRIALS fresh counterfactual runs per case and arm.
 *   - Up to MAX_LESSONS lessons, each from a different train case, most-failed first. Each is gated
 *     on every train case with a wrong answer at baseline, plus the regression suite. Promoted
 *     lessons stack.
 *   - Primary result: held-out passes with the promoted lessons vs without, fresh samples of each
 *     arm, one-sided Fisher p, success if p <= 0.05. Runs of one case are not independent, so the
 *     number of cases improved and worsened is reported too. If nothing is promoted, that is the
 *     result.
 *   - A run that fails for any reason counts as not passing, in both arms.
 *   - One run. The provider's daily limit may pause it; it is not restarted for a better result.
 *
 * Pilot history (both saved in results/): the first pilot passed 0 of 12, and one question's rate
 * did not say whether running matches count. The table notes were made more explicit once; the
 * second pilot passed 3 of 12 (25%), inside the 20-80% rule, so the benchmark was frozen.
 * Known in advance: the notes already state every trap, so a useful lesson is about applying them.
 */
import "../src/env.js";
import { mkdirSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createPool, migrate } from "../src/db.js";
import { AgentRegistry } from "../src/core/define.js";
import { closeAnalystPool } from "../src/agents/analyst.js";
import { critic, critique, fisherGreater, gate, guidanceFrom, localize, outcomes, passed, promotedLessons, runArm, type LabCase, type LabContext } from "../src/core/lab.js";
import { envProviders } from "../src/core/providers/index.js";
import { envLimits } from "../src/core/ratelimit.js";
import { startRun, TERMINAL } from "../src/core/runtime.js";
import { startWorker } from "../src/core/worker.js";
import { HELD_OUT, opsAnalyst, PILOT, REGRESSION, resolve, seedOps, TRAIN } from "./ops-bench.js";

const TRIALS = 3;
const MAX_LESSONS = 3;
const BLAME_SAMPLES = 2;
const AGENT = opsAnalyst.name;
const phase = process.argv[2];
if (phase !== "pilot" && phase !== "run") throw new Error("usage: lab-ops.ts pilot | run [--hours N]");
const h = process.argv.indexOf("--hours");
const deadline = Date.now() + (h > 0 ? Number(process.argv[h + 1]) : 20) * 3_600_000;

const db = createPool();
await migrate(db);
await seedOps(db);
const agents = new AgentRegistry([opsAnalyst, critic]);
if ((await promotedLessons(db, AGENT)).length) throw new Error("this database already has promoted lessons for the agent");
const suites = { pilot: await resolve(db, PILOT), train: await resolve(db, TRAIN), heldOut: await resolve(db, HELD_OUT), regression: await resolve(db, REGRESSION) };
const worker = startWorker({ db, agents, providers: envProviders(), limits: envLimits(), leaseMs: 120_000, concurrency: 2, pollMs: 500 });

const ctx: LabContext = {
  db,
  agents,
  async settle(ids) {
    for (let last = -1; ; ) {
      const { rows } = await db.query(`SELECT count(*)::int AS n FROM runs WHERE id = ANY($1) AND status <> ALL($2)`, [ids, TERMINAL]);
      const n = rows[0].n as number;
      if (n === 0) return;
      if (n !== last) console.log(`  ${new Date().toISOString().slice(11, 19)} ${n} of ${ids.length} open`);
      last = n;
      if (Date.now() > deadline) throw new Error("deadline reached; results so far are saved");
      await new Promise((r) => setTimeout(r, 3000));
    }
  },
};

const startedAt = new Date().toISOString();
const report: Record<string, unknown> = { phase, model: opsAnalyst.model, critic: critic.model, trials: TRIALS, startedAt };
const dir = path.join(path.dirname(fileURLToPath(import.meta.url)), "results");
mkdirSync(dir, { recursive: true });
const file = path.join(dir, `lab-ops-${phase}-${startedAt.replace(/[:.]/g, "-")}.json`);
const save = () => writeFileSync(file, JSON.stringify(report, null, 2));

async function experiment() {
  const { train, heldOut, regression } = suites;
  const runs: { c: LabCase; id: string }[] = [];
  for (const c of train) for (let i = 0; i < TRIALS; i++) runs.push({ c, id: await startRun(db, agents, { agent: AGENT, input: c.input, mode: "counterfactual" }) });
  await ctx.settle(runs.map((r) => r.id));
  const out = await outcomes(db, runs.map((r) => r.id));
  const failures = new Map<string, string[]>();
  for (const { c, id } of runs) {
    const o = out.get(id)!;
    // Only a wrong answer teaches anything: a run killed by a limit has no bad decision to blame.
    if (o.status === "succeeded" && !passed(o, c)) failures.set(c.id, [...(failures.get(c.id) ?? []), id]);
  }
  report.trainRuns = runs.map(({ c, id }) => ({ case: c.id, pass: passed(out.get(id), c), status: out.get(id)!.status, error: out.get(id)!.error, tokens: Number(out.get(id)!.tokens) }));
  save();

  // Most-failed cases first; ties keep the order of the suite.
  const failed = train.filter((c) => failures.has(c.id));
  const ranked = [...failed].sort((a, b) => failures.get(b.id)!.length - failures.get(a.id)!.length);
  const lessonLog: Record<string, unknown>[] = [];
  report.lessons = lessonLog;
  for (const c of ranked.slice(0, MAX_LESSONS)) {
    const runId = failures.get(c.id)![0]!;
    console.log(`learn from ${c.id}`);
    const blame = await localize(ctx, runId, c, BLAME_SAMPLES);
    const entry: Record<string, unknown> = { case: c.id, blame };
    lessonLog.push(entry);
    save();
    const l = await critique(ctx, runId, blame);
    entry.lesson = l?.lesson ?? null;
    save();
    const decision = l ? await gate(ctx, { agent: AGENT, ...l, target: failed, regression, trials: TRIALS }) : null;
    entry.decision = decision;
    console.log(`  ${l?.lesson}\n  ${decision?.reason ?? "no lesson submitted"}`);
    save();
  }

  const lessons = await promotedLessons(db, AGENT);
  report.promoted = lessons;
  save();
  console.log(`held-out: ${heldOut.length} cases x ${TRIALS}, ${lessons.length} promoted lesson(s)`);
  const without = await runArm(ctx, AGENT, heldOut, TRIALS);
  const withL = lessons.length ? await runArm(ctx, AGENT, heldOut, TRIALS, guidanceFrom(lessons)) : null;
  const delta = (id: string) => (withL ? withL.byCase[id]!.passes - without.byCase[id]!.passes : 0);
  report.heldOut = {
    without,
    with: withL,
    p: withL ? fisherGreater(withL, without) : null,
    casesImproved: heldOut.filter((c) => delta(c.id) > 0).length,
    casesWorsened: heldOut.filter((c) => delta(c.id) < 0).length,
  };
}

try {
  if (phase === "pilot") report.pilot = await runArm(ctx, AGENT, suites.pilot, TRIALS);
  else await experiment();
  report.complete = true;
} catch (err) {
  report.error = (err as Error).message;
  console.error(report.error);
} finally {
  report.usage = (
    await db.query(
      `SELECT model, count(*)::int AS runs, sum(input_tokens + output_tokens)::int AS tokens, sum(rate_limit_waits)::int AS waits,
              count(*) FILTER (WHERE status = 'failed')::int AS failed FROM runs WHERE created_at >= $1 GROUP BY 1`,
      [startedAt],
    )
  ).rows;
  report.finishedAt = new Date().toISOString();
  save();
  console.log(JSON.stringify({ pilot: report.pilot, promoted: report.promoted, heldOut: report.heldOut, usage: report.usage }, null, 2));
  await worker.stop();
  await closeAnalystPool();
  await db.end();
}
