import { z } from "zod";
import type { Db } from "../db.js";
import { defineAgent, defineTool, type AgentRegistry } from "./define.js";
import { forkRun, startRun, TERMINAL } from "./runtime.js";
import type { AgentDef, ToolCall } from "./types.js";

/**
 * Keel Lab: learn from failed runs, but only keep what replay can verify.
 *
 *   localize()  re-samples a failed run from each of its model turns and finds the decision
 *               after which success became unlikely
 *   critique()  asks a critic agent for a general lesson; it never sees the right answer
 *   gate()      replays cases with and without the lesson and promotes it only if it helps the
 *               cases it was written for and does not hurt the others
 *
 * Every replay runs in counterfactual mode, so nothing it does outlives it.
 */

export interface LabCase {
  id: string;
  input: string;
  grade: (result: string) => boolean;
}

/** Drives the given runs to a terminal state. Injected so tests and scripts choose their workers. */
export type Settle = (ids: string[]) => Promise<void>;

export interface LabContext {
  db: Db;
  agents: AgentRegistry;
  settle: Settle;
  model?: string;
}

interface Outcome {
  id: string;
  status: string;
  result: string | null;
  error: string | null;
  tokens: number;
}

export async function outcomes(db: Db, ids: string[]): Promise<Map<string, Outcome>> {
  const { rows } = await db.query(`SELECT id, status, result, error, input_tokens + output_tokens AS tokens FROM runs WHERE id = ANY($1)`, [ids]);
  const open = rows.find((r) => !(TERMINAL as readonly string[]).includes(r.status));
  if (open) throw new Error(`run ${open.id} is still ${open.status}`);
  return new Map(rows.map((r) => [r.id as string, r as Outcome]));
}

export const passed = (o: Outcome | undefined, c: LabCase) => o?.status === "succeeded" && c.grade(o.result ?? "");

// ---------------------------------------------------------------------------
// Blame
// ---------------------------------------------------------------------------

export interface TurnScore {
  seq: number;
  /** Passing re-samples out of `samples` when this turn and everything after it is re-decided. */
  passes: number;
  samples: number;
}

export interface Blame {
  /** The turn whose original decision cost the most success probability, or null if none did. */
  seq: number | null;
  drop: number;
  turns: TurnScore[];
  /** A re-sampled run that passed from the blamed turn, if one was found. */
  passingRun: string | null;
}

/**
 * rate[k] is how often the run succeeds when turns before k are kept and k is re-decided.
 * Keeping the original decision at k leaves you at rate[k+1] (or at 0 after the last turn,
 * because the recorded run failed), so the drop rate[k] - rate[k+1] is what that decision cost.
 * Ties go to the earliest turn. With few samples this is an estimate, not proof.
 */
export function blameFrom(turns: TurnScore[]): { seq: number | null; drop: number } {
  let best: { seq: number | null; drop: number } = { seq: null, drop: 0 };
  turns.forEach((t, i) => {
    const next = turns[i + 1];
    const drop = t.passes / t.samples - (next ? next.passes / next.samples : 0);
    if (drop > best.drop + 1e-9) best = { seq: t.seq, drop };
  });
  return best;
}

export async function localize(ctx: LabContext, runId: string, c: LabCase, samples: number): Promise<Blame> {
  const { rows } = await ctx.db.query(`SELECT seq FROM steps WHERE run_id = $1 AND kind = 'model' ORDER BY seq`, [runId]);
  if (!rows.length) throw new Error(`run ${runId} has no model turns to replay`);
  const forks: { seq: number; ids: string[] }[] = [];
  for (const { seq } of rows) {
    const ids: string[] = [];
    for (let i = 0; i < samples; i++) ids.push(await forkRun(ctx.db, runId, seq, { mode: "counterfactual", model: ctx.model }));
    forks.push({ seq, ids });
  }
  const all = forks.flatMap((f) => f.ids);
  await ctx.settle(all);
  const out = await outcomes(ctx.db, all);
  const turns = forks.map((f) => ({ seq: f.seq, samples, passes: f.ids.filter((id) => passed(out.get(id), c)).length }));
  const blame = blameFrom(turns);
  const at = forks.find((f) => f.seq === blame.seq);
  return { ...blame, turns, passingRun: at?.ids.find((id) => passed(out.get(id), c)) ?? null };
}

// ---------------------------------------------------------------------------
// Critique
// ---------------------------------------------------------------------------

export const submitLesson = defineTool({
  name: "submit_lesson",
  description: "Submit the one lesson. Call this exactly once.",
  effect: "read",
  input: z.object({
    diagnosis: z.string().min(1).max(600).describe("What the agent did wrong at the marked step"),
    lesson: z.string().min(1).max(300).describe("One general, reusable instruction, without names or numbers from this task"),
  }),
  async run() {
    return "recorded";
  },
});

export const critic: AgentDef = defineAgent({
  name: "critic",
  description: "Turns a failed run into one general lesson.",
  model: "groq:openai/gpt-oss-120b",
  reasoningEffort: "low",
  maxTurns: 4,
  maxTokens: 20_000,
  maxOutputTokens: 1024,
  system: `You review a failed run of another AI agent and write one lesson that would prevent the same kind of mistake on other tasks.
You are told that the final answer was wrong, not what the right answer is. Do not guess it.
The step marked >>> is where replays show the run went wrong. If a corrected run is shown, compare the two.
The lesson must be general: a rule about method, with no names, dates or numbers from this task.
Call submit_lesson once, then reply "done".`,
  tools: [submitLesson],
});

/** The trace the critic sees. Built from the log, so it contains nothing about grading. */
export async function renderTrace(db: Db, runId: string, markSeq: number | null = null, maxChars = 5000): Promise<string> {
  const { rows } = await db.query(`SELECT seq, kind, name, payload FROM steps WHERE run_id = $1 ORDER BY seq`, [runId]);
  const lines = rows.map((s) => {
    const mark = s.seq === markSeq ? ">>> " : "";
    if (s.kind === "model") {
      const t = s.payload.turn as { text: string; toolCalls: ToolCall[] };
      const calls = t.toolCalls.map((c) => `${c.name}(${JSON.stringify(c.args)})`).join("; ");
      return `${mark}[${s.seq}] AGENT: ${[t.text.trim(), calls].filter(Boolean).join(" -> ")}`;
    }
    return `[${s.seq}] ${s.payload.isError ? "ERROR" : "RESULT"} ${s.name}: ${String(s.payload.content).slice(0, 700)}`;
  });
  return lines.join("\n").slice(0, maxChars);
}

export async function critique(ctx: LabContext, runId: string, blame: Blame): Promise<{ lessonId: string; lesson: string } | null> {
  const run = (await ctx.db.query(`SELECT agent, input FROM runs WHERE id = $1`, [runId])).rows[0];
  const parts = [
    `THE AGENT'S INSTRUCTIONS:\n${ctx.agents.get(run.agent).system}`,
    `TASK:\n${run.input}`,
    `FAILED RUN:\n${await renderTrace(ctx.db, runId, blame.seq)}`,
  ];
  if (blame.passingRun) parts.push(`A CORRECTED RUN:\n${await renderTrace(ctx.db, blame.passingRun)}`);
  const id = await startRun(ctx.db, ctx.agents, { agent: "critic", input: parts.join("\n\n"), mode: "counterfactual" });
  await ctx.settle([id]);
  const call = await ctx.db.query(
    `SELECT payload->'args' AS args FROM steps
      WHERE run_id = $1 AND kind = 'tool' AND name = 'submit_lesson' AND NOT (payload->>'isError')::boolean ORDER BY seq LIMIT 1`,
    [id],
  );
  const args = call.rows[0]?.args as { lesson: string; diagnosis: string } | undefined;
  if (!args) return null;
  const ins = await ctx.db.query(
    `INSERT INTO lessons (agent, lesson, source_run, blamed_seq, evidence) VALUES ($1, $2, $3, $4, $5) RETURNING id`,
    [run.agent, args.lesson, runId, blame.seq, JSON.stringify({ diagnosis: args.diagnosis, blame: { drop: blame.drop, turns: blame.turns } })],
  );
  return { lessonId: ins.rows[0].id, lesson: args.lesson };
}

// ---------------------------------------------------------------------------
// Gate
// ---------------------------------------------------------------------------

export function guidanceFrom(lessons: string[]): string | undefined {
  return lessons.length ? `Lessons from earlier work:\n${lessons.map((l) => `- ${l}`).join("\n")}` : undefined;
}

export async function promotedLessons(db: Db, agent: string): Promise<string[]> {
  const { rows } = await db.query(`SELECT lesson FROM lessons WHERE agent = $1 AND status = 'promoted' ORDER BY decided_at, id`, [agent]);
  return rows.map((r) => r.lesson);
}

/** Guidance for a new run: the agent's promoted lessons, oldest first. */
export async function promotedGuidance(db: Db, agent: string): Promise<string | undefined> {
  return guidanceFrom(await promotedLessons(db, agent));
}

export interface ArmResult {
  passes: number;
  trials: number;
  tokens: number;
  byCase: Record<string, { passes: number; trials: number }>;
}

/** Run every case `trials` times as a fresh counterfactual run with the given guidance. */
export async function runArm(ctx: LabContext, agent: string, cases: LabCase[], trials: number, guidance?: string): Promise<ArmResult> {
  const started: { c: LabCase; id: string }[] = [];
  for (const c of cases) {
    for (let i = 0; i < trials; i++) {
      started.push({ c, id: await startRun(ctx.db, ctx.agents, { agent, input: c.input, model: ctx.model, mode: "counterfactual", guidance }) });
    }
  }
  const ids = started.map((s) => s.id);
  if (ids.length) await ctx.settle(ids);
  const out = await outcomes(ctx.db, ids);
  const arm: ArmResult = { passes: 0, trials: ids.length, tokens: 0, byCase: {} };
  for (const { c, id } of started) {
    const b = (arm.byCase[c.id] ??= { passes: 0, trials: 0 });
    b.trials++;
    if (passed(out.get(id), c)) {
      b.passes++;
      arm.passes++;
    }
    arm.tokens += Number(out.get(id)?.tokens ?? 0);
  }
  return arm;
}

/** One-sided Fisher exact test: the chance of `a` beating `b` by at least this much if both are equal. */
export function fisherGreater(a: { passes: number; trials: number }, b: { passes: number; trials: number }): number {
  const n = a.trials + b.trials;
  const k = a.passes + b.passes;
  const lf = [0];
  for (let i = 1; i <= n; i++) lf[i] = lf[i - 1]! + Math.log(i);
  const choose = (x: number, y: number) => lf[x]! - lf[y]! - lf[x - y]!;
  let p = 0;
  for (let x = a.passes; x <= Math.min(k, a.trials); x++) {
    if (k - x > b.trials) continue;
    p += Math.exp(choose(a.trials, x) + choose(b.trials, k - x) - choose(n, k));
  }
  return Math.min(1, p);
}

export interface GateDecision {
  promoted: boolean;
  reason: string;
  target: { without: ArmResult; with: ArmResult; p: number };
  regression: { without: ArmResult; with: ArmResult };
}

/**
 * Promote only if the lesson improves the target cases (one-sided Fisher, p <= alpha) and the
 * regression cases pass at least as often as without it. Both arms are fresh samples, so a lesson
 * can't be promoted on the luck of the run that produced it.
 */
export async function gate(
  ctx: LabContext,
  args: { agent: string; lessonId: string; lesson: string; target: LabCase[]; regression: LabCase[]; trials: number; alpha?: number },
): Promise<GateDecision> {
  const alpha = args.alpha ?? 0.1;
  const base = await promotedLessons(ctx.db, args.agent);
  const before = guidanceFrom(base);
  const after = guidanceFrom([...base, args.lesson]);
  const t0 = await runArm(ctx, args.agent, args.target, args.trials, before);
  const t1 = await runArm(ctx, args.agent, args.target, args.trials, after);
  const p = fisherGreater(t1, t0);
  const none = (): ArmResult => ({ passes: 0, trials: 0, tokens: 0, byCase: {} });
  let r0 = none();
  let r1 = none();
  let promoted = false;
  let reason: string;
  if (p > alpha) {
    reason = `no significant gain: ${t0.passes}/${t0.trials} without, ${t1.passes}/${t1.trials} with (p=${p.toFixed(3)})`;
  } else {
    r0 = await runArm(ctx, args.agent, args.regression, args.trials, before);
    r1 = await runArm(ctx, args.agent, args.regression, args.trials, after);
    promoted = r1.passes >= r0.passes;
    reason = promoted ? `gain with p=${p.toFixed(3)}, no regression` : `regression: ${r0.passes}/${r0.trials} without, ${r1.passes}/${r1.trials} with`;
  }
  const decision: GateDecision = { promoted, reason, target: { without: t0, with: t1, p }, regression: { without: r0, with: r1 } };
  await ctx.db.query(`UPDATE lessons SET status = $2, decided_at = now(), evidence = evidence || $3 WHERE id = $1`, [
    args.lessonId,
    promoted ? "promoted" : "rejected",
    JSON.stringify({ gate: decision }),
  ]);
  return decision;
}
