import { afterAll, beforeAll, beforeEach, describe, expect, it } from "vitest";
import { z } from "zod";
import type { Db } from "../src/db.js";
import { AgentRegistry, defineAgent, defineTool } from "../src/core/define.js";
import { blameFrom, critic, critique, fisherGreater, gate, localize, promotedGuidance, renderTrace, type Blame, type LabCase, type LabContext } from "../src/core/lab.js";
import { conv, envProviders, ScriptedProvider, type Policy } from "../src/core/providers/index.js";
import { forkRun, SimulatedCrash, startRun } from "../src/core/runtime.js";
import { agents, freshDb, remote, reset, runRow, settle, stepsOf } from "./helpers.js";

let db: Db;
beforeAll(async () => {
  db = await freshDb();
});
beforeEach(async () => {
  await reset(db);
  await db.query(`DELETE FROM lessons`);
});
afterAll(async () => {
  await db.end();
});

const ledgerSum = async () => Number((await db.query(`SELECT coalesce(sum(amount), 0) AS s FROM test_ledger`)).rows[0].s);
const count = async (table: "approvals" | "external_calls") => (await db.query(`SELECT count(*)::int AS n FROM ${table}`)).rows[0].n as number;

describe("counterfactual mode", () => {
  it("runs write tools but leaves nothing behind, makes no external call and asks no one", async () => {
    const id = await startRun(db, agents(), { agent: "ledger", input: "go", mode: "counterfactual" });
    await settle(db, [id]);
    expect((await runRow(db, id)).status).toBe("succeeded");
    const tools = (await stepsOf(db, id)).filter((s) => s.kind === "tool");
    const writes = tools.filter((t) => t.name === "add_entry");
    expect(writes.length).toBe(3);
    expect(writes.every((t) => /"ok":true/.test(t.payload.content))).toBe(true);
    expect(tools.find((t) => t.name === "notify")!.payload.content).toContain("simulated");
    expect(await ledgerSum()).toBe(0);
    expect(remote.calls.size).toBe(0);
    expect(await count("approvals")).toBe(0);
    expect(await count("external_calls")).toBe(0);
  });

  it("is inherited by sub-agents", async () => {
    const id = await startRun(db, agents(), { agent: "boss", input: "go", mode: "counterfactual" });
    await settle(db, [id], { concurrency: 2 });
    expect((await runRow(db, id)).status).toBe("succeeded");
    const kids = (await db.query(`SELECT mode FROM runs WHERE parent_id = $1`, [id])).rows;
    expect(kids.map((k) => k.mode)).toEqual(["counterfactual", "counterfactual", "counterfactual"]);
    expect(await ledgerSum()).toBe(0);
  });

  it("forking a live run neither repeats nor undoes its real effects", async () => {
    const id = await startRun(db, agents(), { agent: "ledger", input: "go" });
    await settle(db, [id]);
    expect(await ledgerSum()).toBe(180);
    const turns = (await stepsOf(db, id)).filter((s) => s.kind === "model").map((s) => s.seq);
    const forks: string[] = [];
    for (const seq of turns) forks.push(await forkRun(db, id, seq, { mode: "counterfactual" }));
    await settle(db, forks);
    expect(await ledgerSum()).toBe(180);
    expect([...remote.calls.values()]).toEqual([1]);
  });

  it("leaks no effect when the worker crashes at any fault point", async () => {
    let points = 0;
    const first = await startRun(db, agents(), { agent: "ledger", input: "go", mode: "counterfactual" });
    await settle(db, [first], { fault: () => void points++ });
    expect(points).toBeGreaterThan(15);
    for (let at = 0; at < points; at++) {
      await reset(db);
      const id = await startRun(db, agents(), { agent: "ledger", input: "go", mode: "counterfactual" });
      let n = 0;
      await settle(db, [id], {
        leaseMs: 300,
        fault: () => {
          if (n++ === at) throw new SimulatedCrash();
        },
      });
      expect((await runRow(db, id)).status).toBe("succeeded");
      expect(await ledgerSum()).toBe(0);
      expect(remote.calls.size).toBe(0);
    }
  }, 120_000);

  it("gives guidance to the model and keeps it on forks", async () => {
    const seen: string[] = [];
    const providers = envProviders({
      scripted: (m) =>
        new ScriptedProvider(m, (_msgs, req) => {
          seen.push(req.system);
          return { text: "ok" };
        }),
    });
    const id = await startRun(db, agents(), { agent: "helper", input: "x", guidance: "Lessons: be careful" });
    await settle(db, [id], { providers });
    const f = await forkRun(db, id, 0);
    await settle(db, [f], { providers });
    expect(seen).toEqual(["s\n\nLessons: be careful", "s\n\nLessons: be careful"]);
  });
});

describe("statistics", () => {
  it("blames the turn whose decision cost the most", () => {
    const t = (seq: number, passes: number) => ({ seq, passes, samples: 4 });
    expect(blameFrom([t(0, 4), t(2, 4), t(4, 0)])).toEqual({ seq: 2, drop: 1 });
    expect(blameFrom([t(0, 4), t(2, 1), t(4, 1)])).toEqual({ seq: 0, drop: 0.75 });
    expect(blameFrom([t(0, 4), t(2, 4), t(4, 4)])).toEqual({ seq: 4, drop: 1 });
    expect(blameFrom([t(0, 0), t(2, 0)])).toEqual({ seq: null, drop: 0 });
  });

  it("computes Fisher's exact test", () => {
    expect(fisherGreater({ passes: 3, trials: 3 }, { passes: 0, trials: 3 })).toBeCloseTo(0.05, 6);
    expect(fisherGreater({ passes: 5, trials: 5 }, { passes: 1, trials: 5 })).toBeCloseTo(0.0238095, 6);
    expect(fisherGreater({ passes: 2, trials: 4 }, { passes: 2, trials: 4 })).toBeCloseTo(0.757143, 6);
    expect(fisherGreater({ passes: 0, trials: 4 }, { passes: 4, trials: 4 })).toBeCloseTo(1, 6);
  });
});

// A worker that reads a value, then converts it. It picks the wrong unit at its second turn unless
// its instructions mention units, or `lucky` allows a re-sample to go right.
describe("learning loop", () => {
  const read = defineTool({ name: "read_value", description: "", effect: "read", input: z.object({}), run: async () => "12" });
  const convert = defineTool({ name: "convert", description: "", effect: "read", input: z.object({ unit: z.string() }), run: async (_c, { unit }) => (unit === "kg" ? "right" : "wrong") });
  let lucky = false;
  let criticSaw = "";
  let lessonText = "";
  let lessonBreaksOthers = false;
  const worker: Policy = (m, req) => {
    const learned = /units/.test(req.system);
    if ((m[0] as { content: string }).content === "other") return { text: learned && lessonBreaksOthers ? "Answer: wrong" : "Answer: right" };
    const t = conv.turns(m);
    if (t === 0) return { calls: [{ name: "read_value", args: {} }] };
    if (t === 1) return { calls: [{ name: "convert", args: { unit: learned || lucky ? "kg" : "lb" } }] };
    return { text: `Answer: ${conv.toolResults(m).at(-1)!.content}` };
  };
  const criticPolicy: Policy = (m) => {
    criticSaw = (m[0] as { content: string }).content;
    return conv.turns(m) === 0 ? { calls: [{ name: "submit_lesson", args: { diagnosis: "wrong unit", lesson: lessonText } }] } : { text: "done" };
  };
  const reg = () =>
    new AgentRegistry([
      defineAgent({ name: "worker", description: "", model: "scripted:worker", system: "s", tools: [read, convert] }),
      { ...critic, model: "scripted:critic" },
    ]);
  const providers = envProviders({ scripted: (m) => new ScriptedProvider(m, m === "critic" ? criticPolicy : worker) });
  const right = (r: string) => r.includes("Answer: right");
  const target: LabCase = { id: "weigh", input: "weigh", grade: right };
  const other: LabCase = { id: "other", input: "other", grade: right };
  const ctx = (): LabContext => ({ db, agents: reg(), settle: (ids) => settle(db, ids, { agents: reg(), providers }) });
  const blame: Blame = { seq: 2, drop: 1, turns: [], passingRun: null };
  const failedRun = async () => {
    const id = await startRun(db, reg(), { agent: "worker", input: "weigh" });
    await settle(db, [id], { agents: reg(), providers });
    expect(right((await runRow(db, id)).result)).toBe(false);
    return id;
  };
  beforeEach(() => {
    lucky = false;
    lessonText = "Check the units before converting.";
    lessonBreaksOthers = false;
  });

  it("blames the decision that went wrong and finds a corrected run", async () => {
    const id = await failedRun();
    lucky = true;
    const b = await localize(ctx(), id, target, 3);
    const turns = (await stepsOf(db, id)).filter((s) => s.kind === "model").map((s) => s.seq);
    expect(b.turns.map((t) => t.passes)).toEqual([3, 3, 0]);
    expect(b.seq).toBe(turns[1]);
    expect(b.drop).toBe(1);
    expect(right((await runRow(db, b.passingRun!)).result)).toBe(true);
  });

  it("blames no one when no replay succeeds", async () => {
    const b = await localize(ctx(), await failedRun(), target, 2);
    expect(b.seq).toBeNull();
    expect(b.passingRun).toBeNull();
  });

  it("shows the critic the trace and the blamed step, and nothing about grading", async () => {
    const id = await failedRun();
    expect(await renderTrace(db, id, 2)).toContain(">>> [2] AGENT: convert");
    const l = await critique(ctx(), id, blame);
    expect(l!.lesson).toBe(lessonText);
    expect(criticSaw).toContain(">>> [2]");
    expect(criticSaw).not.toContain("Answer: right");
  });

  it("promotes a lesson that helps, and new runs get it", async () => {
    const l = (await critique(ctx(), await failedRun(), blame))!;
    const d = await gate(ctx(), { agent: "worker", ...l, target: [target], regression: [other], trials: 4 });
    expect([d.target.without.passes, d.target.with.passes]).toEqual([0, 4]);
    expect(d.promoted).toBe(true);
    const guidance = await promotedGuidance(db, "worker");
    expect(guidance).toContain(lessonText);
    const next = await startRun(db, reg(), { agent: "worker", input: "weigh", guidance });
    await settle(db, [next], { agents: reg(), providers });
    expect(right((await runRow(db, next)).result)).toBe(true);
  });

  it("rejects a lesson that does nothing, without spending regression trials", async () => {
    lessonText = "Try harder.";
    const l = (await critique(ctx(), await failedRun(), blame))!;
    const d = await gate(ctx(), { agent: "worker", ...l, target: [target], regression: [other], trials: 4 });
    expect(d.promoted).toBe(false);
    expect(d.regression.with.trials).toBe(0);
    expect(await promotedGuidance(db, "worker")).toBeUndefined();
  });

  it("rejects a lesson that helps its own case but breaks another", async () => {
    lessonBreaksOthers = true;
    const l = (await critique(ctx(), await failedRun(), blame))!;
    const d = await gate(ctx(), { agent: "worker", ...l, target: [target], regression: [other], trials: 4 });
    expect(d.promoted).toBe(false);
    expect(d.reason).toContain("regression");
  });
});
