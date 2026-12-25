import { afterAll, beforeAll, beforeEach, describe, expect, it } from "vitest";
import type { NestFastifyApplication } from "@nestjs/platform-fastify";
import type { Db } from "../src/db.js";
import { buildApi } from "../src/api.js";
import { claimRun, executeRun } from "../src/core/runtime.js";
import { agents, freshDb, reset, scripted, settle, TEST_DB_URL } from "./helpers.js";

let db: Db;
let app: NestFastifyApplication;
const reg = agents();
beforeAll(async () => {
  db = await freshDb();
  app = await buildApi(db, reg);
});
beforeEach(async () => reset(db));
afterAll(async () => {
  await app.close();
  await db.end();
});

const post = (url: string, payload: unknown) => app.inject({ method: "POST", url, payload: payload as object });

describe("HTTP API", () => {
  it("validates input", async () => {
    expect((await post("/api/runs", { agent: "ledger" })).statusCode).toBe(400);
    expect((await post("/api/runs", { agent: "nope", input: "x" })).statusCode).toBe(404);
    expect((await app.inject({ method: "GET", url: "/api/runs/not-a-uuid" })).statusCode).toBe(400);
    expect((await app.inject({ method: "GET", url: "/api/runs/00000000-0000-0000-0000-000000000000" })).statusCode).toBe(404);
  });

  it("starts a run, exposes the approval, and accepts exactly one decision", async () => {
    const res = await post("/api/runs", { agent: "ledger", input: "go" });
    expect(res.statusCode).toBe(201);
    const { id } = res.json();
    const run = (await claimRun(db, "w", 5000))!;
    expect(await executeRun(run, "w", { db, agents: reg, providers: scripted(), leaseMs: 5000 })).toBe("paused");

    const detail = (await app.inject({ method: "GET", url: `/api/runs/${id}` })).json();
    expect(detail.run.status).toBe("awaiting_approval");
    expect(detail.external).toHaveLength(1);
    const pending = detail.approvals.filter((a: { status: string }) => a.status === "pending");
    expect(pending).toHaveLength(1);
    const url = `/api/runs/${id}/approvals/${pending[0].call_id}`;
    expect((await post(url, { decision: "maybe" })).statusCode).toBe(400);
    expect((await post(url, { decision: "approved" })).statusCode).toBe(200);
    expect((await post(url, { decision: "rejected" })).statusCode).toBe(409);
  });

  it("lists sub-agents, forks at model turns only, and cancels", async () => {
    const { id } = (await post("/api/runs", { agent: "boss", input: "go" })).json();
    await settle(db, [id]);
    const detail = (await app.inject({ method: "GET", url: `/api/runs/${id}` })).json();
    expect(detail.children).toHaveLength(3);
    const list = (await app.inject({ method: "GET", url: "/api/runs" })).json();
    expect(list).toHaveLength(1); // sub-agent runs are not listed at the top level
    expect(list[0].children).toBe(3);

    const toolSeq = detail.steps.find((s: { kind: string }) => s.kind === "tool").seq;
    expect((await post(`/api/runs/${id}/fork`, { atSeq: toolSeq })).statusCode).toBe(409);
    const fork = await post(`/api/runs/${id}/fork`, { atSeq: 0 });
    expect(fork.statusCode).toBe(201);
    expect((await post(`/api/runs/${fork.json().id}/cancel`, {})).json()).toEqual({ cancelled: 1 });
  });

  it("gives promoted lessons to new runs until they are revoked, and hides replays from the list", async () => {
    await db.query(`DELETE FROM lessons`);
    const insert = (lesson: string, status: string) => db.query(`INSERT INTO lessons (agent, lesson, status, decided_at) VALUES ('ledger', $1, $2, now()) RETURNING id`, [lesson, status]);
    const id = (await insert("Read before writing.", "promoted")).rows[0].id;
    await insert("Unproven.", "candidate");
    const guidance = async () => {
      const r = (await post("/api/runs", { agent: "ledger", input: "go" })).json();
      return (await app.inject({ method: "GET", url: `/api/runs/${r.id}` })).json().run.guidance as string | null;
    };
    const g = await guidance();
    expect(g).toContain("Read before writing.");
    expect(g).not.toContain("Unproven.");
    expect((await post(`/api/lessons/${id}/revoke`, {})).statusCode).toBe(200);
    expect((await post(`/api/lessons/${id}/revoke`, {})).statusCode).toBe(409);
    expect(await guidance()).toBeNull();
    expect((await app.inject({ method: "GET", url: "/api/lessons" })).json()).toHaveLength(2);

    await db.query(`UPDATE runs SET mode = 'counterfactual' WHERE guidance IS NULL`);
    expect((await app.inject({ method: "GET", url: "/api/runs" })).json()).toHaveLength(1);
    await db.query(`DELETE FROM lessons`);
  });
  it("keeps the { error } response shape and serves the agent catalog and stats", async () => {
    const bad = await app.inject({ method: "GET", url: "/api/runs/not-a-uuid" });
    expect(bad.json()).toEqual({ error: "invalid id" });
    const invalid = (await post("/api/runs", { agent: "ledger" })).json();
    expect(Array.isArray(invalid.error)).toBe(true); // Zod issues, as before
    expect((await post("/api/runs", { agent: "nope", input: "x" })).json()).toEqual({ error: "unknown agent" });

    const catalog = (await app.inject({ method: "GET", url: "/api/agents" })).json();
    const ledger = catalog.find((a: { name: string }) => a.name === "ledger");
    expect(ledger.tools).toContainEqual({ name: "add_entry", effect: "write", approval: true });

    const { id } = (await post("/api/runs", { agent: "ledger", input: "go" })).json();
    await settle(db, [id]);
    const stats = (await app.inject({ method: "GET", url: "/api/stats" })).json();
    expect(stats).toContainEqual(expect.objectContaining({ agent: "ledger", runs: 1, succeeded: 1 }));
  });
});

describe("live events", () => {
  it("streams the id of every run that changes to Server-Sent Event clients", async () => {
    const live = await buildApi(db, reg, { databaseUrl: TEST_DB_URL });
    await live.listen(0, "127.0.0.1");
    const address = live.getHttpServer().address() as { port: number };
    const controller = new AbortController();
    try {
      const res = await fetch(`http://127.0.0.1:${address.port}/api/events`, { signal: controller.signal });
      expect(res.headers.get("content-type")).toBe("text/event-stream");
      const reader = res.body!.getReader();
      const decoder = new TextDecoder();
      let text = "";
      const readUntil = async (needle: string) => {
        while (!text.includes(needle)) {
          const { value, done } = await reader.read();
          if (done) throw new Error(`stream ended before ${needle}`);
          text += decoder.decode(value);
        }
      };
      await readUntil(": connected");

      const { id } = (await live.inject({ method: "POST", url: "/api/runs", payload: { agent: "ledger", input: "go" } })).json();
      await readUntil(`data: ${id}`);
      expect(text).toContain(`data: ${id}\n\n`);
    } finally {
      controller.abort();
      await live.close();
    }
  });
});
