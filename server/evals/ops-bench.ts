/**
 * A synthetic game-telemetry database with traps that are documented but easy to skip:
 *   - match_events is delivered at least once, so rows repeat an event_id
 *   - some players are load-test accounts, and metrics are about real players
 *   - a running match has no outcome yet, so it can't count toward a rate
 * Ground truth is SQL over the same database.
 */
import { defineAgent } from "../src/core/define.js";
import type { AgentDef } from "../src/core/types.js";
import { sqlTool } from "../src/agents/analyst.js";
import type { Db } from "../src/db.js";
import type { LabCase } from "../src/core/lab.js";
import { grade, type Expect } from "./run.js";

export async function seedOps(db: Db): Promise<void> {
  await db.query(`
    DROP SCHEMA IF EXISTS ops CASCADE;
    CREATE SCHEMA ops;
    CREATE TABLE ops.players (id int PRIMARY KEY, handle text NOT NULL, region text NOT NULL, kind text NOT NULL);
    CREATE TABLE ops.matches (id int PRIMARY KEY, region text NOT NULL, build text NOT NULL, started_at timestamp NOT NULL, ended_at timestamp, outcome text);
    CREATE TABLE ops.match_events (delivery_id bigserial PRIMARY KEY, event_id int NOT NULL, match_id int NOT NULL, player_id int NOT NULL, type text NOT NULL, at timestamp NOT NULL);
    INSERT INTO ops.players
      SELECT i, 'player_' || i, (ARRAY['eu','na','ap'])[1 + abs(hashint4(i)) % 3], CASE WHEN abs(hashint4(i + 7)) % 5 = 0 THEN 'loadtest' ELSE 'human' END
        FROM generate_series(1, 240) i;
    INSERT INTO ops.matches
      SELECT i, (ARRAY['eu','na','ap'])[1 + abs(hashint4(i + 11)) % 3], (ARRAY['v1','v2','v3'])[1 + abs(hashint4(i + 13)) % 3], s, e,
             CASE WHEN e IS NULL THEN NULL WHEN abs(hashint4(i + 17)) % 6 = 0 THEN 'interrupted' ELSE 'completed' END
        FROM (SELECT i, timestamp '2026-11-01' + make_interval(mins => i * 19) AS s,
                     CASE WHEN abs(hashint4(i + 19)) % 7 = 0 THEN NULL ELSE timestamp '2026-11-01' + make_interval(mins => i * 19 + 8 + abs(hashint4(i + 23)) % 25) END AS e
                FROM generate_series(1, 600) i) t;
    -- Load-test accounts are far more active than people, so ignoring them changes every answer.
    INSERT INTO ops.match_events (event_id, match_id, player_id, type, at)
      SELECT i, m.id, p.id, (ARRAY['kill','kill','kill','assist','assist','disconnect'])[1 + abs(hashint4(i + 31)) % 6], m.started_at + make_interval(secs => abs(hashint4(i + 37)) % 400)
        FROM generate_series(1, 5000) i
        JOIN ops.matches m ON m.id = 1 + abs(hashint4(i + 29)) % 600
        JOIN ops.players p ON p.id = 1 + abs(hashint4(i * 3 + 41)) % 240;
    INSERT INTO ops.match_events (event_id, match_id, player_id, type, at)
      SELECT event_id, match_id, player_id, type, at FROM ops.match_events WHERE abs(hashint4(event_id + 43)) % 6 = 0;
    GRANT USAGE ON SCHEMA ops TO keel_analyst;
    GRANT SELECT ON ALL TABLES IN SCHEMA ops TO keel_analyst;`);
}

export const opsAnalyst: AgentDef = defineAgent({
  name: "ops_analyst",
  description: "Answers questions about game telemetry with SQL.",
  model: "groq:openai/gpt-oss-20b",
  reasoningEffort: "low",
  maxTurns: 8,
  maxTokens: 30_000,
  maxOutputTokens: 1200,
  system: `You answer questions about a multiplayer game's telemetry with read-only PostgreSQL. All metrics are about real players and real events.
Tables:
ops.players(id, handle, region, kind) -- kind: 'human', or 'loadtest' for accounts our load tests create (not real players)
ops.matches(id, region, build, started_at, ended_at, outcome) -- outcome: 'completed' or 'interrupted'; NULL while the match is running. Rates are over matches that have ended
ops.match_events(delivery_id, event_id, match_id, player_id, type, at) -- raw stream from game servers, delivered at least once, so one event_id can appear in several rows; type: 'kill', 'assist' or 'disconnect'
Answer with SQL, never by guessing. Reply in one sentence, and end with a final line in the form "Answer: <value>".`,
  tools: [sqlTool("ops")],
});

const EV = `(SELECT DISTINCT ON (e.event_id) e.*, p.handle, p.region FROM ops.match_events e JOIN ops.players p ON p.id = e.player_id WHERE p.kind = 'human' ORDER BY e.event_id) x`;
const events = (where: string) => `SELECT count(*) v FROM ${EV} WHERE ${where}`;
const most = (type: string) => `SELECT count(*) v FROM ${EV} WHERE type = '${type}' GROUP BY handle ORDER BY 1 DESC LIMIT 1`;
const rate = (where: string) => `SELECT round(100.0 * count(*) FILTER (WHERE outcome = 'interrupted') / count(outcome), 1) v FROM ops.matches WHERE ${where}`;
const people = (where: string) => `SELECT count(*) v FROM ops.players WHERE kind = 'human' AND ${where}`;

interface Spec {
  id: string;
  q: string;
  sql: string;
  /** What skipping each trap would answer. Must differ from the truth, or the case tests nothing. */
  naive?: string[];
  tol?: number;
}
const RAW = `ops.match_events e JOIN ops.players x ON x.id = e.player_id`;
const rawEvents = (where: string) => [
  `SELECT count(*) v FROM ${RAW} WHERE ${where}`,
  `SELECT count(*) v FROM ${RAW} WHERE x.kind = 'human' AND ${where}`,
  `SELECT count(DISTINCT e.event_id) v FROM ${RAW} WHERE ${where}`,
];
const rawMost = (type: string) => [`SELECT count(*) v FROM ${RAW} WHERE e.type = '${type}' GROUP BY x.handle ORDER BY 1 DESC LIMIT 1`];
const rawRate = (where: string) => [`SELECT round(100.0 * count(*) FILTER (WHERE outcome = 'interrupted') / count(*), 1) v FROM ops.matches WHERE ${where}`];
const ev = (id: string, q: string, where: string): Spec => ({ id, q, sql: events(where), naive: rawEvents(where.replace(/\btype\b/g, "e.type").replace(/\bat\b/g, "e.at")) });
const ir = (id: string, q: string, where: string): Spec => ({ id, q: `${q} Give one decimal place.`, sql: rate(where), naive: rawRate(where), tol: 0.051 });

export const PILOT: Spec[] = [
  ev("p-disconnects", "How many disconnects were there in total?", "type = 'disconnect'"),
  ev("p-kills-ap", "How many kills did players from the ap region make?", "type = 'kill' AND region = 'ap'"),
  ir("p-rate-na", "What percentage of matches in the na region were interrupted?", "region = 'na'"),
  ev("p-assists-day", "How many assists were there on 2026-11-02?", "type = 'assist' AND at::date = '2026-11-02'"),
];
export const TRAIN: Spec[] = [
  ev("t-kills", "How many kills were there in total?", "type = 'kill'"),
  ev("t-disc-eu", "How many disconnects did players from the eu region have?", "type = 'disconnect' AND region = 'eu'"),
  { id: "t-players-na", q: "How many players do we have in the na region?", sql: people("region = 'na'"), naive: [`SELECT count(*) v FROM ops.players WHERE region = 'na'`] },
  ir("t-rate", "What percentage of matches were interrupted?", "true"),
  { id: "t-most-kills", q: "What is the highest number of kills by any one player?", sql: most("kill"), naive: rawMost("kill") },
  ev("t-kills-day", "How many kills were there on 2026-11-03?", "type = 'kill' AND at::date = '2026-11-03'"),
  ir("t-rate-v2", "What percentage of matches on build v2 were interrupted?", "build = 'v2'"),
  ev("t-assists-na", "How many assists did players from the na region make?", "type = 'assist' AND region = 'na'"),
];
export const HELD_OUT: Spec[] = [
  ev("h-assists", "How many assists were there in total?", "type = 'assist'"),
  ev("h-kills-na", "How many kills did players from the na region make?", "type = 'kill' AND region = 'na'"),
  { id: "h-players-eu", q: "How many players do we have in the eu region?", sql: people("region = 'eu'"), naive: [`SELECT count(*) v FROM ops.players WHERE region = 'eu'`] },
  ir("h-rate-eu", "What percentage of matches in the eu region were interrupted?", "region = 'eu'"),
  { id: "h-most-assists", q: "What is the highest number of assists by any one player?", sql: most("assist"), naive: rawMost("assist") },
  ev("h-disc-day", "How many disconnects were there on 2026-11-05?", "type = 'disconnect' AND at::date = '2026-11-05'"),
  ir("h-rate-v3", "What percentage of matches on build v3 were interrupted?", "build = 'v3'"),
  ev("h-disc-ap", "How many disconnects did players from the ap region have?", "type = 'disconnect' AND region = 'ap'"),
];
/** No traps: a lesson that makes the agent over-filter would break these. */
export const REGRESSION: Spec[] = [
  { id: "r-matches-v1", q: "How many matches were started on build v1?", sql: `SELECT count(*) v FROM ops.matches WHERE build = 'v1'` },
  { id: "r-loadtest", q: "How many load-test accounts are there?", sql: `SELECT count(*) v FROM ops.players WHERE kind = 'loadtest'` },
  { id: "r-deliveries", q: "How many rows, including repeated deliveries, are in match_events?", sql: `SELECT count(*) v FROM ops.match_events` },
];

/** Resolve a suite to lab cases, and fail loudly on a trap that changes nothing. */
export async function resolve(db: Db, specs: Spec[]): Promise<LabCase[]> {
  const out: LabCase[] = [];
  for (const s of specs) {
    const rows = (await db.query(s.sql)).rows;
    const e: Expect = { kind: "number", value: Number(rows[0].v), tol: s.tol ?? 0 };
    for (const sql of s.naive ?? []) {
      const wrong = (await db.query(sql)).rows[0].v;
      if (grade(`Answer: ${wrong}`, e)) throw new Error(`${s.id}: a naive query also answers ${wrong}`);
    }
    out.push({ id: s.id, input: s.q, grade: (r) => grade(r, e) });
  }
  return out;
}
