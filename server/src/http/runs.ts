import { Body, Controller, Get, HttpCode, Inject, Injectable, Param, Post } from "@nestjs/common";
import { z } from "zod";
import type { Db } from "../db.js";
import type { AgentRegistry } from "../core/define.js";
import { promotedGuidance } from "../core/lab.js";
import { cancelRun, decide, forkRun, startRun } from "../core/runtime.js";
import { AGENTS, conflictsAs409, DB, notFound, UuidParam, ZodBody } from "./common.js";

const createRun = z.object({ agent: z.string(), input: z.string().min(1).max(8000), model: z.string().max(200).optional() });
const decision = z.object({ decision: z.enum(["approved", "rejected"]), note: z.string().max(1000).optional() });
const fork = z.object({ atSeq: z.number().int().min(0), model: z.string().max(200).optional(), mode: z.enum(["live", "counterfactual"]).optional() });

/** Reads for the dashboard. All SQL for runs lives here, out of the controller. */
@Injectable()
export class RunsService {
  constructor(
    @Inject(DB) private readonly db: Db,
    @Inject(AGENTS) private readonly agents: AgentRegistry,
  ) {}

  /** Top-level live runs only: sub-agent runs and counterfactual replays are shown inside their parent. */
  async list() {
    const { rows } = await this.db.query(
      `SELECT r.id, r.agent, left(r.input, 140) AS input, r.model, r.status, r.input_tokens, r.output_tokens, r.created_at, r.finished_at,
              r.forked_from, (SELECT count(*)::int FROM runs c WHERE c.parent_id = r.id) AS children,
              (SELECT count(*)::int FROM approvals a WHERE a.run_id = r.id AND a.status = 'pending') AS pending_approvals
         FROM runs r WHERE r.parent_id IS NULL AND r.mode = 'live' ORDER BY r.created_at DESC LIMIT 100`,
    );
    return rows;
  }

  async detail(id: string) {
    const run = (await this.db.query(`SELECT * FROM runs WHERE id = $1`, [id])).rows[0];
    if (!run) return null;
    const [steps, approvals, children, external, outbox] = await Promise.all([
      this.db.query(`SELECT seq, kind, call_id, name, payload, latency_ms, created_at FROM steps WHERE run_id = $1 ORDER BY seq`, [id]),
      this.db.query(`SELECT * FROM approvals WHERE run_id = $1 ORDER BY created_at`, [id]),
      this.db.query(
        `SELECT id, agent, input, status, parent_call_id, parent_task_index, input_tokens, output_tokens, result, error FROM runs WHERE parent_id = $1 ORDER BY created_at, parent_task_index`,
        [id],
      ),
      this.db.query(`SELECT idempotency_key, tool_name, attempts FROM external_calls WHERE run_id = $1`, [id]),
      this.db.query(`SELECT call_id, channel, payload, sent_at FROM outbox WHERE run_id = $1`, [id]),
    ]);
    return { run, steps: steps.rows, approvals: approvals.rows, children: children.rows, external: external.rows, outbox: outbox.rows };
  }

  async start(body: z.infer<typeof createRun>): Promise<string | null> {
    if (!this.agents.has(body.agent)) return null;
    // Promoted lessons are snapshotted into the run, so a later change can't alter its replay.
    const guidance = await promotedGuidance(this.db, body.agent);
    return startRun(this.db, this.agents, { ...body, guidance });
  }
}

@Controller("api/runs")
export class RunsController {
  constructor(
    @Inject(RunsService) private readonly runs: RunsService,
    @Inject(DB) private readonly db: Db,
  ) {}

  @Get()
  list() {
    return this.runs.list();
  }

  @Get(":id")
  async detail(@Param("id", new UuidParam()) id: string) {
    const detail = await this.runs.detail(id);
    if (!detail) throw notFound();
    return detail;
  }

  @Post()
  async start(@Body(new ZodBody(createRun)) body: z.infer<typeof createRun>) {
    const id = await this.runs.start(body);
    if (!id) throw notFound("unknown agent");
    return { id };
  }

  @Post(":id/approvals/:callId")
  @HttpCode(200)
  async decide(@Param("id", new UuidParam()) id: string, @Param("callId") callId: string, @Body(new ZodBody(decision)) body: z.infer<typeof decision>) {
    await conflictsAs409(() => decide(this.db, id, callId, body.decision, body.note));
    return { ok: true };
  }

  @Post(":id/cancel")
  @HttpCode(200)
  async cancel(@Param("id", new UuidParam()) id: string) {
    return { cancelled: await cancelRun(this.db, id) };
  }

  @Post(":id/fork")
  async fork(@Param("id", new UuidParam()) id: string, @Body(new ZodBody(fork)) body: z.infer<typeof fork>) {
    return { id: await conflictsAs409(() => forkRun(this.db, id, body.atSeq, { model: body.model, mode: body.mode })) };
  }
}
