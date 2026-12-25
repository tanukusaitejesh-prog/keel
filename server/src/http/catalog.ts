import { ConflictException, Controller, Get, HttpCode, Inject, Param, Post } from "@nestjs/common";
import type { Db } from "../db.js";
import type { AgentRegistry } from "../core/define.js";
import { AGENTS, DB, UuidParam } from "./common.js";

@Controller("api/agents")
export class AgentsController {
  constructor(@Inject(AGENTS) private readonly agents: AgentRegistry) {}

  @Get()
  list() {
    return this.agents.list().map((a) => ({
      name: a.name,
      description: a.description,
      model: a.model,
      tools: a.tools.map((t) => ({ name: t.name, effect: t.effect, approval: !!t.needsApproval })),
    }));
  }
}

/** Lessons and the replay evidence they were promoted or rejected on (see Keel Lab). */
@Controller("api/lessons")
export class LessonsController {
  constructor(@Inject(DB) private readonly db: Db) {}

  @Get()
  async list() {
    return (await this.db.query(`SELECT * FROM lessons ORDER BY created_at DESC LIMIT 100`)).rows;
  }

  @Post(":id/revoke")
  @HttpCode(200)
  async revoke(@Param("id", new UuidParam()) id: string) {
    const r = await this.db.query(
      `UPDATE lessons SET status = 'rejected', decided_at = now(), evidence = evidence || '{"revoked": true}' WHERE id = $1 AND status = 'promoted'`,
      [id],
    );
    if (r.rowCount !== 1) throw new ConflictException({ error: "not a promoted lesson" });
    return { ok: true };
  }
}

@Controller("api/stats")
export class StatsController {
  constructor(@Inject(DB) private readonly db: Db) {}

  @Get()
  async perAgent() {
    const { rows } = await this.db.query(
      `SELECT agent, count(*)::int AS runs,
              count(*) FILTER (WHERE status = 'succeeded')::int AS succeeded,
              count(*) FILTER (WHERE status = 'failed')::int AS failed,
              coalesce(sum(input_tokens + output_tokens), 0)::int AS tokens,
              coalesce(sum(rate_limit_waits), 0)::int AS rate_limit_waits
         FROM runs GROUP BY agent ORDER BY agent`,
    );
    return rows;
  }
}
