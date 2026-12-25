import { type DynamicModule, Module } from "@nestjs/common";
import { APP_FILTER } from "@nestjs/core";
import type { Db } from "../db.js";
import type { AgentRegistry } from "../core/define.js";
import { AgentsController, LessonsController, StatsController } from "./catalog.js";
import { AGENTS, API_OPTIONS, type ApiOptions, DB, ErrorShapeFilter } from "./common.js";
import { EventsController, RunEvents } from "./events.js";
import { RunsController, RunsService } from "./runs.js";

/**
 * The HTTP API as a Nest module. The database pool and agent registry come in
 * from outside, so the same module serves production, tests and evals.
 */
@Module({})
export class KeelApiModule {
  static forRoot(db: Db, agents: AgentRegistry, opts: ApiOptions = {}): DynamicModule {
    return {
      module: KeelApiModule,
      controllers: [RunsController, AgentsController, LessonsController, StatsController, EventsController],
      providers: [
        { provide: DB, useValue: db },
        { provide: AGENTS, useValue: agents },
        { provide: API_OPTIONS, useValue: opts },
        { provide: APP_FILTER, useClass: ErrorShapeFilter },
        RunsService,
        RunEvents,
      ],
    };
  }
}
