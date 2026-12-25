import "reflect-metadata";
import "./env.js";
import { NestFactory } from "@nestjs/core";
import { FastifyAdapter, type NestFastifyApplication } from "@nestjs/platform-fastify";
import { pathToFileURL } from "node:url";
import { createPool, migrate, type Db } from "./db.js";
import { registry } from "./agents/index.js";
import type { AgentRegistry } from "./core/define.js";
import { KeelApiModule } from "./http/module.js";

/**
 * The HTTP API: NestJS on the Fastify adapter. Controllers live in src/http;
 * the runtime (src/core) knows nothing about HTTP.
 */
export async function buildApi(db: Db, agents: AgentRegistry, opts: { databaseUrl?: string } = {}): Promise<NestFastifyApplication> {
  const app = await NestFactory.create<NestFastifyApplication>(KeelApiModule.forRoot(db, agents, opts), new FastifyAdapter(), { logger: false });
  await app.init();
  await app.getHttpAdapter().getInstance().ready();
  return app;
}

async function main() {
  const url = process.env.DATABASE_URL;
  const db = createPool(url);
  await migrate(db);
  const app = await buildApi(db, registry(), { databaseUrl: url });
  app.enableShutdownHooks();
  const port = Number(process.env.PORT ?? 3002);
  await app.listen(port, "127.0.0.1");
  console.log(`[api] http://127.0.0.1:${port}`);
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? "").href) void main();
