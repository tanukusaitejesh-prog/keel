import { Controller, Get, Inject, Injectable, type OnModuleDestroy, type OnModuleInit, Req, Res } from "@nestjs/common";
import type { FastifyReply, FastifyRequest } from "fastify";
import pg from "pg";
import { API_OPTIONS, type ApiOptions } from "./common.js";

/** One LISTEN connection to Postgres, fanned out to every connected dashboard. */
@Injectable()
export class RunEvents implements OnModuleInit, OnModuleDestroy {
  private readonly subscribers = new Set<(id: string) => void>();
  private listener: pg.Client | null = null;

  constructor(@Inject(API_OPTIONS) private readonly opts: ApiOptions) {}

  async onModuleInit() {
    if (!this.opts.databaseUrl) return;
    this.listener = new pg.Client({ connectionString: this.opts.databaseUrl });
    await this.listener.connect();
    await this.listener.query("LISTEN keel_events");
    this.listener.on("notification", (n) => n.payload && this.subscribers.forEach((fn) => fn(n.payload!)));
  }

  async onModuleDestroy() {
    await this.listener?.end();
  }

  subscribe(fn: (id: string) => void): () => void {
    this.subscribers.add(fn);
    return () => this.subscribers.delete(fn);
  }
}

@Controller("api/events")
export class EventsController {
  constructor(@Inject(RunEvents) private readonly events: RunEvents) {}

  /**
   * Server-Sent Events: `data: <run id>` whenever a run changes. Written to the
   * raw socket (not Nest's @Sse) so comment-line keep-alives don't reach
   * EventSource.onmessage as fake updates.
   */
  @Get()
  stream(@Req() req: FastifyRequest, @Res() reply: FastifyReply) {
    reply.hijack();
    reply.raw.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache", connection: "keep-alive" });
    reply.raw.write(": connected\n\n");
    const unsubscribe = this.events.subscribe((id) => reply.raw.write(`data: ${id}\n\n`));
    const ping = setInterval(() => reply.raw.write(": ping\n\n"), 15000);
    req.raw.on("close", () => {
      clearInterval(ping);
      unsubscribe();
    });
  }
}
