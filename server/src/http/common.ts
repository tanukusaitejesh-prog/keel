import {
  ArgumentsHost,
  BadRequestException,
  Catch,
  ConflictException,
  type ExceptionFilter,
  HttpException,
  NotFoundException,
  type PipeTransform,
} from "@nestjs/common";
import type { FastifyReply } from "fastify";
import { z, type ZodType } from "zod";
import { ConflictError } from "../core/runtime.js";

// Injection tokens. Keel's runtime objects are plain values, not Nest classes,
// and the test runner (esbuild) emits no decorator type metadata, so every
// dependency is injected by token.
export const DB = Symbol("keel.db");
export const AGENTS = Symbol("keel.agents");
export const API_OPTIONS = Symbol("keel.api-options");

export interface ApiOptions {
  /** When set, a LISTEN connection streams run events to Server-Sent Event clients. */
  databaseUrl?: string;
}

/** Validates a request body against a Zod schema; failures become 400 with the issues. */
export class ZodBody<T> implements PipeTransform<unknown, T> {
  constructor(private readonly schema: ZodType<T>) {}
  transform(value: unknown): T {
    const parsed = this.schema.safeParse(value);
    if (!parsed.success) throw new BadRequestException({ error: parsed.error.issues });
    return parsed.data;
  }
}

const uuid = z.string().uuid();

/** Route ids are UUIDs; anything else is rejected before it reaches Postgres. */
export class UuidParam implements PipeTransform<string, string> {
  transform(value: string): string {
    if (!uuid.safeParse(value).success) throw new BadRequestException({ error: "invalid id" });
    return value;
  }
}

export const notFound = (what = "not found") => new NotFoundException({ error: what });

/** Runtime ConflictErrors (decision already made, fork at a tool step...) become 409. */
export async function conflictsAs409<T>(fn: () => Promise<T>): Promise<T> {
  try {
    return await fn();
  } catch (err) {
    if (err instanceof ConflictError) throw new ConflictException({ error: err.message });
    throw err;
  }
}

/**
 * Keeps the API's error shape: `{ error }` with the status code, as the
 * dashboard and earlier clients expect, instead of Nest's default body.
 */
@Catch(HttpException)
export class ErrorShapeFilter implements ExceptionFilter {
  catch(exception: HttpException, host: ArgumentsHost) {
    const reply = host.switchToHttp().getResponse<FastifyReply>();
    const body = exception.getResponse();
    const error = typeof body === "object" && body !== null && "error" in body ? (body as { error: unknown }).error : exception.message;
    void reply.status(exception.getStatus()).send({ error });
  }
}
