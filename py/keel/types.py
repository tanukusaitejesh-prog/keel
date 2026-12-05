"""Provider-neutral conversation types, tool and agent definitions, and the runtime's error types.

The step log stores model turns and tool results as JSON in the same shape the TypeScript
runtime uses (camelCase keys), so either implementation can resume a run the other started.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Literal, Protocol

from pydantic import BaseModel

StopReason = Literal["end", "tool_calls", "length", "refusal", "other"]
Effect = Literal["read", "write", "external", "agent"]
ReasoningEffort = Literal["low", "medium", "high"]


@dataclass
class ToolCall:
    id: str
    name: str
    #: Parsed JSON arguments, or {"__invalid_json": raw} if the model emitted bad JSON.
    args: Any

    def to_json(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "args": self.args}

    @staticmethod
    def from_json(d: dict[str, Any]) -> "ToolCall":
        return ToolCall(id=d["id"], name=d["name"], args=d.get("args"))


@dataclass
class Usage:
    input: int = 0
    output: int = 0


@dataclass
class ModelTurn:
    """One model turn, stored verbatim in the step log and replayed on resume."""

    text: str
    tool_calls: list[ToolCall]
    stop: StopReason
    usage: Usage
    model: str
    provider: str
    #: Provider-native content, replayed unchanged to the same provider.
    raw: Any = None

    def to_json(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "text": self.text,
            "toolCalls": [c.to_json() for c in self.tool_calls],
            "stop": self.stop,
            "usage": {"input": self.usage.input, "output": self.usage.output},
            "model": self.model,
            "provider": self.provider,
        }
        if self.raw is not None:
            d["raw"] = self.raw
        return d

    @staticmethod
    def from_json(d: dict[str, Any]) -> "ModelTurn":
        u = d.get("usage") or {}
        return ModelTurn(
            text=d.get("text") or "",
            tool_calls=[ToolCall.from_json(c) for c in d.get("toolCalls") or []],
            stop=d.get("stop", "other"),
            usage=Usage(int(u.get("input", 0)), int(u.get("output", 0))),
            model=d.get("model", ""),
            provider=d.get("provider", ""),
            raw=d.get("raw"),
        )


@dataclass
class Message:
    """A user, assistant or tool message. Unused fields keep their defaults."""

    role: Literal["user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    call_id: str | None = None
    name: str | None = None
    is_error: bool = False
    provider: str | None = None
    raw: Any = None

    def to_json(self) -> dict[str, Any]:
        if self.role == "user":
            return {"role": "user", "content": self.content}
        if self.role == "tool":
            return {"role": "tool", "callId": self.call_id, "name": self.name, "content": self.content, "isError": self.is_error}
        return {"role": "assistant", "content": self.content, "toolCalls": [c.to_json() for c in self.tool_calls]}


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema

    def to_json(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


@dataclass
class ModelRequest:
    system: str
    messages: list[Message]
    tools: list[ToolSpec]
    max_output_tokens: int
    reasoning_effort: ReasoningEffort | None = None


class ModelProvider(Protocol):
    provider: str
    model: str

    async def complete(self, req: ModelRequest) -> ModelTurn: ...


class RateLimited(Exception):
    """Raised by adapters when the provider says "slow down". The run is parked, not failed."""

    def __init__(self, retry_after_ms: int, message: str):
        super().__init__(message)
        self.retry_after_ms = retry_after_ms


class TransientModelError(Exception):
    """A failure worth retrying later (overload, network, malformed tool call from the model)."""


class ToolError(Exception):
    """A recoverable tool failure: the model sees the message and can try again."""


@dataclass
class ToolContext:
    run_id: str
    call_id: str
    #: Stable across retries of this call: f"{run_id}:{call_id}".
    idempotency_key: str
    db: Any  # keel.db.Db
    #: Set when the worker lost its lease; long-running tools may check it.
    aborted: Any  # asyncio.Event
    #: Only for effect "write": the transaction that also records this step.
    tx: Any = None  # keel.db.Tx | None


ToolRun = Callable[[ToolContext, Any], Awaitable[Any]]


@dataclass
class ToolDef:
    """How a tool touches the world decides what the runtime can guarantee:

    - read:     no side effects. May re-run after a crash.
    - write:    runs inside the transaction that records the step. Exactly once.
    - external: calls something outside Postgres. At least once, always with the
                same idempotency key, so the remote side can deduplicate.
    - agent:    delegates to a child agent run; the parent sleeps until it ends.
    """

    name: str
    description: str
    input: type[BaseModel]
    effect: Effect
    run: ToolRun | None = None
    #: Pause for human approval before running. A function decides per call.
    needs_approval: bool | Callable[[Any], bool] = False
    #: Results longer than this are truncated before the model sees them.
    max_output_chars: int | None = None
    #: For effect "agent": the agent to delegate to, and the tasks (one child run each) for a call.
    agent: str | None = None
    to_tasks: Callable[[Any], list[str]] | None = None


@dataclass
class AgentDef:
    name: str
    description: str
    #: provider:model, e.g. "groq:openai/gpt-oss-120b".
    model: str
    system: str
    tools: list[ToolDef]
    max_turns: int | None = None
    max_tokens: int | None = None
    max_output_tokens: int | None = None
    reasoning_effort: ReasoningEffort | None = None
