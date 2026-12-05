"""Defining tools and agents, JSON Schemas for tool inputs, and the agent registry."""
from __future__ import annotations

import re
from typing import Annotated, Any, Callable

from pydantic import BaseModel, ConfigDict, Field, create_model


from .types import AgentDef, ToolDef, ToolRun, ToolSpec

_NAME = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


class ToolInput(BaseModel):
    """Base class for tool inputs. Strict, like the TS runtime's zod schemas: "10" is not an int."""

    model_config = ConfigDict(strict=True)


def define_tool(
    *,
    name: str,
    description: str,
    input: type[BaseModel],
    effect: str,
    run: ToolRun | None = None,
    needs_approval: bool | Callable[[Any], bool] = False,
    max_output_chars: int | None = None,
    agent: str | None = None,
    to_tasks: Callable[[Any], list[str]] | None = None,
) -> ToolDef:
    if effect not in ("read", "write", "external", "agent"):
        raise ValueError(f"tool {name}: unknown effect {effect!r}")
    if effect == "agent":
        if not agent:
            raise ValueError(f'tool {name}: effect "agent" needs an agent name')
    elif run is None:
        raise ValueError(f"tool {name}: missing run()")
    if not _NAME.match(name):
        raise ValueError(f'tool name "{name}" is not a valid function name')
    return ToolDef(
        name=name,
        description=description,
        input=input,
        effect=effect,  # type: ignore[arg-type]
        run=run,
        needs_approval=needs_approval,
        max_output_chars=max_output_chars,
        agent=agent,
        to_tasks=to_tasks,
    )


def agent_tool(*, name: str, description: str, agent: str, max_tasks: int = 5) -> ToolDef:
    """Expose another agent as a tool. One call takes a list of tasks and fans them out as
    parallel, durable child runs, so fan-out does not depend on the model emitting several
    tool calls in one turn (gpt-oss on Groq emits one)."""
    Task = Annotated[str, Field(min_length=1, max_length=2000)]
    model = create_model(  # type: ignore[call-overload]
        f"{name}_input",
        __base__=ToolInput,
        tasks=(
            Annotated[
                list[Task],  # type: ignore[valid-type]
                Field(
                    min_length=1,
                    max_length=max_tasks,
                    description="Independent, self-contained tasks. Each runs as its own sub-agent, all in parallel.",
                ),
            ],
            ...,
        ),
    )
    return define_tool(name=name, description=description, effect="agent", agent=agent, input=model, to_tasks=lambda i: list(i.tasks))


def define_agent(
    *,
    name: str,
    description: str,
    model: str,
    system: str,
    tools: list[ToolDef],
    max_turns: int | None = None,
    max_tokens: int | None = None,
    max_output_tokens: int | None = None,
    reasoning_effort: str | None = None,
) -> AgentDef:
    seen: set[str] = set()
    for t in tools:
        if t.name in seen:
            raise ValueError(f"agent {name}: duplicate tool {t.name}")
        seen.add(t.name)
    if ":" not in model:
        raise ValueError(f'agent {name}: model must be "provider:model"')
    return AgentDef(
        name=name,
        description=description,
        model=model,
        system=system,
        tools=tools,
        max_turns=max_turns,
        max_tokens=max_tokens,
        max_output_tokens=max_output_tokens,
        reasoning_effort=reasoning_effort,  # type: ignore[arg-type]
    )


def _strip_titles(node: Any) -> Any:
    if isinstance(node, dict):
        return {k: _strip_titles(v) for k, v in node.items() if k != "title" or not isinstance(v, str)}
    if isinstance(node, list):
        return [_strip_titles(v) for v in node]
    return node


def tool_spec(t: ToolDef) -> ToolSpec:
    schema = _strip_titles(t.input.model_json_schema())
    schema.setdefault("properties", {})
    return ToolSpec(name=t.name, description=t.description, parameters=schema)


class AgentRegistry:
    def __init__(self, agents: list[AgentDef] | None = None):
        self._agents: dict[str, AgentDef] = {}
        for a in agents or []:
            self.add(a)

    def add(self, a: AgentDef) -> "AgentRegistry":
        if a.name in self._agents:
            raise ValueError(f"duplicate agent {a.name}")
        self._agents[a.name] = a
        return self

    def get(self, name: str) -> AgentDef:
        try:
            return self._agents[name]
        except KeyError:
            raise KeyError(f'unknown agent "{name}"') from None

    def has(self, name: str) -> bool:
        return name in self._agents

    def list(self) -> list[AgentDef]:
        return list(self._agents.values())
