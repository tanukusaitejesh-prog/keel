"""Model providers: resolving "provider:model" ids, and a scripted provider for tests."""
from __future__ import annotations

import asyncio
import inspect
import json
import math
import os
from typing import Any, Awaitable, Callable

from ..types import Message, ModelProvider, ModelRequest, ModelTurn, ToolCall, Usage
from .openai_compat import OpenAICompatibleProvider

ProviderResolver = Callable[[str], ModelProvider]

OPENAI_COMPATIBLE: dict[str, tuple[str | None, str]] = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
}


def env_providers(extra: dict[str, Callable[[str], ModelProvider]] | None = None) -> ProviderResolver:
    """Resolve "provider:model" ids from environment configuration."""
    extra = extra or {}
    cache: dict[str, ModelProvider] = {}

    def resolve(model_id: str) -> ModelProvider:
        hit = cache.get(model_id)
        if hit:
            return hit
        provider, _, model = model_id.partition(":")
        p: ModelProvider
        if provider in extra:
            p = extra[provider](model)
        elif provider in OPENAI_COMPATIBLE:
            base_url, key_env = OPENAI_COMPATIBLE[provider]
            api_key = os.environ.get(key_env)
            if not api_key:
                raise RuntimeError(f"{key_env} is not set (needed for {model_id})")
            p = OpenAICompatibleProvider(provider, model, api_key=api_key, base_url=base_url or "")
        else:
            raise RuntimeError(f'unknown model provider "{provider}" in "{model_id}"')
        cache[model_id] = p
        return p

    return resolve


PolicyOut = dict[str, Any]  # {"text": str, "calls": [{"name": str, "args": Any}]}
Policy = Callable[[list[Message], ModelRequest], "PolicyOut | Awaitable[PolicyOut]"]


class ScriptedProvider:
    """Deterministic provider for tests and offline demos: a policy function maps the
    conversation so far to the next turn."""

    provider = "scripted"

    def __init__(self, model: str, policy: Policy, latency_ms: int = 0):
        self.model = model
        self.policy = policy
        self.latency_ms = latency_ms

    async def complete(self, req: ModelRequest) -> ModelTurn:
        if self.latency_ms:
            await asyncio.sleep(self.latency_ms / 1000)
        out = self.policy(req.messages, req)
        if inspect.isawaitable(out):
            out = await out
        turn = sum(1 for m in req.messages if m.role == "assistant")
        calls = [ToolCall(id=f"call_{turn}_{i}", name=c["name"], args=c.get("args")) for i, c in enumerate(out.get("calls") or [])]
        tokens = math.ceil(len(json.dumps([m.to_json() for m in req.messages], separators=(",", ":"))) / 4)
        return ModelTurn(
            text=out.get("text") or "",
            tool_calls=calls,
            stop="tool_calls" if calls else "end",
            usage=Usage(tokens, 20),
            model=self.model,
            provider=self.provider,
        )


class conv:
    """Helpers for writing policies."""

    @staticmethod
    def tool_results(messages: list[Message]) -> list[Message]:
        return [m for m in messages if m.role == "tool"]

    @staticmethod
    def last_results(messages: list[Message]) -> list[Message]:
        out: list[Message] = []
        for m in reversed(messages):
            if m.role != "tool":
                break
            out.insert(0, m)
        return out

    @staticmethod
    def turns(messages: list[Message]) -> int:
        return sum(1 for m in messages if m.role == "assistant")


__all__ = ["env_providers", "ScriptedProvider", "OpenAICompatibleProvider", "conv", "Policy", "ProviderResolver"]
