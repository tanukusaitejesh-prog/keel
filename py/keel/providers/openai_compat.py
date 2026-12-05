"""Any OpenAI-compatible chat completions endpoint (Groq, OpenAI, vLLM, Ollama...).

There are no client-side retries: the runtime parks the run in Postgres instead, so a worker
never sits blocked on a backoff.
"""
from __future__ import annotations

import json
import math
import re
from typing import Any, Mapping

import httpx

from ..types import Message, ModelRequest, ModelTurn, RateLimited, StopReason, ToolCall, TransientModelError, Usage


class ProviderError(Exception):
    """A non-retryable provider error (bad request, auth, unknown model...)."""

    def __init__(self, status: int, message: str):
        super().__init__(f"{status} {message}")
        self.status = status


class OpenAICompatibleProvider:
    def __init__(self, provider: str, model: str, *, api_key: str, base_url: str, timeout_s: float = 120.0,
                 transport: httpx.AsyncBaseTransport | None = None):
        self.provider = provider
        self.model = model
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        self._timeout = timeout_s
        self._transport = transport
        self._client: httpx.AsyncClient | None = None

    def _http(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=self._timeout, transport=self._transport)
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()

    async def complete(self, req: ModelRequest) -> ModelTurn:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": req.system}, *(to_openai(m) for m in req.messages)],
            "max_completion_tokens": req.max_output_tokens,
        }
        if req.tools:
            body["tools"] = [{"type": "function", "function": t.to_json()} for t in req.tools]
            body["tool_choice"] = "auto"
        if req.reasoning_effort:
            body["reasoning_effort"] = req.reasoning_effort
        try:
            res = await self._http().post(self._url, headers=self._headers, json=body)
        except (httpx.TransportError, httpx.TimeoutException) as err:  # connection errors and timeouts
            raise TransientModelError(f"connection error: {err!r}") from err
        if res.status_code >= 400:
            raise classify(res)
        data = res.json()
        choices = data.get("choices") or []
        if not choices:
            raise TransientModelError("provider returned no choices")
        choice = choices[0]
        msg = choice.get("message") or {}
        calls = [
            ToolCall(id=c["id"], name=c["function"]["name"], args=parse_args(c["function"].get("arguments") or ""))
            for c in msg.get("tool_calls") or []
            if c.get("type", "function") == "function"
        ]
        finish = choice.get("finish_reason")
        stop: StopReason = (
            "tool_calls"
            if finish == "tool_calls" or calls
            else "end"
            if finish == "stop"
            else "length"
            if finish == "length"
            else "refusal"
            if finish == "content_filter"
            else "other"
        )
        usage = data.get("usage") or {}
        return ModelTurn(
            text=msg.get("content") or "",
            tool_calls=calls,
            stop=stop,
            usage=Usage(int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)),
            model=data.get("model") or self.model,
            provider=self.provider,
        )


def to_openai(m: Message) -> dict[str, Any]:
    if m.role == "user":
        return {"role": "user", "content": m.content}
    if m.role == "tool":
        return {"role": "tool", "tool_call_id": m.call_id, "content": m.content}
    out: dict[str, Any] = {"role": "assistant", "content": m.content or None}
    if m.tool_calls:
        out["tool_calls"] = [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.args if c.args is not None else {}, separators=(",", ":"))}}
            for c in m.tool_calls
        ]
    return out


def parse_args(raw: str) -> Any:
    if not raw or not raw.strip():
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"__invalid_json": raw[:500]}


def classify(res: httpx.Response) -> Exception:
    try:
        payload = res.json()
    except ValueError:
        payload = None
    err = (payload or {}).get("error") if isinstance(payload, dict) else None
    message = (err or {}).get("message") if isinstance(err, dict) else None
    message = message or res.text[:500]
    if res.status_code == 429:
        return RateLimited(retry_after_ms(res.headers) or 20_000, f"429 {message}")
    if res.status_code >= 500:
        return TransientModelError(f"{res.status_code} {message}")
    if res.status_code == 400:
        # Groq rejects a turn when the model emits a malformed tool call; resampling usually fixes it.
        code = err.get("code") if isinstance(err, dict) else None
        if code == "tool_use_failed" or re.search(r"tool call validation failed|failed to call a function", message, re.I):
            return TransientModelError(f"model produced an invalid tool call: 400 {message}")
    return ProviderError(res.status_code, message)


_RESET = re.compile(r"^(?:(\d+)h)?(?:(\d+)m(?!s))?(?:([\d.]+)s)?(?:([\d.]+)ms)?$")


def retry_after_ms(headers: Mapping[str, str]) -> int | None:
    ra = headers.get("retry-after")
    if ra:
        try:
            return math.ceil(float(ra) * 1000)
        except ValueError:
            pass
    # Groq also reports when the token window resets, e.g. "7.66s" or "1m26.4s".
    reset = headers.get("x-ratelimit-reset-tokens") or headers.get("x-ratelimit-reset-requests")
    if reset:
        m = _RESET.match(reset)
        if m:
            h, mi, s, ms = (float(g) if g else 0.0 for g in m.groups())
            return math.ceil(((h * 60 + mi) * 60 + s) * 1000 + ms)
    return None
