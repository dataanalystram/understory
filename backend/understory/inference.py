"""Inference adapter: Nebius Token Factory (OpenAI-compatible) or recorded fixtures.

Live:    NEBIUS_API_KEY set (UNDERSTORY_MODE=live is the default then). Calls
         POST {NEBIUS_BASE_URL}/chat/completions with model nvidia/Nemotron-3.5-Super-VL.
Fixture: no key. Returns recorded/synthesised responses in the same shape, so the whole
         pipeline, UI and tests run without spending anything. Fixture output is always
         labelled mode="fixture" in the ledger, the API and the dossier.
No other provider is wired in on purpose.
"""
from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

from .config import Settings


@dataclass
class ChatResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int = 0
    latency_ms: int = 0
    request_id: str | None = None
    mode: str = "live"
    tool_calls: list[dict] = field(default_factory=list)
    reasoning: str | None = None


class InferenceError(RuntimeError):
    pass


class NebiusClient:
    mode = "live"

    def __init__(self, settings: Settings, transport: httpx.BaseTransport | None = None):
        if not settings.api_key:
            raise InferenceError("NEBIUS_API_KEY is not set")
        self.s = settings
        self.send_sampling = os.environ.get("SEND_SAMPLING", "0") == "1"
        self._http = httpx.Client(
            base_url=settings.base_url.rstrip("/") + "/",
            headers={"Authorization": f"Bearer {settings.api_key}", "Content-Type": "application/json"},
            timeout=httpx.Timeout(180.0, connect=15.0),
            transport=transport,
        )

    def chat(self, messages: list[dict], *, response_format: dict | None = None, tools: list[dict] | None = None,
             max_tokens: int = 16384, temperature: float | None = None, seed: int | None = None,
             fixture: dict | None = None) -> ChatResult:
        """One chat completion.

        Follows the Token Factory cookbook (apps/splitter-lite/src/server/ai/nebius.ts): no sampling fields are
        sent for nvidia/Nemotron-3.5-Super-VL (reasoning is on by default and comes back in reasoning_content);
        strict json_schema first, json_object as the fallback when the server answers 400 to the schema.
        temperature/seed are only sent when SEND_SAMPLING=1.
        """
        body: dict[str, Any] = {"model": self.s.model, "messages": messages, "max_tokens": max_tokens}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        if self.send_sampling and temperature is not None:
            body["temperature"] = temperature
        if self.send_sampling and seed is not None:
            body["seed"] = seed
        formats: list[dict | None] = [response_format]
        if response_format and response_format.get("type") == "json_schema":
            rf = {"type": "json_schema", "json_schema": {**response_format["json_schema"], "strict": True}}
            formats = [rf, {"type": "json_object"}]
        t0 = time.monotonic()
        last = None
        for fmt in formats:
            if fmt:
                body["response_format"] = fmt
            else:
                body.pop("response_format", None)
            for attempt in range(3):
                try:
                    r = self._http.post("chat/completions", json=body)
                except httpx.HTTPError as e:
                    last = f"network error: {type(e).__name__}"
                    time.sleep(1.5 * (attempt + 1))
                    continue
                if r.status_code in (429, 500, 502, 503, 504):
                    last = f"HTTP {r.status_code}"
                    try:
                        wait = min(float(r.headers.get("retry-after", 2 * (attempt + 1))), 30.0)
                    except ValueError:
                        wait = 2.0 * (attempt + 1)
                    time.sleep(wait)
                    continue
                if r.status_code == 400 and fmt is not formats[-1]:
                    last = "HTTP 400 on json_schema; falling back to json_object"
                    break
                if r.status_code >= 400:
                    raise InferenceError(f"Token Factory HTTP {r.status_code}: {r.text[:300]}")
                data = r.json()
                ch = data["choices"][0]["message"]
                u = data.get("usage") or {}
                cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
                return ChatResult(
                    text=ch.get("content") or "",
                    prompt_tokens=int(u.get("prompt_tokens", 0)),
                    completion_tokens=int(u.get("completion_tokens", 0)),
                    cached_tokens=int(cached),
                    latency_ms=int((time.monotonic() - t0) * 1000),
                    request_id=data.get("id"),
                    mode="live",
                    tool_calls=ch.get("tool_calls") or [],
                    reasoning=ch.get("reasoning_content") or ch.get("reasoning"),
                )
        raise InferenceError(f"Token Factory unavailable after retries ({last})")


class FixtureClient:
    """Same interface; answers from recorded fixtures or the deterministic synthesiser."""

    mode = "fixture"

    def __init__(self, settings: Settings, synthesise: Callable[[dict], dict]):
        self.s = settings
        self._synth = synthesise
        self.recorded_dir = settings.data_dir / "recorded"

    def chat(self, messages: list[dict], *, response_format: dict | None = None, tools: list[dict] | None = None,
             max_tokens: int = 16384, temperature: float | None = None, seed: int | None = None,
             fixture: dict | None = None) -> ChatResult:
        if fixture is None:
            raise InferenceError("fixture mode needs fixture context")
        out = self._synth(fixture)
        u = out["usage"]
        return ChatResult(
            text=json.dumps(out["content"]) if not isinstance(out["content"], str) else out["content"],
            prompt_tokens=u["prompt_tokens"], completion_tokens=u["completion_tokens"],
            cached_tokens=u.get("cached_tokens", 0), latency_ms=u.get("latency_ms", 0),
            request_id=out.get("request_id"), mode="fixture",
        )


def get_client(settings: Settings, synthesise: Callable[[dict], dict]):
    if settings.live:
        return NebiusClient(settings)
    return FixtureClient(settings, synthesise)
