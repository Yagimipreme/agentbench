"""Anthropic Messages API.

Separate from the OpenAI adapter because the wire format genuinely differs:
the system prompt is a top-level field rather than a message, and usage comes
back as input/output tokens on the response envelope.
"""

from __future__ import annotations

import os
import time

import httpx

from .base import Completion, Message

DEFAULT_VERSION = "2023-06-01"


class AnthropicProvider:
    roles = ("chat",)

    def __init__(
        self,
        name: str,
        model: str,
        base_url: str = "https://api.anthropic.com/v1",
        api_key_env: str = "ANTHROPIC_API_KEY",
        timeout: float = 120.0,
    ) -> None:
        self.name = name
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.timeout = timeout

    def complete(
        self,
        messages: list[Message],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        stop: list[str] | None = None,
    ) -> Completion:
        # Anthropic takes `system` out of band; everything else stays a turn.
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        turns = [m for m in messages if m["role"] != "system"]
        body: dict = {
            "model": self.model,
            "messages": turns,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if system:
            body["system"] = system
        if stop:
            body["stop_sequences"] = stop
        t0 = time.perf_counter()
        try:
            r = httpx.post(
                f"{self.base_url}/messages",
                json=body,
                headers={
                    "content-type": "application/json",
                    "x-api-key": os.getenv(self.api_key_env, ""),
                    "anthropic-version": DEFAULT_VERSION,
                },
                timeout=self.timeout,
            )
            elapsed = (time.perf_counter() - t0) * 1000
            r.raise_for_status()
            data = r.json()
        except Exception as e:  # noqa: BLE001
            return Completion(
                text="",
                model=self.model,
                latency_ms=(time.perf_counter() - t0) * 1000,
                error=f"{type(e).__name__}: {e}",
            )
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        usage = data.get("usage") or {}
        return Completion(
            text=text,
            model=data.get("model", self.model),
            latency_ms=elapsed,
            prompt_tokens=usage.get("input_tokens", 0),
            completion_tokens=usage.get("output_tokens", 0),
            usage_reported=bool(usage),
            raw=data,
        )
