"""OpenAI-shaped `/v1/chat/completions` — which is most of the world.

One adapter covers OpenRouter, vLLM, llama.cpp's server, LM Studio, Ollama's
compat port, and any local Codex-style gateway. They differ only in base_url,
auth header and model id, so they are configuration, not code.
"""

from __future__ import annotations

import os
import time

import httpx

from .base import Completion, Message


class OpenAICompatProvider:
    roles = ("chat",)

    def __init__(
        self,
        name: str,
        model: str,
        base_url: str,
        api_key_env: str | None = None,
        timeout: float = 120.0,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.name = name
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.timeout = timeout
        self.extra_headers = extra_headers or {}

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json", **self.extra_headers}
        # A missing key is not fatal: local servers accept anything, and failing
        # here would make one unset variable break an otherwise-runnable sweep.
        if self.api_key_env and (key := os.getenv(self.api_key_env)):
            h["Authorization"] = f"Bearer {key}"
        return h

    def complete(
        self,
        messages: list[Message],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        stop: list[str] | None = None,
    ) -> Completion:
        body: dict = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if stop:
            body["stop"] = stop
        t0 = time.perf_counter()
        try:
            r = httpx.post(
                f"{self.base_url}/chat/completions",
                json=body,
                headers=self._headers(),
                timeout=self.timeout,
            )
            elapsed = (time.perf_counter() - t0) * 1000
            r.raise_for_status()
            data = r.json()
        except Exception as e:  # noqa: BLE001 - a dead endpoint is a datapoint, not a crash
            return Completion(
                text="",
                model=self.model,
                latency_ms=(time.perf_counter() - t0) * 1000,
                error=f"{type(e).__name__}: {e}",
            )
        usage = data.get("usage") or {}
        return Completion(
            text=(data["choices"][0]["message"].get("content") or ""),
            model=data.get("model", self.model),
            latency_ms=elapsed,
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            usage_reported=bool(usage),
            raw=data,
        )
