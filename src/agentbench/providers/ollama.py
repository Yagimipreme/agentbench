"""Ollama's native `/api/chat`.

Ollama also serves an OpenAI-compatible port, so this adapter exists for one
reason: the native API reports `prompt_eval_duration` and `eval_duration`,
which separate prompt processing from generation. On a local model that split
is the difference between "the model is slow" and "the prompt is too long".
"""

from __future__ import annotations

import time

import httpx

from .base import Completion, Message


class OllamaProvider:
    def __init__(
        self,
        name: str,
        model: str,
        base_url: str = "http://localhost:11434",
        timeout: float = 300.0,
    ) -> None:
        self.name = name
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def complete(
        self,
        messages: list[Message],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        stop: list[str] | None = None,
    ) -> Completion:
        options: dict = {"temperature": temperature, "num_predict": max_tokens}
        if stop:
            options["stop"] = stop
        t0 = time.perf_counter()
        try:
            r = httpx.post(
                f"{self.base_url}/api/chat",
                json={"model": self.model, "messages": messages, "stream": False, "options": options},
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
        return Completion(
            text=(data.get("message") or {}).get("content", ""),
            model=data.get("model", self.model),
            latency_ms=elapsed,
            prompt_tokens=data.get("prompt_eval_count", 0),
            completion_tokens=data.get("eval_count", 0),
            usage_reported="eval_count" in data,
            raw={
                # Nanoseconds in Ollama's own units; kept raw so the report can
                # show prompt-vs-generation split without re-deriving it.
                "prompt_eval_duration_ns": data.get("prompt_eval_duration"),
                "eval_duration_ns": data.get("eval_duration"),
            },
        )
