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
    roles = ("chat",)

    def __init__(
        self,
        name: str,
        model: str,
        base_url: str = "http://localhost:11434",
        timeout: float = 300.0,
        num_ctx: int = 8192,
        placement: str = "auto",
    ) -> None:
        self.name = name
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        # PINNED ON PURPOSE. With num_ctx unset, Ollama applies its own default
        # (4096) regardless of what the model supports, and silently discards
        # the overflow — so an oversized prompt still returns a confident answer
        # from a model that never saw most of it. An explicit value makes the
        # budget knowable, and prompt_tokens vs this number makes overflow
        # detectable. Raise it per model in models.toml if the model allows.
        self.num_ctx = num_ctx
        # CPU / GPU / hybrid, expressed as Ollama's num_gpu = layers offloaded.
        #   auto      - let Ollama decide (its default behaviour)
        #   cpu       - 0 layers on GPU
        #   gpu       - all layers (999 is the idiomatic "as many as fit")
        #   hybrid:N  - exactly N layers
        # ASKING IS NOT GETTING: with a CPU-only Ollama build, or a card too
        # small for the weights plus KV cache, "gpu" silently runs on the CPU
        # and still returns an answer. placement_observed() reports what
        # actually happened so a run cannot be mislabelled.
        self.placement = placement
        self.num_gpu = _num_gpu_for(placement)

    def placement_observed(self) -> dict:
        """What Ollama ACTUALLY did with this model, from /api/ps.

        `size_vram / size` is the fraction of the loaded model resident on the
        GPU. Zero means it ran on the CPU whatever was requested — the case this
        method exists to catch, because the request succeeds either way.
        """
        try:
            r = httpx.get(f"{self.base_url}/api/ps", timeout=3.0)
            r.raise_for_status()
            m = next((x for x in r.json().get("models", []) if x.get("name") == self.model), None)
        except Exception:  # noqa: BLE001
            return {}
        if not m:
            return {}
        total, vram = m.get("size") or 0, m.get("size_vram") or 0
        frac = (vram / total) if total else 0.0
        return {
            "placement_requested": self.placement,
            "vram_bytes": vram,
            "total_bytes": total,
            "gpu_fraction": round(frac, 3),
            "placement_observed": "gpu" if frac > 0.99 else ("cpu" if frac == 0 else "hybrid"),
        }

    def complete(
        self,
        messages: list[Message],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        stop: list[str] | None = None,
    ) -> Completion:
        options: dict = {
            "temperature": temperature,
            "num_predict": max_tokens,
            "num_ctx": self.num_ctx,
        }
        if self.num_gpu is not None:
            options["num_gpu"] = self.num_gpu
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
                "num_ctx": self.num_ctx,
                "placement_requested": self.placement,
            },
        )


def _num_gpu_for(placement: str) -> int | None:
    p = (placement or "auto").strip().lower()
    if p == "auto":
        return None
    if p == "cpu":
        return 0
    if p == "gpu":
        return 999
    if p.startswith("hybrid:"):
        n = p.removeprefix("hybrid:")
        if not n.isdecimal():
            raise ValueError(f"unknown placement {placement!r} (auto|cpu|gpu|hybrid:N)")
        return int(n)
    raise ValueError(f"unknown placement {placement!r} (auto|cpu|gpu|hybrid:N)")


PLACEMENTS = ("auto", "cpu", "gpu", "hybrid:8", "hybrid:16", "hybrid:24")
