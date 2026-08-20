"""Provider registry: models are configuration, not code.

`models.toml` names endpoints; nothing in the harness imports a specific model.
Adding a model must never require an edit here.
"""

from __future__ import annotations

from .anthropic import AnthropicProvider
from .base import Completion, Message, Provider
from .ollama import OllamaProvider
from .openai_compat import OpenAICompatProvider

KINDS = {
    "openai": OpenAICompatProvider,
    "openrouter": OpenAICompatProvider,
    "vllm": OpenAICompatProvider,
    "llamacpp": OpenAICompatProvider,
    "lmstudio": OpenAICompatProvider,
    "codex": OpenAICompatProvider,
    "anthropic": AnthropicProvider,
    "ollama": OllamaProvider,
}


def build(name: str, spec: dict) -> Provider:
    """Instantiate one provider from its `models.toml` entry."""
    kind = spec.get("kind")
    if kind not in KINDS:
        raise ValueError(f"model {name!r}: unknown kind {kind!r} (known: {', '.join(sorted(KINDS))})")
    kwargs = {k: v for k, v in spec.items() if k != "kind"}
    kwargs.setdefault("model", name)
    return KINDS[kind](name=name, **kwargs)


__all__ = ["KINDS", "Completion", "Message", "Provider", "build"]
