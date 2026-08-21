"""Provider registry: models are configuration, not code.

`models.toml` names endpoints; nothing in the harness imports a specific model.
Adding a model must never require an edit here.
"""

from __future__ import annotations

from .anthropic import AnthropicProvider
from .base import (
    CHAT,
    EMBEDDING,
    RERANKING,
    ROLES,
    Completion,
    Embedder,
    Embedding,
    Message,
    Provider,
    Ranking,
    Reranker,
)
from .hf_local import HFEmbedder, HFReranker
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
    "hf-embedding": HFEmbedder,
    "hf-reranker": HFReranker,
}


def build(name: str, spec: dict) -> Provider:
    """Instantiate one provider from its `models.toml` entry."""
    kind = spec.get("kind")
    if kind not in KINDS:
        raise ValueError(f"model {name!r}: unknown kind {kind!r} (known: {', '.join(sorted(KINDS))})")
    kwargs = {k: v for k, v in spec.items() if k != "kind"}
    kwargs.setdefault("model", name)
    provider = KINDS[kind](name=name, **kwargs)
    # Discovery receives instantiated configured providers. Retain both the
    # discriminator and the complete resolved spec so applying placement later
    # never drops configured timeouts, context budgets, or HF prefixes.
    provider.kind = kind
    provider.spec = {"kind": kind, **kwargs}
    return provider


__all__ = [
    "CHAT", "EMBEDDING", "KINDS", "RERANKING", "ROLES",
    "Completion", "Embedder", "Embedding", "Message", "Provider", "Ranking",
    "Reranker", "build",
]
