"""The one interface every model speaks.

Deliberately smaller than any provider SDK. A benchmark needs exactly two
things from a model — the text it produced and what that cost in time and
tokens — and widening this interface is how a harness accidentally becomes
coupled to one vendor's feature set.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

Message = dict[str, str]  # {"role": "system"|"user"|"assistant", "content": ...}

# What a model can DO, independent of who serves it. A capability declares the
# role it needs and a backend declares the roles it offers, so the two are
# matched rather than assumed.
#
# This exists because "a model" is not one thing. An embedding model cannot
# answer a chat prompt, and pairing them produces either a crash or — worse, as
# this harness has already seen twice — a confident zero that looks like a
# measurement. Roles make the mismatch unrepresentable instead of runtime luck.
CHAT = "chat"            # generates text from messages
EMBEDDING = "embedding"  # maps text to a vector
RERANKING = "reranking"  # scores (query, document) pairs directly
ROLES = (CHAT, EMBEDDING, RERANKING)


@dataclass
class Completion:
    """One model response, with the cost of producing it.

    `latency_ms` is wall-clock at the call site, not a server-reported figure:
    the question this harness exists to answer is whether a small model is
    worth its round trip, and that includes transport and queueing.
    """

    text: str
    model: str
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    # Providers that do not report usage leave the counts at zero rather than
    # guessing; scoring treats 0 as "unknown" and omits it from cost roll-ups.
    usage_reported: bool = False
    error: str | None = None
    raw: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.error is None


@dataclass
class Embedding:
    """Vectors for a batch of texts, with the cost of producing them."""

    vectors: list[list[float]]
    model: str
    latency_ms: float
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


@dataclass
class Ranking:
    """Relevance scores for documents against one query, same order in."""

    scores: list[float]
    model: str
    latency_ms: float
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


@runtime_checkable
class Provider(Protocol):
    """A named endpoint that turns messages into a Completion."""

    name: str
    model: str
    roles: tuple[str, ...]
    # Usable prompt budget in tokens, when the provider knows it. The runner
    # compares reported prompt_tokens against it and flags a scored sample whose
    # prompt was silently clipped.
    num_ctx: int

    def complete(
        self,
        messages: list[Message],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        stop: list[str] | None = None,
    ) -> Completion: ...


@runtime_checkable
class Embedder(Protocol):
    """Maps text to vectors. Ranking by cosine similarity is the caller's job."""

    name: str
    model: str
    roles: tuple[str, ...]

    def embed(self, texts: list[str], *, is_query: bool = False) -> Embedding: ...


@runtime_checkable
class Reranker(Protocol):
    """Scores documents against a query directly.

    Distinct from Embedder because a cross-encoder sees the pair at once and is
    usually far more accurate per parameter — which is exactly the claim worth
    testing for code localization.
    """

    name: str
    model: str
    roles: tuple[str, ...]

    def rerank(self, query: str, documents: list[str]) -> Ranking: ...
