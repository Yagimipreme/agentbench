"""What can this model actually do? Decided by behaviour, never by trust.

THE PROBLEM. A user downloads whatever they like and cannot be expected to know
the taxonomy — nor should they have to. Pairing an encoder with a chat
capability must not be possible, and we cannot maintain a registry of every
model on the Hub.

WHY METADATA IS NOT ENOUGH. Ollama does declare `capabilities` and that is
authoritative, so it is used directly. Hugging Face's `architectures` is NOT:
measured on this machine, both `Qwen/Qwen3-Embedding-0.6B` and
`Qwen/Qwen3-Reranker-0.6B` declare `Qwen3ForCausalLM`, because they are built on
a causal backbone. Believing that string would classify two encoders as chat
models and produce exactly the broken benchmark this module exists to prevent.
The model name is a hint for probe ORDER only; it never decides.

SO: ask the backend when it knows, otherwise run a small behavioural probe and
let the model's own output decide. A role is granted only when the model
demonstrates it. Nothing is scored on an unverified pairing.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import httpx

CACHE = Path.home() / ".cache" / "agentbench" / "probes.json"
PROBE_SCHEMA_VERSION = 1

# A probe pair with an obvious answer. If "a cat sleeping on a rug" is not
# closer to "a feline resting on a carpet" than to "quantum chromodynamics",
# the model is not embedding meaning, whatever it claims to be.
_ANCHOR = "a cat sleeping on a rug"
_NEAR = "a feline resting on a carpet"
_FAR = "quantum chromodynamics lattice gauge theory"


@dataclass
class Probe:
    model: str
    backend: str
    roles: list[str] = field(default_factory=list)
    evidence: dict = field(default_factory=dict)
    error: str | None = None

    @property
    def usable(self) -> bool:
        return bool(self.roles)


def _cache_load() -> dict:
    try:
        return json.loads(CACHE.read_text())
    except Exception:  # noqa: BLE001
        return {}


def _cache_save(d: dict) -> None:
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(d, indent=2))


def probe_ollama(model: str, base_url: str) -> Probe:
    """Ollama publishes what a model supports; take it at its word.

    `capabilities` comes from the model's own manifest, so it is not a guess.
    An embedding model reports ["embedding"] and no "completion".
    """
    p = Probe(model=model, backend="ollama")
    try:
        r = httpx.post(f"{base_url}/api/show", json={"model": model}, timeout=15.0)
        r.raise_for_status()
        caps = r.json().get("capabilities") or []
    except Exception as e:  # noqa: BLE001
        p.error = f"{type(e).__name__}: {e}"
        return p
    p.evidence["declared"] = caps
    if "completion" in caps:
        p.roles.append("chat")
    if "embedding" in caps:
        p.roles.append("embedding")
    if not p.roles:
        p.error = f"declares {caps or 'nothing'} — no role this harness can use"
    return p


def probe_chat_endpoint(provider) -> Probe:
    """Does it answer a trivial prompt with text? That is the whole test."""
    p = Probe(model=getattr(provider, "model", "?"), backend=type(provider).__name__)
    t0 = time.perf_counter()
    c = provider.complete([{"role": "user", "content": "Reply with the single word: ok"}],
                          max_tokens=8)
    p.evidence["latency_ms"] = round((time.perf_counter() - t0) * 1000)
    if not c.ok:
        p.error = c.error
        return p
    if (c.text or "").strip():
        p.roles.append("chat")
        p.evidence["reply"] = c.text.strip()[:60]
    else:
        p.error = "answered a chat prompt with nothing"
    return p


def probe_embedder(embedder) -> Probe:
    """Grant `embedding` only if the vectors separate meaning.

    Three texts, one obvious ordering. A model that returns vectors but places
    the unrelated text closer fails — vectors alone are not embeddings.
    """
    p = Probe(model=getattr(embedder, "model", "?"), backend=type(embedder).__name__)
    query_out = embedder.embed([_ANCHOR], is_query=True)
    docs_out = embedder.embed([_NEAR, _FAR])
    if not query_out.ok or not docs_out.ok:
        p.error = query_out.error or docs_out.error
        return p
    v = query_out.vectors + docs_out.vectors
    if len(v) != 3 or not v[0]:
        p.error = "returned no usable vectors"
        return p
    if any(len(vector) != len(v[0]) for vector in v):
        p.error = "returned inconsistent vector dimensions"
        return p
    dot = lambda a, b: sum(x * y for x, y in zip(a, b, strict=True))
    near, far = dot(v[0], v[1]), dot(v[0], v[2])
    p.evidence.update({"dim": len(v[0]), "sim_near": round(near, 4),
                       "sim_far": round(far, 4),
                       "latency_ms": round(query_out.latency_ms + docs_out.latency_ms)})
    if near > far:
        p.roles.append("embedding")
    else:
        p.error = (f"related text scored {near:.3f} vs unrelated {far:.3f} — "
                   "not separating meaning")
    return p


def probe_provider(provider) -> Probe:
    """Probe a configured provider through the interface it actually exposes."""
    if hasattr(provider, "embed"):
        return probe_embedder(provider)
    if hasattr(provider, "rerank"):
        return probe_reranker(provider)
    return probe_chat_endpoint(provider)


def probe_reranker(reranker) -> Probe:
    """Same idea, cross-encoder shaped: the relevant document must win."""
    p = Probe(model=getattr(reranker, "model", "?"), backend=type(reranker).__name__)
    out = reranker.rerank(_ANCHOR, [_FAR, _NEAR])
    if not out.ok:
        p.error = out.error
        return p
    if len(out.scores) != 2:
        p.error = f"scored {len(out.scores)} of 2 documents"
        return p
    far_s, near_s = out.scores
    p.evidence.update({"score_near": round(near_s, 4), "score_far": round(far_s, 4),
                       "latency_ms": round(out.latency_ms)})
    if near_s > far_s:
        p.roles.append("reranking")
    else:
        p.error = (f"ranked the unrelated document higher ({far_s:.3f} vs "
                   f"{near_s:.3f}) — not a working reranker")
    return p


def _cache_key(detected, placement: str = "auto") -> str:
    """Identify the probe algorithm, model/revision, placement, and behavior settings."""
    revision = getattr(detected, "revision", "")
    spec = json.dumps(getattr(detected, "spec", {}), sort_keys=True, default=str)
    spec_hash = hashlib.sha256(spec.encode()).hexdigest()[:12]
    return ":".join((
        f"v{PROBE_SCHEMA_VERSION}", detected.kind, detected.model,
        getattr(detected, "base_url", ""), revision, placement, spec_hash,
    ))


def probe(detected, *, use_cache: bool = True, placement: str = "auto") -> Probe:
    """Resolve one detected model's roles, caching the verdict.

    Cached because a probe costs a model load. The key includes the probe schema
    and local snapshot revision, so an updated model or changed probe reruns.
    """
    key = _cache_key(detected, placement)
    cache = _cache_load() if use_cache else {}
    if key in cache:
        return Probe(**cache[key])

    if detected.kind == "ollama":
        p = probe_ollama(detected.model, detected.base_url)
    elif detected.kind in ("hf-embedding",):
        p = probe_embedder(detected.provider(placement))
    elif detected.kind in ("hf-reranker",):
        p = probe_reranker(detected.provider(placement))
    else:
        p = probe_chat_endpoint(detected.provider(placement))

    p.evidence["placement"] = placement
    # A transient loader/placement failure says nothing about a model's role;
    # caching it would hide a later successful CPU or recovered-GPU probe.
    # A configured HF model on a moving revision must re-demonstrate its role;
    # only a pinned revision identifies immutable weights. Cache discovery has
    # the active local snapshot revision, so its verdict remains reusable.
    pinned_hf = not (
        detected.source == "configured" and detected.kind.startswith("hf-")
        and not getattr(detected, "revision", "")
    )
    if p.usable and pinned_hf:
        cache[key] = asdict(p)
        _cache_save(cache)
    return p


def resolve_hf(detected, *, use_cache: bool = True, placement: str = "auto"):
    """Return the HF backend that demonstrated a role, not merely its name hint.

    Cache discovery intentionally picks a cheap first guess from the repo name.
    If that guess cannot load the model, try the other local ranking backend and
    hand the successful `Detected` back to the TUI so its later run builds the
    same provider that passed the behavioural probe.
    """
    if not detected.kind.startswith("hf-"):
        return detected, probe(detected, use_cache=use_cache, placement=placement)
    alternate = "hf-reranker" if detected.kind == "hf-embedding" else "hf-embedding"
    first = probe(detected, use_cache=use_cache, placement=placement)
    if first.usable:
        return detected, first
    fallback = detected.as_kind(alternate)
    second = probe(fallback, use_cache=use_cache, placement=placement)
    return (fallback, second) if second.usable else (detected, first)


def roles_for(capability, probes: dict[str, Probe]) -> list[str]:
    """Model names that can serve this capability, given probe results."""
    want = set(getattr(capability, "model_roles", ()) or ())
    return sorted(n for n, p in probes.items() if want & set(p.roles))
