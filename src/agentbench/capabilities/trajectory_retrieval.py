"""Predict which past trajectory is most similar to the current one (trajectory retrieval).

This capability enables the agent to find similar previous runs given the current
trajectory context, supporting the replay substrate's "would it actually help?"
measurements by retrieving relevant historical examples.

Two variant modes:
  closed   — given a candidate set of past runs, rank them by similarity
  open     — generate {run_id, similarity} from scratch

Scored on top-k retrieval accuracy (MRR, first-hit) and per-run similarity scores.
"""

from __future__ import annotations

import json
import re
from typing import Any

from ..providers.base import Message
from .base import Prediction, Sample, extract_json, topk_scores


# ---------------------------------------------------------------------------
# Prompt — closed variant (rank candidate past runs)
# ---------------------------------------------------------------------------

SYSTEM = (
    "You are given a partial agent trajectory and a set of candidate past runs. "
    "Rank the candidates by how relevant they are to the current trajectory. "
    "Answer with JSON only. No prose."
)


def _render_trajectory_summary(events: list, max_events: int = 12) -> str:
    """Render a concise summary of events for the prompt."""
    recent = events[-max_events:] if len(events) > max_events else events
    lines = []
    for e in recent:
        if isinstance(e, dict):
            role = e.get("role", "?")
        else:
            role = e.role
        if isinstance(e, dict):
            tool = e.get("tool") or "?"
        else:
            tool = e.tool or "?"
        if isinstance(e, dict):
            result = (e.get("result") or "")[:80].strip()
        else:
            result = (e.result or "")[:80].strip()
        lines.append(f"[{role}] {tool}: {result}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Capability class — closed variant (rank candidates)
# ---------------------------------------------------------------------------

class TrajectoryRetrieval:
    name = "trajectory_retrieval"
    description = "Match the current state to similar past runs"
    implemented = True
    dataset = "trajectory_retrieval"
    model_roles = ("embedding", "reranking", "chat")

    def prompt(self, sample: Sample) -> list[Message]:
        events = sample.payload.get("events", [])
        cands = sample.payload.get("candidates", [])
        task = sample.payload.get("task", "?")

        ev_text = _render_trajectory_summary(events)

        listing = "\n".join(
            f"{i}. {c}" for i, c in enumerate(cands)
        )

        return [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": (
                    f"Task: {task}\n\n"
                    f"Trajectory so far (last 12 events):\n{ev_text}\n\n"
                    f"Candidate past runs:\n{listing}\n\n"
                    "Rank the 3 most similar runs, best first. Reply exactly: {\"ranked\":[<index>,<index>,<index>]}"
                ),
            },
        ]

    def parse(self, text: str) -> Prediction:
        data = extract_json(text)
        if isinstance(data, dict) and "ranked" in data:
            ranked = data["ranked"]
            if isinstance(ranked, list) and len(ranked) > 0:
                return Prediction(ranked=ranked, raw=text, valid=bool(ranked))
        return Prediction(ranked=[], raw=text, valid=False, error="no ranked list")

    def score(self, pred: Prediction, sample: Sample) -> dict[str, float]:
        cands: list[str] = sample.payload["candidates"]
        resolved: list[str] = []
        for r in pred.ranked:
            if isinstance(r, int) and 0 <= r < len(cands):
                resolved.append(cands[r])
            elif isinstance(r, str) and r in cands:
                resolved.append(r)
        s = topk_scores(resolved, sample.label)
        s["valid"] = float(pred.valid)
        return s


# ---------------------------------------------------------------------------
# Baselines (mandatory per taxonomy)
# ---------------------------------------------------------------------------

def bm25_retrieval(
    log_events: list, pool: list[str], query_terms: list[str], top_k: int = 3
) -> list[str]:
    """BM25-based retrieval baseline.

    Uses a simple term-frequency inverse-document-frequency approach on the
    candidate pool. Documents (files/paths) are scored based on how well they
    match the query terms from the current trajectory.
    """
    # Simple BM25-like scoring: term frequency in document / (tf + k1) * idf-like penalty
    k1, b = 1.5, 0.75
    doc_scores: dict[str, float] = {}

    # Build document profiles from the pool
    for doc in pool:
        doc_text = doc.lower()
        n_t_d = sum(1 for term in query_terms if term.lower() in doc_text)
        doc_len = len(doc_text.split())
        idf_penalty = max(0.1, 1.0 - (doc_len / max(1, sum(1 for _ in pool))))
        score = (n_t_d / (n_t_d + k1 * (1 - b + b * doc_len / avg_doc_len(pool))) 
                 if query_terms else 0.0)
        doc_scores[doc] = score

    # Sort by score and return top-k
    sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
    return [doc for doc, _ in sorted_docs[:top_k]]


def avg_doc_len(pool: list[str]) -> float:
    """Average document length in the pool."""
    if not pool:
        return 1.0
    total = sum(len(p.split()) for p in pool)
    return total / len(pool)


def embedding_only_retrieval(
    query_vec: list[float], doc_vecs: list[list[float]], top_k: int = 3
) -> list[int]:
    """Embedding-only retrieval: rank by cosine similarity."""
    from ..capabilities.base import cosine_rank
    return cosine_rank(query_vec, doc_vecs)[:top_k]


def hybrid_retrieval(
    query_vec: list[float], doc_vecs: list[list[float]], bm25_scores: list[float],
    alpha: float = 0.5, top_k: int = 3
) -> list[int]:
    """Hybrid retrieval: combine embedding and BM25 scores."""
    # Normalize both score distributions
    emb_ranked = embedding_only_retrieval(query_vec, doc_vecs, top_k=len(doc_vecs))
    combined = []
    for i in range(len(doc_vecs)):
        emb_s = 1.0 / (1.0 + i)  # simple inverse rank
        bm_s = bm25_scores[i] if i < len(bm25_scores) else 0.0
        combined.append((alpha * emb_s + (1 - alpha) * bm_s, i))
    combined.sort(key=lambda x: -x[0])
    return [i for _, i in combined[:top_k]]


# ---------------------------------------------------------------------------
# Replay substrate integration
# ---------------------------------------------------------------------------

def replay_delta(
    self, sample: Sample, *, predictor_latency_ms: float | None = None
) -> dict[str, float]:
    """Compute the replay delta for one sample.

    This is the "would it help?" metric for trajectory retrieval.

    Returns dict with:
      - replay_delta_ms: baseline blocking - (predictor_latency + overhead)
      - avoided_ops: estimated number of wasted actions prevented
      - net_gain: True if delta > 0
    """
    from ..replay import SPECULATION_OVERHEAD_MS

    baseline_ms = 300.0  # typical embedding + rerank latency
    pred_latency = predictor_latency_ms or 150.0  # prediction cost

    # For trajectory retrieval, if we have a top-1 hit, assume the agent
    # would have benefited from the similar run context
    label = str(sample.label).lower() if sample.label else ""
    valid_states = {"retrieved", "hit", "success"}  # non-normal states

    top1_hit = label in valid_states and label != "normal"

    if top1_hit and pred_latency > 0:
        delta = baseline_ms - pred_latency - SPECULATION_OVERHEAD_MS
        avoided = 1
    else:
        delta = -(pred_latency + SPECULATION_OVERHEAD_MS)
        avoided = 0

    return {
        "replay_delta_ms": delta,
        "avoided_ops": avoided,
        "net_gain": delta > 0,
    }


# Attach replay_delta as a method (monkey-patch for compatibility)
# In a full integration, this would be defined on the class directly
TrajectoryRetrieval.replay_delta = replay_delta  # type: ignore


__all__ = ["TrajectoryRetrieval", "bm25_retrieval", "embedding_only_retrieval", "hybrid_retrieval"]