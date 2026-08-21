"""Drive the matrix: models x capabilities x samples."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from .capabilities import Capability, Prediction, Sample
from .capabilities.base import cosine_rank
from .providers import Provider
from .scoring import aggregate
from .replay import replay_dataset, compute_summary, ReplayResult


def run_capability(
    provider: Provider,
    cap: Capability,
    samples: list[Sample],
    *,
    max_tokens: int = 256,
    on_progress: Callable[[int, int, dict], None] | None = None,
) -> dict:
    """Score one model on one capability. Never raises on a model failure.

    A provider that errors is recorded as an error row rather than aborting the
    sweep: a dead endpoint partway through a matrix should cost you that cell,
    not the run.
    """
    rows = []
    budget = getattr(provider, "num_ctx", 0)
    roles = set(getattr(provider, "roles", ("chat",)))
    for i, s in enumerate(samples, 1):
        messages = cap.prompt(s)
        prompt_chars = sum(len(m["content"]) for m in messages)
        if "embedding" in roles or "reranking" in roles:
            query_and_documents = getattr(cap, "query_and_documents", None)
            if not query_and_documents:
                pred = Prediction([], valid=False, error=f"{cap.name} has no ranking input")
                latency_ms, prompt_tokens, completion_tokens, error = 0.0, 0, 0, pred.error
            else:
                query, documents = query_and_documents(s)
                try:
                    if "embedding" in roles:
                        query_out = provider.embed([query], is_query=True)
                        docs_out = provider.embed(documents)
                        latency_ms = query_out.latency_ms + docs_out.latency_ms
                        error = query_out.error or docs_out.error
                        pred = (
                            Prediction(cosine_rank(query_out.vectors[0], docs_out.vectors), raw="embedding")
                            if not error and len(query_out.vectors) == 1 and len(docs_out.vectors) == len(documents)
                            else Prediction([], valid=False, error=error or "embedding returned incomplete vectors")
                        )
                    else:
                        out = provider.rerank(query, documents)
                        latency_ms, error = out.latency_ms, out.error
                        pred = (
                            Prediction(sorted(range(len(out.scores)), key=out.scores.__getitem__, reverse=True), raw="reranking")
                            if not error and len(out.scores) == len(documents)
                            else Prediction([], valid=False, error=error or "reranker returned incomplete scores")
                        )
                except Exception as e:  # noqa: BLE001 - run_capability records all model failures
                    latency_ms = 0.0
                    pred = Prediction([], valid=False, error=f"{type(e).__name__}: {e}")
                prompt_tokens, completion_tokens = 0, 0
                error = pred.error
            scores = cap.score(pred, s) if not pred.error else {}
            raw = pred.raw
        else:
            comp = provider.complete(messages, max_tokens=max_tokens)
            if comp.ok:
                pred = cap.parse(comp.text)
                scores = cap.score(pred, s)
            else:
                pred, scores = None, {}
            latency_ms = comp.latency_ms
            prompt_tokens = comp.prompt_tokens
            completion_tokens = comp.completion_tokens
            error = comp.error
            raw = (comp.text or "")[:500]
        # Silent clipping is the failure mode that produces a confident wrong
        # number: the model answers from a prompt it only partly received, and
        # nothing in the response says so. Flag it per sample so a run can be
        # discarded rather than believed.
        clipped = bool(budget and prompt_tokens and prompt_tokens >= budget - 8)
        row = {
            "sample_id": s.id,
            "group": s.group,
            "scores": scores,
            "latency_ms": latency_ms,
            "prompt_tokens": prompt_tokens,
            "prompt_chars": prompt_chars,
            "completion_tokens": completion_tokens,
            "context_budget": budget,
            "prompt_clipped": clipped,
            "error": error,
            "raw": raw,
            "predicted": (pred.ranked[:3] if pred else []),
            "label": s.label,
        }
        rows.append(row)
        if on_progress:
            on_progress(i, len(samples), row)
    summary = aggregate(rows)
    # Majority-class baseline. Without it a 70% score on a corpus that is 72%
    # one label reads as competence when it is worse than a constant answer —
    # and the phase corpus really is that skewed (verify 1786, edit 642,
    # exploration 56, stuck 0).
    labels = [s.label for s in samples]
    if labels and len(set(labels)) <= 12:
        top = max(set(labels), key=labels.count)
        summary["majority_baseline"] = round(labels.count(top) / len(labels), 4)
        summary["majority_label"] = str(top)[:60]
        if "top1" in summary:
            summary["beats_baseline"] = bool(summary["top1"] > summary["majority_baseline"])
    # What the hardware actually did, not what was requested. A "gpu" run that
    # silently executed on the CPU is a different measurement, and only the
    # provider can tell us which happened.
    if hasattr(provider, "placement_observed"):
        summary.update(provider.placement_observed())
    return {
        "model": provider.name,
        "capability": cap.name,
        "summary": summary,
        "rows": rows,
    }


def run_workload(workload, root: Path, size: str) -> dict:
    """Set up and time one workload at one size."""
    # ABSOLUTE, always. Workloads pass their directory both as the subprocess
    # cwd and as a path argument; a relative one resolves against itself and
    # pytest exits 4 (usage error) having run nothing — which reads as a fast
    # green run rather than a broken one.
    d = (root / workload.name / size).resolve()
    d.mkdir(parents=True, exist_ok=True)
    workload.setup(d, size)
    res = workload.run(d, size)
    return asdict(res)


def save(result: dict, results_dir: Path, label: str) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{label}-{int(time.time())}.json"
    path.write_text(json.dumps(result, indent=2, default=str))
    return path


def run_replay_substrate(
    samples: list[Sample],
    capability: Capability,
    *,
    provider: Any | None = None,
) -> dict:
    """Run the replay substrate on a set of samples for a capability.

    This inserts the capability predictor into the recorded trajectory at each
    sample's insertion point and measures whether the prediction would have
    helped (net time saved) or hurt (net time wasted).

    Returns a dict with:
      - "model": capability name
      - "capability": capability name
      - "summary": aggregated replay metrics (delta T, etc.)
      - "results": list of ReplayResult one per sample
    """
    results = replay_dataset(samples, capability, provider=provider)
    summary = compute_summary(results)
    return {
        "model": capability.name,
        "capability": capability.name,
        "summary": summary,
        "results": [asdict(r) for r in results],
    }
