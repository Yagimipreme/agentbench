"""Drive the matrix: models x capabilities x samples."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from .capabilities import Capability, Sample
from .providers import Provider
from .scoring import aggregate


def run_capability(
    provider: Provider,
    cap: Capability,
    samples: list[Sample],
    *,
    max_tokens: int = 256,
    on_progress: Callable[[int, int], None] | None = None,
) -> dict:
    """Score one model on one capability. Never raises on a model failure.

    A provider that errors is recorded as an error row rather than aborting the
    sweep: a dead endpoint partway through a matrix should cost you that cell,
    not the run.
    """
    rows = []
    for i, s in enumerate(samples, 1):
        comp = provider.complete(cap.prompt(s), max_tokens=max_tokens)
        if comp.ok:
            pred = cap.parse(comp.text)
            scores = cap.score(pred, s)
        else:
            pred, scores = None, {}
        rows.append(
            {
                "sample_id": s.id,
                "group": s.group,
                "scores": scores,
                "latency_ms": comp.latency_ms,
                "prompt_tokens": comp.prompt_tokens,
                "completion_tokens": comp.completion_tokens,
                "error": comp.error,
                "raw": (comp.text or "")[:500],
                "predicted": (pred.ranked[:3] if pred else []),
                "label": s.label,
            }
        )
        if on_progress:
            on_progress(i, len(samples))
    return {
        "model": provider.name,
        "capability": cap.name,
        "summary": aggregate(rows),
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
