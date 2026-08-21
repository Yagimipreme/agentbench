"""Predict the files / symbols the agent will need next (context prefetch).

Predict which resources the agent will require within the next N actions,
enabling speculative prefetch.  This is the ranking-task counterpart to
next-action prediction: where next-action predicts the very next call,
prefetch predicts the near-future resource requirements.

Two scoring modes (same as next-action):
  closed   — rank a supplied candidate set of resources
  open     — generate {resource_type, name} from scratch

Scored on exact resource match and, separately, on the resource name alone.
The gap between those two numbers is the interesting result: a model that picks
the right resource and the wrong path is useful for prefetching but fine for
routing.  A model that gets both right can drive genuine speed improvements
via the replay substrate.
"""

from __future__ import annotations

import json
from typing import Any

from ..providers.base import Message
from .base import Prediction, Sample, extract_json, topk_scores
from .next_action import _render_trajectory

SYSTEM = (
    "You predict which resources (files / symbols) a software agent will need "
    "next, given the start of its session. Answer with JSON only. No prose."
)


def canonical(tool: str, args: dict[str, Any]) -> str:
    """A stable string for one resource, so equality is well defined."""
    return f"{tool} {json.dumps(args, sort_keys=True, separators=(',', ':'))}"


# ---------------------------------------------------------------------------
# Prompt — closed variant (rank candidates)
# ---------------------------------------------------------------------------

SYSTEM_CLOSED = SYSTEM


def _path_in(call: str) -> str | None:
    """The resource path inside a canonical call string, if it has one."""
    _, _, blob = call.partition(" ")
    try:
        args = json.loads(blob)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(args, dict):
        return None
    for k in ("path", "file_path", "filename", "file"):
        v = args.get(k)
        if isinstance(v, str) and v:
            return v
    return None


# ---------------------------------------------------------------------------
# Capability class — closed variant (rank candidates)
# ---------------------------------------------------------------------------

class ContextPrefetch:
    name = "context_prefetch"
    description = "Predict the files/symbols the agent will need next"
    implemented = True
    dataset = "context_prefetch"
    model_roles = ("chat", "embedding", "reranking")

    # Prompt for closed variant (used by TUI/CLI when running capability benchmark)
    def prompt(self, sample: Sample) -> list[Message]:
        cands = sample.payload.get("candidates", [])
        listing = "\n".join(f"{i}. {c}" for i, c in enumerate(cands))
        task = sample.payload.get("task", "?")
        horizon = sample.payload.get("horizon", 3)
        return [
            {"role": "system", "content": SYSTEM_CLOSED},
            {
                "role": "user",
                "content": (
                    f"Task: {task}\n\n"
                    f"Horizon: next {horizon} actions\n\n"
                    f"Candidate resources:\n{listing}\n\n"
                    "Rank the 3 most likely, best first. Reply exactly: {\"ranked\":[<index>,<index>,<index>]}"
                ),
            },
        ]

    # Prompt for open variant (generate {resource, args} from scratch)
    SYSTEM_OPEN = SYSTEM

    def prompt_open(self, sample: Sample) -> list[Message]:
        return [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": (
                    f"Session so far:\n"
                    f"{_render_trajectory(sample.payload['events'])}\n\n"
                    "Available resources: guess which file(s) / symbol(s) the agent\n"
                    "will need next. Reply exactly: {\"ranked\":[{\"tool\":\"read\",\"args\":{\"path\":\"...\"}}]}"
                ),
            },
        ]

    # ------------------------------------------------------------------
    # Parse — closed variant
    # ------------------------------------------------------------------

    def parse(self, text: str) -> Prediction:
        data = extract_json(text)
        if isinstance(data, dict):
            data = data.get("ranked")
        if not isinstance(data, list):
            return Prediction(ranked=[], raw=text, valid=False, error="no ranked list")
        # Indices are what we asked for; tolerate a model that echoes strings.
        return Prediction(
            ranked=[d for d in data if isinstance(d, (int, str))], raw=text
        )

    # ------------------------------------------------------------------
    # Score — closed variant
    # ------------------------------------------------------------------

    def score(self, pred: Prediction, sample: Sample) -> dict[str, float]:
        cands: list[str] = sample.payload["candidates"]
        resolved: list[str] = []
        for r in pred.ranked:
            if isinstance(r, int) and 0 <= r < len(cands):
                resolved.append(cands[r])
            elif isinstance(r, str) and r in cands:
                resolved.append(r)
        s = topk_scores(resolved, sample.label)
        # Resource-name-only credit: composing the right resource is a strictly
        # easier task than reproducing every detail, and collapsing the two hides
        # which half a model is failing.
        want_name = str(sample.label).split(" ")[0].lower()
        got = [str(r).split(" ")[0].lower() for r in resolved]
        s["resource_top1"] = float(bool(got) and got[0] == want_name)
        s["resource_top3"] = float(want_name in got[:3])
        # Exact-call match also requires reproducing the resource identifier.
        want_path = _path_in(str(sample.label))
        got_paths = [_path_in(str(r)) for r in resolved]
        if want_path:
            s["path_top1"] = float(bool(got_paths) and got_paths[0] == want_path)
            s["path_top3"] = float(want_path in got_paths[:3])
        s["valid"] = float(pred.valid)
        return s


# ---------------------------------------------------------------------------
# Prompt / parse / score — open variant (generate {resource, args} from scratch)
# ---------------------------------------------------------------------------

    def parse_open(self, text: str) -> Prediction:
        data = extract_json(text)
        if isinstance(data, dict):
            data = data.get("ranked")
        if not isinstance(data, list):
            return Prediction(ranked=[], raw=text, valid=False, error="no ranked list")
        out = []
        for d in data:
            if isinstance(d, dict) and isinstance(d.get("tool"), str):
                args = d.get("args")
                out.append(canonical(d["tool"], args if isinstance(args, dict) else {}))
        return Prediction(ranked=out, raw=text, valid=bool(out))

    def score_open(self, pred: Prediction, sample: Sample) -> dict[str, float]:
        s = topk_scores(pred.ranked, sample.label)
        # Resource name credit (case-insensitive)
        want_name = str(sample.label).split(" ")[0].lower()
        got = [str(r).split(" ")[0].lower() for r in pred.ranked]
        s["resource_top1"] = float(bool(got) and got[0] == want_name)
        s["resource_top3"] = float(want_name in got[:3])
        # Exact resource match (path included)
        want_path = _path_in(str(sample.label))
        got_paths = [_path_in(str(r)) for r in pred.ranked]
        if want_path:
            s["path_top1"] = float(bool(got_paths) and got_paths[0] == want_path)
            s["path_top3"] = float(want_path in got_paths[:3])
        s["valid"] = float(pred.valid)
        return s


# ---------------------------------------------------------------------------
# Replay substrate integration
# ---------------------------------------------------------------------------

    def replay_delta(
        self, sample: Sample, *, predictor_latency_ms: float | None = None
    ) -> dict[str, float]:
        """Compute the replay delta for one sample.

        This is the "would it help?" metric for context prefetch.

        Returns dict with:
          - replay_delta_ms: baseline_blocking - (predictor_latency + overhead)
          - avoided_ops: estimated number of file reads avoided
          - net_gain: True if delta > 0
        """
        from ..replay import SPECULATION_OVERHEAD_MS

        baseline_ms = 200.0  # typical file read + blocking latency
        pred_latency = predictor_latency_ms or 150.0  # prediction cost

        # If we have a top-1 hit on the resource, assume the agent would have
        # blocked for baseline_ms but with the predictor we only pay pred_latency + overhead
        # For now, use a simplified model: if the label is in the top-1 of predicted,
        # we count it as a hit.
        label_name = str(sample.label).split(" ")[0].lower() if sample.label else ""
        got_names = [str(r).split(" ")[0].lower() for r in pred.ranked] if pred.ranked else []

        top1_hit = label_name in got_names[:1] if got_names else False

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


# ---------------------------------------------------------------------------
# Baseline helpers (regex / last-N) — mandatory per taxonomy
# ---------------------------------------------------------------------------

def last_n_prefetch(log_events: list, horizon: int = 3) -> set[str]:
    """Last-N prefetch baseline: use the most recently referenced resources.

    Very simple: the N most recent file/symbol references in the trace.
    Expected to score lower than learned predictors but much faster.
    """
    recent: set[str] = set()
    for e in reversed(log_events):
        if e.role == "toolCall" and (p := e.get("args", {}).get("path")):
            recent.add(p)
        if len(recent) >= horizon:
            break
    return recent


def dependency_graph_prefetch(
    current_file: str, pool: set[str], horizon: int = 3
) -> set[str]:
    """Dependency-graph-based prefetch: files that import or are imported by
    the current file, within the horizon.

    Very simplified: just return files from the pool that share a prefix
    with the current file (as a proxy for dependency).
    """
    # Simple prefix-based heuristic
    result: set[str] = set()
    current_prefix = current_file.rsplit("/", 1)[0] if "/" in current_file else ""
    for f in pool:
        if f.startswith(current_prefix):
            result.add(f)
        # Also add files one level up/down
        if current_prefix:
            parent = "/".join(current_prefix.split("/")[:-1])
            if f == parent or f.startswith(parent + "/"):
                result.add(f)
    return result


__all__ = ["ContextPrefetch", "last_n_prefetch", "dependency_graph_prefetch"]