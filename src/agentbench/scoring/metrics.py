"""Aggregate per-sample scores into a reportable row."""

from __future__ import annotations

import statistics as st
from collections import defaultdict
from collections.abc import Sequence

from .stats import bootstrap_ci, enough_samples


def aggregate(rows: Sequence[dict]) -> dict:
    """Roll up scored samples: means with CIs, latency percentiles, validity."""
    if not rows:
        return {"n": 0}
    by_metric: dict[str, list[float]] = defaultdict(list)
    lat: list[float] = []
    ptok: list[int] = []
    ctok: list[int] = []
    errors = 0
    clipped = 0
    for r in rows:
        for k, v in (r.get("scores") or {}).items():
            by_metric[k].append(float(v))
        if r.get("latency_ms") is not None:
            lat.append(r["latency_ms"])
        if r.get("error"):
            errors += 1
        if r.get("prompt_clipped"):
            clipped += 1
        ptok.append(r.get("prompt_tokens") or 0)
        ctok.append(r.get("completion_tokens") or 0)

    out: dict = {
        "n": len(rows),
        "errors": errors,
        # A run with clipped prompts is not a weaker result, it is a different
        # experiment. Reported, never averaged away.
        "prompts_clipped": clipped,
        "underpowered": not enough_samples(len(rows)),
    }
    for k, vals in sorted(by_metric.items()):
        mean, lo, hi = bootstrap_ci(vals)
        out[k] = round(mean, 4)
        out[f"{k}_ci"] = [round(lo, 4), round(hi, 4)]
    if lat:
        s = sorted(lat)
        out["latency_p50_ms"] = round(st.median(s), 1)
        out["latency_p90_ms"] = round(s[max(0, int(0.9 * len(s)) - 1)], 1)
    if any(ptok) or any(ctok):
        out["tokens_in_mean"] = round(st.fmean(ptok), 1)
        out["tokens_out_mean"] = round(st.fmean(ctok), 1)
    return out
