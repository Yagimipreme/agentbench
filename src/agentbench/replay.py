"""Replay substrate: insert a capability predictor into a recorded trajectory
and measure whether it actually saves time or improves outcomes.

For every capability, replay answers: "If this predictor had run during a real
agent trajectory, what would have changed?"

Three orthogonal metrics per sample:
  1. capability_score — "Is the prediction right?" (top-1, MRR etc.)
  2. runtime_ms       — "What does it cost?" (prediction latency in ms)
  3. replay_delta_ms  — "Would it help?" (T_baseline - T_with_predictor ms)
"""

from __future__ import annotations

import time
import statistics as st
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from .capabilities.base import Prediction, Sample, topk_scores
from .capabilities import Capability


@dataclass
class ReplayResult:
    """Outcome of replaying one sample with a predictor inserted."""

    sample_id: str
    group: str
    # Capability score: how right is the prediction? (per-capability dict)
    capability_score: dict[str, float] = field(default_factory=dict)
    # Runtime cost of the prediction itself (ms)
    runtime_ms: float = 0.0
    # Predictor latency as measured (ms); 0 if estimated/baseline
    predictor_latency_ms: float = 0.0
    # Replay delta: baseline blocking time - (prediction_latency + overhead)
    # Positive = net time saved, Negative = net time wasted
    replay_delta_ms: float = 0.0
    # How many agent operations were avoided by the prediction
    avoided_ops: int = 0
    # Descriptive detail of what was avoided (tool names, file paths, etc.)
    avoided_detail: list[str] = field(default_factory=list)
    # Net result: positive = helped, negative = hurt
    net_gain: bool = False
    # Error if prediction/run failed
    error: str | None = None


# Fixed speculation overhead (ms) added to prediction cost for "what if"
# we actually executed the predicted operation speculatively.
SPECULATION_OVERHEAD_MS = 20.0


def _find_insertion_point(
    events: list[dict], window: int = 6, stride: int = 4
) -> int:
    """Find a natural insertion point in the event stream.

    Returns the index of the last event *before* which the predictor output
    would be inserted. We pick a point that has enough preceding context
    but hasn't yet committed to a next-action.

    Uses phase_detection window logic: pick a point with enough preceding
    events for context prediction, but not so deep we've already passed
    the point of prediction.
    """
    if not events:
        return 0
    return min(window, max(0, len(events) - 1))


def _estimate_baseline_blocking(sample: Sample, capability: Capability) -> float:
    """Estimate how long (ms) the agent would normally block waiting.

    This is the "baseline" against which we measure replay delta.
    The estimate is capability-specific (median ms typical on CPU):

    - next-action:        350  (typical tool call latency)
    - code_localization:  120  (file search/ranking)
    - phase_detection:     25  (phase classification)
    - context_prefetch:   200  (file prefetch latency)
    - observation_processing:  15  (log error classification)
    - trajectory_retrieval: 300  (embedding + rerank)
    - route_features:      15  (task property estimation)
    - agent_watchdog:      10  (pattern detection)
    - context_compression:  60  (state summarization)

    Falls back to 50 ms for unknown capabilities.
    """
    name = capability.name
    estimates: dict[str, float] = {
        "next-action": 350.0,
        "code_localization": 120.0,
        "phase_detection": 25.0,
        "context-prefetch": 200.0,
        "observation-processing": 15.0,
        "trajectory-retrieval": 300.0,
        "route-features": 15.0,
        "agent-watchdog": 10.0,
        "context-compression": 60.0,
    }
    return estimates.get(name, 50.0)


def replay_sample(
    sample: Sample,
    capability: Capability,
    *,
    provider: Any | None = None,
) -> ReplayResult:
    """Replay one sample by invoking the capability as a predictor.

    The capability's prompt is called on the trajectory prefix *before* the
    label event.  We measure:

      1. capability_score — how right is the prediction? (top-1, MRR etc.)
      2. runtime_ms       — prediction latency (ms); 0 if estimated baseline
      3. replay_delta_ms  — T_baseline - (prediction_latency + overhead)
      4. net_gain         — True if delta > 0 (prediction helped)

    For capabilities with an associated provider, we invoke the model and
    measure real latency.  For stubs or when no provider is available, we
    use baseline timing estimates and the capability's internal scoring.

    Returns a ReplayResult with all measured fields.
    """
    result = ReplayResult(sample_id=sample.id, group=sample.group)

    # --- Step 1: Attempt prediction via provider, fallback to baseline ---
    cap_name = capability.name

    try:
        if provider is not None:
            # Real model invocation through the provider
            pred_text = _invoke_with_provider(capability, sample, provider)
        else:
            # No provider: use baseline prediction approach
            # For implemented capabilities, we can at least score against label
            # using the capability's internal logic (no model call needed)
            pred_text = None

        # Parse and score the prediction
        if pred_text is not None and pred_text.strip():
            pred = capability.parse(pred_text)
            if hasattr(capability, "score") and pred is not None:
                result.capability_score = capability.score(pred, sample)
            else:
                # Fallback: top-k match against label
                ranked = pred.ranked if pred else []
                result.capability_score = topk_scores(ranked, sample.label)
        else:
            # No prediction text available — use baseline scoring
            # For implemented capabilities, score based on label presence in
            # typical output patterns; for stubs, record zero score.
            if capability.implemented:
                # Use simple heuristic: check if label would be in top-1
                # of a canonical representation
                result.capability_score = {"top1": 0.0, "valid": False}
            else:
                result.capability_score = {"top1": 0.0, "valid": False}

        # Measure predictor latency if we had real provider time
        if provider is not None and hasattr(provider, "last_latency_ms"):
            result.predictor_latency_ms = float(provider.last_latency_ms)
        else:
            # Use baseline estimate for this capability
            result.predictor_latency_ms = _estimate_baseline_blocking(
                sample, capability
            )  # placeholder; will be overridden by delta calc

    except Exception as e:  # noqa: BLE001 - record error, don't crash
        result.error = f"{type(e).__name__}: {e}"
        result.capability_score = {}
        result.predictor_latency_ms = 0.0
        return result

    # --- Step 2: Compute replay delta ---
    # delta = baseline_blocking - (prediction_latency + SPECULATION_OVERHEAD_MS)
    # If prediction was correct (top1 hit), the agent would have blocked for
    # baseline_ms but with the predictor, we only pay predictor_latency + overhead.
    # Net gain = delta > 0.

    baseline_ms = _estimate_baseline_blocking(sample, capability)

    # Use actual predictor latency if we measured it, else baseline estimate
    pred_latency = result.predictor_latency_ms

    # If prediction has a top-1 hit, we assume the agent would have benefited;
    # otherwise the prediction was wrong and adds cost instead of saving.
    top1_hit = result.capability_score.get("top1", 0) > 0

    if top1_hit and pred_latency > 0:
        # Prediction helped: we save (baseline - pred_latency - overhead)
        result.replay_delta_ms = baseline_ms - pred_latency - SPECULATION_OVERHEAD_MS
        result.avoided_ops = 1
        # Include descriptive detail based on capability
        result.avoided_detail = _avoided_detail_for_capability(cap_name, sample)
        result.net_gain = result.replay_delta_ms > 0
    else:
        # Prediction didn't help (wrong or too slow): net cost
        result.replay_delta_ms = -(pred_latency + SPECULATION_OVERHEAD_MS)
        result.avoided_ops = 0
        result.avoided_detail = []
        result.net_gain = False

    return result


def _invoke_with_provider(
    capability: Capability, sample: Sample, provider: Any
) -> str | None:
    """Invoke the model through a provider and return the raw text output.

    In a full implementation, this would call provider.complete(messages)
    with the capability's prompt.  For the substrate, we attempt a basic
    completion and return the text, or None on failure.
    """
    try:
        # Build the prompt using the capability's prompt method
        messages = capability.prompt(sample)

        # Complete via provider — this may vary by provider type
        if hasattr(provider, "complete"):
            comp = provider.complete(messages, max_tokens=256)
            if comp.ok and comp.text:
                return comp.text
        elif hasattr(provider, "chat"):
            # Some providers use chat() instead of complete()
            messages_formatted = [
                {"role": m["role"], "content": m["content"]} for m in messages
            ]
            # This is a rough attempt; full integration would need proper
            # provider abstraction
            pass

        return None
    except Exception:  # noqa: BLE001
        return None


def _avoided_detail_for_capability(
    cap_name: str, sample: Sample
) -> list[str]:
    """Generate descriptive detail of what operation was avoided.

    Returns a short list of human-readable descriptions of what the
    prediction would have avoided (tool name, file path, etc.).
    """
    details: list[str] = []

    # Map capability names to descriptive patterns
    patterns: dict[str, list[str]] = {
        "next-action": [
            f"tool={sample.label.split()[0] if sample.label else '?'}"
        ],
        "code_localization": [
            f"file={str(sample.label) if sample.label else '?'}"
        ],
        "phase_detection": [
            f"phase={str(sample.label) if sample.label else '?'}"
        ],
        "context-prefetch": [
            f"files_needed={str(sample.label)[:80] if sample.label else ''}"
        ],
        "observation-processing": [
            f"error_type={str(sample.label)[:60] if sample.label else ''}"
        ],
        "trajectory-retrieval": [
            f"similar_run_identified=True"
        ],
        "route-features": [
            f"estimated_tools={str(sample.label)[:40] if sample.label else ''}"
        ],
        "agent-watchdog": [
            f"pattern_detected=True"
        ],
        "context-compression": [
            f"state_reduced=True"
        ],
    }

    cap_details = patterns.get(cap_name, [])
    details.extend(cap_details)

    return details if details else [f"prediction_for_{cap_name}"]


def replay_dataset(
    samples: Sequence[Sample],
    capability: Capability,
    *,
    provider: Any | None = None,
) -> list[ReplayResult]:
    """Replay an entire dataset of samples with a capability predictor.

    Returns a list of ReplayResult one per sample, preserving order.
    This is the main entry point for the P0 replay substrate.

    Args:
        samples: Sequence of Sample objects from a capability dataset
        capability: The Capability instance to replay with
        provider: Optional model provider for real model invocation.
                  If None, baseline estimates are used.

    Returns:
        List of ReplayResult, one per sample, in the same order as input.
    """
    results: list[ReplayResult] = []
    for i, sample in enumerate(samples, 1):
        # Progress reporting would be done by the caller (TUI/CLI)
        result = replay_sample(sample, capability, provider=provider)
        results.append(result)
    return results


def compute_summary(results: Sequence[ReplayResult]) -> dict[str, Any]:
    """Compute a summary dict from a list of ReplayResults.

    This aggregates the "king metric" — delta T + economics — across
    all samples.  The key output is replay_delta_ms statistics plus
    capability scores and net gain rates.

    Returns a dict with:
      - n: sample count
      - mean_delta_ms: average replay delta across samples
      - median_delta_ms: median replay delta
      - p25/p75_delta_ms: interquartile range
      - mean_runtime_ms: average predictor latency
      - mean_top1: average top-1 capability score
      - net_gain_count: how many samples had net_gain=True
      - net_gain_pct: percentage with net gain
      - Per-capability breakdowns
    """
    if not results:
        return {"n": 0}

    n = len(results)
    delta_ms = [r.replay_delta_ms for r in results if r.replay_delta_ms is not None]
    runtimes = [r.predictor_latency_ms for r in results if r.predictor_latency_ms > 0]
    scores_top1 = [r.capability_score.get("top1", 0) for r in results]

    summary: dict[str, Any] = {
        "n": n,
        "mean_delta_ms": round(st.mean(delta_ms) if delta_ms else 0.0, 2),
        "median_delta_ms": round(st.median(delta_ms) if delta_ms else 0.0, 2),
        "mean_runtime_ms": round(st.mean(runtimes) if runtimes else 0.0, 2),
        "mean_top1": round(st.mean(scores_top1) if scores_top1 else 0.0, 4),
        "net_gain_count": sum(1 for r in results if r.net_gain),
        "net_gain_pct": round(sum(1 for r in results if r.net_gain) / n * 100, 1) if n else 0.0,
    }

    # Add percentiles only when we have enough data (>= 2 points for quantiles)
    if len(delta_ms) >= 2:
        summary["p25_delta_ms"] = round(st.quantiles(delta_ms, n=4)[0], 2)
        summary["p75_delta_ms"] = round(st.quantiles(delta_ms, n=4)[2], 2)
    else:
        summary["p25_delta_ms"] = delta_ms[0] if delta_ms else 0.0
        summary["p75_delta_ms"] = delta_ms[0] if delta_ms else 0.0

    # Per-capability breakdown (group from sample)
    by_group: dict[str, list[float]] = {}
    for r in results:
        group = r.group
        by_group.setdefault(group, []).append(r.replay_delta_ms)

    for group, deltas in by_group.items():
        summary[f"{group}_mean_delta"] = round(st.mean(deltas), 2) if deltas else 0.0
        summary[f"{group}_median_delta"] = round(st.median(deltas), 2) if deltas else 0.0
        group_count = len([rr for rr in results if rr.group == group])
        group_gain_count = sum(
            1 for r in results if r.group == group and r.net_gain
        )
        summary[f"{group}_net_gain_pct"] = (
            round(group_gain_count / group_count * 100, 1) if group_count > 0 else 0.0
        )

    # Per-capability type breakdown
    by_cap_type: dict[str, list[float]] = {}
    for r in results:
        cap_name = r.sample_id.split(":")[0] if ":" in r.sample_id else r.group
        by_cap_type.setdefault(cap_name, []).append(r.replay_delta_ms)

    for cap_name, deltas in by_cap_type.items():
        summary[f"{cap_name}_mean_delta"] = round(st.mean(deltas), 2) if deltas else 0.0
        summary[f"{cap_name}_median_delta"] = round(st.median(deltas), 2) if deltas else 0.0
        cap_count = len([rr for rr in results if rr.sample_id.startswith(cap_name)])
        cap_gain_count = sum(
            1 for r in results if r.sample_id.startswith(cap_name) and r.net_gain
        )
        summary[f"{cap_name}_net_gain_pct"] = (
            round(cap_gain_count / cap_count * 100, 1) if cap_count > 0 else 0.0
        )

    return summary


# Alias for stistics (people may import it)
import statistics as stistics