"""Detect loops, repetition and stagnation in agent trajectories.

The agent watchdog monitors a running (or just completed) agent session and
flags when the agent is going in circles, hitting the same code repeatedly
without progress, or stagnating on a task.

Two variant modes:
  closed   — given a candidate set of states, decide which one the agent
             has entered (repetition / stagnation / loop / normal)
  open     — generate a diagnosis from scratch (less common, harder)

Labels are synthetic, derived from the trajectory itself — they answer
"would it actually help?" by identifying where the agent is wasting cycles.
"""

from __future__ import annotations

import json
import re
from typing import Any

from ..providers.base import Message
from .base import Prediction, Sample, extract_json, topk_scores


# ---------------------------------------------------------------------------
# Helper functions (trajectory analysis on Event objects)
# ---------------------------------------------------------------------------

def _has_recent_repetition(events: list, window: int = 6, max_errors: int = 3) -> bool:
    """Check if the same tool call has occurred multiple times in a window."""
    calls = [e for e in events[-window:] if e.role == "toolCall"]
    tool_counts: dict[str, int] = {}
    for c in calls:
        key = c.tool
        tool_counts[key] = tool_counts.get(key, 0) + 1
    return any(v >= 2 for v in tool_counts.values())


def _has_stagnation(events: list, window: int = 6) -> bool:
    """Check if the agent is accessing the same files without modification."""
    calls = [e for e in events[-window:] if e.role == "toolCall"]
    paths: set[str] = set()
    for c in calls:
        args = c.args
        path = args.get("path") if isinstance(args, dict) else None
        if path:
            paths.add(path)
    # Stagnation: many calls to the same few paths
    return len(paths) > 0 and len(calls) / max(len(paths), 1) >= 3


def _detect_ab_ab_pattern(events: list) -> bool:
    """Detect A→B→A→B pattern: alternating two tools/calls."""
    calls = [e for e in events if e.role == "toolCall"]
    if len(calls) < 4:
        return False
    # Look at the last 6 calls for ABAB
    recent = calls[-6:]
    tools = [e.tool for e in recent]
    # Check for alternating pattern: tools[i] == tools[i+2] == tools[i+4]
    for i in range(len(tools) - 4):
        if (tools[i] == tools[i + 2] == tools[i + 4]
                and tools[i] != tools[i + 1]):
            return True
    return False


def _no_state_delta(events: list, window: int = 6) -> bool:
    """Check if there's been no state change (file modifications) in the window."""
    calls = [e for e in events[-window:] if e.role == "toolCall"]
    has_write = any(
        e.tool and e.tool.lower() in ("write", "edit", "multiedit")
        for e in calls
    )
    if not has_write:
        # Even without writes, check if paths change
        paths: set[str] = set()
        for e in calls:
            args = e.args
            path = args.get("path") if isinstance(args, dict) else None
            if path:
                paths.add(path)
        # No state delta if only 1 path seen repeatedly
        return len(paths) <= 1
    return False


# ---------------------------------------------------------------------------
# Prompt — closed variant (classify the current state)
# ---------------------------------------------------------------------------

SYSTEM = (
    "You are an agent watchdog. Given a partial agent trajectory, classify "
    "the current state into one of the known categories. Answer with JSON only. "
    "No prose."
)


def _render_events(events: list, max_events: int = 12) -> str:
    """Render events as a text summary for the prompt."""
    recent = events[-max_events:] if len(events) > max_events else events
    lines = []
    for e in recent:
        role = e.get("role", "?")
        tool = e.get("tool") or "?"
        result = (e.get("result") or "").strip()[:100]
        lines.append(f"[{role}] {tool}: {result}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Capability class — closed variant (classify state)
# ---------------------------------------------------------------------------

class AgentWatchdog:
    name = "agent_watchdog"
    description = "Detect loops, repetition and stagnation in agent trajectories"
    implemented = True
    dataset = "agent_watchdog"
    model_roles = ("chat",)

    def prompt(self, sample: Sample) -> list[Message]:
        events = sample.payload.get("events", [])
        ev_text = _render_events(events)
        return [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": (
                    f"Trajectory so far (last 12 events):\n{ev_text}\n\n"
                    "Classify the agent's current state. Reply exactly:\n"
                    '{"state": "<one of: normal, repetition, stagnation, loop_ab, no_state_delta>"}'
                ),
            },
        ]

    def parse(self, text: str) -> Prediction:
        data = extract_json(text)
        if isinstance(data, dict):
            # Handle {"state": "..."} format
            if "state" in data:
                state = str(data["state"]).lower()
                valid_states = {"normal", "repetition", "stagnation", "loop_ab", "no_state_delta"}
                if state in valid_states:
                    return Prediction(ranked=[], raw=text, valid=True)
                return Prediction(ranked=[], raw=text, valid=False, error=f"unknown state: {state}")
            # Handle {"ranked": [index]} format
            if "ranked" in data:
                ranked = data["ranked"]
                if isinstance(ranked, list) and len(ranked) > 0:
                    # The ranked item is an index into the candidates list;
                    # the label is the state we want to match
                    return Prediction(ranked=ranked, raw=text, valid=bool(ranked))
        return Prediction(ranked=[], raw=text, valid=False, error="no state in output")

    def score(self, pred: Prediction, sample: Sample) -> dict[str, float]:
        # The label is the ground-truth state from trajectory analysis
        label = str(sample.label).lower() if sample.label else ""
        valid_states = {"normal", "repetition", "stagnation", "loop_ab", "no_state_delta"}

        if label not in valid_states:
            return {"top1": 0.0, "valid": False, "error": f"unknown label: {label}"}

        # Extract state from prediction raw text (which is JSON: {"state": "..."})
        predicted_state = None
        if pred.raw:
            try:
                data = json.loads(pred.raw)
                if isinstance(data, dict) and "state" in data:
                    predicted_state = str(data["state"]).lower()
            except (json.JSONDecodeError, ValueError):
                predicted_state = str(pred.raw).lower() if pred.raw else ""

        if predicted_state is None:
            # Fallback: compare raw text directly
            top1 = 1.0 if (pred.raw or "") == str(sample.label) else 0.0
        else:
            # Simple exact match on state
            top1 = 1.0 if predicted_state == label else 0.0

        return {
            "top1": top1,
            "valid": True,
            "state_match": top1,
        }


# ---------------------------------------------------------------------------
# Baselines (mandatory per taxonomy)
# ---------------------------------------------------------------------------

def regex_baseline(log_events: list) -> dict[str, Any]:
    """Regex-based watchdog baseline.

    Detects repetition by looking for the same tool name repeated within a
    window, and stagnation by checking for repeated file accesses without
    intervening writes.
    """
    calls = [e for e in log_events if e.role == "toolCall"]
    if not calls:
        return {"state": "normal", "confidence": 0.0}

    # Check for repetition: same tool repeated within last 6 events
    recent = calls[-6:]
    tool_counts: dict[str, int] = {}
    for c in recent:
        tool = c.tool
        tool_counts[tool] = tool_counts.get(tool, 0) + 1

    has_repetition = any(v >= 2 for v in tool_counts.values())

    # Check for stagnation: repeated file accesses without writes
    recent_paths: set[str] = set()
    for c in recent:
        args = c.args
        path = args.get("path") if isinstance(args, dict) else None
        if path:
            recent_paths.add(path)

    has_stagnation = len(recent_paths) > 0 and len(recent) / max(len(recent_paths), 1) >= 3

    if has_repetition and has_stagnation:
        state = "loop_ab"
    elif has_repetition:
        state = "repetition"
    elif has_stagnation:
        state = "stagnation"
    else:
        state = "normal"

    return {"state": state, "confidence": 1.0 if state != "normal" else 0.0}


def fsm_baseline(log_events: list) -> dict[str, Any]:
    """Finite-state-machine watchdog baseline.

    Uses a simple FSM to detect patterns:
    - Normal → Repetition (same tool 2+ times) → Stagnation (same file) → Loop (A→B→A→B)
    - Transitioning back from any state to normal means progress was made.
    """
    calls = [e for e in log_events if e.role == "toolCall"]
    if not calls:
        return {"state": "normal", "confidence": 1.0}

    # Track state transitions
    seen_tools: list[str] = []
    seen_paths: set[str] = set()
    state = "normal"

    for c in calls:
        tool = c.tool
        seen_tools.append(tool)
        args = c.args
        path = args.get("path") if isinstance(args, dict) else None
        if path:
            seen_paths.add(path)

        # FSM transitions
        if len(seen_tools) >= 3:
            # Check for ABAB pattern in last 4 tools
            if (len(seen_tools) >= 4
                    and seen_tools[-1] == seen_tools[-3]
                    and seen_tools[-2] == seen_tools[-4]
                    and seen_tools[-1] != seen_tools[-2]):
                state = "loop_ab"
            elif tool_counts(seen_tools[-3:]) >= 2:
                # Repetition: same tool 3+ times in window
                state = "repetition"
            elif len(seen_paths) > 0 and len(seen_tools[-3:]) / max(len(seen_paths), 1) >= 3:
                # Stagnation
                state = "stagnation"
            else:
                state = "normal"
        else:
            state = "normal"

    return {"state": state, "confidence": 1.0 if state != "normal" else 0.9}


def tool_counts(tools: list[str]) -> dict[str, int]:
    """Count tool occurrences in a list."""
    counts: dict[str, int] = {}
    for t in tools:
        counts[t] = counts.get(t, 0) + 1
    return counts


# ---------------------------------------------------------------------------
# Replay substrate integration
# ---------------------------------------------------------------------------

def replay_delta(
    self, sample: Sample, *, predictor_latency_ms: float | None = None
) -> dict[str, float]:
    """Compute the replay delta for one sample.

    This is the "would it help?" metric for agent watchdog.

    Returns dict with:
      - replay_delta_ms: baseline blocking - (predictor_latency + overhead)
      - avoided_ops: estimated number of wasted actions prevented
      - net_gain: True if delta > 0
    """
    from ..replay import SPECULATION_OVERHEAD_MS

    baseline_ms = 10.0  # typical pattern detection latency
    pred_latency = predictor_latency_ms or 5.0  # prediction cost

    # The watchdog label tells us the state; if it's a non-normal state,
    # the agent would benefit from intervention
    label = str(sample.label).lower() if sample.label else ""
    valid_states = {"repetition", "stagnation", "loop_ab", "no_state_delta"}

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
AgentWatchdog.replay_delta = replay_delta  # type: ignore


__all__ = ["AgentWatchdog", "regex_baseline", "fsm_baseline"]