"""Predict the agent's next tool call from a partial trajectory.

Two variants, because they measure different things and the easy one is often
mistaken for the hard one:

  closed — rank a supplied candidate set. Answers "can a small model choose?"
  open   — emit {tool, args} against the schema. Answers "can it compose?"

Scored on the exact canonical call and, separately, on the tool name alone. The
gap between those two numbers is the interesting result: a model that picks the
right tool and the wrong path is useless for prefetching but fine for routing.
"""

from __future__ import annotations

import json
from typing import Any

from ..providers.base import Message
from .base import Prediction, Sample, extract_json, topk_scores

SYSTEM = (
    "You predict the NEXT tool call a software agent will make, given the start "
    "of its session. Answer with JSON only. No prose."
)


def canonical(tool: str, args: dict[str, Any]) -> str:
    """A stable string for one call, so equality is well defined.

    Key order and whitespace must not decide whether a prediction is correct.
    """
    return f"{tool} {json.dumps(args, sort_keys=True, separators=(',', ':'))}"


# How much trajectory to show. Bounded for two reasons, and the second is the
# one that bites: an unbounded prefix on a real Claude Code session reaches
# 114k tokens, which a local 7B silently TRUNCATES to its num_ctx — reporting a
# score for a model that never saw the relevant part of the trajectory. The
# window keeps the TAIL, because recent events are what predict the next call.
DEFAULT_MAX_EVENTS = 24
DEFAULT_MAX_CHARS = 8000


def _render_trajectory(
    events: list[dict],
    max_events: int = DEFAULT_MAX_EVENTS,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> str:
    dropped = max(0, len(events) - max_events)
    events = events[-max_events:] if max_events else events
    lines = []
    for e in events:
        role = e.get("role", "?")
        if role == "toolCall":
            lines.append(f"[tool] {e['tool']} {json.dumps(e.get('args', {}), sort_keys=True)}")
        elif role == "toolResult":
            body = (e.get("result") or "").strip().replace("\n", " ")
            lines.append(f"[result:{e.get('tool','?')}] {body[:280]}")
        else:
            lines.append(f"[{role}] {(e.get('text') or '').strip()[:400]}")
    if dropped:
        lines.insert(0, f"[… {dropped} earlier event(s) omitted …]")
    out = "\n".join(lines)
    # Second bound: a few huge results can blow the budget even inside the
    # event window. Trim from the FRONT so the newest events always survive.
    if max_chars and len(out) > max_chars:
        out = "[… truncated …]\n" + out[-max_chars:]
    return out


class NextActionClosed:
    name = "next_action_closed"
    description = "Rank a supplied candidate set of next tool calls"
    implemented = True
    dataset = "next_action"

    def prompt(self, sample: Sample) -> list[Message]:
        cands = sample.payload["candidates"]
        listing = "\n".join(f"{i}. {c}" for i, c in enumerate(cands))
        return [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": (
                    f"Session so far:\n{_render_trajectory(sample.payload['events'])}\n\n"
                    f"Candidate next calls:\n{listing}\n\n"
                    'Rank the 3 most likely, best first. Reply exactly: {"ranked":[<index>,<index>,<index>]}'
                ),
            },
        ]

    def parse(self, text: str) -> Prediction:
        data = extract_json(text)
        if isinstance(data, dict):
            data = data.get("ranked")
        if not isinstance(data, list):
            return Prediction(ranked=[], raw=text, valid=False, error="no ranked list")
        # Indices are what we asked for; tolerate a model that echoes strings.
        return Prediction(ranked=[d for d in data if isinstance(d, (int, str))], raw=text)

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


class NextActionOpen:
    name = "next_action_open"
    description = "Generate the next tool call and arguments from scratch"
    implemented = True
    dataset = "next_action"

    def __init__(self, tools: list[str] | None = None) -> None:
        self.tools = tools or ["read", "grep", "find", "ls", "list_symbols", "read_symbol"]

    def prompt(self, sample: Sample) -> list[Message]:
        return [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": (
                    f"Session so far:\n{_render_trajectory(sample.payload['events'])}\n\n"
                    f"Available read-only tools: {', '.join(self.tools)}\n\n"
                    "Give the 3 most likely next calls, best first. Reply exactly:\n"
                    '{"ranked":[{"tool":"read","args":{"path":"..."}}]}'
                ),
            },
        ]

    def parse(self, text: str) -> Prediction:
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

    def score(self, pred: Prediction, sample: Sample) -> dict[str, float]:
        s = topk_scores(pred.ranked, sample.label)
        # Tool-name-only credit, scored separately: composing the right call is
        # a strictly harder task than naming the right tool, and collapsing the
        # two hides which half a model is failing.
        want_tool = str(sample.label).split(" ", 1)[0]
        got = [str(r).split(" ", 1)[0] for r in pred.ranked]
        s["tool_top1"] = float(bool(got) and got[0] == want_tool)
        s["tool_top3"] = float(want_tool in got[:3])
        s["valid"] = float(pred.valid)
        return s
