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


def _path_in(call: str) -> str | None:
    """The file path inside a canonical call string, if it has one."""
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
    model_roles = ("chat", "embedding", "reranking")

    def query_and_documents(self, sample: Sample) -> tuple[str, list[str]]:
        """Ranking view: the trajectory is the query, the candidates the docs.

        Lets an encoder attempt the same task as a chat model, which is the
        comparison worth making — a 0.6B reranker against a 7B generator."""
        return (_render_trajectory(sample.payload["events"]), sample.payload["candidates"])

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
    model_roles = ("chat",)

    def __init__(self, tools: list[str] | None = None) -> None:
        self.tools = tools or ["read", "grep", "find", "ls", "list_symbols", "read_symbol"]

    def prompt(self, sample: Sample) -> list[Message]:
        # The corpus's own vocabulary wins over the default: see the note in
        # datasets/events.py on why a hardcoded list pins accuracy at zero.
        tools = sample.payload.get("tools") or self.tools
        return [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": (
                    f"Session so far:\n{_render_trajectory(sample.payload['events'])}\n\n"
                    f"Available read-only tools: {', '.join(tools)}\n\n"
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
        # Tool names compare case-insensitively. `canonical()` already sorts
        # argument keys, so normalising case is the same kind of harmless
        # canonicalisation — and a dispatcher would do it anyway. Measured:
        # qwen2.5:7b answers "read" when the Claude corpus says "Read", which
        # is a spelling difference, not a wrong tool. No harness in use here
        # has two tools differing only by case.
        want_tool = str(sample.label).split(" ", 1)[0].lower()
        got = [str(r).split(" ", 1)[0].lower() for r in pred.ranked]
        s["tool_top1"] = float(bool(got) and got[0] == want_tool)
        s["tool_top3"] = float(want_tool in got[:3])
        # Exact-call match also requires reproducing every argument — for a
        # Claude `Read` that includes byte offsets, which nothing could guess.
        # Naming the right FILE is the outcome a prefetcher actually needs, so
        # it is scored on its own rather than hidden inside the exact match.
        want_path = _path_in(str(sample.label))
        got_paths = [_path_in(str(r)) for r in pred.ranked]
        if want_path:
            s["path_top1"] = float(bool(got_paths) and got_paths[0] == want_path)
            s["path_top3"] = float(want_path in got_paths[:3])
        s["valid"] = float(pred.valid)
        return s


# ---------------------------------------------------------------------------
# Baselines (mandatory per taxonomy)
# ---------------------------------------------------------------------------

def next_action_keyword_baseline(candidates: list[str]) -> str:
    """Keyword-based next-action baseline: pick the most frequent tool.

    Very simple: return the most common tool name from the candidate set.
    """
    if not candidates:
        return 'read'
    return max(set(candidates), key=candidates.count)


def next_action_fsm_baseline(candidates: list[str], events: list) -> str:
    """FSM-style next-action baseline: pick tool based on recent event patterns.

    Looks at the most recent tool calls and returns the most likely next tool.
    """
    recent_tools = [e.tool for e in events[-6:] if e.role == 'toolCall']
    if recent_tools:
        # Return the most recent tool as a simple prediction
        return recent_tools[-1]
    return candidates[0] if candidates else 'read'


# Export baselines
__all__ = ['NextActionClosed', 'NextActionOpen', 'next_action_keyword_baseline', 'next_action_fsm_baseline']
