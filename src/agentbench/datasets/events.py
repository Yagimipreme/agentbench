"""One normalised trajectory schema, many agent harnesses.

The insight this module encodes: pi, Claude Code and Hive all record the same
underlying thing — an ordered stream of tool calls, their results, and the text
around them — in three different shapes. Normalise once and every capability,
scorer and split works on all of them.

An adapter's only job is to yield `Event`s. Sample construction, candidate
pools, grouping and labelling live here, so a new harness costs one small file
and inherits everything else.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any, Protocol

from ..capabilities.base import Sample
from ..capabilities.next_action import canonical

# Read-only tool names across harnesses. Deliberately a union: an adapter maps
# its own vocabulary onto these, and anything unmapped is treated as effectful.
READ_ONLY = {
    # pi
    "read", "grep", "find", "ls", "list_symbols", "read_symbol",
    # Claude Code
    "Read", "Grep", "Glob", "NotebookRead",
}

_REDACT = {"token", "api_key", "apikey", "password", "secret", "authorization", "credential"}


def redact(args: dict) -> dict:
    return {k: ("<redacted>" if k.lower() in _REDACT else v) for k, v in args.items()}


@dataclass
class Event:
    """One step of a trajectory, harness-independent."""

    role: str  # "toolCall" | "toolResult" | "assistant" | "user"
    ts: float | None = None  # epoch ms, normalised by the adapter
    tool: str | None = None
    call_id: str | None = None
    args: dict[str, Any] = field(default_factory=dict)
    result: str | None = None
    is_error: bool = False
    text: str | None = None

    def as_prompt_dict(self) -> dict:
        """The shape the capability prompts render."""
        return {
            "role": self.role,
            "tool": self.tool,
            "args": self.args,
            "result": self.result,
            "is_error": self.is_error,
            "text": self.text,
        }


@dataclass
class Session:
    id: str
    source: str  # "pi" | "claude" | ...
    events: list[Event]


class TraceSource(Protocol):
    name: str

    def sessions(self, root: Any) -> Iterator[Session]: ...
    def default_root(self) -> Any: ...


def next_action_samples(
    sessions: Iterable[Session],
    *,
    read_only: bool = True,
    min_prefix: int = 4,
    n_candidates: int = 8,
) -> list[Sample]:
    """One sample per tool call: the prefix before it, labelled with the call.

    `group` is the session id, so a grouped split keeps a whole trajectory on
    one side and no prefix can leak its own continuation.

    The candidate pool is drawn from calls that really occurred in this corpus,
    so distractors are plausible. Synthetic distractors make the task easy in a
    way that does not transfer.
    """
    sessions = list(sessions)
    pool: set[str] = set()
    # The tool NAMES this corpus actually uses. Harnesses disagree on spelling
    # (pi "read" vs Claude Code "Read"), so a hardcoded vocabulary makes the
    # open-generation task unwinnable on the other source: the prompt offers
    # names the labels can never contain, and tool accuracy is pinned at zero
    # for reasons that have nothing to do with the model.
    vocab: set[str] = set()
    for s in sessions:
        for e in s.events:
            if e.role == "toolCall" and (not read_only or e.tool in READ_ONLY):
                pool.add(canonical(e.tool or "?", e.args))
                if e.tool:
                    vocab.add(e.tool)
    ordered_pool = sorted(pool)
    ordered_vocab = sorted(vocab)

    out: list[Sample] = []
    for s in sessions:
        for i, e in enumerate(s.events):
            if e.role != "toolCall" or i < min_prefix:
                continue
            if read_only and e.tool not in READ_ONLY:
                continue
            label = canonical(e.tool or "?", e.args)
            distractors = [c for c in ordered_pool if c != label][: max(0, n_candidates - 1)]
            out.append(
                Sample(
                    id=f"{s.id}:{i}",
                    group=s.id,
                    payload={
                        "events": [ev.as_prompt_dict() for ev in s.events[:i]],
                        "candidates": sorted([label, *distractors]),
                        "tools": ordered_vocab,
                    },
                    label=label,
                    meta={"tool": e.tool, "source": s.source},
                )
            )
    return out


def parse_args(raw: Any) -> dict:
    """Tool arguments arrive as a dict OR a JSON string, depending on harness
    and provider. Assuming one shape crashes on the other."""
    if isinstance(raw, dict):
        return redact(raw)
    try:
        v = json.loads(raw or "{}")
    except (json.JSONDecodeError, TypeError):
        return {}
    return redact(v) if isinstance(v, dict) else {}


def flatten_content(content: Any) -> str:
    """Tool results are a string, a list of blocks, or a dict. Flatten to text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for b in content:
            if isinstance(b, dict):
                parts.append(b.get("text") or b.get("content") or "")
            else:
                parts.append(str(b))
        return "\n".join(str(p) for p in parts)
    return json.dumps(content) if content is not None else ""
