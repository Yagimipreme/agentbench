"""Build samples from pi session JSONL.

Field names verified against real traces (pi 0.84.2):

  assistant message -> content[] items of {"type":"toolCall","id","name","arguments"}
  tool result       -> message {"role":"toolResult","toolCallId","toolName","content","isError","timestamp"}

`toolCallId` is the join key, and it is the reason to read pi's own JSONL rather
than a control-plane rendering of it: Hive's `agent_session_events` carries
tool args and results but no call id, while its `agent-events.jsonl` carries the
id and lifecycle timings but no args. Neither can be joined to the other.

Timestamps are epoch milliseconds. Note that the assistant-message timestamp
precedes token generation, so (result_ts - call_ts) is generation + execution,
NOT tool latency — measure execution with the workload layer instead.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from ..capabilities.base import Sample
from ..capabilities.next_action import canonical

READ_ONLY = {"read", "grep", "find", "ls", "list_symbols", "read_symbol"}

# Argument keys whose values are dropped before a trace leaves the machine.
_REDACT = {"token", "api_key", "apikey", "password", "secret", "authorization", "credential"}


def _redact(args: dict) -> dict:
    return {k: ("<redacted>" if k.lower() in _REDACT else v) for k, v in args.items()}


def iter_events(path: Path) -> Iterator[dict]:
    """Flatten one session file into an ordered event stream."""
    for line in path.read_text(errors="replace").splitlines():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if e.get("type") != "message":
            continue
        m = e.get("message") or {}
        role, ts = m.get("role"), m.get("timestamp")
        if role == "assistant":
            for c in m.get("content") or []:
                if not isinstance(c, dict):
                    continue
                if c.get("type") == "toolCall":
                    # pi emits `arguments` as EITHER a JSON string or an already
                    # decoded dict, depending on the provider that produced the
                    # call. Assuming one shape crashes on the other.
                    raw_args = c.get("arguments")
                    if isinstance(raw_args, dict):
                        args = raw_args
                    else:
                        try:
                            args = json.loads(raw_args or "{}")
                        except (json.JSONDecodeError, TypeError):
                            args = {}
                    yield {
                        "role": "toolCall",
                        "id": c.get("id"),
                        "tool": c.get("name"),
                        "args": _redact(args if isinstance(args, dict) else {}),
                        "ts": ts,
                    }
                elif c.get("type") == "text" and c.get("text"):
                    yield {"role": "assistant", "text": c["text"], "ts": ts}
        elif role == "toolResult":
            content = m.get("content")
            yield {
                "role": "toolResult",
                "id": m.get("toolCallId"),
                "tool": m.get("toolName"),
                "result": content if isinstance(content, str) else json.dumps(content),
                "is_error": bool(m.get("isError")),
                "ts": ts,
            }
        elif role == "user":
            for c in m.get("content") or []:
                if isinstance(c, dict) and c.get("text"):
                    yield {"role": "user", "text": c["text"], "ts": ts}


def next_action_samples(
    session_dir: Path,
    *,
    read_only: bool = True,
    min_prefix: int = 4,
    n_candidates: int = 8,
) -> list[Sample]:
    """One sample per tool call: the prefix before it, labelled with the call.

    `group` is the session id, so a grouped split keeps a whole session on one
    side and no prefix of a trajectory can leak its own continuation.
    """
    samples: list[Sample] = []
    files = sorted(session_dir.glob("*/*.jsonl")) or sorted(session_dir.glob("*.jsonl"))
    # Candidate pool is drawn from real calls across the corpus, so distractors
    # are plausible rather than synthetic.
    pool: list[str] = []
    per_file: list[tuple[Path, list[dict]]] = []
    for f in files:
        evs = list(iter_events(f))
        per_file.append((f, evs))
        for e in evs:
            if e["role"] == "toolCall" and (not read_only or e["tool"] in READ_ONLY):
                pool.append(canonical(e["tool"], e["args"]))
    pool = sorted(set(pool))

    for f, evs in per_file:
        group = f.parent.name
        for i, e in enumerate(evs):
            if e["role"] != "toolCall" or i < min_prefix:
                continue
            if read_only and e["tool"] not in READ_ONLY:
                continue
            label = canonical(e["tool"], e["args"])
            distractors = [c for c in pool if c != label][: max(0, n_candidates - 1)]
            samples.append(
                Sample(
                    id=f"{group}:{i}",
                    group=group,
                    payload={"events": evs[:i], "candidates": sorted([label, *distractors])},
                    label=label,
                    meta={"tool": e["tool"], "file": str(f)},
                )
            )
    return samples


def default_session_dir() -> Path:
    return Path.home() / ".pi" / "agent" / "sessions"
