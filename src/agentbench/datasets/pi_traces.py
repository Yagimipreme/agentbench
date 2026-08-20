"""pi session JSONL -> normalised events.

Format (verified against real traces, pi 0.84.2):

  assistant message -> content[] items of {"type":"toolCall","id","name","arguments"}
  tool result       -> message {"role":"toolResult","toolCallId","toolName","content","isError","timestamp"}

`toolCallId` is the join key, and it is the reason to read pi's own JSONL rather
than a control-plane rendering of it: Hive's `agent_session_events` carries tool
args and results but no call id, while its `agent-events.jsonl` carries the id
and lifecycle timings but no args. Neither can be joined to the other.

Timestamps are epoch milliseconds. Note the assistant-message timestamp
PRECEDES token generation, so (result_ts - call_ts) is generation + execution,
NOT tool latency — measure execution with the workload layer instead.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from .events import Event, Session, flatten_content, parse_args

name = "pi"


def iter_events(path: Path) -> Iterator[Event]:
    for line in path.read_text(errors="replace").splitlines():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if e.get("type") != "message":
            continue
        m = e.get("message") or {}
        role, ts = m.get("role"), m.get("timestamp")
        ts = float(ts) if isinstance(ts, (int, float)) else None
        if role == "assistant":
            for c in m.get("content") or []:
                if not isinstance(c, dict):
                    continue
                if c.get("type") == "toolCall":
                    yield Event(
                        "toolCall", ts,
                        tool=c.get("name"), call_id=c.get("id"),
                        args=parse_args(c.get("arguments")),
                    )
                elif c.get("type") == "text" and c.get("text"):
                    yield Event("assistant", ts, text=c["text"])
        elif role == "toolResult":
            yield Event(
                "toolResult", ts,
                tool=m.get("toolName"), call_id=m.get("toolCallId"),
                result=flatten_content(m.get("content"))[:4000],
                is_error=bool(m.get("isError")),
            )
        elif role == "user":
            for c in m.get("content") or []:
                if isinstance(c, dict) and c.get("text"):
                    yield Event("user", ts, text=c["text"])


def sessions(root: Path | None = None, *, limit: int | None = None) -> Iterator[Session]:
    root = root or default_root()
    files = sorted(root.glob("*/*.jsonl")) or sorted(root.glob("*.jsonl"))
    for f in files[:limit]:
        evs = list(iter_events(f))
        if evs:
            yield Session(id=f.parent.name, source=name, events=evs)


def default_root() -> Path:
    return Path.home() / ".pi" / "agent" / "sessions"
