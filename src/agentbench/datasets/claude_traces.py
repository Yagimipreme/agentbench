"""Claude Code transcripts -> normalised events.

Format (verified against real transcripts, 2026-08-20):

  {"type":"assistant","timestamp":"<ISO8601>","message":{"content":[
      {"type":"tool_use","id":"toolu_…","name":"Read","input":{…}}]}}
  {"type":"user","timestamp":"<ISO8601>","message":{"content":[
      {"type":"tool_result","tool_use_id":"toolu_…","content":…,"is_error":false}]}}

`id`/`tool_use_id` is the join key. Timestamps are ISO-8601 here, where pi uses
epoch milliseconds — normalised to epoch ms by this adapter so downstream code
never branches on provenance.

A CAVEAT WORTH KNOWING BEFORE USING THIS CORPUS. In permissive modes Claude
Code is steered toward doing file reads through `Bash` (`cat`, `sed -n`,
`grep`) rather than the `Read` tool. On this machine that shows as 6,574 Bash
calls against 587 Read. So "read-only tool call" undercounts real read
intent here, and a next-read-tool benchmark built only on `Read` is measuring a
minority of the reads that actually happened. `bash_reads=True` recovers them.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

from .events import Event, Session, flatten_content, parse_args

name = "claude"

# Bash invocations that only observe. Anchored and conservative: anything with a
# redirect, pipe-to-writer, or an unlisted head command is treated as effectful.
_READONLY_BASH = re.compile(
    r"^\s*(cat|head|tail|sed\s+-n|grep|rg|ls|find|wc|stat|file|jq|column|sort|uniq|cut|awk)\b"
)
_EFFECTFUL = re.compile(r"(>>?|\brm\b|\bmv\b|\bcp\b|\btee\b|\bmkdir\b|\bgit\s+(add|commit|push)\b)")


def _epoch_ms(ts: str | None) -> float | None:
    if not ts:
        return None
    try:
        # Python 3.11+ fromisoformat parses the trailing 'Z' directly.
        return datetime.fromisoformat(ts).timestamp() * 1000
    except ValueError:
        return None


def _bash_is_read_only(cmd: str) -> bool:
    return bool(_READONLY_BASH.match(cmd or "")) and not _EFFECTFUL.search(cmd or "")


def iter_events(path: Path, *, bash_reads: bool = False) -> Iterator[Event]:
    for line in path.read_text(errors="replace").splitlines():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:  # a truncated tail line is normal
            continue
        kind, ts = e.get("type"), _epoch_ms(e.get("timestamp"))
        msg = e.get("message") or {}
        content = msg.get("content")
        if kind == "assistant" and isinstance(content, list):
            for c in content:
                if not isinstance(c, dict):
                    continue
                if c.get("type") == "tool_use":
                    tool = c.get("name")
                    args = parse_args(c.get("input"))
                    # Reclassify an observing Bash call as a read, so the corpus
                    # reflects read INTENT rather than which tool spelled it.
                    if bash_reads and tool == "Bash" and _bash_is_read_only(str(args.get("command", ""))):
                        tool = "Grep"
                    yield Event("toolCall", ts, tool=tool, call_id=c.get("id"), args=args)
                elif c.get("type") == "text" and c.get("text"):
                    yield Event("assistant", ts, text=c["text"])
        elif kind == "user" and isinstance(content, list):
            for c in content:
                if not isinstance(c, dict):
                    continue
                if c.get("type") == "tool_result":
                    yield Event(
                        "toolResult",
                        ts,
                        call_id=c.get("tool_use_id"),
                        result=flatten_content(c.get("content"))[:4000],
                        is_error=bool(c.get("is_error")),
                    )
                elif c.get("type") == "text" and c.get("text"):
                    yield Event("user", ts, text=c["text"])
        elif kind == "user" and isinstance(content, str):
            yield Event("user", ts, text=content)


def sessions(root: Path | None = None, *, bash_reads: bool = False, limit: int | None = None) -> Iterator[Session]:
    root = root or default_root()
    files = sorted(root.glob("*/*.jsonl")) or sorted(root.glob("*.jsonl"))
    for f in files[:limit]:
        evs = list(iter_events(f, bash_reads=bash_reads))
        if evs:
            # Project dir + file stem: transcripts from one repo are more alike
            # than transcripts across repos, but each file is still one session.
            yield Session(id=f"{f.parent.name}/{f.stem[:8]}", source=name, events=evs)


def default_root() -> Path:
    return Path.home() / ".claude" / "projects"
