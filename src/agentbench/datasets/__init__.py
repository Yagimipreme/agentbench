"""Trace sources: one adapter per agent harness, one normalised schema.

Mirrors the provider layer. Adding a harness — Hive's transcripts, Codex,
Aider — is a small adapter that yields `Event`s; nothing downstream changes.
"""

from __future__ import annotations

from pathlib import Path

from . import claude_traces, pi_traces
from .builders import BUILDERS, build_samples
from .events import READ_ONLY, Event, Session, next_action_samples

SOURCES = {
    pi_traces.name: pi_traces,
    claude_traces.name: claude_traces,
}


def load_sessions(source: str, root: Path | None = None, **kw) -> list[Session]:
    if source not in SOURCES:
        raise KeyError(f"unknown source {source!r} (known: {', '.join(sorted(SOURCES))})")
    return list(SOURCES[source].sessions(root, **kw))


def default_session_dir(source: str = "pi") -> Path:
    return SOURCES[source].default_root()


__all__ = [
    "BUILDERS", "READ_ONLY", "SOURCES", "Event", "Session", "build_samples",
    "default_session_dir", "load_sessions", "next_action_samples",
]
