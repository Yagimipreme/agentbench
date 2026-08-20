"""Sample builders: one per capability shape.

WHY THIS MODULE EXISTS. Every capability used to be fed `next_action_samples`
regardless of what it needed. `code_localization` crashed on the missing
payload key, which was the lucky outcome; `phase_detection` did not crash — it
compared a phase label against a canonical tool call, so a PERFECT answer
scored 0.00 and the harness reported it as a result. A capability now declares
its builder and the runner refuses to pair mismatched ones.

LABELS COME FROM WHAT THE AGENT ACTUALLY DID NEXT, never from a heuristic
guess about intent. Scoring a model against a regex would measure agreement
with the regex — and if the regex were trustworthy, the model would be
unnecessary. Every label below is an observable fact about the continuation of
the trajectory.
"""

from __future__ import annotations

from collections.abc import Iterable

from ..capabilities.base import Sample
from .events import READ_ONLY, Session
from .events import next_action_samples as _next_action

# Tool-name families, by observable effect rather than by harness vocabulary.
_EDIT = {"edit", "write", "Edit", "Write", "NotebookEdit", "MultiEdit", "apply_patch"}
_VERIFY_HINT = ("test", "pytest", "go test", "cargo test", "npm test", "build", "lint", "vet")


def _path_of(args: dict) -> str | None:
    for k in ("path", "file_path", "filename", "file"):
        v = args.get(k)
        if isinstance(v, str) and v:
            return v
    return None


def next_action(sessions: Iterable[Session], **kw) -> list[Sample]:
    """Predict the next tool call. Label: the call that actually followed."""
    return _next_action(sessions, **kw)


def code_localization(
    sessions: Iterable[Session], *, n_candidates: int = 10, min_prefix: int = 2
) -> list[Sample]:
    """Rank files by relevance to the user's request.

    Label: the file the agent actually opened next. That is a real preference
    expressed by a capable agent with the whole repo available — a weaker signal
    than a human relevance judgement, but an honest and checkable one.
    """
    sessions = list(sessions)
    pool: set[str] = set()
    for s in sessions:
        for e in s.events:
            if e.role == "toolCall" and e.tool in READ_ONLY and (p := _path_of(e.args)):
                pool.add(p)
    ordered = sorted(pool)

    out: list[Sample] = []
    for s in sessions:
        task: str | None = None
        for i, e in enumerate(s.events):
            if e.role == "user" and e.text:
                task = e.text.strip()[:1500]
                continue
            if not task or i < min_prefix:
                continue
            if e.role != "toolCall" or e.tool not in READ_ONLY:
                continue
            gold = _path_of(e.args)
            if not gold:
                continue
            distractors = [c for c in ordered if c != gold][: max(0, n_candidates - 1)]
            if not distractors:
                continue
            out.append(
                Sample(
                    id=f"{s.id}:loc:{i}",
                    group=s.id,
                    payload={"task": task, "candidates": sorted([gold, *distractors])},
                    label=gold,
                    meta={"source": s.source, "tool": e.tool},
                )
            )
    return out


def _phase_of(events: list) -> str | None:
    """The phase implied by what the agent did NEXT.

    Observable, not interpretive:
      stuck       - the same call repeated and erroring
      verify      - ran a test/build/lint command
      edit        - wrote or modified a file
      exploration - only read-only calls
    Order matters: a window containing both an edit and a test is `verify`,
    because the verification is the later, defining act.
    """
    calls = [e for e in events if e.role == "toolCall"]
    if not calls:
        return None
    errs = [e for e in events if e.role == "toolResult" and e.is_error]
    sigs = [f"{e.tool}:{sorted(e.args.items())!r}" for e in calls]
    if len(errs) >= 2 and len(set(sigs)) < len(sigs):
        return "stuck"
    blob = " ".join(str(e.args.get("command", "")) + " " + (e.tool or "") for e in calls).lower()
    if any(h in blob for h in _VERIFY_HINT):
        return "verify"
    if any(e.tool in _EDIT for e in calls):
        return "edit"
    if all(e.tool in READ_ONLY for e in calls):
        return "exploration"
    return None


def phase_detection(
    sessions: Iterable[Session], *, window: int = 6, stride: int = 4
) -> list[Sample]:
    """Classify the agent's phase from recent activity.

    Label: the phase implied by the NEXT `window` events, so the task is
    genuinely predictive rather than a restatement of the prompt.
    """
    out: list[Sample] = []
    for s in list(sessions):
        evs = s.events
        for i in range(window, len(evs) - window, stride):
            label = _phase_of(evs[i : i + window])
            if label is None:
                continue
            out.append(
                Sample(
                    id=f"{s.id}:phase:{i}",
                    group=s.id,
                    payload={"events": [e.as_prompt_dict() for e in evs[max(0, i - window) : i]]},
                    label=label,
                    meta={"source": s.source},
                )
            )
    return out


BUILDERS = {
    "next_action": next_action,
    "code_localization": code_localization,
    "phase_detection": phase_detection,
}


def build_samples(dataset: str, sessions: Iterable[Session], **kw) -> list[Sample]:
    if dataset not in BUILDERS:
        raise KeyError(f"no sample builder {dataset!r} (known: {', '.join(sorted(BUILDERS))})")
    return BUILDERS[dataset](sessions, **kw)
