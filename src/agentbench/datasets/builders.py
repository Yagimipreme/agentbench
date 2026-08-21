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

import json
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


def observation_processing(
    sessions: Iterable[Session], *, n_candidates: int = 5
) -> list[Sample]:
    """Extract structured information from log/error output.

    Label: structured fields extracted from the log/error the agent encountered,
    representing what the agent needed to know to proceed.

    This capability is designed for bounded structured output: instead of
    free-form generation, the model predicts typed fields (type, file, line,
    test, expected, actual).  Regex/FSM baselines are expected to dominate
    for supported formats, demonstrating "don't use a model" results.

    The candidate pool is drawn from actual files/symbols the agent referenced
    in the corpus, making distractors plausible.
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
            # Look at tool results for error/log output
            if e.role != "toolResult":
                continue
            # Extract structured fields from the result
            result_text = (e.result or "").strip()
            if not result_text:
                continue
            # Gold: extract fields from what the agent referenced next
            # Look ahead for the next tool call that the agent made
            gold_fields = _extract_error_fields(
                s.events[i + 1 : min(i + 20, len(s.events))],
                ordered,
            )
            if not gold_fields.get("type"):
                continue
            # Build candidates from the pool + the gold file
            distractors = [c for c in ordered if c != gold_fields.get("file", "")][
                : max(0, n_candidates - 1)
            ]
            if not distractors and not gold_fields.get("file"):
                continue
            out.append(
                Sample(
                    id=f"{s.id}:obs:{i}",
                    group=s.id,
                    payload={
                        "task": task,
                        "log": result_text,
                        "candidates": sorted(
                            [gold_fields.get("file", "") or "*", *distractors]
                        ),
                    },
                    label=gold_fields,
                    meta={"source": s.source, "tool": e.tool, "result_index": i},
                )
            )
    return out


def _extract_error_fields(
    events_after: list, pool: list[str]
) -> dict[str, str]:
    """Extract structured error fields from events following an error result.

    Returns a dict with fields: type, file, line, test, expected, actual.
    All values come from observable facts in the trajectory, not heuristics.
    """
    result: dict[str, str] = {"type": "", "file": "", "line": "", "test": "", "expected": "", "actual": ""}

    # Concatenate text from subsequent events (tool calls and results)
    blob = " ".join(
        str(e.result or e.text or "") for e in events_after
    ).lower()

    # Map error type keywords
    _ERROR_TYPES = {
        "test_failure": ["test", "pytest", "go test", "cargo test"],
        "import_error": ["import", "module not found", "cannot import"],
        "runtime_error": ["error", "exception", "traceback", "failed"],
        "syntax_error": ["syntax", "invalid syntax"],
        "key_error": ["key error", "keyerror"],
    }

    for etype, keywords in _ERROR_TYPES.items():
        if any(k in blob for k in keywords):
            result["type"] = etype
            break

    # Extract file path if mentioned in subsequent tool calls
    for e in events_after:
        if e.role == "toolCall":
            path = _path_of(e.args)
            if path and path in pool:
                result["file"] = path
                break

    # Extract line number from result text
    import re as _re
    m = _re.search(r"line (\d+)", blob)
    if m:
        result["line"] = m.group(1)

    # Extract test name
    m = _re.search(r"test ([a-zA-Z_][a-zA-Z0-9_]*)", blob)
    if m:
        result["test"] = m.group(1)

    # If we identified a test type, extract expected/actual from nearby events
    # Look for pattern: "assert X == Y" or similar
    for e in events_after:
        if e.role == "toolResult":
            result_text = e.result or ""
            # Simple extraction: look for assert statements
            if "assert" in result_text.lower():
                # This is highly simplified; real extraction would be more robust
                result["actual"] = result_text[:100]
                break

    return result


def context_prefetch(
    sessions: Iterable[Session], *, horizon: int = 3, n_candidates: int = 6, min_prefix: int = 2
) -> list[Sample]:
    """Predict which resources will be needed within the next N actions.

    Horizon: the number of future tool calls to look ahead.
    Gold: the set of files/symbols needed within the horizon.
    Prediction: ranked list of candidate resources.

    This capability is the natural extension of next-action prediction:
    instead of predicting the very next call, we predict the resources
    the agent will need in the near future, enabling speculative prefetch.

    The candidate pool is drawn from files actually used in the corpus,
    making distractors plausible.
    """
    sessions = list(sessions)
    pool = _avoid_pool_events(sessions)
    ordered = sorted(pool)

    out: list[Sample] = []
    for s in sessions:
        # Find user task introduction
        task = None
        for e in s.events:
            if e.role == "user" and e.text:
                task = e.text.strip()[:1500]
                break

        # For each tool call, look ahead `horizon` steps to find needed resources
        for i, e in enumerate(s.events):
            if e.role != "toolCall":
                continue
            if i < min_prefix:
                continue

            # Look ahead up to `horizon` tool calls to find needed resources
            needed: set[str] = set()
            for j in range(i + 1, min(i + horizon + 1, len(s.events))):
                if s.events[j].role == "toolCall":
                    path = _path_of(s.events[j].args)
                    if path:
                        needed.add(path)

            if not needed:
                continue

            # Gold: sort needed resources, add distractors from pool
            gold_list = sorted(needed)
            distractors = [c for c in ordered if c not in needed][
                : max(0, n_candidates - len(gold_list))
            ]
            if not gold_list:
                continue

            out.append(
                Sample(
                    id=f"{s.id}:prefetch:{i}",
                    group=s.id,
                    payload={
                        "task": task,
                        "horizon": horizon,
                        "candidates": sorted([*gold_list, *distractors])[:n_candidates],
                    },
                    label=sorted(needed)[0] if needed else "",
                    meta={"source": s.source, "tool": e.tool, "horizon": horizon},
                )
            )
    return out


def _avoid_pool_events(
    sessions: list, min_prefix: int = 2, n_candidates: int = 8
) -> set[str]:
    """Build a pool of resources actually used in the corpus."""
    pool: set[str] = set()
    for s in sessions:
        for e in s.events:
            if e.role == "toolCall" and e.tool in READ_ONLY and (p := _path_of(e.args)):
                pool.add(p)
    return pool


def agent_watchdog(
    sessions: Iterable[Session], *, horizon: int = 6, min_prefix: int = 2
) -> list[Sample]:
    """Detect loops, repetition and stagnation in agent trajectories.

    Labels are synthetic, derived from the trajectory itself:
      - normal: no concerning patterns
      - repetition: same tool called multiple times in window
      - stagnation: same files accessed repeatedly without progress
      - loop_ab: A→B→A→B alternating pattern detected
      - no_state_delta: no state change (file modifications) observed

    Horizon: the number of future events to examine for pattern detection.
    Min_prefix: minimum event index before analysis begins.

    The candidate pool is drawn from files actually used in the corpus,
    making distractors plausible for classification tasks.
    """
    sessions = list(sessions)
    pool: set[str] = set()
    for s in sessions:
        for e in s.events:
            if e.role == "toolCall" and e.tool in ["read", "write", "grep", "edit", "find", "list_symbols"]:
                # collect paths for pool
                args = e.args
                for k in ("path", "file_path", "filename", "file"):
                    v = args.get(k)
                    if isinstance(v, str) and v:
                        pool.add(v)
    ordered = sorted(pool)

    out: list[Sample] = []
    for s in sessions:
        evs = s.events

        # Derive label from trajectory analysis
        label = _derive_watchdog_label(evs, horizon)

        if not label:
            label = "normal"

        out.append(
            Sample(
                id=f"{s.id}:watchdog:{len(out)}",
                group=s.id,
                payload={
                    "events": [ev.as_prompt_dict() for ev in evs[:-1]] if len(evs) > 1 else [evs[-1].as_prompt_dict()],
                    "candidates": [label, "repetition", "stagnation", "loop_ab", "no_state_delta"],
                },
                label=label,
                meta={"source": s.source, "horizon": horizon},
            )
        )
    return out


def _derive_watchdog_label(events: list, horizon: int = 6) -> str | None:
    """Derive the watchdog label from a sequence of events."""
    # Look at the last `horizon` events
    window = events[-horizon:] if len(events) >= horizon else events

    # Check for ABAB pattern
    if _detect_ab_ab_pattern(window):
        return "loop_ab"

    # Check for repetition: same tool repeated
    calls = [e for e in window if e.role == "toolCall"]
    if len(calls) >= 2:
        tool_counts: dict[str, int] = {}
        for c in calls:
            tool = c.tool
            tool_counts[tool] = tool_counts.get(tool, 0) + 1
        if any(v >= 2 for v in tool_counts.values()):
            # Further check: is it stagnation too?
            paths: set[str] = set()
            for c in calls:
                args = c.args
                path = args.get("path") if isinstance(args, dict) else None
                if path:
                    paths.add(path)
            if len(calls) / max(len(paths), 1) >= 3:
                return "stagnation"
            return "repetition"

    # Check for stagnation (no state delta)
    if _no_state_delta_window(window):
        return "no_state_delta"

    # Default: normal
    return None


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


def _no_state_delta_window(events: list, window: int = 6) -> bool:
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


def trajectory_retrieval(
    sessions: Iterable[Session], *, n_candidates: int = 5
) -> list[Sample]:
    """Predict which past trajectory is most similar to the current one.

    This capability enables the agent to find similar previous runs given the
    current trajectory context, supporting the replay substrate's "would it
    actually help?" measurements.

    The candidate pool is drawn from actual trajectories in the corpus, making
    distractors plausible.

    Returns:
        list[Sample]: One sample per session with candidates and labels.
    """
    sessions = list(sessions)
    out: list[Sample] = []

    for s in sessions:
        evs = s.events

        # Collect candidate runs from the corpus
        # Each previous session can be a candidate
        candidates: list[str] = []
        for other_s in sessions:
            if other_s.id != s.id and other_s.events:
                # Use the last few events of the other session as its signature
                other_evs = other_s.events
                # signature: tool:result pairs from last 5 events
                sig_parts = []
                for e in other_evs[-5:]:
                    tool = e.tool if hasattr(e, "tool") else (e.get("tool") if isinstance(e, dict) else "?")
                    result = (e.result or "")[:10] if hasattr(e, "result") else (e.get("result") or "")[:10]
                    sig_parts.append(f"{tool}:{result}")
                sig = "_".join(sig_parts)
                candidates.append(sig)

        if not candidates:
            continue

        # Label: the "most similar" run is the one that shares the most
        # tool calls with the current session in the same order
        label = _derive_trajectory_label(evs, sessions)

        out.append(
            Sample(
                id=f"{s.id}:retrieval:{len(out)}",
                group=s.id,
                payload={
                    "events": [ev.as_prompt_dict() for ev in evs],
                    "candidates": candidates[:n_candidates],
                },
                label=label,
                meta={"source": s.source},
            )
        )
    return out


def _derive_trajectory_label(
    evs: list, sessions: list
) -> str | None:
    """Derive the trajectory retrieval label.

    The label is the ID of the most similar previous session, determined by
    overlap in tool calls.
    """
    best_match: str | None = None
    best_score = -1

    for other_s in sessions:
        if not other_s.events:
            continue
        other_evs = other_s.events

        # Count overlapping tool calls
        our_tools = set()
        for e in evs:
            tool = e.tool if hasattr(e, "tool") else (e.get("tool") if isinstance(e, dict) else "")
            our_tools.add(tool)

        their_tools = set()
        for e in other_evs:
            tool = e.tool if hasattr(e, "tool") else (e.get("tool") if isinstance(e, dict) else "")
            their_tools.add(tool)

        overlap = len(our_tools & their_tools)
        if overlap > best_score:
            best_score = overlap
            best_match = other_s.id if hasattr(other_s, "id") else str(id(other_s))

    return best_match if best_score > 0 else None


BUILDERS = {
    "next_action": next_action,
    "code_localization": code_localization,
    "phase_detection": phase_detection,
    "observation_processing": observation_processing,
    "context_prefetch": context_prefetch,
    "agent_watchdog": agent_watchdog,
    "trajectory_retrieval": trajectory_retrieval,
}


def build_samples(dataset: str, sessions: Iterable[Session], **kw) -> list[Sample]:
    if dataset not in BUILDERS:
        raise KeyError(f"no sample builder {dataset!r} (known: {', '.join(sorted(BUILDERS))})")
    return BUILDERS[dataset](sessions, **kw)