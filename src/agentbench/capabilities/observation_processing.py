"""Observe and structure extract from unfamiliar logs / error output.

Classify unfamiliar logs and error output into bounded categories with typed
fields. This is the P1 capability for observation processing — designed for
bounded structured output where regex/FSM baselines are expected to dominate.

Three scoring dimensions (each scored independently):
  1. event_type   — what kind of error/test/failure occurred
  2. file         — which file is relevant
  3. line         — which line number is relevant
  4. test         — which test name is referenced
  5. expected     — what was expected (if discernible)
  6. actual       — what was actual (if discernible)

Scoring is per-field: a model can score well on some fields and poorly on
others. This is intentional: it reveals where regex/FSM shine and where
LLMs add value.
"""

from __future__ import annotations

import re
from typing import Any

from ..providers.base import Message
from .base import Prediction, Sample, extract_json, topk_scores


# ---------------------------------------------------------------------------
# Prompt / parsing / scoring
# ---------------------------------------------------------------------------

PHASES = ("exploration", "edit", "verify", "recover")


class ObservationProcessing:
    name = "observation_processing"
    description = "Classify unfamiliar logs and error output into bounded categories"
    implemented = True
    dataset = "observation_processing"
    model_roles = ("chat",)

    # ------------------------------------------------------------------
    # Prompt
    # ------------------------------------------------------------------

    def prompt(self, sample: Sample) -> list[Message]:
        candidates = sample.payload.get("candidates", [])
        listing = "\n".join(f"{i}. {c}" for i, c in enumerate(candidates))
        return [
            {"role": "system", "content": "You extract structured information from log/error output. JSON only, no prose."},
            {
                "role": "user",
                "content": (
                    f"Task: {sample.payload.get('task', '?')}\n\n"
                    f"Log / error output:\n{sample.payload.get('log', '')}\n\n"
                    f"Candidate files (may be * if none):\n{listing}\n\n"
                    'Reply exactly: {"type":"<error_type>","file":"<path_or_empty>","line":"<number_or_empty>","test":"<name_or_empty>","expected":"<or_empty>","actual":"<or_empty>"}'
                ),
            },
        ]

    # ------------------------------------------------------------------
    # Parse
    # ------------------------------------------------------------------

    def parse(self, text: str) -> Prediction:
        data = extract_json(text)
        if isinstance(data, dict):
            # Normalise: ensure every expected key exists with a string value
            fields: dict[str, str] = {}
            for key in ("type", "file", "line", "test", "expected", "actual"):
                val = data.get(key, "")
                fields[key] = str(val) if val is not None else ""
            return Prediction(ranked=[fields], raw=text, valid=True)
        # Last resort: a bare label with no JSON around it still carries the
        # answer, and refusing it would score formatting, not classification.
        hit = [k for k in PHASES if k in (text or "").lower()]
        if len(hit) == 1:
            return Prediction(ranked=[{"type": hit[0], "file": "", "line": "", "test": "", "expected": "", "actual": ""}], raw=text, valid=False)
        return Prediction(ranked=[], raw=text, valid=False, error="no structured output")

    # ------------------------------------------------------------------
    # Score
    # ------------------------------------------------------------------

    def score(self, pred: Prediction, sample: Sample) -> dict[str, float]:
        got = pred.ranked[0] if pred.ranked else {}
        label = sample.label if isinstance(sample.label, dict) else {}

        # Score each field individually (case-insensitive for type/file comparison)
        results: dict[str, float] = {}

        # event_type / type
        got_type = str(got.get("type", "")).lower()
        want_type = str(label.get("type", "")).lower()
        results["type_exact"] = float(got_type == want_type) if got_type and want_type else 0.0
        results["type_in_vocab"] = float(got_type in {t.lower() for t in ("test_failure", "import_error", "runtime_error", "syntax_error", "key_error")}) if got_type else 0.0

        # file
        got_file = str(got.get("file", "")).strip()
        want_file = str(label.get("file", "")).strip()
        results["file_exact"] = float(got_file == want_file) if got_file and want_file else 0.0

        # line
        got_line = str(got.get("line", "")).strip()
        want_line = str(label.get("line", "")).strip()
        results["line_match"] = float(got_line == want_line) if got_line and want_line else 0.0

        # test
        got_test = str(got.get("test", "")).lower()
        want_test = str(label.get("test", "")).lower()
        results["test_match"] = float(got_test == want_test) if got_test and want_test else 0.0

        # expected
        got_expected = str(got.get("expected", "")).strip()
        want_expected = str(label.get("expected", "")).strip()
        results["expected_match"] = float(got_expected == want_expected) if got_expected and want_expected else 0.0

        # actual
        got_actual = str(got.get("actual", "")).strip()
        want_actual = str(label.get("actual", "")).strip()
        results["actual_match"] = float(got_actual == want_actual) if got_actual and want_actual else 0.0

        # Overall: how many fields got right?
        n_fields = sum(1 for v in results.values() if v > 0)
        results["fields_correct"] = round(n_fields / 6.0, 4)  # 6 total fields

        # Valid if at least one field matched
        results["valid"] = float(any(v > 0 for v in results.values()))

        return results


# ---------------------------------------------------------------------------
# Baselines (non-LLM — regex / FSM) — mandatory per the new taxonomy
# ---------------------------------------------------------------------------

# These are not classes but callables included in the capability module so
# they can be imported and used in the TUI/CLI baseline comparison.


def regex_baseline(log: str) -> dict[str, str]:
    """Extract structured fields using regex patterns.

    This baseline is expected to dominate for supported error formats,
    producing a useful result that is not a "disappointment" for an LLM
    comparison.
    """
    result: dict[str, str] = {"type": "", "file": "", "line": "", "test": "", "expected": "", "actual": ""}

    # Test failure detection
    if "pytest" in log.lower() or "go test" in log.lower() or "test failed" in log.lower():
        result["type"] = "test_failure"

    # Import error detection
    if "import " in log.lower() or "module not found" in log.lower():
        result["type"] = "import_error"

    # Extract file path
    m = re.search(r"(?:file|path)[\s:]+(\S+)", log, re.IGNORECASE)
    if m:
        result["file"] = m.group(1)

    # Extract line number
    m = re.search(r"line (\d+)", log)
    if m:
        result["line"] = m.group(1)

    # Extract test name
    m = re.search(r"test ([a-zA-Z_][a-zA-Z0-9_]*)", log)
    if m:
        result["test"] = m.group(1)

    # Extract actual from assert patterns
    m = re.search(r"assert .+?\n?\s*\"(.+?)\"", log)
    if m:
        result["actual"] = m.group(1)

    return result


def fsm_baseline(log: str) -> dict[str, str]:
    """Finite-state-machine style extraction for common error patterns.

    Simpler than regex, good for quick comparison. Expected to score
    differently than regex for certain formats.
    """
    result: dict[str, str] = {"type": "", "file": "", "line": "", "test": "", "expected": "", "actual": ""}

    # Look for "ERROR" or "error" keyword
    if re.search(r"\berror\b", log, re.IGNORECASE) or re.search(r"\bERROR\b", log):
        result["type"] = "runtime_error"

    # Extract line number
    m = re.search(r"line (\d+)", log)
    if m:
        result["line"] = m.group(1)

    # Extract file path (common patterns)
    for pattern in [r'["\']?(\.\/|\/)[a-zA-Z0-9_/-]+\.\w+["\']?', r"in\s+(.+?)\s+$"]:
        m = re.search(pattern, log)
        if m and not result["file"]:
            result["file"] = m.group(1)

    return result


# Export baselines for import by TUI/CLI
__all__ = ["ObservationProcessing", "regex_baseline", "fsm_baseline"]