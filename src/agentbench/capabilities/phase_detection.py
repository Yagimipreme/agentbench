"""Classify what the agent is currently doing.

Four labels, one token of useful output. It is here as the cheap end of the
range: if a 0.5B model cannot do this reliably, the larger capabilities are not
worth attempting, which makes it the harness's canary.
"""

from __future__ import annotations

from ..providers.base import Message
from .base import Prediction, Sample, extract_json

PHASES = ("exploration", "edit", "verify", "stuck")


class PhaseDetection:
    name = "phase_detection"
    description = "Classify agent phase: exploration / edit / verify / stuck"
    implemented = True
    dataset = "phase_detection"

    def prompt(self, sample: Sample) -> list[Message]:
        recent = sample.payload["events"][-12:]
        lines = []
        for e in recent:
            if e.get("role") == "toolCall":
                lines.append(f"[tool] {e['tool']}")
            elif e.get("role") == "toolResult":
                flag = "ERROR " if e.get("is_error") else ""
                lines.append(f"[result:{e.get('tool','?')}] {flag}{(e.get('result') or '')[:160]}")
            else:
                lines.append(f"[{e.get('role')}] {(e.get('text') or '')[:200]}")
        return [
            {"role": "system", "content": "You label an agent's current phase. JSON only."},
            {
                "role": "user",
                "content": (
                    "Recent activity:\n" + "\n".join(lines) + "\n\n"
                    "Phases:\n"
                    "  exploration - reading/searching to understand\n"
                    "  edit        - writing or modifying code\n"
                    "  verify      - running tests/builds/linters\n"
                    "  stuck       - repeating itself or failing the same way\n\n"
                    'Reply exactly: {"phase":"<one of the four>"}'
                ),
            },
        ]

    def parse(self, text: str) -> Prediction:
        data = extract_json(text)
        phase = data.get("phase") if isinstance(data, dict) else None
        if not isinstance(phase, str):
            # Last resort: a bare label with no JSON around it still carries the
            # answer, and refusing it would score formatting, not classification.
            hit = [p for p in PHASES if p in (text or "").lower()]
            if len(hit) == 1:
                return Prediction(ranked=[hit[0]], raw=text, valid=False)
            return Prediction(ranked=[], raw=text, valid=False, error="no phase")
        return Prediction(ranked=[phase.strip().lower()], raw=text, valid=True)

    def score(self, pred: Prediction, sample: Sample) -> dict[str, float]:
        got = pred.ranked[0] if pred.ranked else None
        return {
            "top1": float(got == sample.label),
            "valid": float(pred.valid),
            "in_vocab": float(got in PHASES) if got else 0.0,
        }
