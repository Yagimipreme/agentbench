"""Rank the files or symbols relevant to a task description.

The one capability where a small model has a structural advantage: rerankers a
fraction of a flagship's size are competitive at relevance ordering, and the
output is a permutation rather than generated code, so there is nothing to get
subtly wrong.
"""

from __future__ import annotations

from ..providers.base import Message
from .base import Prediction, Sample, extract_json, topk_scores


class CodeLocalization:
    name = "code_localization"
    description = "Rank candidate files/symbols by relevance to a task"
    implemented = True
    dataset = "code_localization"

    def prompt(self, sample: Sample) -> list[Message]:
        cands = sample.payload["candidates"]
        listing = "\n".join(f"{i}. {c}" for i, c in enumerate(cands))
        return [
            {
                "role": "system",
                "content": "You rank code locations by relevance to a task. JSON only, no prose.",
            },
            {
                "role": "user",
                "content": (
                    f"Task:\n{sample.payload['task']}\n\n"
                    f"Candidate locations:\n{listing}\n\n"
                    'Rank the 5 most relevant, best first. Reply exactly: {"ranked":[<index>,...]}'
                ),
            },
        ]

    def parse(self, text: str) -> Prediction:
        data = extract_json(text)
        if isinstance(data, dict):
            data = data.get("ranked")
        if not isinstance(data, list):
            return Prediction(ranked=[], raw=text, valid=False, error="no ranked list")
        return Prediction(ranked=[d for d in data if isinstance(d, (int, str))], raw=text)

    def score(self, pred: Prediction, sample: Sample) -> dict[str, float]:
        cands: list[str] = sample.payload["candidates"]
        resolved = []
        for r in pred.ranked:
            if isinstance(r, int) and 0 <= r < len(cands):
                resolved.append(cands[r])
            elif isinstance(r, str) and r in cands:
                resolved.append(r)
        s = topk_scores(resolved, sample.label, ks=(1, 3, 5))
        s["valid"] = float(pred.valid)
        # Reciprocal rank rewards "second instead of eighth", which top-k alone
        # flattens away — and for localization, near-misses are the whole story.
        s["mrr"] = 1.0 / s["rank"] if s["rank"] else 0.0
        return s
