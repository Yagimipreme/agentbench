"""The shape every capability shares.

A capability is a narrow prediction task lifted out of the agent loop. All ten
reduce to the same four steps — build a prompt, parse the answer, rank it,
score it against a label — which is what lets one runner drive all of them and
one report compare them.

RANKED OUTPUT IS THE DEFAULT, even for tasks that look like plain
classification. Speculation is only useful if you can act on more than the top
guess, so top-k is the unit of measurement everywhere; a single-answer task is
just k=1.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from ..providers.base import Message


@dataclass
class Sample:
    """One scored item.

    `group` is the task family, and it is load-bearing: consecutive steps of one
    agent session are near-duplicates, so splitting by sample would leak the
    answer across train/test. Every split in this harness is grouped.
    """

    id: str
    group: str
    payload: dict[str, Any]
    label: Any
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Prediction:
    ranked: list[Any]
    raw: str = ""
    valid: bool = True
    abstained: bool = False
    error: str | None = None


def extract_json(text: str) -> Any | None:
    """Pull the first JSON value out of a model response.

    Small models fence their JSON, prefix it with prose, or emit it bare, and
    penalising that as a parse failure measures formatting compliance rather
    than the capability under test. Genuinely malformed output still returns
    None and is scored invalid.
    """
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(.+?)```", text, re.DOTALL)
    candidates = [fenced.group(1)] if fenced else []
    candidates.append(text)
    for c in candidates:
        c = c.strip()
        # Take whichever bracket OPENS FIRST, then its last matching close.
        # Scanning "[" before "{" would pull the inner array out of
        # {"ranked":[1,2]} and silently return the wrong shape.
        opens = [(c.find(o), o, cl) for o, cl in (("{", "}"), ("[", "]")) if c.find(o) != -1]
        for _, opener, closer in sorted(opens):
            i, j = c.find(opener), c.rfind(closer)
            if i != -1 and j > i:
                try:
                    return json.loads(c[i : j + 1])
                except json.JSONDecodeError:
                    continue
    return None


@runtime_checkable
class Capability(Protocol):
    name: str
    description: str
    implemented: bool
    # Which sample builder produces the payload/label shape this capability
    # scores. Pairing a capability with the wrong dataset used to crash
    # (code_localization) or silently score zero (phase_detection).
    dataset: str
    # Which model roles can serve this capability. A ranking-shaped task can be
    # answered by a chat model, a bi-encoder or a cross-encoder, and comparing
    # those three IS the experiment — so it is a tuple, not a single value.
    model_roles: tuple[str, ...]

    def prompt(self, sample: Sample) -> list[Message]: ...
    def parse(self, text: str) -> Prediction: ...
    def score(self, pred: Prediction, sample: Sample) -> dict[str, float]: ...


class NotImplementedCapability:
    """A named placeholder.

    Registered so the matrix, the CLI listing and the report all show the full
    ten from day one — a capability missing from the registry is invisible,
    whereas one that reports `implemented: False` is a known gap.
    """

    implemented = False
    dataset = ""
    model_roles = ()

    def __init__(self, name: str, description: str, blocked_on: str = "") -> None:
        self.name = name
        self.description = description
        self.blocked_on = blocked_on

    def prompt(self, sample: Sample) -> list[Message]:
        raise NotImplementedError(f"{self.name} is not implemented ({self.blocked_on})")

    def parse(self, text: str) -> Prediction:
        raise NotImplementedError(self.name)

    def score(self, pred: Prediction, sample: Sample) -> dict[str, float]:
        raise NotImplementedError(self.name)


def topk_scores(ranked: list[Any], label: Any, ks: tuple[int, ...] = (1, 3)) -> dict[str, float]:
    """Hit-rate at each k, plus the rank of the correct answer when present."""
    out = {f"top{k}": float(label in ranked[:k]) for k in ks}
    out["rank"] = float(ranked.index(label) + 1) if label in ranked else 0.0
    return out


def cosine_rank(query_vec: list[float], doc_vecs: list[list[float]]) -> list[int]:
    """Indices of documents by descending cosine similarity.

    Vectors arrive L2-normalised from the embedder, so the dot product IS the
    cosine and no second normalisation is needed.
    """
    scored = [(sum(q * d for q, d in zip(query_vec, dv, strict=False)), i)
              for i, dv in enumerate(doc_vecs)]
    scored.sort(key=lambda t: -t[0])
    return [i for _, i in scored]
