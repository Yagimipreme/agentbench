"""All ten capabilities, registered.

Seven are placeholders. They are listed anyway, each naming what blocks it, so
the gap is visible in `agentbench caps` and in every report rather than living
in someone's head.
"""

from __future__ import annotations

from .base import Capability, NotImplementedCapability, Prediction, Sample
from .code_localization import CodeLocalization
from .next_action import NextActionClosed, NextActionOpen
from .phase_detection import PhaseDetection

_STUBS = [
    (
        "context_prefetch",
        "Predict the files/symbols the agent will need next",
        ("needs a labelled next-N-files corpus; note that prefetch-into-context "
        "changes model behaviour, so it needs a quality eval, not just accuracy"),
    ),
    (
        "observation_processing",
        "Classify unfamiliar logs and error output into bounded categories",
        "needs a labelled error/log corpus with an agreed category set",
    ),
    (
        "trajectory_retrieval",
        "Match the current state to similar past runs",
        ("embedding/reranking task - needs an embedding provider interface and "
        "an indexed trace corpus"),
    ),
    (
        "route_features",
        "Estimate task difficulty and type for routing",
        ("needs outcome labels (did the flagship succeed, how long did it take) "
        "joined onto task descriptions"),
    ),
    (
        "speculative_patching",
        "Produce a cheap candidate patch, validated by tests",
        ("depends on the execution layer: only safe when isolated and "
        "deterministically tested"),
    ),
    (
        "agent_watchdog",
        "Detect loops, repetition and stagnation",
        ("sequence classification - needs sessions labelled for where they went "
        "wrong, which nothing currently records"),
    ),
    (
        "context_compression",
        "Compress old state into a compact typed summary",
        ("needs a fidelity metric: scoring a summary requires knowing what the "
        "agent later needed from it"),
    ),
]

REGISTRY: dict[str, Capability] = {
    c.name: c
    for c in (NextActionClosed(), NextActionOpen(), CodeLocalization(), PhaseDetection())
}
for _name, _desc, _blocked in _STUBS:
    REGISTRY[_name] = NotImplementedCapability(_name, _desc, _blocked)


def get(name: str) -> Capability:
    if name not in REGISTRY:
        raise KeyError(f"unknown capability {name!r} (known: {', '.join(sorted(REGISTRY))})")
    return REGISTRY[name]


def implemented() -> list[str]:
    return sorted(n for n, c in REGISTRY.items() if c.implemented)


__all__ = ["REGISTRY", "Capability", "Prediction", "Sample", "get", "implemented"]
