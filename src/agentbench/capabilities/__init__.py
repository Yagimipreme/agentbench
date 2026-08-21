"""All ten capabilities, registered.

Seven are placeholders. They are listed anyway, each naming what blocks it, so
the gap is visible in `agentbench caps` and in every report rather than living
in someone's head.
"""

from __future__ import annotations

from .base import Capability, NotImplementedCapability, Prediction, Sample
from .code_localization import CodeLocalization
from .context_prefetch import ContextPrefetch
from .next_action import NextActionClosed
from .observation_processing import ObservationProcessing
from .trajectory_retrieval import TrajectoryRetrieval
from .agent_watchdog import AgentWatchdog
from .phase_detection import PhaseDetection

_IMPLEMENTED = (
    NextActionClosed(),
    CodeLocalization(),
    ContextPrefetch(),
    ObservationProcessing(),
    PhaseDetection(),
    AgentWatchdog(),
    TrajectoryRetrieval(),
)

_STUBS = [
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
        "context_compression",
        "Compress old state into a compact typed summary",
        ("needs a fidelity metric: scoring a summary requires knowing what the "
         "agent later needed from it"),
    ),
]

REGISTRY: dict[str, Capability] = {
    c.name: c for c in _IMPLEMENTED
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
