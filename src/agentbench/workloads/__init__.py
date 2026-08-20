"""Workload registry."""

from __future__ import annotations

from .base import Workload, WorkloadResult
from .fix_broken import FixBroken
from .read_file import ReadFile
from .test_suite import TestSuite

REGISTRY: dict[str, Workload] = {w.name: w for w in (ReadFile(), FixBroken(), TestSuite())}


def get(name: str) -> Workload:
    if name not in REGISTRY:
        raise KeyError(f"unknown workload {name!r} (known: {', '.join(sorted(REGISTRY))})")
    return REGISTRY[name]


__all__ = ["REGISTRY", "Workload", "WorkloadResult", "get"]
