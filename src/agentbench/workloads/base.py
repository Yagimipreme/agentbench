"""Workloads: the real, timed operations a capability might short-circuit.

These exist to supply the denominator. A capability's accuracy is meaningless
on its own — what matters is accuracy against the cost of the thing it would
avoid, and that cost has to be measured on this machine, not assumed.
"""

from __future__ import annotations

import statistics as st
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable


@dataclass
class WorkloadResult:
    name: str
    size: str
    wall_ms: float
    repeats: int = 1
    samples_ms: list[float] = field(default_factory=list)
    detail: dict = field(default_factory=dict)
    error: str | None = None

    @property
    def median_ms(self) -> float:
        return st.median(self.samples_ms) if self.samples_ms else self.wall_ms

    @property
    def p90_ms(self) -> float:
        if not self.samples_ms:
            return self.wall_ms
        s = sorted(self.samples_ms)
        return s[max(0, int(0.9 * len(s)) - 1)]


@runtime_checkable
class Workload(Protocol):
    name: str
    sizes: tuple[str, ...]

    def setup(self, root: Path, size: str) -> None: ...
    def run(self, root: Path, size: str) -> WorkloadResult: ...


def timed(fn, repeats: int) -> list[float]:
    """Wall-clock a callable `repeats` times.

    No warm-up pass is discarded: a cold first run is a real cost an agent pays
    too, and hiding it would flatter every cache-shaped optimisation.
    """
    out = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t0) * 1000)
    return out
