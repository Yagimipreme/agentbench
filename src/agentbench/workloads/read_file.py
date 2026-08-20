"""Read a file: the cheapest thing an agent does, and the usual straw man.

Included precisely because it is cheap. Any proposal to speculatively execute
reads has to be weighed against this number, and it is much smaller than people
expect.
"""

from __future__ import annotations

from pathlib import Path

from .base import WorkloadResult, timed
from .fixtures import write_module

SIZES = {"tiny": 5, "small": 200, "huge": 20000}  # functions per module


class ReadFile:
    name = "read_file"
    sizes = tuple(SIZES)

    def setup(self, root: Path, size: str) -> None:
        write_module(root / f"mod_{size}.py", SIZES[size], seed=f"read-{size}")

    def run(self, root: Path, size: str, repeats: int = 20) -> WorkloadResult:
        path = root / f"mod_{size}.py"
        samples = timed(lambda: path.read_bytes(), repeats)
        return WorkloadResult(
            name=self.name,
            size=size,
            wall_ms=samples[0],
            repeats=repeats,
            samples_ms=samples,
            detail={"bytes": path.stat().st_size, "lines": path.read_text().count("\n")},
        )
