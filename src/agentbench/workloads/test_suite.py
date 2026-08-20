"""Run a pytest suite. The expensive end of the range."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from .base import WorkloadResult, timed
from .fixtures import write_test_suite

SIZES = {"small": (20, 0), "large": (400, 0), "slow": (200, 5)}  # (n_tests, sleep_ms)


class TestSuite:
    name = "test_suite"
    sizes = tuple(SIZES)

    def setup(self, root: Path, size: str) -> None:
        n, sleep_ms = SIZES[size]
        write_test_suite(root / size, n, sleep_ms=sleep_ms, seed=f"suite-{size}")

    def run(self, root: Path, size: str, repeats: int = 3) -> WorkloadResult:
        d = root / size
        cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(d / "tests")]

        def once() -> None:
            subprocess.run(cmd, cwd=d, capture_output=True, timeout=600, check=False)

        try:
            samples = timed(once, repeats)
        except Exception as e:  # noqa: BLE001
            return WorkloadResult(self.name, size, 0.0, error=f"{type(e).__name__}: {e}")
        n, sleep_ms = SIZES[size]
        return WorkloadResult(
            name=self.name,
            size=size,
            wall_ms=samples[0],
            repeats=repeats,
            samples_ms=samples,
            detail={"n_tests": n, "sleep_ms": sleep_ms},
        )
