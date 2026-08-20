"""Fix a broken file, verified by running its test.

The only workload with a correctness verdict rather than just a duration, which
makes it the one that can score `speculative_patching` once that lands. The
grader is the test suite, not a diff comparison: a different-but-correct fix
must pass.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from .base import WorkloadResult, timed
from .fixtures import write_broken_module

TEST = '''from broken import running_total


def test_running_total_keeps_final():
    assert running_total([1, 2, 3]) == [1, 3, 6]


def test_running_total_empty():
    assert running_total([]) == []
'''


class FixBroken:
    name = "fix_broken"
    sizes = ("default",)

    def setup(self, root: Path, size: str = "default") -> None:
        root.mkdir(parents=True, exist_ok=True)
        _, self.intent = write_broken_module(root / "broken.py")
        (root / "test_broken.py").write_text(TEST)

    def run(self, root: Path, size: str = "default", repeats: int = 3) -> WorkloadResult:
        """Time the verification step — the cost of *checking* a candidate fix.

        That is the number a speculative patcher trades against: producing a
        patch is only worthwhile if validating it is cheaper than the flagship
        writing the correct one.
        """
        cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(root)]
        proc_out: dict = {}

        def once() -> None:
            p = subprocess.run(cmd, cwd=root, capture_output=True, timeout=300, check=False)
            proc_out["code"] = p.returncode

        try:
            samples = timed(once, repeats)
        except Exception as e:  # noqa: BLE001
            return WorkloadResult(self.name, size, 0.0, error=f"{type(e).__name__}: {e}")
        return WorkloadResult(
            name=self.name,
            size=size,
            wall_ms=samples[0],
            repeats=repeats,
            samples_ms=samples,
            # Non-zero is expected on a fresh fixture: the bug is still there.
            detail={"exit_code": proc_out.get("code"), "still_broken": proc_out.get("code") != 0},
        )
