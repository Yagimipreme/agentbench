"""Generate self-contained fixture repos.

Generated rather than vendored so that size is a dial, not a property of
whatever repo happened to be handy — the whole point is measuring how cost
scales from a tiny file to a huge one. Deterministic: same seed, same bytes,
so two runs are comparable.
"""

from __future__ import annotations

import hashlib
import random
from pathlib import Path

# A deliberately boring function body. Realistic enough to tokenize like code,
# regular enough that file size is the only variable that moves.
_TEMPLATE = '''

def op_{i}(value: int) -> int:
    """Operation {i}."""
    total = value
    for step in range({steps}):
        total = (total * 31 + step) % 1000003
    return total
'''


def _seeded(seed: str) -> random.Random:
    return random.Random(int(hashlib.sha256(seed.encode()).hexdigest()[:8], 16))


def write_module(path: Path, n_funcs: int, steps: int = 7, seed: str = "agentbench") -> Path:
    rng = _seeded(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = ['"""Generated fixture module — do not edit by hand."""']
    for i in range(n_funcs):
        body.append(_TEMPLATE.format(i=i, steps=steps + rng.randint(0, 3)))
    path.write_text("\n".join(body))
    return path


def write_test_suite(root: Path, n_tests: int, sleep_ms: int = 0, seed: str = "agentbench") -> Path:
    """A pytest suite of n_tests.

    `sleep_ms` models I/O-bound tests. Without it a 'huge' suite is only huge in
    file count and finishes in milliseconds, which would make the small-vs-huge
    comparison measure pytest's collection overhead rather than test runtime.
    """
    tests = root / "tests"
    tests.mkdir(parents=True, exist_ok=True)
    (root / "fixture_mod.py").exists() or write_module(root / "fixture_mod.py", 20, seed=seed)
    sleep_line = f"    time.sleep({sleep_ms / 1000.0})\n" if sleep_ms else ""
    for shard in range(max(1, n_tests // 50)):
        lines = ["import time", "from fixture_mod import op_0", "", ""]
        for i in range(min(50, n_tests - shard * 50)):
            lines += [
                f"def test_shard{shard}_case{i}():",
                sleep_line.rstrip("\n") if sleep_line else "",
                f"    assert op_0({i}) >= 0",
                "",
            ]
        (tests / f"test_shard{shard}.py").write_text("\n".join(l for l in lines if l is not None))
    return tests


def write_broken_module(path: Path, seed: str = "agentbench") -> tuple[Path, str]:
    """A module with exactly one deterministic bug, plus a test that catches it.

    Returns the path and a description of the intended fix, so a capability can
    be scored on whether it found *this* bug rather than merely producing code
    that happens to pass.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        '"""Generated fixture with one deliberate bug."""\n\n'
        "def running_total(values):\n"
        '    """Return the running totals of `values`."""\n'
        "    out = []\n"
        "    total = 0\n"
        "    for v in values:\n"
        "        total += v\n"
        "        out.append(total)\n"
        "    return out[:-1]  # BUG: drops the final total\n"
    )
    return path, "running_total drops the last element; the slice should not be there"
