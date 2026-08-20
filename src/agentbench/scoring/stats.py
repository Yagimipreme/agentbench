"""Confidence intervals and grouped splits.

A benchmark that reports a bare mean over 35 samples invites conclusions the
data cannot support. Every headline number here carries an interval.
"""

from __future__ import annotations

import random
import statistics as st
from collections.abc import Sequence


def bootstrap_ci(
    values: Sequence[float], *, iters: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    """Return (mean, lo, hi) for a percentile bootstrap."""
    vals = list(values)
    if not vals:
        return (0.0, 0.0, 0.0)
    if len(vals) == 1:
        return (vals[0], vals[0], vals[0])
    rng = random.Random(seed)
    n = len(vals)
    means = sorted(st.fmean(rng.choices(vals, k=n)) for _ in range(iters))
    lo = means[int((alpha / 2) * iters)]
    hi = means[min(iters - 1, int((1 - alpha / 2) * iters))]
    return (st.fmean(vals), lo, hi)


def grouped_split(
    groups: Sequence[str], *, test_frac: float = 0.3, seed: int = 0
) -> tuple[set[str], set[str]]:
    """Split by GROUP, never by sample.

    Consecutive steps of one agent session are near-duplicates. Splitting by
    sample puts step 4 in train and step 5 in test, and the resulting accuracy
    measures memorisation of a trajectory the model has already seen.
    """
    uniq = sorted(set(groups))
    rng = random.Random(seed)
    rng.shuffle(uniq)
    cut = max(1, int(len(uniq) * test_frac))
    return set(uniq[cut:]), set(uniq[:cut])


def enough_samples(n: int, *, effect: float = 0.10) -> bool:
    """Crude guard against over-reading a tiny corpus.

    A normal-approximation half-width for a proportion at n samples; if it
    exceeds the effect size you care about, the number cannot support a claim.
    """
    if n <= 1:
        return False
    return 1.96 * (0.25 / n) ** 0.5 <= effect
