"""Is the small model worth it?

The question every one of these capabilities exists to answer, and the one an
accuracy table cannot. A predictor pays only when

    hit_rate x saved_per_hit  >  predictor_latency + miss_rate x miss_penalty

Two properties of that inequality are easy to miss and both have burned real
projects:

  - `saved_per_hit` is bounded by the cost of the work avoided. If the avoided
    work is a 0.35 ms file read, no accuracy makes the trade positive.
  - `miss_penalty` is not always zero. Discarding a speculatively executed
    read costs nothing, but injecting a wrong file into context costs tokens
    AND slows generation, so the penalty is real and scales with the payload.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class BreakEven:
    hit_rate: float
    saved_per_hit_ms: float
    predictor_latency_ms: float
    miss_penalty_ms: float = 0.0
    k: int = 1

    @property
    def miss_rate(self) -> float:
        return max(0.0, 1.0 - self.hit_rate)

    @property
    def expected_saving_ms(self) -> float:
        return self.hit_rate * self.saved_per_hit_ms

    @property
    def expected_cost_ms(self) -> float:
        # Every prediction pays the predictor. With k candidates acted on, a
        # miss pays the penalty for each wrong one that was materialised.
        return self.predictor_latency_ms + self.miss_rate * self.miss_penalty_ms * self.k

    @property
    def net_ms(self) -> float:
        return self.expected_saving_ms - self.expected_cost_ms

    @property
    def worth_it(self) -> bool:
        return self.net_ms > 0

    def required_hit_rate(self) -> float | None:
        """The accuracy at which this becomes break-even, or None if unreachable.

        Returning None is the useful answer: it means no achievable accuracy
        makes the trade positive, and the idea should be abandoned rather than
        tuned.
        """
        denom = self.saved_per_hit_ms + self.miss_penalty_ms * self.k
        if denom <= 0:
            return None
        need = (self.predictor_latency_ms + self.miss_penalty_ms * self.k) / denom
        return need if need <= 1.0 else None

    def summary(self) -> str:
        need = self.required_hit_rate()
        verdict = "WORTH IT" if self.worth_it else "NET NEGATIVE"
        target = f"{need:.1%}" if need is not None else "unreachable at any accuracy"
        return (
            f"{verdict}: net {self.net_ms:+.2f} ms/call "
            f"(save {self.expected_saving_ms:.2f}, cost {self.expected_cost_ms:.2f}); "
            f"break-even hit rate {target}"
        )
