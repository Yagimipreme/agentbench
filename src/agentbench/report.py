"""Render results as tables."""

from __future__ import annotations

from rich.console import Console
from rich.table import Table

from .scoring import BreakEven


def capability_table(results: list[dict], console: Console) -> None:
    t = Table(title="Capability results", header_style="bold")
    for c in ("model", "capability", "n", "top1", "top3", "valid", "p50 ms", "tok in/out"):
        t.add_column(c)
    for r in results:
        s = r["summary"]
        if not s.get("n"):
            continue
        ci = s.get("top1_ci")
        top1 = f"{s.get('top1', 0):.2f}" + (f" [{ci[0]:.2f}-{ci[1]:.2f}]" if ci else "")
        warn = " [yellow]!" if s.get("underpowered") else ""
        t.add_row(
            r["model"],
            r["capability"],
            f"{s['n']}{warn}",
            top1,
            f"{s.get('top3', 0):.2f}" if "top3" in s else "-",
            f"{s.get('valid', 0):.2f}" if "valid" in s else "-",
            f"{s.get('latency_p50_ms', 0):.0f}",
            f"{s.get('tokens_in_mean', 0):.0f}/{s.get('tokens_out_mean', 0):.0f}",
        )
    console.print(t)
    if any(r["summary"].get("underpowered") for r in results):
        console.print(
            "[yellow]![/] = too few samples to resolve a 10-point difference; "
            "treat these as directional only."
        )


def workload_table(results: list[dict], console: Console) -> None:
    t = Table(title="Workload cost (this machine)", header_style="bold")
    for c in ("workload", "size", "median ms", "p90 ms", "detail"):
        t.add_column(c)
    for r in results:
        detail = ", ".join(f"{k}={v}" for k, v in (r.get("detail") or {}).items())
        samples = r.get("samples_ms") or [r.get("wall_ms", 0)]
        srt = sorted(samples)
        med = srt[len(srt) // 2]
        p90 = srt[max(0, int(0.9 * len(srt)) - 1)]
        t.add_row(r["name"], r["size"], f"{med:.2f}", f"{p90:.2f}", detail or "-")
    console.print(t)


def breakeven_table(
    cap_results: list[dict], workload_results: list[dict], console: Console, *, miss_penalty_ms: float = 0.0
) -> None:
    """Cross the two: is any capability worth its latency against real work?"""
    t = Table(title="Break-even: predictor vs the work it would avoid", header_style="bold")
    for c in ("model", "capability", "vs workload", "hit", "saves ms", "costs ms", "verdict"):
        t.add_column(c)
    for r in cap_results:
        s = r["summary"]
        if not s.get("n") or "top1" not in s:
            continue
        for w in workload_results:
            samples = sorted(w.get("samples_ms") or [w.get("wall_ms", 0)])
            saved = samples[len(samples) // 2]
            be = BreakEven(
                hit_rate=s["top1"],
                saved_per_hit_ms=saved,
                predictor_latency_ms=s.get("latency_p50_ms", 0.0),
                miss_penalty_ms=miss_penalty_ms,
            )
            t.add_row(
                r["model"],
                r["capability"],
                f"{w['name']}/{w['size']}",
                f"{be.hit_rate:.2f}",
                f"{be.expected_saving_ms:.2f}",
                f"{be.expected_cost_ms:.2f}",
                ("[green]worth it" if be.worth_it else "[red]net negative"),
            )
    console.print(t)
