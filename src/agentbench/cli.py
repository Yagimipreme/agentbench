"""agentbench CLI."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from . import capabilities as caps
from . import config, report, runner
from . import workloads as wl
from .datasets import build_samples, load_sessions

app = typer.Typer(add_completion=False, help="Benchmark LLMs on agentic sub-tasks.")
console = Console()
RESULTS = Path("results")
FIXTURES = Path("fixtures")


@app.command("models")
def list_models(config_path: Path = typer.Option(Path("models.toml"), "--config")) -> None:
    """List configured models and probe whether each answers."""
    provs = config.load(config_path)
    t = Table(title="Models", header_style="bold")
    for c in ("name", "kind", "model", "reachable", "latency ms"):
        t.add_column(c)
    for name, p in provs.items():
        r = p.complete([{"role": "user", "content": "Reply with the single word: ok"}], max_tokens=5)
        t.add_row(
            name,
            type(p).__name__.replace("Provider", ""),
            p.model,
            "[green]yes" if r.ok else f"[red]no ({(r.error or '')[:40]})",
            f"{r.latency_ms:.0f}",
        )
    console.print(t)


@app.command("caps")
def list_caps() -> None:
    """List all ten capabilities and their status."""
    t = Table(title="Capabilities", header_style="bold")
    for c in ("name", "status", "description"):
        t.add_column(c)
    for name in sorted(caps.REGISTRY):
        c = caps.REGISTRY[name]
        status = "[green]implemented" if c.implemented else "[yellow]stub"
        desc = c.description + (
            f"\n[dim]blocked on: {c.blocked_on}" if not c.implemented and c.blocked_on else ""
        )
        t.add_row(name, status, desc)
    console.print(t)


@app.command("workloads")
def run_workloads(
    only: str = typer.Option("", "--only", help="comma-separated workload names"),
) -> None:
    """Measure what the real operations cost on this machine."""
    names = [n.strip() for n in only.split(",") if n.strip()] or sorted(wl.REGISTRY)
    out = []
    for n in names:
        w = wl.get(n)
        for size in w.sizes:
            console.print(f"[dim]running {n}/{size}…")
            out.append(runner.run_workload(w, FIXTURES, size))
    report.workload_table(out, console)
    console.print(f"[dim]saved {runner.save({'workloads': out}, RESULTS, 'workloads')}")


@app.command("run")
def run(
    capability: str = typer.Option("next_action_closed", "--cap"),
    models: str = typer.Option("", "--models", help="comma-separated; default all enabled"),
    limit: int = typer.Option(50, "--limit", help="max samples"),
    source: str = typer.Option("pi", "--source", help="trace source: pi | claude"),
    sessions: Path = typer.Option(None, "--sessions", help="session dir (default: the source's own)"),
    bash_reads: bool = typer.Option(False, "--bash-reads", help="claude: count read-only Bash as reads"),
    placement: str = typer.Option("auto", "--placement", help="ollama: auto|cpu|gpu|hybrid:N"),
    config_path: Path = typer.Option(Path("models.toml"), "--config"),
) -> None:
    """Score models on one capability."""
    cap = caps.get(capability)
    if not cap.implemented:
        console.print(f"[red]{capability} is a stub[/] — blocked on: {cap.blocked_on}")
        raise typer.Exit(1)

    kw = {"bash_reads": bash_reads} if source == "claude" else {}
    samples = build_samples(cap.dataset, load_sessions(source, sessions, **kw))[:limit]
    if not samples:
        console.print("[red]no samples found.[/] Point --sessions at a pi session directory.")
        raise typer.Exit(1)
    console.print(f"[dim]{len(samples)} samples from {len({s.group for s in samples})} sessions")

    provs = config.load(config_path)
    if models:
        want = {m.strip() for m in models.split(",")}
        provs = {k: v for k, v in provs.items() if k in want}

    if len(provs) > 1:
        # One at a time: concurrent models contend for the same device and
        # every latency number becomes unattributable.
        console.print(f"[dim]{len(provs)} models, sequentially: {', '.join(provs)}[/]")
    results = []
    for mi, (name, p) in enumerate(provs.items(), 1):
        if placement != "auto" and hasattr(p, "placement"):
            p = type(p)(name=name, model=p.model, base_url=p.base_url, placement=placement)
        console.print(f"[bold]{name}[/] ({mi}/{len(provs)}) on {capability}  placement={placement}…")
        with console.status(f"{name}") as status:
            results.append(
                runner.run_capability(
                    p, cap, samples,
                    on_progress=lambda i, n, _m=name: status.update(f"{_m}  {i}/{n}"),
                )
            )
    report.capability_table(results, console)
    console.print(f"[dim]saved {runner.save({'results': results}, RESULTS, capability)}")


@app.command("breakeven")
def breakeven(
    miss_penalty_ms: float = typer.Option(
        0.0,
        "--miss-penalty-ms",
        help="Cost of one wrong prediction. 0 for discard-on-miss (caching); "
        "for prefetch-into-context use the added generation time, which is NOT free.",
    ),
) -> None:
    """Cross the newest capability results with the newest workload costs.

    The question this harness exists to answer: does the predictor repay the
    work it avoids? A capability can be accurate and still be a bad trade.
    """
    cap_files = sorted(RESULTS.glob("*.json"))
    caps_latest, work_latest = None, None
    for f in reversed(cap_files):
        data = json.loads(f.read_text())
        if "workloads" in data and work_latest is None:
            work_latest = data["workloads"]
        elif "results" in data and caps_latest is None:
            caps_latest = data["results"]
        if caps_latest and work_latest:
            break
    if not caps_latest or not work_latest:
        console.print("[red]need both a capability run and a workload run first.[/]")
        console.print("  uv run agentbench workloads")
        console.print("  uv run agentbench run --cap next_action_closed")
        raise typer.Exit(1)
    report.breakeven_table(caps_latest, work_latest, console, miss_penalty_ms=miss_penalty_ms)


@app.command("tui")
def tui() -> None:
    """Interactive: pick models, pick a task or type a prompt, see the metrics."""
    from .tui import main as tui_main

    tui_main()


def main() -> None:
    app()


if __name__ == "__main__":
    main()
