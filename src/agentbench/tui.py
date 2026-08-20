"""Interactive front end.

Three modes, because they answer three different questions:

  capability - how well does this model do a benchmark task, scored
  workload   - what does the real work cost on this machine (no model involved)
  prompt     - what does this model say to this prompt, and what did it cost

The third has no score, deliberately. It is there to eyeball a model's output
and its latency before committing to a scored sweep — a step people otherwise
do in a separate terminal and never write down.
"""

from __future__ import annotations

import typing
from pathlib import Path

from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import (
    Button,
    DataTable,
    Footer,
    Header,
    Input,
    Label,
    RadioButton,
    RadioSet,
    RichLog,
    Select,
    SelectionList,
)

from . import capabilities as caps
from . import config, runner
from . import workloads as wl
from .datasets import SOURCES, load_sessions, next_action_samples
from .discovery import detect_all
from .scoring import BreakEven

RESULTS = Path("results")
FIXTURES = Path("fixtures")


def _source_count(name: str) -> int:
    """How many session files a source has, for the dropdown label.

    Counted by globbing, not parsing: this runs at compose time and a 938 MB
    corpus must not be read to draw a menu.
    """
    try:
        root = SOURCES[name].default_root()
        return len(list(root.glob("*/*.jsonl")) or list(root.glob("*.jsonl")))
    except Exception:  # noqa: BLE001
        return 0


class AgentBenchTUI(App):
    CSS = """
    Screen { layout: vertical; }
    #top { height: auto; }
    #left { width: 42%; height: auto; border: round $accent; padding: 0 1; }
    #right { width: 1fr; height: auto; border: round $accent; padding: 0 1; }
    SelectionList { height: 10; }
    #log { height: 8; border: round $primary; }
    #results { height: 1fr; border: round $success; }
    .hint { color: $text-muted; }
    Button { margin: 1 0; }
    """
    BINDINGS: typing.ClassVar = [
        Binding("q", "quit", "Quit"),
        Binding("r", "run", "Run"),
        Binding("d", "rescan", "Rescan models"),
    ]
    TITLE = "agentbench"
    SUB_TITLE = "benchmark SLM draft roles against real work"

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal(id="top"):
            with Vertical(id="left"):
                yield Label("Models  [dim](space to toggle)[/]")
                yield SelectionList[str](id="models")
            with VerticalScroll(id="right"):
                yield Label("Mode")
                with RadioSet(id="mode"):
                    yield RadioButton("Capability benchmark", value=True, id="m_cap")
                    yield RadioButton("Workload cost (no model)", id="m_work")
                    yield RadioButton("Free prompt", id="m_prompt")
                yield Label("Task")
                # Seeded with the default mode's options: Textual refuses an
                # empty Select when a blank value is not allowed.
                yield Select(
                    [(n, n) for n in caps.implemented()], id="task", allow_blank=False
                )
                yield Label("Trace source  [dim](capability mode)[/]")
                yield Select(
                    [(f"{n}  ({_source_count(n)} sessions)", n) for n in sorted(SOURCES)],
                    id="source",
                    allow_blank=False,
                )
                yield Label("Prompt  [dim](free-prompt mode)[/]")
                yield Input(placeholder="Ask the model something…", id="prompt")
                yield Label("Samples")
                yield Input(value="10", id="limit")
                yield Button("Run  (r)", variant="primary", id="run")
        yield RichLog(id="log", markup=True, highlight=False)
        yield DataTable(id="results", zebra_stripes=True)
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#results", DataTable).add_columns("run", "metric", "value")
        self.action_rescan()
        self._sync_tasks()

    # ── model discovery ────────────────────────────────────────────────────
    def action_rescan(self) -> None:
        log = self.query_one("#log", RichLog)
        try:
            configured = config.load()
        except Exception:  # noqa: BLE001 - a missing models.toml is fine here
            configured = {}
        self._detected = {d.name: d for d in detect_all(configured)}
        sel = self.query_one("#models", SelectionList)
        sel.clear_options()
        for d in self._detected.values():
            tag = "•" if d.source == "detected" else "○"
            sel.add_option((f"{tag} {d.name}  [dim]{d.detail}[/]", d.name))
        log.write(f"[green]{len(self._detected)}[/] model(s): "
                  f"{', '.join(self._detected) or 'none — is Ollama running?'}")

    # ── mode / task coupling ───────────────────────────────────────────────
    @on(RadioSet.Changed, "#mode")
    def _mode_changed(self) -> None:
        self._sync_tasks()

    def _mode(self) -> str:
        rs = self.query_one("#mode", RadioSet)
        return {0: "cap", 1: "work", 2: "prompt"}[rs.pressed_index]

    def _sync_tasks(self) -> None:
        """Repopulate the task list for the selected mode.

        Only implemented capabilities are offered: a stub in this dropdown would
        be a dead end the user discovers only after picking models and pressing
        Run.
        """
        task = self.query_one("#task", Select)
        mode = self._mode()
        if mode == "cap":
            opts = [(n, n) for n in caps.implemented()]
        elif mode == "work":
            opts = [(f"{w}/{s}", f"{w}:{s}") for w in sorted(wl.REGISTRY) for s in wl.get(w).sizes]
        else:
            opts = [("(free prompt)", "prompt")]
        task.set_options(opts)
        if opts:
            task.value = opts[0][1]

    # ── run ────────────────────────────────────────────────────────────────
    @on(Button.Pressed, "#run")
    def _run_pressed(self) -> None:
        self.action_run()

    def action_run(self) -> None:
        mode = self._mode()
        chosen = list(self.query_one("#models", SelectionList).selected)
        if mode != "work" and not chosen:
            self.query_one("#log", RichLog).write("[red]select at least one model first[/]")
            return
        self.query_one("#run", Button).disabled = True
        self.query_one("#results", DataTable).clear()
        self._execute(mode, chosen, str(self.query_one("#task", Select).value))

    @work(thread=True)
    def _execute(self, mode: str, chosen: list[str], task: str) -> None:
        log = self.query_one("#log", RichLog)
        try:
            if mode == "work":
                self._run_workload(task, log)
            elif mode == "cap":
                self._run_capability(task, chosen, log)
            else:
                self._run_prompt(chosen, log)
        except Exception as e:  # noqa: BLE001 - surface it, never kill the app
            self.call_from_thread(log.write, f"[red]{type(e).__name__}: {e}[/]")
        finally:
            self.call_from_thread(setattr, self.query_one("#run", Button), "disabled", False)

    def _row(self, run: str, metric: str, value: str) -> None:
        self.call_from_thread(self.query_one("#results", DataTable).add_row, run, metric, value)

    def _run_workload(self, task: str, log: RichLog) -> None:
        name, size = task.split(":", 1)
        self.call_from_thread(log.write, f"running workload [b]{name}/{size}[/]…")
        res = runner.run_workload(wl.get(name), FIXTURES, size)
        samples = sorted(res.get("samples_ms") or [res.get("wall_ms", 0)])
        med = samples[len(samples) // 2]
        self._row(f"{name}/{size}", "median ms", f"{med:.3f}")
        self._row(f"{name}/{size}", "p90 ms", f"{samples[max(0, int(.9*len(samples))-1)]:.3f}")
        for k, v in (res.get("detail") or {}).items():
            self._row(f"{name}/{size}", k, str(v))
        self.call_from_thread(log.write, f"[green]done[/] — median {med:.3f} ms")

    def _run_capability(self, task: str, chosen: list[str], log: RichLog) -> None:
        cap = caps.get(task)
        try:
            limit = int(self.query_one("#limit", Input).value or "10")
        except ValueError:
            limit = 10
        source = str(self.query_one("#source", Select).value)
        samples = next_action_samples(load_sessions(source))[:limit]
        if not samples:
            self.call_from_thread(log.write, "[red]no samples — no pi traces found[/]")
            return
        n_groups = len({s.group for s in samples})
        self.call_from_thread(
            log.write, f"{len(samples)} samples from {n_groups} session(s)"
        )
        for name in chosen:
            prov = self._detected[name].provider()
            self.call_from_thread(log.write, f"[b]{name}[/] on {task}…")
            out = runner.run_capability(
                prov, cap, samples,
                on_progress=lambda i, n, _m=name: self.call_from_thread(
                    log.write, f"  {_m} {i}/{n}"
                ) if i % 5 == 0 or i == n else None,
            )
            s = out["summary"]
            for key in ("n", "top1", "top3", "valid", "latency_p50_ms", "tokens_in_mean"):
                if key in s:
                    self._row(name, key, str(s[key]))
            if ci := s.get("top1_ci"):
                self._row(name, "top1 95% CI", f"{ci[0]:.2f} – {ci[1]:.2f}")
            if s.get("underpowered"):
                self._row(name, "warning", "n too small to resolve 10pp")
            # The decision, not just the score: is it worth its own latency?
            be = BreakEven(
                hit_rate=s.get("top1", 0.0),
                saved_per_hit_ms=0.35,  # a file read, measured; see README
                predictor_latency_ms=s.get("latency_p50_ms", 0.0),
            )
            self._row(name, "vs a 0.35ms read", "WORTH IT" if be.worth_it else "NET NEGATIVE")
            runner.save({"results": [out]}, RESULTS, task)
        self.call_from_thread(log.write, "[green]done[/]")

    def _run_prompt(self, chosen: list[str], log: RichLog) -> None:
        text = self.query_one("#prompt", Input).value.strip()
        if not text:
            self.call_from_thread(log.write, "[red]enter a prompt first[/]")
            return
        for name in chosen:
            prov = self._detected[name].provider()
            self.call_from_thread(log.write, f"[b]{name}[/]…")
            c = prov.complete([{"role": "user", "content": text}], max_tokens=512)
            if not c.ok:
                self._row(name, "error", c.error or "?")
                continue
            self._row(name, "latency ms", f"{c.latency_ms:.0f}")
            if c.usage_reported:
                self._row(name, "tokens in/out", f"{c.prompt_tokens}/{c.completion_tokens}")
                if c.completion_tokens and c.latency_ms:
                    tps = c.completion_tokens / (c.latency_ms / 1000)
                    self._row(name, "tokens/sec", f"{tps:.1f}")
            self._row(name, "reply", c.text.strip().replace("\n", " ")[:120])
            self.call_from_thread(log.write, f"  {c.text.strip()[:300]}")
        self.call_from_thread(log.write, "[green]done[/]")


def main() -> None:
    AgentBenchTUI().run()
