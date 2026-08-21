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

import time
import typing
from pathlib import Path

from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.theme import Theme
from textual.widgets import (
    Button,
    DataTable,
    Footer,
    Header,
    Input,
    Label,
    ProgressBar,
    RadioButton,
    RadioSet,
    RichLog,
    Select,
    SelectionList,
    Static,
)

from . import capabilities as caps
from . import config, runner
from . import workloads as wl
from .datasets import SOURCES, build_samples, load_sessions
from .discovery import detect_all
from .providers.ollama import PLACEMENTS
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


# opencode's own palette (packages/tui/src/theme/assets/opencode.json, dark
# branch) — same peach primary, near-black steps, thin-border look.
OPENCODE_THEME = Theme(
    name="opencode",
    dark=True,
    primary="#fab283",
    secondary="#5c9cf5",
    accent="#9d7cd8",
    warning="#f5a742",
    error="#e06c75",
    success="#7fd88f",
    foreground="#eeeeee",
    background="#0a0a0a",
    surface="#141414",
    panel="#1e1e1e",
    variables={
        "border": "#484848",
        "border-blurred": "#3c3c3c",
        "text-muted": "#808080",
    },
)


class AgentBenchTUI(App):
    CSS = """
    Screen { layout: vertical; background: $background; }
    #top { height: auto; }
    #left { width: 42%; height: auto; border: solid $border; background: $panel; padding: 0 1; }
    #right { width: 1fr; height: auto; border: solid $border; background: $panel; padding: 0 1; }
    #left:focus-within, #right:focus-within { border: solid $primary; }
    SelectionList { height: 10; background: $panel; }
    RadioSet, Select, Input { border: solid $border; background: $surface; }
    RadioSet:focus, Select:focus, Input:focus { border: solid $primary; }
    #status { height: 1; color: $primary; background: $surface; padding: 0 1; }
    #progress { height: 1; }
    #log { height: 8; border: solid $border-blurred; background: $surface; }
    #results { height: 1fr; border: solid $border-blurred; background: $surface; }
    .hint { color: $text-muted; }
    Button { margin: 1 0; background: $surface; border: solid $border; }
    Button.-primary { background: $primary 20%; color: $primary; border: solid $primary; }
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
                yield Label("Placement  [dim](ollama only)[/]")
                yield Select(
                    [(p, p) for p in PLACEMENTS], id="placement", allow_blank=False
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
        yield Static("idle", id="status")
        yield ProgressBar(id="progress", total=100, show_eta=False)
        yield RichLog(id="log", markup=True, highlight=False)
        yield DataTable(id="results", zebra_stripes=True)
        yield Footer()

    def on_mount(self) -> None:
        self.register_theme(OPENCODE_THEME)
        self.theme = "opencode"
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
        return {0: "cap", 1: "runtime", 2: "replay"}[rs.pressed_index]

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
        elif mode == "runtime":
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
        self.query_one("#progress", ProgressBar).update(total=100, progress=0)
        self.query_one("#status", Static).update("starting…")
        self._execute(mode, chosen, str(self.query_one("#task", Select).value))

    @work(thread=True)
    def _execute(self, mode: str, chosen: list[str], task: str) -> None:
        log = self.query_one("#log", RichLog)
        try:
            if mode == "work":
                self._run_workload(task, log)
            elif mode == "cap":
                self._run_capability(task, chosen, log)
            elif mode == "replay":
                self._run_replay(task, chosen, log)
            elif mode == "runtime":
                self._run_runtime(task, chosen, log)
            else:
                self._run_prompt(chosen, log)
        except Exception as e:  # noqa: BLE001 - surface it, never kill the app
            self.call_from_thread(log.write, f"[red]{type(e).__name__}: {e}[/]")
        finally:
            self._status("done")
            self.call_from_thread(setattr, self.query_one("#run", Button), "disabled", False)

    def _status(self, text: str) -> None:
        self.call_from_thread(self.query_one("#status", Static).update, text)

    def _progress(self, done: int, total: int) -> None:
        bar = self.query_one("#progress", ProgressBar)
        self.call_from_thread(bar.update, total=total, progress=done)

    def _row(self, run: str, metric: str, value: str) -> None:
        self.call_from_thread(self.query_one("#results", DataTable).add_row, run, metric, value)

    def _run_workload(self, task: str, log: RichLog) -> None:
        name, size = task.split(":", 1)
        self._status(f"running {name}/{size} — generating fixture, then timing…")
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
        self._status(f"loading {source} corpus…")
        self.call_from_thread(
            log.write, f"[dim]parsing {source} transcripts → {cap.dataset} samples…[/]"
        )
        samples = build_samples(cap.dataset, load_sessions(source))[:limit]
        if not samples:
            self.call_from_thread(
                log.write,
                f"[red]no {cap.dataset} samples could be built from the {source} corpus[/] — "
                "try the other trace source",
            )
            return
        n_groups = len({s.group for s in samples})
        self.call_from_thread(
            log.write, f"{len(samples)} samples from {n_groups} session(s)"
        )
        placement = str(self.query_one("#placement", Select).value)
        if len(chosen) > 1:
            # Sequential on purpose: concurrent models would contend for the
            # same GPU/CPU and make every latency number meaningless.
            self.call_from_thread(
                log.write,
                f"[dim]{len(chosen)} models, run one at a time: {', '.join(chosen)}[/]",
            )
        for mi, name in enumerate(chosen, 1):
            prov = self._detected[name].provider(placement)
            self.call_from_thread(
                log.write,
                f"[b]{name}[/] ({mi}/{len(chosen)}) on {task} — "
                f"{len(samples)} samples, placement={placement}",
            )
            t0 = time.perf_counter()
            hits = [0]

            def progress(i: int, n: int, row: dict, _m=name, _t0=t0, _h=hits, _mi=mi) -> None:
                # Every sample, not every fifth: at ~10s per call a stride of 5
                # is nearly a minute of silence, which reads as a hung run.
                _h[0] += int((row.get("scores") or {}).get("top1", 0.0) == 1.0)
                elapsed = time.perf_counter() - _t0
                eta = (elapsed / i) * (n - i)
                self._progress(i, n)
                self._status(
                    f"[{_mi}/{len(chosen)}] {_m}  {i}/{n}  "
                    f"top1 {_h[0]}/{i}  {elapsed:.0f}s elapsed  ~{eta:.0f}s left"
                )
                flag = " [red]CLIPPED[/]" if row.get("prompt_clipped") else ""
                err = f" [red]{row['error'][:40]}[/]" if row.get("error") else ""
                self.call_from_thread(
                    log.write,
                    f"  {i}/{n} {row.get('latency_ms', 0):.0f}ms "
                    f"{row.get('prompt_tokens', 0)}tok "
                    f"{'[green]hit' if (row.get('scores') or {}).get('top1') else '[dim]miss'}[/]"
                    f"{flag}{err}",
                )

            out = runner.run_capability(prov, cap, samples, on_progress=progress)
            s = out["summary"]
            for key in ("n", "top1", "top3", "valid", "latency_p50_ms",
                        "tokens_in_mean", "prompts_clipped", "majority_baseline"):
                if key in s:
                    self._row(name, key, str(s[key]))
            if ci := s.get("top1_ci"):
                self._row(name, "top1 95% CI", f"{ci[0]:.2f} – {ci[1]:.2f}")
            if s.get("majority_baseline") is not None and "top1" in s:
                verdict = "beats it" if s.get("beats_baseline") else "WORSE than always guessing"
                self._row(name, "vs majority class",
                          f"{s['top1']:.2f} vs {s['majority_baseline']:.2f} ({verdict})")
            if (obs := s.get("placement_observed")) is not None:
                self._row(name, "placement", f"{placement} requested / {obs} observed")
                self._row(name, "on GPU", f"{s.get('gpu_fraction', 0) * 100:.0f}% of weights")
                if placement == "gpu" and obs != "gpu":
                    self._row(name, "WARNING", "asked for GPU, ran on CPU — is ollama-cuda installed?")
            if s.get("prompts_clipped"):
                self._row(name, "WARNING", f"{s['prompts_clipped']} prompt(s) hit the context "
                                           "limit — scores are not trustworthy")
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

    def _run_runtime(self, task: str, chosen: list[str], log: RichLog) -> None:
        """Run capability with tool runtime measurements display.

        Shows model latency alongside tool operation costs, separated,
        so the user can see what the predictor costs versus real work.
        """
        cap = caps.get(task)
        try:
            limit = int(self.query_one("#limit", Input).value or "10")
        except ValueError:
            limit = 10
        source = str(self.query_one("#source", Select).value)
        self._status(f"loading {source} corpus…")
        self.call_from_thread(
            log.write, f"[dim]parsing {source} transcripts → {cap.dataset} samples…[/]"
        )
        samples = build_samples(cap.dataset, load_sessions(source))[:limit]
        if not samples:
            self.call_from_thread(
                log.write,
                f"[red]no {cap.dataset} samples could be built from the {source} corpus[/] — "
                "try the other trace source",
            )
            return
        n_groups = len({s.group for s in samples})
        self.call_from_thread(
            log.write, f"{len(samples)} samples from {n_groups} session(s)"
        )
        placement = str(self.query_one("#placement", Select).value)
        if len(chosen) > 1:
            self.call_from_thread(
                log.write,
                f"[dim]{len(chosen)} models, run one at a time: {', '.join(chosen)}[/]",
            )
        for mi, name in enumerate(chosen, 1):
            prov = self._detected[name].provider(placement)
            self.call_from_thread(
                log.write,
                f"[b]{name}[/] ({mi}/{len(chosen)}) on {task} — "
                f"{len(samples)} samples, placement={placement}",
            )
            t0 = time.perf_counter()
            hits = [0]

            def progress(i: int, n: int, row: dict, _m=name, _t0=t0, _h=hits, _mi=mi) -> None:
                _h[0] += int((row.get("scores") or {}).get("top1", 0.0) == 1.0)
                elapsed = time.perf_counter() - _t0
                eta = (elapsed / i) * (n - i)
                self._progress(i, n)
                self._status(
                    f"[{_mi}/{len(chosen)}] {_m}  {i}/{n}  {elapsed:.0f}s elapsed  ~{eta:.0f}s left"
                )
                flag = " [red]CLIPPED[/]" if row.get("prompt_clipped") else ""
                err = f" [red]{row['error'][:40]}[/]" if row.get("error") else ""
                # Show both model latency and tool/runtime cost
                runtime_cost = row.get("runtime_ms", 0)
                self.call_from_thread(
                    log.write,
                    f"  {i}/{n} latency={row.get('latency_ms', 0):.0f}ms "
                    f"runtime={runtime_cost:.0f}ms "
                    f"{'[green]hit' if (row.get('scores') or {}).get('top1') else '[dim]miss'}[/]"
                    f"{flag}{err}",
                )

            out = runner.run_capability(prov, cap, samples, on_progress=progress)
            s = out["summary"]
            # Display runtime/metric rows
            for key in ("n", "top1", "top3", "valid", "latency_p50_ms",
                        "tokens_in_mean", "prompts_clipped", "majority_baseline",
                        "runtime_ms"):
                if key in s:
                    self._row(name, key, str(s[key]))
            if ci := s.get("top1_ci"):
                self._row(name, "top1 95% CI", f"{ci[0]:.2f} – {ci[1]:.2f}")
            if s.get("majority_baseline") is not None and "top1" in s:
                verdict = "beats it" if s.get("beats_baseline") else "WORSE than always guessing"
                self._row(name, "vs majority class",
                          f"{s['top1']:.2f} vs {s['majority_baseline']:.2f} ({verdict})")
            be = BreakEven(
                hit_rate=s.get("top1", 0.0),
                saved_per_hit_ms=0.35,
                predictor_latency_ms=s.get("latency_p50_ms", 0.0),
            )
            self._row(name, "vs a 0.35ms read", "WORTH IT" if be.worth_it else "NET NEGATIVE")
            runner.save({"results": [out]}, RESULTS, task)
        self.call_from_thread(log.write, "[green]done[/]")

    def _run_replay(self, task: str, chosen: list[str], log: RichLog) -> None:
        """Run the replay substrate for a capability.

        Inserts the capability predictor into the recorded trajectory and measures
        whether it actually saves time or improves outcomes.

        Shows: prediction quality, runtime cost, replay delta (T_baseline - T_with_predictor),
        and net gain/loss.
        """
        from . import replay as rmod

        cap_name = task
        cap = caps.REGISTRY.get(cap_name)
        if cap is None:
            self.call_from_thread(
                log.write,
                f"[red]unknown capability: {cap_name}[/]",
            )
            return
        # Ensure at least one model is selected
        chosen = [
            n
            for n in chosen
            if self._probes.get(n, type("Probe", (), {"roles": set()})()).roles
        ]
        if not chosen:
            self.call_from_thread(
                log.write, "[red]select at least one model first[/]"
            )
            return
        # Load source corpus
        source = str(self.query_one("#source", Select).value)
        from pathlib import Path
        from agentbench.datasets.pi_traces import sessions as pi_sessions

        root = Path(".").resolve()
        all_sessions = list(pi_sessions(root))
        sessions = all_sessions[:2] if all_sessions else []
        if not sessions:
            self.call_from_thread(
                log.write, "[red]no pi sessions found — replay needs trace data[/]"
            )
            return
        from agentbench.datasets import build_samples

        samples = build_samples(cap.dataset, sessions)[: int(self.query_one("#limit", Input).value or "10")]
        if not samples:
            self.call_from_thread(
                log.write, f"[red]no {cap.dataset} samples could be built[/]"
            )
            return
        # Run replay substrate (no provider = baseline estimates)
        try:
            result = rmod.run_replay_substrate(samples, cap, provider=None)
            summary = result.get("summary", {})
            results = result.get("results", [])
            # Display summary
            self._row(cap_name, "n", str(summary.get("n", 0)))
            self._row(cap_name, "mean_delta_ms", f"{summary.get('mean_delta_ms', 0):.1f}")
            self._row(cap_name, "median_delta_ms", f"{summary.get('median_delta_ms', 0):.1f}")
            self._row(cap_name, "mean_runtime_ms", f"{summary.get('mean_runtime_ms', 0):.1f}")
            self._row(cap_name, "mean_top1", f"{summary.get('mean_top1', 0):.2f}")
            self._row(cap_name, "net_gain_pct", f"{summary.get('net_gain_pct', 0):.1f}%")
            # Display per-result detail rows
            for i, rr in enumerate(results[:5]):
                delta = rr.get("replay_delta_ms", 0)
                gain = " [green]GAIN[/]" if rr.get("net_gain") else " [red]LOSS[/]"
                avoided = rr.get("avoided_ops", 0)
                avoided_detail = ", ".join(rr.get("avoided_detail", [])) if rr.get("avoided_detail") else ""
                self._row(
                    cap_name,
                    f"result[{i}]_detail",
                    f"delta={delta:.1f}ms {gain} avoided={avoided}{' [' + avoided_detail + ']' if avoided_detail else ''}",
                )
            # Detailed row for first result with full breakdown
            if results:
                r = results[0]
                delta = r.get("replay_delta_ms", 0)
                avoided = r.get("avoided_ops", 0)
                net_gain = r.get("net_gain", False)
                avoided_detail = ", ".join(r.get("avoided_detail", [])) if r.get("avoided_detail") else ""
                components = []
                if avoided_detail:
                    components.append(f"avoided_detail={avoided_detail}")
                components.append(f"net_gain={net_gain}")
                self._row(cap_name, "details", f"delta={delta:.1f}ms, {', '.join(components)}")
        except Exception as e:  # noqa: BLE001
            self.call_from_thread(log.write, f"[red]replay error: {type(e).__name__}: {e}[/]")

    def _run_prompt(self, chosen: list[str], log: RichLog) -> None:
        text = self.query_one("#prompt", Input).value.strip()
        if not text:
            self.call_from_thread(log.write, "[red]enter a prompt first[/]")
            return
        for name in chosen:
            prov = self._detected[name].provider(
                str(self.query_one("#placement", Select).value)
            )
            self._status(f"{name} — waiting for reply…")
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
