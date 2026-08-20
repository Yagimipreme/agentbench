from pathlib import Path

from agentbench import capabilities as caps
from agentbench import workloads as wl
from agentbench.capabilities.base import Sample, extract_json
from agentbench.capabilities.next_action import canonical
from agentbench.scoring import BreakEven, bootstrap_ci, grouped_split


def test_all_ten_capabilities_registered():
    # Ten use cases; next_action ships as two variants (closed + open).
    assert len(caps.REGISTRY) == 11
    assert set(caps.implemented()) == {
        "next_action_closed", "next_action_open", "code_localization", "phase_detection",
    }


def test_stubs_name_what_blocks_them():
    for name, c in caps.REGISTRY.items():
        if not c.implemented:
            assert c.blocked_on, f"{name} must say why it is not implemented"


def test_canonical_is_key_order_independent():
    assert canonical("read", {"a": 1, "b": 2}) == canonical("read", {"b": 2, "a": 1})


def test_extract_json_survives_fences_and_prose():
    assert extract_json('Sure!\n```json\n{"phase":"edit"}\n```') == {"phase": "edit"}
    assert extract_json('{"ranked":[1,2]}') == {"ranked": [1, 2]}
    assert extract_json("no json here") is None


def test_phase_detection_scores_exact_label():
    cap = caps.get("phase_detection")
    s = Sample(id="1", group="g", payload={"events": []}, label="verify")
    assert cap.score(cap.parse('{"phase":"verify"}'), s)["top1"] == 1.0
    assert cap.score(cap.parse('{"phase":"edit"}'), s)["top1"] == 0.0


def test_closed_ranking_resolves_indices():
    cap = caps.get("next_action_closed")
    s = Sample(id="1", group="g", payload={"events": [], "candidates": ["a", "b", "c"]}, label="b")
    sc = cap.score(cap.parse('{"ranked":[1,0,2]}'), s)
    assert sc["top1"] == 1.0 and sc["rank"] == 1.0


def test_grouped_split_never_straddles_a_group():
    train, test = grouped_split(["s1"] * 5 + ["s2"] * 5 + ["s3"] * 5)
    assert not (train & test)


def test_bootstrap_ci_brackets_the_mean():
    mean, lo, hi = bootstrap_ci([1.0, 0.0, 1.0, 1.0, 0.0, 1.0])
    assert lo <= mean <= hi


def test_breakeven_rejects_cheap_work():
    # The read-speculation result: a 0.35 ms read cannot repay a 40 ms predictor.
    be = BreakEven(hit_rate=0.9, saved_per_hit_ms=0.35, predictor_latency_ms=40.0)
    assert not be.worth_it
    assert be.required_hit_rate() is None  # unreachable at any accuracy


def test_breakeven_accepts_expensive_work():
    be = BreakEven(hit_rate=0.5, saved_per_hit_ms=8000.0, predictor_latency_ms=40.0)
    assert be.worth_it


def test_miss_penalty_can_flip_the_verdict():
    cheap = BreakEven(hit_rate=0.6, saved_per_hit_ms=100.0, predictor_latency_ms=10.0)
    costly = BreakEven(
        hit_rate=0.6, saved_per_hit_ms=100.0, predictor_latency_ms=10.0,
        miss_penalty_ms=500.0, k=3,
    )
    assert cheap.worth_it and not costly.worth_it


def test_workloads_registered():
    assert set(wl.REGISTRY) == {"read_file", "fix_broken", "test_suite"}


def test_read_file_workload_runs(tmp_path: Path):
    w = wl.get("read_file")
    w.setup(tmp_path, "tiny")
    r = w.run(tmp_path, "tiny", repeats=3)
    assert r.detail["bytes"] > 0 and r.median_ms >= 0


def test_workload_runs_from_a_relative_root(tmp_path, monkeypatch):
    """Workloads must survive a relative fixtures root.

    `run_workload` is called with Path("fixtures") from the CLI. Passing that
    through as both cwd and target made pytest exit 4 without running a thing.
    """
    from agentbench import runner

    monkeypatch.chdir(tmp_path)
    out = runner.run_workload(wl.get("fix_broken"), Path("fixtures"), "default")
    assert out["error"] is None
    # Exit 1 = the fixture bug was detected. Exit 4 = pytest never ran.
    assert out["detail"]["exit_code"] == 1, out["detail"]


def test_both_trace_sources_registered():
    from agentbench.datasets import SOURCES

    assert set(SOURCES) == {"pi", "claude"}


def test_adapters_normalise_to_one_schema(tmp_path):
    """A pi trace and a Claude trace must produce the same Event shape."""
    import json

    from agentbench.datasets import claude_traces, pi_traces

    pi_file = tmp_path / "s" / "a.jsonl"
    pi_file.parent.mkdir()
    pi_file.write_text(
        json.dumps({"type": "message", "message": {"role": "assistant", "timestamp": 1000,
                    "content": [{"type": "toolCall", "id": "c1", "name": "read",
                                 "arguments": '{"path":"x.go"}'}]}}) + "\n"
        + json.dumps({"type": "message", "message": {"role": "toolResult", "timestamp": 1200,
                      "toolCallId": "c1", "toolName": "read", "content": "ok"}}) + "\n"
    )
    cc_file = tmp_path / "p" / "b.jsonl"
    cc_file.parent.mkdir()
    cc_file.write_text(
        json.dumps({"type": "assistant", "timestamp": "2026-08-20T09:00:00.000Z",
                    "message": {"content": [{"type": "tool_use", "id": "t1", "name": "Read",
                                             "input": {"path": "x.go"}}]}}) + "\n"
        + json.dumps({"type": "user", "timestamp": "2026-08-20T09:00:01.000Z",
                      "message": {"content": [{"type": "tool_result", "tool_use_id": "t1",
                                               "content": "ok"}]}}) + "\n"
    )
    pe = list(pi_traces.iter_events(pi_file))
    ce = list(claude_traces.iter_events(cc_file))
    for evs in (pe, ce):
        assert [e.role for e in evs] == ["toolCall", "toolResult"]
        assert evs[0].args == {"path": "x.go"}
        assert evs[0].call_id == evs[1].call_id  # the join key holds
        assert isinstance(evs[0].ts, float)      # both normalised to epoch ms


def test_credential_shaped_args_are_redacted():
    from agentbench.datasets.events import parse_args

    assert parse_args('{"path":"x","api_key":"sk-live"}') == {"path": "x", "api_key": "<redacted>"}


def test_bash_read_classifier_rejects_effectful_commands():
    from agentbench.datasets.claude_traces import _bash_is_read_only

    assert _bash_is_read_only("grep -rn foo internal/")
    assert _bash_is_read_only("sed -n '1,20p' a.go")
    assert not _bash_is_read_only("cat a > b")        # redirect writes
    assert not _bash_is_read_only("rm -rf /tmp/x")
    assert not _bash_is_read_only("git commit -m x")
    assert not _bash_is_read_only("grep x a | tee b")  # pipes to a writer


class _FakeProvider:
    """Deterministic stand-in so progress/clipping are testable without a model."""

    name = "fake"
    model = "fake"
    num_ctx = 100

    def __init__(self, prompt_tokens: int = 10, text: str = '{"ranked":[0]}') -> None:
        self._pt = prompt_tokens
        self._text = text

    def complete(self, messages, **kw):
        from agentbench.providers.base import Completion

        return Completion(
            text=self._text, model=self.model, latency_ms=1.0,
            prompt_tokens=self._pt, completion_tokens=3, usage_reported=True,
        )


def test_progress_callback_fires_once_per_sample_with_the_row():
    """Every sample, not every Nth: at ~10s/call a stride reads as a hung run."""
    from agentbench import capabilities as c
    from agentbench import runner
    from agentbench.capabilities.base import Sample

    cap = c.get("next_action_closed")
    samples = [
        Sample(id=str(i), group="g", payload={"events": [], "candidates": ["a", "b"]}, label="a")
        for i in range(5)
    ]
    seen: list[tuple[int, int, bool]] = []
    runner.run_capability(
        _FakeProvider(), cap, samples,
        on_progress=lambda i, n, row: seen.append((i, n, "latency_ms" in row)),
    )
    assert [s[0] for s in seen] == [1, 2, 3, 4, 5]
    assert all(s[1] == 5 and s[2] for s in seen)


def test_prompt_clipping_is_detected_and_reported():
    """A prompt at the context limit was silently truncated by the server; a
    score derived from it is a different experiment, not a weaker one."""
    from agentbench import capabilities as c
    from agentbench import runner
    from agentbench.capabilities.base import Sample

    cap = c.get("next_action_closed")
    samples = [Sample(id="1", group="g", payload={"events": [], "candidates": ["a"]}, label="a")]

    ok = runner.run_capability(_FakeProvider(prompt_tokens=10), cap, samples)
    assert ok["summary"]["prompts_clipped"] == 0

    over = runner.run_capability(_FakeProvider(prompt_tokens=100), cap, samples)
    assert over["summary"]["prompts_clipped"] == 1
    assert over["rows"][0]["prompt_clipped"] is True


def test_trajectory_window_is_bounded():
    """An unbounded prefix reached 114k tokens on a real Claude session, which a
    local model silently truncates — scoring a prompt it never fully saw."""
    from agentbench.capabilities.base import Sample
    from agentbench.capabilities.next_action import DEFAULT_MAX_CHARS, NextActionOpen

    events = [
        {"role": "toolResult", "tool": "read", "result": "x" * 5000} for _ in range(200)
    ]
    s = Sample(id="1", group="g", payload={"events": events}, label="read {}")
    size = sum(len(m["content"]) for m in NextActionOpen().prompt(s))
    assert size < DEFAULT_MAX_CHARS + 2000, f"prompt not bounded: {size} chars"


def test_trajectory_window_keeps_the_most_recent_events():
    """The tail predicts the next call; dropping it would invert the task."""
    from agentbench.capabilities.next_action import _render_trajectory

    events = [{"role": "toolCall", "tool": f"t{i}", "args": {}} for i in range(100)]
    out = _render_trajectory(events)
    assert "t99" in out and "t0 " not in out
    assert "earlier event(s) omitted" in out


def test_placement_maps_to_ollama_layer_counts():
    from agentbench.providers.ollama import PLACEMENTS, _num_gpu_for

    assert _num_gpu_for("auto") is None      # let ollama decide
    assert _num_gpu_for("cpu") == 0
    assert _num_gpu_for("gpu") == 999
    assert _num_gpu_for("hybrid:16") == 16
    assert set(PLACEMENTS) >= {"auto", "cpu", "gpu"}


def test_unknown_placement_is_rejected_not_silently_ignored():
    import pytest

    from agentbench.providers.ollama import _num_gpu_for

    with pytest.raises(ValueError, match="unknown placement"):
        _num_gpu_for("turbo")


def test_placement_only_reaches_backends_that_understand_it():
    """Only Ollama exposes layer placement; others would reject the kwarg."""
    from agentbench.discovery import Detected

    oll = Detected("m", "ollama", "m", "http://x", "detected")
    assert oll.to_spec("cpu")["placement"] == "cpu"
    assert "placement" not in oll.to_spec("auto")

    api = Detected("m", "openai", "m", "http://x", "detected")
    assert "placement" not in api.to_spec("gpu")


def test_every_capability_declares_a_dataset_that_exists():
    from agentbench.datasets import BUILDERS

    for name in caps.implemented():
        ds = caps.get(name).dataset
        assert ds in BUILDERS, f"{name} declares dataset {ds!r} with no builder"


def _synthetic_sessions():
    """A trajectory with a user request, reads, an edit and a test run."""
    from agentbench.datasets.events import Event, Session

    evs = [
        Event("user", 1.0, text="Fix the running total helper in totals.py"),
        Event("toolCall", 2.0, tool="read", call_id="c1", args={"path": "totals.py"}),
        Event("toolResult", 3.0, tool="read", call_id="c1", result="def running_total(): ..."),
        Event("toolCall", 4.0, tool="grep", call_id="c2", args={"pattern": "running_total"}),
        Event("toolResult", 5.0, tool="grep", call_id="c2", result="totals.py:1"),
        Event("toolCall", 6.0, tool="read", call_id="c3", args={"path": "test_totals.py"}),
        Event("toolResult", 7.0, tool="read", call_id="c3", result="assert ..."),
        Event("toolCall", 8.0, tool="write", call_id="c4", args={"path": "totals.py"}),
        Event("toolResult", 9.0, tool="write", call_id="c4", result="ok"),
        Event("toolCall", 10.0, tool="bash", call_id="c5", args={"command": "pytest -q"}),
        Event("toolResult", 11.0, tool="bash", call_id="c5", result="1 passed"),
        Event("toolCall", 12.0, tool="read", call_id="c6", args={"path": "totals.py"}),
        Event("toolResult", 13.0, tool="read", call_id="c6", result="def running_total(): ..."),
    ]
    return [Session(id=f"s{i}", source="test", events=list(evs)) for i in range(3)]


def test_each_capability_scores_a_correct_answer_as_one():
    """The regression that motivated builders.

    Feeding every capability the next-action dataset made code_localization
    crash on a missing key and made phase_detection compare a phase against a
    tool call — so a PERFECT answer scored 0.00 and was reported as a result.
    A correct prediction must score 1.0 for every implemented capability.
    """
    from agentbench.datasets import build_samples

    sessions = _synthetic_sessions()
    for name in caps.implemented():
        cap = caps.get(name)
        samples = build_samples(cap.dataset, sessions)
        assert samples, f"{name}: builder {cap.dataset!r} produced no samples"
        s = samples[0]
        cap.prompt(s)  # must not raise on its own payload shape

        if name == "phase_detection":
            text = '{"phase":"%s"}' % s.label
        elif name == "next_action_open":
            import json

            tool, _, args = str(s.label).partition(" ")
            text = json.dumps({"ranked": [{"tool": tool, "args": json.loads(args)}]})
        else:
            idx = s.payload["candidates"].index(s.label)
            text = '{"ranked":[%d]}' % idx

        score = cap.score(cap.parse(text), s)
        assert score["top1"] == 1.0, f"{name}: a correct answer scored {score}"


def test_phase_labels_come_from_observable_actions():
    from agentbench.datasets.builders import phase_detection

    samples = phase_detection(_synthetic_sessions(), window=3, stride=1)
    assert samples
    assert {s.label for s in samples} <= {"exploration", "edit", "verify", "stuck"}
