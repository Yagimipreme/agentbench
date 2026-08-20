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
