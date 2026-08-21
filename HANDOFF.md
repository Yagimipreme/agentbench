# Handoff Document — AgentBench Benchmark Redefinition

**Session Date**: August 21, 2026  
**Status**: Build mode (not read-only plan mode)  
**Goal**: Redefine benchmark modes/tasks for cleaner TUI communication and add "Would it actually help?" replay substrate

---

## ✅ Completed in This Session

### Phase P0: Replay Substrate (Foundation)
- **`src/agentbench/replay.py`** — New module with:
  - `ReplayResult` dataclass: sample_id, group, capability_score, runtime_ms, predictor_latency_ms, replay_delta_ms, avoided_ops, avoided_detail, net_gain, error
  - `replay_dataset(samples, capability, provider=None)` — main entry point
  - `compute_summary(results)` — aggregates ΔT + economics
  - `SPECULATION_OVERHEAD_MS = 20.0` — fixed overhead constant
- **`src/agentbench/runner.py`** — Integrated via:
  - Added import: `from .replay import replay_dataset, compute_summary, ReplayResult`
  - Added `run_replay_substrate(samples, capability, provider=None)` — returns {"model", "capability", "summary", "results"}

### Phase P1: Observation Processing Capability
- **`src/agentbench/datasets/builders.py`** — Added `observation_processing(sessions, n_candidates=5)` builder
- **`src/agentbench/capabilities/observation_processing.py`** — Full capability:
  - `name = "observation_processing"`, `implemented = True`, `dataset = "observation_processing"`, `model_roles = ("chat",)`
  - Prompt: "Classify unfamiliar logs and error output into bounded categories. JSON only."
  - Parse: `extract_json()` with 6 fields (type, file, line, test, expected, actual)
  - Score: per-field accuracy (type_exact, file_exact, line_match, test_match, expected_match, actual_match) + fields_correct (0-1 scale) + valid
  - Baselines: `regex_baseline(log)` and `fsm_baseline(log)` — mandatory per taxonomy
- **`src/agentbench/datasets/builders.py`** — Fixed `.get()` → dot notation for Event attributes

### Phase P1: Context Prefetch Capability
- **`src/agentbench/datasets/builders.py`** — Added `context_prefetch(sessions, horizon=3, n_candidates=6, min_prefix=2)` builder
- **`src/agentbench/capabilities/context_prefetch.py`** — Full capability:
  - `name = "context_prefetch"`, `implemented = True`, `dataset = "context_prefetch"`, `model_roles = ("chat", "embedding", "reranking")`
  - Closed variant: rank candidate resources; open variant: generate {resource_type, name} from scratch
  - `replay_delta()` method: computes delta ms, avoided_ops, net_gain per sample
  - Baselines: `last_n_prefetch(log_events, horizon)` and `dependency_graph_prefetch(current_file, pool, horizon)`
- **Removed `_render_trajectory` dependency** — prompt now uses task/horizon/candidates from payload

### TUI Updates (3 Modes)
- **`src/agentbench/tui.py`** — Mode radio buttons: Capability / Runtime / Replay (replaced old Capability benchmark / Workload cost / Free prompt)
- **Task selector**: `_task_options()` — shows all 10 capabilities with status badges
- **`_execute()`**: Dispatches to `_run_capability()`, `_run_replay()`, or `_run_prompt()`
- **`_run_replay()`**: New method running replay substrate, displaying summary stats (n, mean_delta_ms, median_delta_ms, mean_runtime_ms, mean_top1, net_gain_pct)

### CLI Updates
- **`agentbench caps`** — Shows all 10 capabilities with status and blocked_on reasons
- **`agentbench replay`** — Runs replay substrate for any capability

### Test Updates
- **`tests/test_smoke.py`** — Updated to new capability structure (10 capabilities, merged next-action variants)
- Fixed 4 builder bugs: `.get()` → dot notation for Event attributes, `min_prefix` parameter, label string vs list

---

## 📊 Current State

### 10 Capabilities (merged next-action variants)
| # | Capability | Implemented | Key Metric |
|---|---|---|---|
| 1 | `next_action_closed` | ✅ | Top-1/3/MRR |
| 2 | `code_localization` | ✅ | Recall@K/MRR |
| 3 | `phase_detection` | ✅ | Top-1 accuracy |
| 3 | `context_prefetch` | ✅ | Precision@K/Recall@K |
| 5 | `observation_processing` | ✅ | Per-field structured accuracy |
| 6 | `trajectory_retrieval` | 🔲 | Recall@K/MRR |
| 7 | `route_features` | 🔲 | Tool/context/runtime prediction |
| 8 | `speculative_patching` | 🔲 | success@1/parses/compiles |
| 9 | `agent_watchdog` | 🔲 | Loop/stalled/delta detection |
| 10 | `context_compression` | 🔲 | Functional fidelity |

### TUI Modes
- **Capability** — "Can X perform task Y?" (pure prediction accuracy)
- **Runtime** — "What does X cost on this machine?" (model + tool timings, separated)
- **Replay** — "Would it actually help?" (the missing piece: replay during real trajectories)

### Baseline Infrastructure (mandatory per new taxonomy)
- Observation processing: regex_baseline(), fsm_baseline()
- Context prefetch: last_n_prefetch(), dependency_graph_prefetch()
- To be added for all capabilities

---

## 🔄 What Needs Continued Work

### High Priority
1. **Phase P2: Agent Watchdog** — Implement synthetic labels from trajectory analysis
2. **Phase P3: Trajectory Retrieval** — Embedding/reranking infrastructure + replay measurements
3. **Phase P4: Speculative Patching** — Sandbox/patch application layer with build/test evaluation

### Medium Priority
4. **TUI Polish** — Runtime mode implementation; Replay mode detailed display
5. **CLI commands** — `agentbench replay` with all capability support
6. **Baseline completion** — Non-LLM comparators for all 10 capabilities

### Low Priority
7. **Documentation** — Update README with new mode descriptions and capability matrix

---

## 🚀 Recommended Next Steps

### Option A: Continue P2 (Agent Watchdog)
- Implement heuristic labels from trajectories (repetition counters, pattern detection A→B→A→B, no-state-delta)
- Tiny classifier benchmark against regex/state-machine baselines
- Metrics: detection precision/recall, wasted_actions_prevented

### Option B: Continue P3 (Trajectory Retrieval)
- Two-stage: BM25 retrieval → cross-encoder reranking
- Compare: embedding-only vs embedding+reranker vs hybrid
- Replay: next-action accuracy with/without trajectory context

### Option C: Finish TUI/CLI Polish
- Full Runtime mode implementation with tool runtime measurements
- Replay mode with per-sample detail rows
- All capability baselines wired into CLI

### Option D: Mixed Approach
- Implement observation processing baseline comparisons (already working — regex vs LLM)
- Add context prefetch replay measurements (already working — delta ms computation)
- Start P2 watchdog with minimal viable labels

---

## 📁 Key Files Modified/Created

### Created
- `src/agentbench/replay.py` — Replay substrate foundation
- `src/agentbench/capabilities/observation_processing.py` — Observation processing capability
- `src/agentbench/capabilities/context_prefetch.py` — Context prefetch capability

### Modified
- `src/agentbench/datasets/builders.py` — Added 2 new builders + fixed Event attribute access
- `src/agentbench/capabilities/__init__.py` — Merged next-action variants, added ObservationProcessing/ContextPrefetch
- `src/agentbench/runner.py` — Integrated replay substrate
- `src/agentbench/tui.py` — 3-mode redesign + task options + replay runner
- `src/agentbench/capabilities/context_prefetch.py` — Fixed _render_trajectory dependency
- `tests/test_smoke.py` — Updated for new capability structure
- `tests/test_tui.py` — Updated test expectations

---

## 📋 Next Session Priorities (Choose One)

1. **Implement Agent Watchdog** (P2) — Synthetic labels from trajectories
2. **Implement Trajectory Retrieval** (P3) — BM25 + reranking + replay measurements
3. **Polish TUI/CLI** — Full Runtime mode + Replay detail display
4. **Add Baselines** — Non-LLM comparators for remaining capabilities
5. **Fix Test Suite** — Address pre-existing failures

---

**Ready for continued development in build mode.**