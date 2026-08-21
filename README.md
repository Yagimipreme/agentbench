# agentbench

Benchmark local and hosted LLMs on the **narrow sub-tasks** that agentic work
decomposes into — next-action speculation, code localization, phase detection —
and weigh each one against the **real cost of the work it would replace**.

The second half is the point. Accuracy alone cannot tell you whether a 0.5B
model is worth adding to an agent loop; that is an economics question, and it is
decided by numbers measured on your machine, not assumed.

## Why the break-even table exists

This harness was built after a speculative-execution idea was measured and
found to have a ceiling of **0.0036%** end-to-end improvement. Not because the
predictor was bad — with a *perfect oracle*. Read-only tool calls turned out to
cost 0.01–22 ms while the agent's blocking time was 2–15 s of model generation,
so there was nothing meaningful to save.

That result took ten minutes to measure and would have taken weeks to discover
by building the predictor first. So `agentbench breakeven` is a first-class
output, not an afterthought:

```
hit_rate x saved_per_hit  >  predictor_latency + miss_rate x miss_penalty x k
```

`BreakEven.required_hit_rate()` returns `None` when **no achievable accuracy**
makes the trade positive. That is the most valuable answer the tool can give.

## Layout

```
src/agentbench/
  providers/     one interface; models are config, never code
  capabilities/  the 11 registered use cases (4 implemented, 7 stubs that say why)
  workloads/     real, timed operations on generated fixtures
  scoring/       top-k, bootstrap CIs, grouped splits, break-even
  datasets/      one adapter per agent harness -> one Event schema
  discovery.py   what is reachable right now, vs what is configured
  tui.py         interactive front end (textual)
```

## Quick start

```sh
uv sync --extra dev
uv run agentbench tui                  # interactive — start here
```

The TUI auto-detects running models (Ollama's `/api/tags`, plus OpenAI-shaped
servers on the usual local ports) so no config is needed to try it. Three modes:

| mode | what it answers |
|---|---|
| **Capability benchmark** | how well does this model do a scored task |
| **Workload cost** | what does the real work cost here (no model involved) |
| **Free prompt** | what does this model reply, and what did it cost (latency, tok/s) |

Metrics land in the results pane after the run — including the break-even
verdict, not just the score. Keys: `r` run, `d` rescan models, `q` quit.

CLI equivalents, for scripting:

```sh
cp models.example.toml models.toml     # only needed for hosted models
uv run agentbench models               # probe reachability + latency
uv run agentbench caps                 # all 10, with status
uv run agentbench workloads            # what real work costs here
uv run agentbench run --cap next_action_closed --limit 50
uv run agentbench breakeven            # cross the two
```

## Adding a model

Config only. `kind` picks the adapter:

| kind | for |
|---|---|
| `ollama` | local Ollama (native API — reports prompt vs generation split) |
| `openai`, `vllm`, `llamacpp`, `lmstudio`, `codex` | anything OpenAI-shaped |
| `openrouter` | OpenRouter |
| `anthropic` | Claude |
| `hf-embedding` | local Hugging Face bi-encoder |
| `hf-reranker` | local Hugging Face cross-encoder |

```toml
[models."my-model"]
kind = "vllm"
model = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
base_url = "http://localhost:8001/v1"
```

Local Hugging Face rankers need `uv sync --extra hf`. Configure them with
`hf-embedding` or `hf-reranker`; their `device` is `auto`, `cpu`, `gpu`, or
`cuda:N`. `hybrid:N` is intentionally Ollama-only and rejected for HF models.

## Trace sources

Agent harnesses record the same underlying thing — an ordered stream of tool
calls, their results, and the text around them — in different shapes.
`datasets/events.py` defines one normalised `Event`; each harness gets a small
adapter that yields them. Sample construction, candidate pools, grouping and
labelling are shared, so a new harness is one file.

| source | join key | timestamps | notes |
|---|---|---|---|
| `pi` | `toolCallId` | epoch ms | `~/.pi/agent/sessions` |
| `claude` | `tool_use_id` | ISO-8601 | `~/.claude/projects` |

```sh
uv run agentbench run --cap next_action_closed --source claude --bash-reads
```

**`--bash-reads` matters more than it looks.** In permissive modes Claude Code
does most file reading through `Bash` (`cat`, `sed -n`, `grep`) rather than the
`Read` tool — measured here at 6,574 `Bash` calls against 587 `Read`. A
next-read benchmark built only on `Read` therefore measures a minority of the
reads that actually happened; the flag reclassifies provably-observing Bash
commands as reads and roughly doubles the usable corpus. The classifier is
deliberately conservative: any redirect, pipe-to-writer, or unlisted head
command counts as effectful.

**Hive is the obvious third adapter, with one caveat.** Its transcript
(`agent_session_events`) carries tool args and results but no call id; its
`agent-events.jsonl` carries the call id and lifecycle timings but no args.
There is no key to join them on, and Hive's own schema comments describe the
transcript as a lossy browser-shaped rendering. Prefer the underlying pi JSONL
where it exists.

## Device placement (CPU / GPU / hybrid)

Ollama offloads a chosen number of layers to the GPU; the TUI and CLI expose it
as a placement:

| placement | layers on GPU |
|---|---|
| `auto` | Ollama decides (its default) |
| `cpu` | 0 |
| `gpu` | all that fit |
| `hybrid:N` | exactly N |

```sh
uv run agentbench run --cap next_action_closed --placement cpu
uv run agentbench run --cap next_action_closed --placement hybrid:16
```

**Asking is not getting, so the result records both.** With a CPU-only Ollama
build, or a card too small for the weights plus KV cache, `gpu` runs on the CPU
and still returns a perfectly confident answer. After every run the provider
reads `/api/ps` and reports `placement_observed` and `gpu_fraction` alongside
what was requested; a mismatch is flagged, not averaged in.

If `gpu` reports `cpu` on Arch, the usual cause is the CPU-only package —
`ollama` rather than `ollama-cuda`. Check with:

```sh
journalctl -u ollama | grep "inference compute"   # library=cpu means no CUDA backend
```

**Multiple models run in sequence, never concurrently.** Two models sharing one
GPU (or one CPU) contend for it, and every latency number becomes
unattributable — which for a harness whose whole output is a latency-vs-accuracy
trade would be self-defeating.

## Context budget

`num_ctx` is pinned explicitly (default 8192). Left unset, Ollama applies its
own default of 4096 regardless of what the model supports and silently discards
the overflow, so an oversized prompt still returns an answer from a model that
saw only part of it. Every sample records `prompt_tokens` against the budget and
`prompts_clipped` is reported per run.

The trajectory window is bounded for the same reason: an unbounded prefix on a
real Claude Code session reached **114k tokens**. The window keeps the most
recent 24 events, because the tail is what predicts the next call.

## Two invariants worth keeping

**Grouped splits, always.** Consecutive steps of one agent session are
near-duplicates. Splitting by sample puts step 4 in train and step 5 in test,
and the resulting accuracy measures memorisation. `scoring.grouped_split` splits
by session; `Sample.group` is what it keys on.

**Report the interval, not the mean.** Every headline number carries a bootstrap
CI, and `n` is flagged `!` when the corpus is too small to resolve a 10-point
difference. A local trace corpus is usually far smaller than it feels.

## Data handling

Traces contain source, paths, commands and tool output, and may contain
credentials. `datasets.pi_traces` redacts credential-shaped argument keys, but
that is a backstop, not a guarantee. `fixtures/`, `data/` and `results/` are all
gitignored — keep them that way.

## Status

Implemented: `next_action_closed`, `next_action_open`, `code_localization`,
`phase_detection`.

Stubs, each naming what blocks it (`agentbench caps`): `context_prefetch`,
`observation_processing`, `trajectory_retrieval`, `route_features`,
`speculative_patching`, `agent_watchdog`, `context_compression`. Most are
blocked on a labelled corpus rather than on code.
