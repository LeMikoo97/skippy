# Inference qualification (performance)

`inference-performance.yml` compares two Skippy commits, and optionally
llama.cpp's own server, on the same machine. It is separate from
qualification: qualification proves one commit works; this measures whether
one commit is faster than another, so it needs every arm on one host, repeated
rounds, and load that exercises batching.

## Running it

Dispatch it from the Actions tab or with `gh`:

```bash
gh workflow run inference-performance.yml -f candidate=main \
  -f baseline=a192dece58aaef5618ab6101fb09cecc8f83c829 \
  -f models=qwen35-4b,qwen3-coder-30b-a3b -f nodes=METAL_NODE_A,METAL_NODE_B
```

| input | meaning |
|---|---|
| `candidate` | ref or SHA on main to measure, `pr:N` for the head of open pull request N, or `branch:NAME` for a branch's head; default `main` |
| `baseline` | ref, SHA, `pr:N` or `branch:NAME` to compare against; passing the candidate again gives an A/A noise run |
| `reference` | add llama.cpp's `llama-server` at the candidate's `llama_cpp/upstream.txt` pin; default on |
| `backend` | the backend every job runs on, one of the table's below; default `metal` |
| `models` | `ci/inference-ladder.json` ids; shards are the hash-pinned files in `ci/inference-artifacts.json` |
| `nodes` | nodes of that backend, one job each (or one pool job when `node_pool` is true); empty runs one job on any Metal Mac or Spark with room for the largest model plus 16 GiB, and is refused for a backend that must be pinned |
| `node_pool` | when true, dispatch one JY job with `target.nodes` set to the comma-separated `nodes` list (`num_nodes: 1`) so JY's scheduler picks one free, unbooked host from the pool instead of fanning out N jobs; default off |
| `book` | when true, reserve one available target host atomically via JY `POST /v1/bookings` (`nodes` or `selector`, optional `prefer_node`, `require_available: true`) before dispatching and release it on completion or cancellation; default off |
| `servers` | `ci/inference-performance.json` server ids; empty runs the scenario's default servers |
| `rounds` | rounds per arm, at most 9; default 3 |
| `trace` | after the rounds, one diagnostic pass of the candidate with debug telemetry; default off |
| `split` | run atomic two-Spark pipeline-split JY formations (`backend=cuda`, `reference=false`, and `leader:worker` pairs in `nodes`); default off |

### Running from a pull request

Repository collaborators with write access can trigger a full controlled A/B comparison on an open same-repository PR via comment (`.github/workflows/inference-performance-pr.yml`):

- `/perf` or `/perf cuda` — Spark CUDA (`qwen35-9b` on `spark-001272`, 3 rounds, `reference=true`, against `main`)
- `/perf metal` — Mac Studio Metal (`qwen36-35b-a3b` on `macstudio-2l0352`, 3 rounds, `reference=true`, against `main`)
- Optional `key=value` overrides: `backend`, `models`, `nodes`, `servers`, `rounds` (`1..9`), `reference` (`true|false`), `trace` (`true|false`), `baseline` (`main`, 40-char SHA, `pr:N`, or `branch:NAME`)

## Split formations

Setting `SPLIT=true` (with `BACKEND=cuda`, `REFERENCE=false`, and `NODES=leader:worker[,leader2:worker2]`)
admits atomic two-machine JY formations (`/v1/formations`) with `leader` and `worker` roles and
`peers` rendezvous on port `9400`. Both machines build the same Skippy arms and execute each
`(model, round, arm, server)` step in lockstep through `PeerControl` (unique step ID per segment,
so `restart_before` restarts both leader and worker together on their preserved isolated
`--kv-cache-disk-dir` directories). The leader runs `plan-split`, serves the HTTP endpoint, drives
AIPerf, and records `performance.json` (with `host.split = true` and `host.worker_node`); the
controller collects both leader evidence and worker logs and verifies that both members succeeded.

## Nightly

`inference-performance-nightly.yml` runs this comparison every night from main, and on
dispatch. It measures the commit main is at when the run starts against the commit the last
successful nightly measured, with `llama-server` at each one's pin, by calling
`inference-performance.yml` once for each lane in `ci/inference-performance-nightly.json`.

A lane is one model on either a single pinned `"node"`, an ordered `"nodes"` pool of
interchangeable hosts (dispatched as one `node_pool: true` JY job with `num_nodes: 1`), or an
unpinned `"node": null` target guarded by `"hardware"` (such as `"Apple M5 Pro"` or
`"NVIDIA GB10"`). Any lane may also declare `"hardware"` as an explicit audit guard, and no
hostname may appear in more than one lane's pinned `node`/`nodes` so two lanes never contend for
the same host inside a single controller's deadline. A lane can name its `servers` and add a
`trace` pass; `rounds` is shared by all of them.

| night | baseline | measured |
|---|---|---|
| main has moved | the last successful nightly's commit | every lane |
| the first night, or a dispatch with `rebaseline` | tonight's commit, an A/A run | every lane |
| main has not moved | none | nothing, and the night passes |

A night that fails leaves the baseline where it was, so the next night compares with the last
commit that passed. A dispatch with `rebaseline` measures main against itself, which gives the
spread of two equal builds, and once it passes that commit is the next night's baseline.

After the lanes, the `report` job checks each job's evidence against its plan and compares the
two commits cell by cell: each model, point and headline metric. The checks are what makes a
finished job a measurement: it ran on the pinned node (or a member of the lane's allowed pool),
its host GPU/chip matched any declared `hardware` guard, every arm measured every point each
round, no arm ran without a setting, every request wrote the output length asked for, no
metric is missing, and only `llama-server` rejected requests, only where its pool could not
hold them.

A cell is regressed when tonight's median is worse than the baseline's by more than its
effective threshold — the maximum of the 1% global floor, the empirical 2-sigma floor in
`ci/inference-performance-noise.json` (`exact -> nodes -> hardware -> backends`, so an unseen
hostname in a pool still resolves its calibrated hardware-tier floor), and the dynamic same-host
noise band from up to 14 prior `nightly.json` artifacts — and none of its rounds reaches the
baseline's; improved is the same the other way. Dynamic `series_changes` are keyed by
`(lane_id, ran_on, model, server, point, metric)` so absolute levels from different physical
machines never mix into one noise band, whereas `previous_regressions` consecutive-night
confirmation keys by `(lane_id, model, server, point, metric)` because within-run interleaved A/B
deltas are machine-invariant across interchangeable pool hosts. Past the threshold with
overlapping rounds counts as neither. First-night Skippy exceedances are reported as
`unconfirmed` (non-gating) until the immediately preceding nightly also exceeded the threshold
for that cell. A regression is llama.cpp's when the pin moved and `llama-server` lost as much
at that cell, to within the effective threshold; otherwise it is Skippy's. A cell an arm did
not measure is never a regression. When both `candidate` and `reference` (`llama-server`) arms
measured a cell, the report also records the machine-invariant parity ratio (`parity_pct`, where
`>= 100%` means Skippy is at least as fast as `llama-server` for both throughput and latency) and
renders a per-lane parity summary in `nightly.md`.

Opt-in atomic JY machine bookings (`POST /v1/bookings`, `DELETE /v1/bookings/:id`) are supported
via the `book` workflow input (default `false`, forwarded as `BOOK=true` to
`scripts/inference-performance.py`, and also available on `inference-performance-nightly.yml`
dispatches). When enabled, `book_first_available` sends one atomic `POST /v1/bookings` request
with `require_available: true` targeting either the job's `nodes` pool or its hardware
`selector` (plus optional `prefer_node` via `PREFER_NODE`, or `BOOK_FALLBACK_SIMILAR=true` on a
single-node job with a `selector` to prefer the pinned host and fall back to any matching
machine). The dispatched job is pinned to the returned `node`, its `booking_id` is persisted in
`jobs.json`, and the booking is released on completion or cancellation. Before enabling `book`
in CI, verify that `JIANYANG_INFERENCE_SSH_KEY` maps to a JY person/`user_id` so a 30-minute
session renewal never locks a job out of its own booking.

The night's log is the run summary and the `nightly-inference-performance-RUN-ATTEMPT`
artifact, kept 90 days: `nightly.md`, and `nightly.json` with every lane's checks and cells.

The `record` job then records the night in MLflow. It is the only job that holds the tracking
credentials, the `inference-records` environment's `SKIPPY_MLFLOW_TRACKING_URI`,
`SKIPPY_MLFLOW_TRACKING_USERNAME`, `SKIPPY_MLFLOW_TRACKING_PASSWORD` and
`SKIPPY_MLFLOW_EXPERIMENT` secrets, and it runs no measured code. It uses the client pinned in
`ci/inference-record-requirements.txt`. This repository's logs are public, so it prints
neither the server nor the experiment nor a run's address, and masks the server's name. The
MLflow client would print a link to every run it ends: that is switched off, and whatever the
client or the script writes is redacted on its way to the log.

- Each lane's job is a job run with a top-level run per arm and that arm's per-round detail
  beneath it: verified when its checks held, awaiting audit otherwise. Every arm's run carries
  `params.machine_type` and `params.model`, the tag `arm.role`, and its medians as
  `<field>/<point>`; a Skippy arm also carries each as a ratio of `llama-server`'s in the same
  job, `<field>_vs_llama/<point>`. When a job runs `llama-server` at two pins, each Skippy arm
  is set beside the one at its own.
- Tonight's commit has the role `main`: it becomes the current run of its machine type and
  model, and adds a point to their trend at the time of its commit. So does `llama-server` at
  its pin, as `reference`.
- The commit it was compared with is `baseline`, or `noise` when it is tonight's own commit
  on an A/A night, and `llama-server` at an older pin is `baseline-reference`. None of them
  is ever current or on a trend, so two commits of one line never share a role.
- The night is a run tagged `eval.phase = nightly`, with the report's counts, each compared
  cell as `vs_previous/LANE/FIELD/POINT` (above 1 is better, so latencies are inverted;
  `spread/...` on an A/A night), the log as its description and `nightly.json` attached.

A job already recorded is left as it is, so rerunning the `record` job records only what is
missing. A run that an earlier attempt left unfinished stops the recording until it has been
looked at. A traced lane's spans stay in its evidence artifact; they are not recorded yet.

The `publish` job runs beside `record` on protected `main` and updates the public Hugging Face
dataset card (`meshllm/skippy-inference-qualification`) from the same verified nightly evidence.
It holds `HF_TOKEN` (no other job in this workflow does), installs the reporting dependencies in
`ci/inference-publish-requirements.txt`, writes `runs/<run_id>/<attempt>.parquet` under profile
`nightly-performance` alongside updated `baselines.json`, PNG health charts, and `README.md`, and
uploads `publication-report.json`. Published workloads and `contract_sha256` fingerprints are
scoped to the actual executing host (`record.host.node` / `lane.ran_on`), so a pool lane failing
over to another machine starts an independent host-scoped longitudinal series in `baselines.json`
instead of clobbering the primary host's saved baseline. History and baselines share the existing
Parquet schema so the dataset transitions cleanly from single-commit nightly AgentX runs to
controlled nightly runs.

The `verdict` job then fails the run when a lane did not finish, a lane's checks did not hold,
Skippy regressed in any cell, or the night was not recorded or published. An accepted regression
is cleared with a `rebaseline` dispatch.

## Backends

`admit` reads `BACKEND` (default `metal`) and refuses any value that has no entry in the
backend table, `scripts/lib/performance_backends.py`. The plan records the backend; build
and execute read it from the plan and never infer it from the host, so a job always
measures the machine it was planned for. Each entry holds the selector fragment of the JY
target, the Skippy build overrides, the reference build's accelerator CMake flags, the
tool check that runs before any build, the script that resolves a native toolkit for the
reference build when it needs one, the device prefixes that count as GPU offload evidence,
and the functions that prove the host and measure its free memory. A backend without a
complete entry fails at plan time, not partway through a job.

The table holds `metal` (any Apple M-series Mac whose Metal device is its own GPU),
`cuda` (a DGX Spark: Linux aarch64, an NVIDIA GB10, unified memory, CUDA architecture
121) and `cuda-x86` (a discrete NVIDIA GPU on Linux x86_64). The Spark's reference arm
builds with `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121`, configuring with the same
toolkit environment `scripts/lib/cuda-toolkit.sh` resolves for Skippy's build. The
GitHub workflow passes its `backend` input to `admit` as `BACKEND`, and its
`servers` input as `SERVERS`.

`cuda-x86` differs from the Spark in four ways, all in its table entry:

- **Pinned to one node.** x86 hosts carry different cards, so an unpinned `cuda-x86`
  plan is refused at plan time; a result is only comparable on the card it was measured on.
- **One GPU.** The job environment sets `CUDA_VISIBLE_DEVICES=0`, so both arms see the
  same single GPU; the host record says how many GPUs the host has and that GPU 0 was used.
- **The host's own architecture.** Both arms read GPU 0's compute capability at build time
  (`nvidia-smi --query-gpu=compute_cap`, 8.9 meaning 89) and build for it, not the release
  lists from `ci/targets.json`. The architecture is recorded in the evidence.
- **Discrete memory.** Admission checks the weights plus a 6 GiB discrete reserve against
  GPU 0's free VRAM and against system `MemAvailable`, since Skippy can hold KV in host
  RAM. The reserve is not the unified 16 GiB: a discrete GPU runs no operating system
  beside the model, so the reserve covers only the KV pools and recurrent state of the
  deepest cells (3.0 GiB and 0.94 GiB for the largest full-attention and hybrid models at
  a 32K pool and 16 lanes) plus both arms' compute buffers. The host record also lists any
  other compute process already on GPU 0.

`rocm` is AMD ROCm on Linux x86_64, written for the lab's Strix-Halo-class hosts with
unified memory. A plan must name exactly one node and targets it bare — the lab's ROCm
agents report no `os` facts, and a selector holding an `os` key never matches them —
and the job pins GPU 0 with `HIP_VISIBLE_DEVICES=0`; no `HSA_OVERRIDE_GFX_VERSION` or
other override is set. Both builds carry the pinned target `gfx1151`: the job env sets
`SKIPPY_AMDGPU_TARGETS=gfx1151` (which `scripts/build-llama.sh` falls back to) and puts
`/opt/rocm/bin` on `PATH` and `/opt/rocm/lib` on `LD_LIBRARY_PATH`, which the job shell
does not inherit on its own; the reference arm configures with
`-DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1151`, the variable the pinned llama.cpp's
`ggml-hip/CMakeLists.txt` forwards to `CMAKE_HIP_ARCHITECTURES`. No optional HIP
feature is enabled in either build. The tool
check runs `rocminfo` and requires `rocm-smi` or `amd-smi`; the host facts record the
GPU's name and `gfx` target, the ROCm version from `/opt/rocm/.info/version`, the amdgpu
driver version, VRAM and GTT total and used, the OS release and kernel. Admission is the
unified rule: the weights plus 16 GiB must fit in the smaller of `MemAvailable` and free
VRAM plus free GTT, since the GPU allocates from its carve-out plus GTT and the kernel
caps GTT; a smoke job records the figures beside the device memory `llama-server` prints
at load. No CI exercises Skippy's Linux ROCm build, so a performance smoke job is its
first run.

Both commits must be on protected main, unless an arm is `pr:N`: the head of an
open pull request from this repository, never a fork's, authored by a collaborator with write access, so only code that could
already run on trusted CI reaches the lab. An arm can also be `branch:NAME`, the head of a
branch of this repository, for a line of work that tracks main without a pull request: only
collaborators with write access can push one, the bar `pr:N` sets for its author. Such an arm is reported, and stored,
as not on main; with `pr:N` as the baseline, a change stacked on another pull
request is measured against that one alone. The controller and the harness
always come from main, so every arm is driven by the same scripts and scenario,
and an older commit is never asked to run code it does not have.

## What one job does

1. Builds each arm from its own checkout with release settings: `just
   llama-build` with the backend's build overrides, then `cargo build --release -p
   skippy-cli`; the reference builds `llama-server` with CMake. Qualification
   uses the fast optimised `ci-perf` profile (`opt-level = 2`, no LTO,
   16 codegen units); a comparison measures full `--release` LTO builds.
2. Admits each model through the same hash-verified cache as qualification and
   checks the weights plus the backend's reserve against the backend's free memory:
   the lesser of free and inactive memory and Metal's working-set limit on `metal`,
   `MemAvailable` on `cuda`.

Any Apple M-series Mac whose Metal device is its own GPU, or a DGX Spark, can
run a job, not only the hardware qualification requires: arms are compared on
one host, never across hosts. The job refuses to run as root.
3. For each model and round, runs every arm in rotated order (each arm leads one
   round in three), and for each arm starts one server per entry in
   `ci/inference-performance.json`, then drives each of its points with the
   pinned AIPerf.

Each of these is a step of its own in the job's command (`just
inference-performance-build-arm` per arm, then `just inference-performance-step`
for the start, each model, each arm's server in each round, each trace pass and
the final archive), and after each the command writes the percent of the job's
expected time spent to `$JIANYANG_PROGRESS_PATH`, with what just finished. The
expected times are rough: fifteen minutes for a Skippy build, five for
`llama-server`, and half a minute per server start plus two seconds per request,
or for a conversation point two minutes to load its dataset plus its duration or
four seconds a turn. A step expected to take two minutes or more also reports
once a minute while it runs, climbing toward the percent it will report when it
ends, so a build or a replay never sits still for a quarter of an hour.
A failed step names itself on stderr and the archive still runs.

The scenario covers one request at a time, four lanes with short and long
output, sixteen lanes with and without a 4,096-token shared prefix in a 32K
pool, and four lanes at that depth with 16K and 32K pools: the cells where KV
pressure and batching show.

Two more servers replay conversations, minutes a point: one lane at a 64K
context for ten minutes of AgentX's traces, and four lanes for 64 ShareGPT
turns, each with a grid and a branch admission variant. Like a variant, each
runs only when a plan names it in `SERVERS`, so a default campaign keeps its
cells and its time.

A server with `skippy_flags` is a variant of another: the same lanes and pool,
with Skippy flags of its own, such as a larger prefill step. It runs only when a
plan names it in `SERVERS`, so a campaign keeps the same cells. Its flags reach
Skippy arms only, never `llama-server`, and may not set what the harness sets
itself (context, lanes, pool, speculation, telemetry). An arm whose build lacks
one of them fails before any round, since without it the variant would measure
the server it varies. A switch takes its value attached
(`"prefix-cache-flush-on-shutdown": "false"` reaches Skippy as
`--prefix-cache-flush-on-shutdown=false`), since Skippy reads a switch's value
only in that form.

A plan admitted without `BASELINE` compares servers instead of commits: the
candidate alone, on two or more servers named in `SERVERS` that differ in their
`skippy_flags` and nothing else, such as a server and its variant or two
variants of one server. Admission and the job both refuse any other set, since
a change between servers of different shapes would not be the flags'. Its
report compares each server with the first one named, point for point. The
workflow always names a baseline, so admit such a plan with
`just inference-performance-admit`.

A point drives its server one of three ways. By default AIPerf keeps `concurrency`
requests in flight, sending the next as one finishes. Requests that finish together
are then replaced together, so a policy that lets them finish together keeps every
wave as synchronized as the first. A point with `request_rate` instead sends requests
at that many a second, in a Poisson schedule seeded the same for every arm, with
`concurrency` only as a ceiling. The rate is set per backend, at about 60% of what the
slowest arm served with four in flight on the lab's host for it, as each backend's
hardware serves a different rate; a plan for a backend a rate point has no rate for
is refused.

A point with `dataset` replays recorded conversations instead of generated prompts,
`concurrency` of them at a time, each turn sent with every turn before it, so a
conversation re-reads its own growing prefix the way a chat client does:

- `agentx` replays the Claude Code traces admitted in `inference-corpus.json` under
  the nightly's `inferencex-agentx-mvp` scenario, keeping only traces whose peak
  context fits a lane. The traces pace their own turns, so the point runs for
  `duration_s` (60 to 3,600 seconds); below the scenario's 900 it passes
  `--unsafe-override`, which marks the run as no submission and changes nothing else.
  By default it passes `--cache-bust first-turn-prefix`; setting `"cache_bust": "none"`
  omits that flag so concurrent conversations can share turn-1 system prefixes.
- `sharegpt` replays ShareGPT's conversations, as split to about 2,048 tokens,
  pinned in `inference-chat-corpus.json`, for `requests` turns. Each turn asks for
  its recorded reply's length with `ignore_eos`, so every arm generates the same tokens.

Generated points with `depth > 0` may set `prefix_pool_size` (defaulting to
`concurrency`) to fan multiple lanes onto fewer shared prefixes or oversubscribe
exact-state retention caps. Any point after the first on a server may set
`"restart_before": true` (and an optional per-point `warmup_requests`, such as `0`)
to restart the server while keeping its isolated L3 disk cache directory intact.

Every Skippy measurement step receives its own temporary `--kv-cache-disk-dir`
(and `SKIPPY_KV_CACHE_DISK_DIR`), cleaned up on exit, so rounds and arms never
share `~/.skippy/kv-cache`. Variant servers may set `kv-cache-disk` (e.g. `off` vs
`auto`) or prefix-cache flags (`prefix-cache`, `prefix-cache-ram`),
but never `kv-cache-disk-dir`. The `...-turn-end` variants pair with the
`...-disk-auto` server of the same points and add
`prefix-cache-turn-persistence=turn-end`, which captures each finished turn at
once; their `restart_before` point measures what that leaves in the disk tier.
`lanes4-sharegpt-turn-end-delta-off` pairs with `lanes4-sharegpt-turn-end` and
adds `prefix-cache-record-format=full-snapshot`, so that pair measures what delta
capture saves when every finished turn is captured over the turn before it.

AIPerf's loaders resolve each dataset's main branch, so the point checks main
against the pin before and after it runs, as qualification does, and keeps both
answers beside its AIPerf export. A server may set its own `context_per_lane` for
conversations longer than the scenario's, and its pool, if it has one, must hold
that much for each conversation in flight.

Every model is served a lane no longer than it was trained on: the server's
context per lane, cut to the `context_length` in the model's GGUF header, which
the record keeps beside the model's revision. Past it a model has never seen a
position and writes nonsense, which a mixture of experts routes through other
experts than real text, so its speed would not be its speed. A shorter lane also
keeps only the AgentX traces that fit it, so a model's conversation numbers
compare its arms with each other, not with another model's. A generated point
longer than a model's trained context fails that model's step.

Each model's pin in `inference-artifacts.json` carries that `trained_context`, and
admission refuses weights whose header says otherwise (or `gguf_context_length`
when a model's GGUF header advertises a different limit than its trained
window). So a plan is checked before
anything is built: a conversation point whose dataset's shortest conversation
(44,048 tokens for AgentX, whose every trace carries a coding agent's system
prompt) does not fit the lane a model is served is refused, naming the server to
leave out. gemma3-1b (32,768) and phi-4 (16,384) cannot replay AgentX.

An arm that lacks a setting, such as `--kv-pool-tokens` on a commit from before
the pool existed, runs without it. Each sample records what was applied and
what the arm did not support. All arms are probed before model measurements begin.
An arm missing required endpoint/model/context/GPU or startup options fails explicitly
as unsupported before any measured round; required options are never silently omitted. `llama-server` gets the same lanes and the same
total context (`-np`, `-c`, `-kvu`). It also starts with `-lv 4`: at the pinned
llama.cpp that is the lowest log verbosity that prints the GPU-offload line the
startup check reads, and the sample records it as `log_verbosity`.

A failed request fails the job: a point counts only when AIPerf reports every
request served. `llama-server` has one exception. It frees KV from idle slots
only, so at a point whose requests, all in flight, need more than its pool holds
it fails them: sixteen lanes at depth 4,096 in the 32K pool, and four lanes at
that depth in the 16K pool. There the failures are its result; a conversation
point's pool is held to fit, so there they are faults as well. The sample keeps
them as `rejected`, with null metrics, and the summary table shows `rejected` for
that arm. The server must still be running afterwards, or the job fails. A Skippy
arm is held to every point.

## Logs

The controller also keeps each run's logs beside its evidence, for a job that
failed as well as one that succeeded: every server's and build's log under
`LABEL-logs/`, and AIPerf's per-request exports as `LABEL-aiperf.tar.gz`. They
are what a failed or surprising point is read from.

Each measured server's startup also reports what it allocated beyond its
weights, and every sample carries it as `memory`: each KV cache with its cells (a
sliding-window model has two), the recurrent state, and the largest compute
buffer on the device. Those are the figures a host's memory reserve is sized
from, measured rather than estimated. During each point, `memory.process` also
samples live and peak OS memory on the serving process (Linux `/proc/<pid>/status`
`VmRSS`/`VmHWM`/`RssAnon`/`RssFile`/`RssShmem`; macOS `proc_pid_rusage`
`ri_resident_size`, `ri_phys_footprint`, and `ri_lifetime_max_phys_footprint`,
which includes unified Metal buffers), exported to flat rows and rendered under
`## Process memory (peak)` when present.

Each job also logs best-effort host CPU, GPU, and memory utilisation (`scripts/lib/host_resources.py`):
a `host_resources_start` snapshot on `record["host"]` at measurement start, plus a per-point
`HostResourceMonitor` summary (`host_resources`) on every measured sample (and one-line stderr summaries
in the job log). On Linux it reads `/proc/stat`, `/proc/meminfo`, and `nvidia-smi` (or `rocm-smi`),
treating unified-memory `[N/A]` VRAM fields as null and counting foreign compute PIDs; on macOS it
reads `sysctl hw.memsize`, `vm_stat`, `ps`, and non-root `ioreg -r -d 1 -c IOAccelerator`
`PerformanceStatistics`. Nightly reports aggregate these into an observation-only, non-gating
`## Host resource utilisation (Observation only — non-gating)` table without altering verdicts,
`contract_sha256`, or the published Parquet schema.

## Traces

With `trace` on, each job runs the candidate once more per model and server after
the measured rounds, with `--telemetry-level debug`. It writes the spans and the
resource gauges as OTLP/JSON lines, one file each per model and server
(`MODEL-SERVER.otlp.jsonl` and `.metrics.jsonl`), packed as `traces.tar.gz` in the
job's artifacts; the controller downloads it beside the evidence as
`LABEL-traces.tar.gz`. Each line is an `ExportTraceServiceRequest` that an
OTLP/HTTP collector accepts as it is, and DuckDB reads the files directly. Tracing slows the arm it runs on, so these
samples sit under `diagnostic` in `performance.json` and never join the medians.
An arm whose `serve` has no `--telemetry-level` records it as unsupported and
writes nothing.

## Evidence

The job writes `performance.json` with the harness commit, scenario digest,
the host facts the backend records (chip, macOS version and Metal working-set limit on
`metal`; GPU, driver, CUDA version, OS release and kernel on `cuda`), every arm's commit
and binary SHA-256, the model
shards, and one sample per model, round, arm and point. Each sample holds output
tokens per second, requests per second, time to first token (p50 and p95),
inter-token latency (p50), request latency (p50) and mean output tokens. A sample
from a point its server rejected has those as null and a `rejected` entry: the
measured requests, how many AIPerf recorded as failed, how many were cut short,
and its error details with their counts. Cut short means a stream that ended on
an error event: AIPerf counts it as served and leaves it without an output
length. Server logs, build logs and the AIPerf exports (as `aiperf.tar.gz`) sit
beside it.

The controller checks that evidence against the admitted plan and writes a table
of medians, round ranges and the candidate's change against the baseline to the
run summary. It uses the same measured-health layout as nightly Actions and the
Hugging Face card: verdict counts, regressions first, comparison charts and current
numbers. All model/server/point configurations appear. Ad-hoc controlled comparisons
use the ±1% global tolerance (nightly gating applies calibrated noise floors and dynamic
noise bands): higher throughput and lower latency are favorable. Overlapping round ranges are
reported separately as uncertainty and do not override the tolerance verdict.
Controlled latency is the median of round p50 values, distinct from nightly's
mean of two trial p95 values. Baseline, candidate and optional llama.cpp reference
arms are measurements from the same experiment, not artificial history points.
Stored rows retain their actual timestamps for future trend analysis.

For graphs over time it also writes `LABEL-rows.jsonl` beside each job's
`LABEL-performance.json`, LABEL being the job's node or `any`: one row per measured sample,
with the job, when the run started, the host, the arm's commit and when it was
committed, the model revision, the server's lanes and pool, the lane the model
was served, the point's concurrency, dataset, depth, token counts, requests and
duration (null where the point has none), the round, and each metric as its own
column. A point that restarts the server first also carries `restart_stop_s`,
the seconds its stop took (a shutdown prefix flush runs inside it), and
`restart_ready_s`, the seconds until the restarted server was ready; every
other point has null in both.
A rejected point keeps its row, with null metrics and the `rejected` entry as JSON text.
An arm taken from a pull request has `on_main` false and its number in
`pull_request`; one taken from a branch has `on_main` false and its name in `branch`;
llama.cpp's server has `on_main` null. Rows from every run can
share one table. With DuckDB, over a folder per run, main's history alone:

```sql
select committed_at, arm, model, point,
       median(output_tok_s) as output_tok_s, median(ttft_ms_p50) as ttft_ms_p50
from read_json_auto('runs/*/*-rows.jsonl', union_by_name = true)
where on_main is not false
group by all order by committed_at, model, point, arm;
```

## Limits

- Results live in artifacts, not yet in `jy result`.
- AIPerf's prefix flags (`--prefix-prompt-length`, `--prefix-prompt-pool-size`)
  and `ignore_eos` handling are taken from its documentation; the first run
  confirms them, and a renamed metric shows as null with the raw export kept.
- Nothing here has run on hardware yet.
- Admission counts weights and a fixed reserve, sized for the CI ladder at a
  32K pool, not the KV cache a longer lane needs: about 10 GiB for a 24B dense
  model at 64K. A model whose cache outgrows the reserve can spill KV to host
  memory on a discrete GPU; its server log shows the KV buffer sizes.
