# DGX Spark inference qualification

The agreed inventory lives in `inference-ladder.json`. Generate a source-bound
plan with `just inference-plan pr FULL_COMMIT_SHA`, or use `nightly` / `release`
for the extended ladder. Split runs apply only to models with at least 27B total
parameters (not activated parameters for MoE). Smaller models run standalone.
PR selects four architecture representatives: four standalone and three split
runs (seven rows). Nightly and release select all eight models: eight standalone
and four split runs (twelve rows). The inventory's explicit `split` flag records
this selection. `just inference-contracts` checks this contract
offline. Planning does not load weights or produce qualification evidence.

The protected same-repository PR controller starts without a native path filter.
It paginates the complete current PR file list and applies the `inference` rules
in protected-main `.github/path-filters.yml`, including removed/renamed paths.
An implementation change after the first 300 files still requires all seven PR
configurations. Incomplete file lists, API errors and changed source/base identity
fail routing; they never produce a passing skip. A complete unrelated diff reports
`Not required for changed paths` without admission or native dispatch.

Fork target events remain skipped. Approved forks use their existing protected
controller's full-file route and unchanged admission boundary. Required runs
never accept skipped admission, plans or matrix rows. The aggregate independently
uses the same YAML route on the complete diff, so a missing or partial required
qualification cannot pass. Manual, nightly and release qualification retain
their existing complete rosters.

## Execution boundary

Reuse the Pilot GitHub App, signed workflow-job webhooks and JY-managed runner
integration. The Actions jobs orchestrate at most three configurations concurrently. Each hosted
job is bounded to six hours; model execution runs in native JY jobs with five-hour
leases. Model loading, serving,
correctness checks and AgentX run in native JY jobs, outside the Actions
container's 6 GiB limit. Do not raise the limit globally or expose the host
Docker socket to a workflow to work around it.

Trusted same-repository PRs from verified repository collaborators may use native
execution on persistent dedicated Sparks. Protected dispatch code must verify
repository identity and collaborator status before submitting the candidate SHA.
Jobs use the standard JY account and its existing host permissions without
publication credentials, with fresh source-pinned workspaces, read-only admitted
model inputs and exclusive reservations. Clean up processes and workspaces on
every outcome, quarantining allocations when cleanup fails. Fork and other
untrusted PRs require isolated ephemeral execution. An `unconfined` capability
alone does not reject a trusted native job. No separate account migration is required.

Standalone requires a GB10 Spark allocation. Split requires an atomic JY
formation containing two distinct GB10 Sparks on the same reachable network.
Both members must receive the same immutable source SHA and model identity.
Use JY rendezvous, member failure teardown and bounded leases; never reserve
only the coordinator and SSH into an unreserved second machine. Hardware
selection must apply to every formation member, not just a job selector that
the formation renderer discards.

Memory budgets must include actual quantized weights, native allocations,
context/cache capacity, concurrency and an operating-system reserve. Nominal
parameter counts are not memory budgets. Admit the measured footprint before
executing; insufficient capacity must queue or fail. There is no passing skip.

Comparisons between commits are a separate workflow with its own rules: see
[`INFERENCE_PERFORMANCE.md`](INFERENCE_PERFORMANCE.md).

## Evidence and checks

Correctness, scored answer quality and serving performance are separate gates.
Retain raw outputs and diagnostics for each. PR checks are bounded endpoint
smoke tests and make no performance-score claim. Extended qualification
requires a locked harness/scenario/corpus, declared context and load, consistent
warmup, repeated measurements and retained request-level timings and errors.
Do not gate latency on an arbitrary threshold before measuring baseline noise.

Bind evidence to the source SHA, native pin and patch digest, ABI, model shard
hashes, tokenizer and chat template revisions, quantization, split boundaries,
backend/toolkit, actual JY machine identities and harness/settings digest.
Nightly receipts record optional executing host identity (`measurements.json`
`host`, derived from the JY job or `leader+worker` split formation snapshot) and
persist it on active baselines and `latest_passing` entries without altering the
public Parquet schema. When a nightly Spark pool run executes on a different
physical host than the saved baseline's recorded host, comparison markdown annotates
the row (`cross-host: <current> vs <saved>`) so host swaps are visible alongside
any delta.
Compare each model to its own trusted baseline. Check standalone against an
independent reference and split against standalone. A shared implementation
cannot establish independent numerical correctness by comparing with itself.

PR triggers must include serving, runtime, scheduler, cache, tokenizer, model
loading, topology/transport, native patch queues and their dependency/build
inputs, as well as changes to qualification itself. Existing ordinary CI stays
required; this lane supplements it. Cancel superseded PR allocations and tear
down the entire split formation. Retain nightly and release evidence.

## Implementation and activation

`inference.yml` is the protected controller: pull-request-target dispatch verifies an
open, current same-repository PR and a write-capable collaborator via GitHub.
It uses controller source from main, never executes the candidate on that runner,
and selects inference-related paths. Nightly and manual/reusable release runs
use the same dispatcher. Release publishing depends on qualification.

The repository secret `JIANYANG_INFERENCE_SSH_KEY` is a dedicated submitter SSH
identity. The controller signs a challenge, caches a short-lived session for at
most 30 minutes and renews it during long runs. No admin key is given to Actions
or model jobs. The controller records launches and terminal snapshots under
`target/ci-evidence/inference`; native attempt logs stream into the Actions
qualification step and are copied into its uploaded evidence.
Native artifacts include flat AgentX profile summaries and `agentx.tar.gz` with
the complete nested request evidence, including when the client fails.

`.gi/templates.yaml` defines standalone native jobs and atomic two-Spark
formations. For a PR revision carrying `inference-pr-split-queued`, the protected
matrix selects that template from the admitted commit. The controller sends JY
the eligible Spark pool, including busy machines, and requests both members
on one network. The template bounds both roles to the approved Sparks. JY
can hold the first available machine while waiting for the second. The
controller saves the formation ID for cleanup before waiting for any member,
and records placement status and queue time in the evidence. The 90-minute
placement and start deadline is separate from the 31-minute native execution
budget. PR revisions with the older template and the extended qualification
profiles submit an explicitly selected pair.
Each native member independently verifies Linux/aarch64 and an actual GB10.
The process supervisor bounds foreground commands; serving process groups are
terminated on normal and error paths. JY leases bound abrupt termination.

`inference-artifacts.json` pins the base GGUF shard hashes and sizes plus the
matching official tokenizer revision and layer count. Most fixtures use Q4_K_M;
Flash-Next uses the four-shard IQ4_XS base model, not similarly named MTP sidecars.
Admission reserves at least 16 GiB beyond weight bytes and checks available
unified memory. This floor is not proof every context fits; real allocation
failures remain failures. Model caches are explicit, hash-verified inputs.

Nightly and release run CPU chain parity and state-handoff checks against native
monolithic execution (sharing file-backed weights avoids duplicate GPU copies
for the largest model), then requires positive GPU offload evidence and scores three exact-output cases and deterministic
repeats through the serving endpoint. These are a small regression set, not a
comprehensive capability benchmark or an independent numerical implementation.

Performance uses AIPerf 0.14.0 on Python 3.12, seed 42, concurrency one and the
2026-06-21 256k trace variant admitted in `inference-corpus.json`. The upstream loader resolves
main; qualification checks it against the pin before and after replay and retains
both responses, failing if upstream moves. This guards the upstream resolution;
it does not modify the official harness. Tokenizer assets use explicit per-model
file lists, including vocabulary and merges, without CLI wildcard filtering.
PR runs a short endpoint smoke at context 4096: real GPU startup, the three
scored cases with deterministic repeats, and a streamed answer with a 60-second
request deadline and 16-token output cap. It does not run CPU parity or AgentX.
Nightly uses two 900-second AgentX measurements; release uses two 1800-second
measurements, both at context 65536, with an explicit 300-second drain grace
period (`--benchmark-grace-period 300`). AIPerf 0.14.0 requires at least 95%
profiling metric coverage over the configured duration; at concurrency 1 on
slow dense models (for example Qwen3.8-27B on GB10), a boundary turn can exceed
the default 30-second grace period, get cancelled, and drop its telemetry below
95%. Extending the drain window to 300 seconds returns as soon as the in-flight
turn finishes while bounding a stalled server to five minutes and preserving
`submission_valid=true`. Streaming and first-turn-prefix cache busting are explicit. Extended
runs require exactly two complete, valid AIPerf trial exports; every profile
rejects nonzero request error rates, error summaries and missing error evidence.
These capacity-limited runs are not full-native-context leaderboard submissions.

Native builds use a host-local executable cache keyed by the immutable source,
Rust/C++/CUDA/CMake toolchains, backend, architecture and build environment.
Cached executable hashes are verified before use and retained in provenance;
invalid entries rebuild. A locked, persistent Cargo target directory is keyed
by toolchains, lockfile and build settings so dependency artifacts survive fresh
checkouts. A separate bounded sccache stores compiler results across commits;
its base directories are refreshed for each workspace. Model shards are copied once into host-local
content-addressed storage, verified by SHA-256 on every admission, then hardlinked
into each fresh job workspace. Native qualification builds `skippy` and
`skippy-correctness` with the `ci-perf` Cargo profile (`opt-level = 2`, no LTO,
16 codegen units) into `target/ci-perf` so PR smoke throughput reflects
optimised Rust execution while preserving fast incremental compilation. Hosted
CI caches Cargo dependencies and build outputs per OS, architecture, job,
matrix row and toolchain/lockfile.
Cache hits accelerate execution and never replace the required smoke evidence.
Cold model startup has a separate five-minute allowance; scored PR requests have
a 60-second deadline and 64-token output cap. Streaming remains capped at 16 tokens.

At `f87a734fdee03dcec0196078a3873a1b8337d3e4`, all seven short PR
configurations passed on DGX Sparks with three configurations in parallel.
The first pass, including cache population, took 21m12s; a second pass took
8m47s. Placement can change between passes, so the second pass is not a
controlled measurement with every cache hot on identical hosts. These timings
cover the inference ladder, excluding unrelated repository CI and its queue.

Local checks and live template-schema admission must precede a native pilot.
No successful hardware qualification is implied by implementation or schema
validation. Record pilot job IDs and any failures before enabling required checks.
The schedule becomes active only when this workflow lands on the default branch.

## Verified bring-up

At source `4f82589ef774b26b6ac1e550c0b2e33ecb7976b7`, both PR-profile
pilots completed successfully on 2026-11-17:

| Configuration | JY job / formation | Result run |
| --- | --- | --- |
| Qwen3.5-4B standalone, Spark 000945 | `job_55bt0pvrgs7sdjr` | `run_b7sd2xddvw9q1pp` |
| Qwen3-Coder-30B-A3B split, Sparks 000137 + 000281 | `frm_q9bm9qy60g9w43p` | `run_j0h6577r5mjqzv2` (leader), `run_jce4kg43p2vc9q9` (worker) |

Both qualification receipts report `passed`, including native parity/state
handoff, positive GPU offload, scored endpoint repeats and AgentX smoke.
Both split members terminated successfully. These pilots do not establish
extended-ladder qualification. The archive retention fix followed these runs;
their nested AgentX files were validated in the workload but were not uploaded
by JY's flat artifact collector. Its regression test checks retention separately.

Standard JY jobs, including the existing job account permissions, are authorized
for trusted same-repository candidate dispatch. Activation requires passing CI
and merging the workflow onto the default branch.
The wider product CI and release roster currently excludes Windows through
`ci/targets.json`'s explicit `enabled_hosts` policy; its definitions are retained
for re-enablement. Disabled Windows rows are not qualified or published.

The 2026-11-17 native repair passed all 308 CPU contract tests, including the
48-layer, three-MTP MiMo2 fixture. Its focused Linux run
`job_r60cpsab1919a8z` peaked at 2,033,428 KiB RSS after releasing temporary MTP
planning contexts. The recipe binding was refreshed only after that full battery
passed; the certified architecture list is unchanged.

At source `a9e1ce8de42af64b779da333c73ff39b175f9b97`, nightly Qwen3.5-0.8B
passed both 900-second AgentX trials in `job_y68xn4m7cnk2f16`, run
`run_mcysg2qc4sd5f5f`. The retained exports contain 62 and 63 completed requests,
zero reported request errors and `submission_valid=true`. This is one extended
configuration, not a completed nightly ladder.

Cold GGUF downloads use HTTP instead of Xet's chunk cache on shared NFS and
remain bounded by the native JY lease. Admission and formation-member polling
share one controller deadline, leaving ten minutes before Actions' six-hour
limit for cleanup and evidence retention.

## Split admission

All profiles use ordinary `plan-split` native admission. Both formation members
retain `split-admissions.json`, containing the native stage descriptors and
activation frontiers. `qualification.json` binds their canonical digest to the
source, model, backend and mode. Missing or malformed native evidence fails
qualification. Nightly also requires chain parity, state handoff and both AgentX
trials. Qualification describes the exact configuration tested by that run.

## PR results comment

The protected inference workflow publishes one bot-owned results comment per PR,
updating it on reruns. The heading is
"Skippy Lab Qualification". It shows
the tested SHA, each serving configuration's Actions outcome, prefill/decode
tokens per second, workflow timing/log links, GitHub evidence and available
durable lab records. PR smoke does not claim AgentX performance measurements.
Rates describe the first response of each of the three scored quality cases at
concurrency 1, excluding the deterministic repeats. They are total phase tokens
divided by total server-reported phase seconds, rather than an average of request
rates. Prefill counts prompt tokens minus cached tokens; decode counts generated
tokens. For `qwen35-4b-standalone`, PR qualification also runs a 20-request
Mooncake multi-turn micro-trace (`ci/inference-pr-trace.jsonl`, concurrency 4,
2 warmup requests, context 8192) via pinned AIPerf against the `ci-perf`-built
server and renders `output_tok_s`, `ttft_ms_p50`, and `itl_ms_p50` in the PR
comment. These short samples do not establish AgentX performance scores or a
controlled same-host speedup comparison.

Each trace row supplies a user message delta. AIPerf accumulates these deltas
and live assistant responses in file order within each session. At every turn,
the validator checks that all input and output tokens through that turn plus
32 chat-template tokens per turn fit the 8,192-token trace context. The fourth
turn budgets 6,400 tokens for messages and 128 for the template, or 6,528 total.
Rows without a session ID are independent single-turn requests.

Each hash ID identifies a block of one fixed length across all sessions.
Every user delta starts with the same 512-token block `100`. Session
`sX` uses `10X1` through `10X4` for its full 512-token blocks and reserves
`10X5` for the 256-token tail of the 1,792-token turn. The 2,560-token turn
reuses the first three full blocks and continues with `10X3` and `10X4`.

The comment also shows each phase's percentage change and main TPS against the
latest successful `main` inference workflow run, with its run, attempt and commit
linked, and flags regressions worse than 10% (`⚠️`) with an advisory warning
pointing to `/perf` for a controlled same-host A/B run. It reuses the matching PR-profile smoke artifacts, including those
produced alongside nightly AgentX by the nightly publisher. This is distinct
from the saved performance baseline in the public dataset, which can be older.
Comparison requires unchanged harness/model/template inputs, matching serving
host class and equal phase token counts. The reporter checks Git tree metadata
without executing candidate code. AgentX receipts never substitute for smoke.
Missing, expired or incompatible evidence shows `Unavailable`; it does not
search older runs or change qualification verdicts. Physical machine placement
and runtime conditions can differ, so these are descriptive smoke deltas.

The protected controller retrieves `qualification.json` and `quality.json` from
the successful native attempt and writes a numeric, per-configuration throughput
receipt into the Actions evidence. Qualification identity must match the tested
SHA, model, mode and PR profile; every scored case must match and pass. The report
checks the receipt against the job and attempt before rendering numbers. Raw
candidate text and logs are never inserted into the comment. Missing native
artifacts or any missing/invalid phase timing show `Unavailable` for the affected
rate; they do not manufacture zero TPS, a partial aggregate or a passing test.
Irrelevant changes explicitly report that model tests did not run; failed,
cancelled, skipped or missing configurations remain visible.

The reporting job runs on success or failure, uses only protected-main code and
has pull-requests-write permission without the native dispatch credential. Its payload
never includes PR titles, candidate-generated Markdown or native log contents.
It refuses to update a comment when the PR head changed or a newer run/attempt
has already reported. The report links directly to each configuration’s Actions
log and the workflow’s saved evidence; no external lab login is needed.
Missing controller artifacts do not hide Actions outcomes. Comment failures are visible separately and do not
change the source-bound qualification verdict. GitHub artifact copies have a
30-day retention period. Per-attempt JSONL logs cover standalone jobs and both
split members, including retries and failures. The controller reads incremental
log pages during status polling and gives terminal logs a 30-second final drain window
within the existing deadline; in-flight API reads retain their existing timeout
and retry limits. Capture errors/gaps are visible in Actions and
`*-logs/diagnostics.txt`; they do not change the native qualification verdict.
Actions command processing is disabled around native output using a fresh,
controller-only resume token. Lines are prefixed and control characters escaped.

### Native failure diagnostics

A serving failure records `failure-diagnostics.json` in the native artifact
directory before child cleanup. It includes the source/configuration/run identity,
server PID and log tail, GPU memory/process inventory, process names and RSS,
`/proc/meminfo`, process limits and cgroup memory limits/events. Each file or
command result is bounded to 64 KiB; truncated results are marked. Each diagnostic
command has a five-second timeout. Process arguments and environment values are
excluded. Missing tools or unreadable files are recorded as diagnostic errors.

The same JSON is emitted to the native log stream, forwarded into Actions and
retained in the per-attempt JSONL log artifact, so diagnosis does not require an
external lab console. Evidence collection cannot turn a failed qualification into
a pass or replace its original error; the successful path collects nothing.
