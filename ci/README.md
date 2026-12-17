# Skippy continuous integration

`ci.yml` reports `CI` for automation, code checks and selected PR/main package smoke, and
`Full CI gate` for the complete package roster and Graph Contracts. Release callers
require the full workflow result independently
of the check name. The single required status is `PR checks`, the
aggregate of all applicable PR workflows, checks and statuses.

`pr-checks.yml` evaluates that aggregate on the selected Ubuntu runner, using
protected-main code and no Rust setup, candidate
execution, model inputs or lab credentials. It re-evaluates on PR events and
producer workflow starts/completions, including reruns. Failed, cancelled,
timed-out and startup-failed runs fail the gate; queued/running or missing
applicable workflows leave it pending. Successful, neutral and intentionally
skipped results are accepted except for required inference qualification. Its
latest run must contain successful plan, summary and every PR matrix job selected
by the protected inference ladder. Each job's latest execution governs, including
successful jobs inherited by partial reruns; a green workflow with skipped jobs
does not count. Results bind to the current PR head; older runs
and attempts cannot override newer results. GitHub Actions job checks from
superseded producer runs are ignored even if no replacement job used the same
name. Inference retries leave the gate pending while the retry is in progress
or the protected qualification status records an infrastructure retry. It
includes additional automatic PR workflows and independent checks/statuses,
rather than requiring their names in branch protection. The aggregate reads native PR trigger paths for CI,
documentation and images
from protected workflows, and the inference route from protected
`.github/path-filters.yml`. Missing matching producers keep it pending even
before GitHub schedules their runs.
New PR producers must also be added to the `workflow_run` trigger list so their
reruns re-evaluate the aggregate.

The same required status validates the live PR description's
`## Acceptance criteria` section. It requires exactly one nonempty checklist,
all standard criteria from the protected-main PR template, and every task in
that section to be checked (`[x]` or `[X]`). Removing a standard criterion does
not satisfy it. Comments, fenced examples, blockquotes, and indented code do not
supply criteria. Additional tasks, including nested tasks, must be complete.
Failures identify the missing or incomplete criterion in the status and log.
PR description edits trigger a new evaluation, and the controller re-reads the
live description before publishing success. These are contributor declarations;
passing checkboxes do not establish test results or replace CI and review.
Verified Dependabot dependency-update PRs (same-repository `dependabot/*` branch
targeting `main`, authored by Dependabot's bot account ID `49699333`) are exempt
from this checklist because the bot cannot complete human contributor
declarations; the review and CI requirements still apply.
This gate takes effect once the controller reaches `main`, and then applies
to existing open PRs at their next evaluation as well as new PRs.

The controller reports pending and exits while producers work; it does not
hold a hosted runner open waiting for native hardware. Repository `GITHUB_TOKEN`
status updates cannot recursively trigger the controller.

`ci.yml` uses native paths to start on automation, code, package or qualification
inputs on PRs and pushes to `main`. Its protected `pull_request_target` path
admits same-repository PRs from repository collaborators against any base
branch. Fork PRs start on the approval-gated `pull_request` path, then enter
the protected `fork-native.yml` controller described below. A pinned
`dorny/paths-filter` action reads `.github/path-filters.yml` from the PR base
commit using `some-with-excludes`: each changed file must match an inclusion
and no exclusion. The routes are independent; mixed PRs run all applicable work.
The protected path loads its author admission helper from `main` so stacked
PRs can qualify against base commits that predate the helper. Author admission
accepts repository collaborators with write access, the configured upgrade
publisher App on `automation/llama-*` branches, and Dependabot's bot account
(ID `49699333`) on same-repository `dependabot/*` branches targeting `main`.

| Route | Selected work |
| --- | --- |
| `automation` | Hosted offline Python, Node and shell contracts, including report/publication tests. No Rust setup, native source, compiler image or model inputs. |
| `code` | Quality canary: formatting, Clippy, FFI, Rust and C++ tests, after automation passes. It also runs a pinned cargo-machete unused-dependency scan before it builds, so a dead dependency fails in about a minute. |
| `packages` | Linux ARM64 CUDA 13 and macOS ARM64 Metal builds and packaged inference on real devices, after automation and any applicable source checks pass. |
| `inference` | Qualification on each matching PR head, selected from its complete paginated file list by the protected controller. |

## Approved fork PRs

Keep **Settings → Actions → General → Approval for running fork pull request
workflows → Require approval for all external contributors** enabled
(`approval_policy: all_external_contributors`). The existing **Approve workflows
to run** button is the only approval needed; there is no environment approval,
label, or shadow branch. Repository owners, members and organization members
retain GitHub's normal trusted-contributor behavior; GitHub evaluates both the PR
author and the event actor. A successful upstream run means GitHub released it
under that policy, not proof that every run required an explicit click. Re-running
the same SHA may reuse that admission; a different SHA needs its own released run.

Approval admits that candidate to the **same native execution trust boundary as
trusted branch code**, including the persistent lab and shared build caches. It
is not a hostile-code sandbox and does not grant the contributor repository write
access. Review the complete diff first, especially workflow files, local Actions,
`Justfile`, build scripts and `build.rs`. Do not relax the repository approval
setting: a successful fork workflow is the admission signal, not independent
proof that a maintainer approved it under some weaker setting.

1. GitHub releases the fork's hosted CI after approval. Its ordinary CI gate no
   longer fails just because native work is required elsewhere.
2. `fork-native.yml` receives that successful run. Protected-main code verifies
   its ordinary `.github/workflows/ci.yml` producer path (forks cannot read the
   base repository's Depot variable, even after approval),
   repository, event, attempt, fork identity and current open PR head. Admission
   runs on GitHub-hosted Ubuntu; existing runner allowlists stay unchanged. It reads
   PR metadata/files from GitHub, never candidate artifacts, outputs or caches.
3. The controller calls the existing `ci.yml` and `inference.yml` implementations
   against the exact source, using protected path decisions. These repeat selected
   automation/source checks, CUDA/Metal package/device smoke and all seven Spark
   PR configurations where applicable. Fork-reported success is not treated as
   evidence that those tests ran. Branch routing and nightly/release profiles are
   unchanged. Dispatch credentials stay in the protected inference controller;
   candidate-running CI receives only read permissions and no publisher secrets.
   Cargo download/build cache keys and restore prefixes use `approved-fork-pr-`,
   separate from main/release and `same-repo-pr-`; sccache remains read-only.
4. `PR checks` requires the protected controller's admission, CI gate and complete
   selected inference roster. Missing/pending work stays pending; skipped or failed
   required work cannot green the PR. Its source-bound workflow title identifies
   the candidate because GitHub records the default-branch SHA for `workflow_run`
   controllers. New commits need their own released upstream run and cannot reuse
   an older commit's qualification.

The controller must land on the default branch before GitHub can exercise this
route. Existing fork branches based on older CI may still contain the old hosted
failure gate; update them from main, then approve/re-run their CI. The base
runner-provider setting does not select the fork producer: fork CI,
documentation and image builds use their ordinary workflows, not Depot wrappers.
The existing inference PR comment is target-event-only; fork qualification links
and artifacts are available in **Approved fork CI** and the aggregate status.

Inference implementation changes require native qualification on every PR head.
This includes serving, scheduling, runtime/FFI, native patches and qualification
execution code; adding report or test files to the same PR does not remove that
requirement.

On PRs, runtime source and package/build/smoke inputs select device package smoke.
Qualification planning, dispatch, scoring, baselines and publication select
qualification and offline automation without rebuilding packages. Renderers,
charts, display labels, health views, workflow controllers and standalone automation
tests select only offline automation. Admission, dispatch, workload definitions, scoring,
baselines and evidence validation remain qualification inputs. Unknown scripts
retain conservative code checks. Separate Rust
source test files and `test_support/` directories select code checks without device
smoke or the Spark ladder. Inline tests in production source files still select
hardware: split tests into dedicated files when they should select only code checks.
Docs-only and metadata-only PRs avoid code/package checks; the lightweight
inference routing controller still runs. The gate requires successful selected jobs
and rejects missing, failed, cancelled or unexpectedly skipped results.

These are file-level rules: inline tests in production files, shared Cargo
manifests/lockfiles, and any root `Justfile` edit remain build inputs. Reporting
and offline automation recipes live in the imported `ci/automation.just`;
editing those recipes selects only automation. Qualification controller and execution
recipes live in the imported `ci/inference.just`; edits select the Spark ladder
without rebuilding packaged runtimes. Its contents remain part of the qualification
native build-cache identity. Public Just command names are unchanged. Add new
reporting recipes to `ci/automation.just` and qualification recipes to
`ci/inference.just` instead of editing the root file.
`.gi/templates.yaml` selects qualification, while `.gi/agents/**` is excluded.

PR package routing changes take effect after the filters reach the PR's base commit.
The inference controller starts on every same-repository PR target event and
uses protected-main YAML rules against the complete paginated PR diff. This
avoids GitHub's 300-file native trigger limit. Missing/truncated file lists and
source/base changes during routing fail closed; only a successful explicit
`required=false` route can skip native qualification. The required aggregate and
approved-fork controller use the same declarative rules.
Existing PRs must first integrate the recipe relocation; this policy does not
reinterpret their old root `Justfile` changes. Windows-only changes inside shared
build scripts, production source and Cargo manifests also remain conservative.
They need separate platform validation before their hardware routes can be narrowed.
Unknown inference helpers remain qualification inputs; only named display modules
are excluded.

Main pushes keep conservative source checks with the short CI profile, including
when the latest push changes only automation. Inference, packaging or native
changes select the same ARM64 CUDA 13 and Metal device smokes on the exact
merged SHA; native changes additionally select Graph Contracts and the Windows
x64 CPU archive build, so a patch that only MSVC rejects fails on the merge push
instead of at the next nightly, release or llama.cpp upgrade. Main-only
`packaging` and `native` filters extend the PR package route without changing PR
admission. Main still treats qualification execution/configuration as smoke
inputs; the narrower package route applies to PRs.

Main compares against the most recent verified successful ancestor main-push
CI run, including changes from failed runs and pending runs replaced by
concurrency coalescing. If prior coverage cannot be verified, require both
device smokes and Graph Contracts. The gate rejects missing, skipped, failed
or cancelled selected jobs. Exact promoted-release receipt reuse avoids
repeating validated work. Scheduled, manual and reusable full validation
require all sixteen packages and Graph Contracts. Main merges do not start the
separate Spark qualification ladder.

The protected inference workflow has its own qualification paths, separate from
package smoke. Matching PRs automatically run qualification on opening,
synchronization, reopening and readiness for review; no `qualify` label is needed.
Label changes do not restart or cancel qualification. Skipped admission or matrix
jobs fail qualification and cannot satisfy `PR checks`.
Qualification may queue behind another PR's atomic Spark pair; the PR
budget allows up to 90 minutes for placement and queueing instead of failing
fast. Once either split member (or the standalone job) is observed running,
the controller gives it 31 minutes to finish: the native 30-minute lease plus
its 60-second grace. This execution clock starts once and never resets on
later status polls or when the other split member starts. The Actions job
allows 130 minutes in total, leaving nine minutes for setup, evidence and
cleanup. Nightly/release total deadlines and native lease budgets are unchanged.
Each leg records `outcome.json` with one of three outcomes. `passed`: the job
succeeded and its evidence verified. `failed`: the candidate ran and failed, or
its evidence did not verify (a native lease overrun counts here, since a hang
causes it too). `infrastructure`: the lab stopped the leg before judging it —
JY 5xx/overload, sign-in, placement or queue timeouts, a job JY keeps `blocked`
for ten minutes (for example an unlinked Hugging Face token), an unclaimed
expiry, an outside cancellation, or an interrupted controller. Only `failed`
reports a regression. Sign-in retries with a fresh challenge for up to ten
minutes; launches and cancels resend the identical body (the idempotency key
returns the original job, so a split placement never moves on resend); 503
`Retry-After` is honoured; status reads keep polling a running job through a
control-plane outage until the leg's deadline. A failed run whose every
non-passing leg is `infrastructure` sets the `Inference qualification` status to
`pending`, and `inference-retry.yml` re-runs its failed jobs after 5, then 15
minutes, up to three attempts, unless a newer run or PR head superseded it. A
retried leg still has to pass; an outage never satisfies `PR checks`. Admission
or route failures are not retried. Before loading a model, native
execution waits up to five minutes for enough free unified memory and an idle
GPU, since the previous job on a Spark may still be releasing memory. A Spark
that never becomes ready, or CUDA failing to initialise for lack of memory
before any model allocation, exits with code 75; the controller records that
leg, or a split whose member reported it, as `infrastructure`. Approved-fork and Release callers keep manual
re-runs.
Split readiness uses a control listener on each reserved machine, bound to the
JY formation, source SHA, model, profile, role and native attempt ID. The leader
waits for its own worker's ready response; an unrelated stage listener cannot
satisfy readiness. The worker joins the serving child's Linux `/proc/PID/fd`
socket inodes with its TCP LISTEN table to verify ownership of the exact stage
endpoint, as well as requiring a live child and reachable port. A port taken
by another process during model loading cannot make it ready. This uses the
existing same-user process visibility; no tracing subscriber is required.
Leader control is already served during the longer nightly/release numerical
checks, so the worker can identify it without waiting for those checks to end.
Existing data/control listeners cause failure rather than
being reused or killed. The worker must acknowledge the leader's completion
before either writes passing peer evidence. Missing peers and acknowledgements
fail within the existing native lease; this does not change JY scheduling.
The protected controller requires both formation members to succeed on their
distinct reserved nodes with overlapping execution windows and matching
two-way `split-peer.json` evidence. It checks the leader's `qualification.json`
and worker's peer receipt before accepting the split, independently of optional
throughput reporting. These identities are diagnostic provenance, not secrets.
Older split receipts without this evidence cannot qualify a new run; update the
candidate harness from main before rerunning qualification.
Branch PRs retain
same-repository/collaborator admission; forks use the approved
controller above. Both retain a fresh-head check and all seven GPU smoke
configurations. The credentialed controller runs only protected source.
Python admission verifies trust and source identity. A green native PR run therefore
cannot validate changes to that controller. The candidate's `just ci-automation`
runs a credential-free streaming rehearsal in `Automation checks`: synthetic API
pages exercise the real controller and log forwarder through a buffered subprocess
pipe. Standalone, leader and worker lines must arrive before the parent permits
completion, and saved log contents must match. Look for `[stream-proof-` lines and
`STREAMING PROOF PASSED` in the Actions output. This proves incremental candidate
output reaches Actions before merge; it does not qualify the live lab API or
artifact upload. Verify those on a real qualification run after merge.
Release candidates are admitted only from scheduled or manually dispatched
protected-main Release runs, with their exact source parent, candidate ref and
run trailer verified. JY reads retry transient disconnects, timeouts and HTTP
408/429/500/502/503/504 responses. Status reads for already-launched jobs and
formations use backoff with jitter for up to five minutes within the remaining
qualification deadline. Other reads try up to four times. Authentication and
launch/cancellation writes keep their existing single-attempt behavior.
Exhausted status reads fail qualification and trigger cleanup.
The admitted profile distinguishes a scheduled Release call from the scheduled
nightly ladder: only the nightly ladder adds smoke rows, collects public metrics
and requires nightly report publication in its summary.
The syntax/dependency classifier and offline replay command have been removed.
Native attempt logs stream into the qualification Actions step, including both
split members and retries. The evidence artifact retains per-attempt JSONL logs
and capture-gap diagnostics. Log polling uses five-second per-attempt/worker-read
budgets inside a thirty-second capture budget, including the final tail. Read
socket timeouts and retry admission use the remaining budget; these are not
hard process deadlines for authentication, slow response bodies or local output.
Capture errors are isolated so other attempts can still be collected. Incomplete
capture is reported without replacing the native qualification verdict; cancellation
still propagates. Results comments direct readers to GitHub Actions logs and saved
evidence, not an external lab console.
The lab-results comment uses `scripts/inference-report.sh` with hosted-runner
`gh` and `jq`; it needs no Rust setup or compilation. It checks receipt source,
configuration and native-attempt identity, updates only its bot-owned comment,
and refuses to replace results for a newer commit or workflow attempt.

The shared health renderer takes normalized qualification JSON. Hugging Face
cards and Actions summaries show the same regression-first summary, complete
trend panels for every measured configuration, and compact latest values.
Output throughput, first-token latency and token-gap latency are charted for
both standalone and split runs. Unmeasured workloads do not become result rows.
PNG export uses the reporting requirements. Actions embeds public PNGs pinned
to the exact dataset commit, and retains the complete normalized report as an
artifact. Formatting Markdown alone uses the Python standard library.

```sh
examples=docs/design/inference-qualification-examples
uv run --python 3.12 --with-requirements ci/inference-report-requirements.txt \
  python scripts/inference-render-report.py dataset-card "$examples/examples.json" \
  --output "$examples/README.md"
just inference-render-report summary "$examples/examples.json" --run pr-pass
```

Scheduled and manually dispatched nightly inference runs on protected main run
the twelve AgentX configurations and the seven PR-profile smoke configurations.
The smoke runs use the same harness as automatically qualified PRs. PR smoke, nightly, and
release qualification verify the native stage admissions from each split plan
and run the full checks for their profile.

The protected nightly publisher reads the current public dataset revision,
compares verified measurements directly with its saved baselines, and uploads
aggregate Parquet results, the baseline manifest, and the generated card in
one revision-checked commit to
[the public qualification dataset](https://huggingface.co/datasets/meshllm/skippy-inference-qualification).
Nightly comparisons use a 5% tolerance per metric and apply a
per-series noise band from `scripts/lib/inference_noise_band.py`: the larger of
the tolerance and three robust standard deviations (1.4826 × median absolute
change) of the configuration, workload and metric's night-to-night changes
across the last 14 earlier scheduled runs, using the latest published attempt of
each. Only consecutive measurements with the same workload fingerprint form a
change. Changes beyond 5% but inside the band are
published as `noise` ("Within noise"). A regression beyond the band is
`unconfirmed` until the latest attempt of the previous scheduled run also
exceeded the band against the current baseline; only then does it fail. Another
attempt of the same run never confirms it. Every attempt still publishes its
own results. Series with fewer than four changes
report regressions as `inconclusive` without failing. The band appears in the
Actions summary and the dataset card; Parquet keeps the verdict, and the band
can be recomputed from the published history. PR comparisons without history
keep the 1% flat tolerance.
A changed benchmark recipe seeds its own reference. Passing and within-noise
measurements are recorded while the saved reference remains in force until a
new source improves beyond the band. Confirmed regressions, failed or
incomplete configurations and incomplete evidence fail nightly after
publication and preserve the affected baseline.

Trend comparisons use the saved reference, with the previous comparable
measurement as fallback when no saved reference exists. A benchmark change
starts a new series; gaps remain gaps. Recipe identities bind measured model
inputs, mode, admission, corpus, client lock and the benchmark functions, rather
than hashing whole controller/reporting files. `ci/inference-comparability.json`
records the explicit, configuration/workload-scoped audit of the legacy
standalone history and the transition to recipe version 2. It changes no saved
measurements. The 1% rule expresses tolerance, not statistical significance.

The nightly publisher uses the existing `HF_TOKEN` Actions secret. It needs
write access to this Hugging Face dataset. Only the publisher step receives
the token. Public receipts contain aggregate results, source and workload
identities, and verdicts. Native logs, lab receipts, and native access
credentials stay in their existing systems.

Labeled PRs and manual smoke runs use
the same metric receipts and 1% tolerance to compare with the public dataset.
They read a pinned dataset revision anonymously and publish a chart and table
to the Actions summary. A regression, incomplete required lab evidence, or a
failure to read or verify the published baseline fails qualification. The
summary identifies measurements with no matching baseline, including before
the first nightly publication and when benchmark inputs change. The longer
`release` workload shows measured lab results without comparisons because the
dataset has no comparable release workload. A merge to `main` adds no
qualification run.

Dispatch `inference.yml` on `main` with `profile=nightly` to run the same
nineteen-configuration matrix, collect public measurements, and publish the
report as a scheduled run. Both triggers require publication to succeed for
the final qualification status to pass. Manual PR and release profiles retain
their own qualification contracts.
`inference-performance.yml` is manual/reusable and compares protected-main commits or admitted same-repository PR heads
on one host of a chosen backend at a time; it reports into the run summary and gates nothing
(see [`INFERENCE_PERFORMANCE.md`](INFERENCE_PERFORMANCE.md)). `inference-performance-nightly.yml`
runs it every night for main against the commit its last successful run measured, one lane per
pinned node.

Scheduled, manual and reusable full/candidate validation bypass path selection.
Tagged releases retain their explicit triggers; llama upgrades run each evening
and on manual dispatch. The
`CI images` workflow retains its native paths for its workflow,
`ci/Dockerfile*`, `ci/targets.json`, `scripts/ci-preserve-cuda-license.sh`,
`rust-toolchain.toml` and `ci/images.just`.
Protected inference and aggregate workflow changes take effect after they
reach `main`.
Nightly, reusable candidate validation and tagged releases use the full profile.
Manual dispatch from protected main defaults to full. Both nightly workflows run
at 14:00 UTC. Release validation uses the complete CUDA architecture lists from
`targets.json`. Full runs may instead use the assigned GPU's native architecture
for the Linux ARM64 CUDA 13 device job. Compiler-only CUDA builds always use the
manifest architecture lists. The only source override is the immutable bundle
produced by the protected-main llama upgrade workflow.

`targets.json` defines five hosts and sixteen active runtimes. After the
automation checks and Quality canary, each CPU job builds and verifies its
runtime and the shared CLI for that platform. Linux x64 builds its shared CLI
on Ubuntu 24.04 for compatibility with the compiler images. Each backend
job waits for its matching CPU job. Linux x64 CUDA 12 and 13 and Linux ARM64
CUDA 12 run on Ubuntu in the corresponding compiler images and check the
packaged CLI and runtime artifact without a device. Linux ARM64 CUDA 13 and
macOS Metal run device smoke on ephemeral JY runners. Full CI also builds and
smokes Linux x64 ROCm on the JY ROCm pool, reusing the CPU job's verified CLI.
Tagged releases add device smoke for the other three CUDA packages using their exact
archives. JY hardware jobs declare literal runner groups and labels. The routine
CUDA device job uses the existing ARM64 CUDA 13 runner group to use the larger
Spark pool; x64 CUDA 13 device coverage remains required for releases. The full
CI gate matches all package jobs to the plan and checks required device results.

Full CI and releases also package Windows ARM64 CPU on Windows 11 ARM64
and verify the CLI and runtime archive inputs without running smoke.
Windows x64 CPU, CUDA 12, CUDA 13, ROCm 7.2.0 and Vulkan require archive smoke.
The x64 Windows jobs use Windows Server 2022 for the pinned SDKs and
compatible MSVC toolset. CUDA
components and the HIP SDK are downloaded from checksum-pinned inputs. The
Windows CUDA installer includes the NVML development component for both pinned
toolkits and requires a nonempty `include/nvml.h` before exposing the toolkit
to package builds. This supplies headers for llama.cpp's driver-library lookup.
The Linux ROCm job uses the published compiler image resolved to a digest and
adds the SHA-256-pinned ROCm 7.2.4 BLAS libraries to a job-local prefix for
compilation and packaged GPU inference smoke.
Windows users need the Microsoft Visual C++ Redistributable for their
architecture and, for CUDA, a compatible NVIDIA driver. Linux ROCm users need a matching ROCm runtime
visible to the system loader. The three Windows CUDA/ROCm variants require real Windows inference in two native
JY VM jobs: CUDA 12 and 13 share a guest, and ROCm runs independently after its
archive builds. Full CI requires both results. Windows x64 CPU and Vulkan retain archive-only
verification. See [Windows GPU smoke](windows-gpu-smoke.md) for profiles and recovery.

## Vulkan packages and device smoke

Full CI, scheduled nightly CI, release validation and llama-upgrade full CI
build Linux x64 and Windows x64 Vulkan packages with Vulkan SDK 1.4.328.1.
Both reuse the existing platform CLI producer. SDK version, header hash and
shader compiler identity travel inside the source-bound runtime receipt. The short PR/main profile stays
at eight runtimes. The full roster has sixteen.

The Linux archive is built on hosted Ubuntu 24.04, then the same bytes run
on the existing x64 CUDA 13 NVIDIA pool and the x64 ROCm AMD pool. Both literal-pool device
jobs must succeed in the full CI gate. NVIDIA smoke runs directly inside the
pool's existing digest-pinned GPU runner image as its unprivileged runner account;
that image has graphics-capable driver injection and no nested Docker socket.
Its ephemeral setup installs `libegl1`, which NVIDIA loads even for headless
Vulkan initialization.
AMD smoke uses the digest-pinned Ubuntu 24.04 CUDA compiler container with
`/dev/dri`, installing the Vulkan loader, inspection tools and Mesa's RADV driver.
Neither job rebuilds the product or replaces host drivers. Hardware ICD selection
excludes software rasterizers. AMD restores native workspace ownership through the
existing container cleanup action; NVIDIA uses the runner container lifecycle.

Smoke forces Vulkan runtime selection, admits only real GPUs from the assigned
vendor, records Vulkan API and driver versions, and requires positive GPU layer
offload, generated tokens and graceful shutdown. Missing devices and CPU fallback
fail. Each vendor uploads a separate source- and archive-hash-bound receipt.
Release verification requires both receipts. Windows retains archive-only
validation and appears in release notes as awaiting inference qualification.
Linux users need a Vulkan loader and compatible GPU driver; Windows uses the
system Vulkan loader. The backend-neutral CLI still cannot import Vulkan.

The Vulkan shader generator builds directly beneath the native build directory,
rather than ExternalProject's deeply nested default. This keeps MSVC's compiler
checks within Windows path limits for ordinary checkout locations. The Windows
Vulkan package job deliberately uses a longer native build root to retain this
regression coverage. Custom `SKIPPY_LLAMA_BUILD_ROOT` inputs are still honored.

The separate DGX Spark inference benchmark ladder and its published performance
baselines remain CUDA-only; package smoke makes no performance claim.

See the [Vulkan rehearsal record](../docs/design/VULKAN_CI_REHEARSAL.md) for the
tested source, archive hashes, both vendor results and runner fixes.

## Linux ROCm device smoke

The existing `package_linux_x86_64_rocm` job builds, packages and runs the
pinned Qwen3 GPU smoke on `jy-rnr_gsxt2m73mgpcbbh`. The pool admits the two
Linux x86_64 Radeon 8060S machines in `james-lab`, with capacity two, repository
access scoped to Skippy, and workflow access restricted to `ci.yml` on main.
Native runners carry `self-hosted`, `Linux`, `X64`, `skippy-ephemeral`, and
`rocm` labels. JY reservations exclude overlapping native/CI work.

The job remains full-only: nightly, manual full CI, release candidates and
llama-upgrade full validation require it; routine PR and main-push checks do
not run it. The short plan retains eight runtimes and full CI retains sixteen.
`full_only` selects scheduling independently of the manifest's `validation`
evidence requirement. Linux ROCm requires inference evidence within its package
job. Windows CUDA/ROCm runtimes require detached inference evidence from the two
full-only Windows VM jobs. Windows x64 CPU and Vulkan remain archive-only. Neither
backend retains a standalone rehearsal workflow.

The existing plan resolves the ROCm compiler image to a digest. The ROCm job
uses that image in an Actions job container with `/dev/kfd` and `/dev/dri`,
eight CPUs and 32 GiB RAM. It downloads the same-source verified Linux x86_64
CLI from the CPU job, builds the complete ROCm architecture set, packages it,
and smokes the exact archive before uploading the product and evidence.
Release inventory requires that product's source/archive-bound `smoke.json`;
archive-only evidence cannot satisfy the Linux ROCm release requirement.

`just ci-rocm-preflight` runs after exact candidate source restoration. It
requires Linux x86_64, the manifest's pinned ROCm version, AMD device nodes and
successful HIP device discovery. `SKIPPY_CI_ROCM_DEVICE_SMOKE=1` retains the
checksum-pinned BLAS device kernels needed for real inference. Smoke requires
a ROCm/HIP device event, positive GPU layer offload, a nonempty completion and
graceful shutdown. Missing devices, CPU fallback or other backend events fail.

Cache extraction ignores archived numeric owners. The `rocm-workspace` action
restores workspace ownership to the native account after package/cache post
hooks, so JY can replace its ephemeral runner. Git trusts the exact mounted
checkout. Actions removes the job container and its processes after every
outcome. Preflight logs are uploaded even when the build fails. The job has
read-only contents/packages permissions and no publication credentials.

### Depot runners

The repository Actions variable `SKIPPY_DEPOT_RUNNERS_ENABLED=true` selects
Depot for eligible Linux and macOS jobs and for the Windows CUDA 13 package.
Windows CUDA 13 uses `depot-windows-2022-8` with Depot enabled. The Windows CPU,
CUDA 12, and ROCm package jobs use GitHub-hosted `windows-2022`.
This includes PR validation and its aggregate, code and package CI, compiler images and
publishing, documentation and deployment, release validation and publication,
the inference controllers, and llama upgrade publication. Most
Linux jobs use four-core Ubuntu 24.04 runners of the existing architecture.
Graph Contracts uses eight-core x64 runners. Llama upgrade preparation and repair
use the JY native-contracts pool on Linux x64 or ARM64. The
macOS CPU package uses Depot's macOS 15 ARM64 runner. Device jobs use their
specified JY groups. Clearing the variable or setting it to `false` restores
GitHub-hosted placement and direct PR workflow routing for subsequent runs.
[Depot runner labels](https://depot.dev/docs/github-actions/runner-types)

The Depot runner group admits Skippy and uses exact protected workflow refs.
Allow these entries alongside the existing approved workflows:

```text
Mesh-LLM/skippy/.github/workflows/ci.yml@refs/heads/main
Mesh-LLM/skippy/.github/workflows/ci-images.yml@refs/heads/main
Mesh-LLM/skippy/.github/workflows/ci-image-builds.yml@refs/heads/main
Mesh-LLM/skippy/.github/workflows/docs.yml@refs/heads/main
Mesh-LLM/skippy/.github/workflows/inference.yml@refs/heads/main
Mesh-LLM/skippy/.github/workflows/llama-upgrade.yml@refs/heads/main
Mesh-LLM/skippy/.github/workflows/pr-checks.yml@refs/heads/main
Mesh-LLM/skippy/.github/workflows/release.yml@refs/heads/main
```

With Depot enabled, `ci-pr.yml`, `ci-images-pr.yml`, and `docs-pr.yml` retain
GitHub's ordinary PR triggers and call their runner-owning workflows from
protected `main` without forwarding secrets. The image dispatcher enters
through `ci.yml`, which calls the read-only image builders at its protected
revision. The read-only builders smoke images without exporting archives. Protected-main
publishers build, smoke, verify and push on one runner, using the same recipes
and the validated compiler image matrix.
The CI dispatcher requests `cache-mode: read` for the Actions cache. The image
and docs dispatchers request `cache-mode: none`. All retain GitHub's fork-run
approval policy.
Same-repository PRs to main continue to use the protected `ci.yml` path for
code and native admission. The PR controller expects the producer for the
active route. Refresh affected open PRs with a new PR event after cutover so
their selected workflows run against the current head.

On Depot, sccache uses WebDAV with the job connection supplied by the Depot
organization setting **Allow Actions jobs to automatically connect to Depot
Cache**. sccache writes only when building the exact protected `main` commit
on push, schedule, or manual dispatch with a write-capable job cache mode.
PR and other branch builds use `SCCACHE_WEBDAV_RW_MODE=READ_ONLY`. Ordinary
Depot jobs skip shared Cargo, model, native source, and npm caches. The
GitHub-hosted jobs use sccache's Actions backend. Windows CUDA archive
builds use a native cache namespace keyed by their release GPU architectures,
compiler and SDK identity, and native source recipe. A release version bump
can reuse entries from a protected full run with the same native inputs and
cache backend. The shared Windows CLI keeps its Rust cache namespace.
[Depot sccache integration](https://depot.dev/docs/cache/integrations/sccache)

After enabling the switch, verify full CI and `CI images` with
`build_only=true`, then check one ordinary PR and one same-repository PR
through the aggregate.

### PR admission and quality

Same-repository PRs to `main` use the workflow definition on protected `main`.
The workflow verifies repository identity, the PR author's write access and the
exact candidate SHA before running candidate code. The ordinary PR workflow
runs approved forks on the selected ephemeral runner. Changes requiring native hardware
stay blocked until an isolated native runner path is available.

Restrict each Skippy lab runner group to the protected workflow references
below before enabling public fork builds. Validate a same-repository PR and a
release canary after applying the restrictions.

```text
Mesh-LLM/skippy/.github/workflows/ci.yml@refs/heads/main
Mesh-LLM/skippy/.github/workflows/release.yml@refs/heads/main
Mesh-LLM/skippy/.github/workflows/llama-upgrade.yml@refs/heads/main
```

The CPU-only `quality` job runs on Ubuntu 24.04 inside
`ghcr.io/mesh-llm/skippy-ci-cpu:latest` for lint, tests and FFI binding
freshness. The image supplies the pinned Rust toolchain, Just, sccache,
build-essential, mold and LLVM/Clang 22 development inputs. The job verifies
its tools and pulls the private image with its own `GITHUB_TOKEN` using
`packages: read`.

Cargo and CMake compilation use two workers on standard private-repository
hosted runners. The plan pins compiler image tags to digests. Cargo snapshots
use the selected digest, and sccache uses `/etc/skippy-ci-image-id` to identify
the compiler image. Cargo downloads use separate container cache scopes
to avoid restoring archives made with hosted-VM home/workspace paths. Native
source caches remain shared. Protected candidate admission precedes build-cache
restoration and compiler-cache credential export.

Full CI runs `just llama-check` in the same x64 CPU toolchain image after the
canary, in parallel with packaging. It uses Depot Ubuntu 24.04 with four build
workers when the repository switch is enabled, and GitHub-hosted Ubuntu 24.04
with two build workers otherwise. It checks Graph Contracts, patch regeneration,
public headers and generated API docs. The gate requires both CTest batches to
pass. The `native-contracts-evidence` artifact retains logs and patch reports.

`docs.yml` triggers directly for `docs-site/**` changes on PRs and pushes to
`main`. It installs the lockfile, builds Nextra, generates the Pagefind index
and retains `docs-site/out`. The protected PR aggregate waits for this workflow
on docs-only and mixed PRs. Only the main push deploys to `beta.skippy.sh`.
Release validation calls the workflow to create the `release-docs-site` artifact.

The release workflow downloads that exact
`release-docs-site` artifact after validation and GitHub release publication,
then deploys it to `skippy.sh` with `just docs-publish`. The publication job
does not rebuild the site. It installs the lockfile-pinned `cf` CLI and exposes
`CLOUDFLARE_API_TOKEN` only to the deploy step.

Configure `SKIPPY_DOCS_CLOUDFLARE_API_TOKEN` as a GitHub Actions repository
secret. Create it from Cloudflare's **Edit Cloudflare Workers** token template
and scope it to the account that owns the `skippy-docs`, `skippy-docs-beta`,
`skippy.sh` and `beta.skippy.sh` resources. The workflow maps it to the
`CLOUDFLARE_API_TOKEN` environment variable expected by `cf` only in the
protected-main beta deploy step and the release production deploy step.
Pull requests, documentation builds and shared release validation do not
receive this secret.

## Build prerequisites

### CPU dependency image

`ci/Dockerfile` builds the x86_64 CPU dependency image
`ghcr.io/mesh-llm/skippy-ci-cpu:latest`. It includes **build-essential
and mold**, LLVM/Clang 22 development packages (including `libclang-cpp22-dev`),
libc++/libc++abi 22, OpenMP and sanitizers, Rust/Clippy/rustfmt
from `rust-toolchain.toml`, Just, sccache, CMake, Ninja, Python, jq, OpenSSH client tools and
system libraries. `ssh-keygen` supports the offline private-key normalization
test; the image build also generates and reloads a disposable Ed25519 fixture.
The Ubuntu base is digest-pinned and release binaries are checksum-verified.
The image runs as uid 1001 to match GitHub-hosted workspace ownership. Cargo uses
its default `$HOME/.cargo` directory so the existing dependency cache follows the
job's home directory. Preinstalled Rust toolchains live at `/opt/rust/rustup`,
outside GitHub's fresh `/github/home` mount.
Cargo's Rust wrapper and CMake's C/C++ compiler launchers use the installed
sccache by default. The repository's Linux Rust linker driver selects mold.

Use `just ci-image-build` and `just ci-image-smoke` locally. The Docker build
compiles and runs Rust with mold and sanitized C++23/OpenMP with both libstdc++
and libc++ using lld without networking;
the smoke command checks the installed tools in a read-only, offline container
with a fresh `/github/home` mount, as used by GitHub container jobs.
`just ci-image-export` saves the image to `target/ci-image/skippy-ci-cpu.tar`.

The `.github/workflows/ci-images.yml` workflow is named `CI images` and builds
and tests relevant PRs. Main pushes and manual main dispatches publish the exact
tested CPU and GPU images from the runner that built and smoked each image.
The publisher verifies image metadata before pushing the build and latest tags. Run manual refreshes
with `gh workflow run ci-images.yml --ref main` after the workflow lands.

Container jobs pull the compiler image by its planned digest. Private same-repository pulls use `GITHUB_TOKEN` with `packages: read`.

### CUDA and ROCm compiler images

The `CI images` workflow also builds
`ghcr.io/mesh-llm/skippy-ci-cuda12`,
`ghcr.io/mesh-llm/skippy-ci-cuda13`, and
`ghcr.io/mesh-llm/skippy-ci-rocm` from digest-pinned vendor development
images. CUDA 12.9.2 and 13.1.2 use separate images, matching `targets.json`, so
each hosted runner only needs space for one toolkit. Both CUDA toolkits build
on native x86_64 and ARM64 Ubuntu runners.
Use `skippy-ci-cuda12:latest-arm64` and `skippy-ci-cuda13:latest-arm64` for
Linux ARM64. The `latest` tags serve Linux x86_64. ROCm builds for Linux x86_64.
The ROCm image installs the Ubuntu libraries used by HSA and verifies the
HIP loader dependency chain during the image build.
Before pruning documentation, CUDA images retain the supplied toolkit's EULA
or matching `cuda-cudart` package copyright at `/usr/local/cuda/EULA.txt`.
Image builds and smoke checks require this file so runtime packaging can copy
the original redistribution terms into `licenses/NVIDIA-CUDA-LICENSE.txt`.
The images include Rust and native build tools and compile a small
backend-specific kernel during the image build. PRs build and smoke each image without exporting archives or receiving
publication credentials. Protected-main publication builds and smokes each
image on its publishing runner, checks its platform, source revision, backend
and toolkit labels, then pushes immutable build tags and the corresponding latest
tags. ARM64 build tags also end in `-arm64`.

The kernel compiler probes and container smoke establish compiler/toolkit image
contents only. The CUDA device jobs produce GPU evidence, and ROCm inference
qualification is pending.
Run `just ci-gpu-image-build cuda12 BASE_IMAGE 12.9.2`,
`just ci-gpu-image-build cuda13 BASE_IMAGE 13.1.2`, or
`just ci-gpu-image-build rocm BASE_IMAGE 7.2.4`, then the matching smoke and
export recipes. For ARM64, pass `arm64` as the final argument to both the build
and smoke recipes. Use the digest-pinned base for the selected architecture from
the workflow matrix.

### Source and build caches

Cargo download caches are shared by jobs with compatible dependency sets on the
same OS and keyed by both workspace lockfiles. Tools, quality, host producers and
upgrade builders have separate download scopes so a tools-only first writer
cannot freeze an incomplete product dependency cache. Cargo build snapshots have
a compatibility prefix binding the OS, architecture, job role/backend, profile
debug/incremental settings, toolchain, both lockfiles and native build recipe,
followed by the actual checked-out source SHA. A new revision restores
the latest compatible snapshot and saves updated outputs after success. A rerun
of the same revision can reuse the exact snapshot without another upload. Snapshot
retention and eviction follow the repository's Actions cache settings. Cargo still
validates and rebuilds changed source; caches are not qualification evidence.

Small command-runner jobs cache only `target/debug`. Quality additionally caches
the Rust facade's debug outputs; host producers cache `target/release` as well as
their command runner. Candidate admission uses a separate
`target/ci-admission/debug` cache before source restoration, then build caches
are selected from the admitted checkout. Cache paths exclude native build trees,
packages and qualification evidence. Dependency downloads are separate from
compiled outputs, and the GitHub-backed sccache is not redundantly archived as a
local disk cache.

Jobs that initialize the shared compiler cache send Cargo and CMake C/C++
compilation through sccache. Pushes, scheduled runs, and manual runs on protected
`main` warm the GitHub compiler cache when they build the triggering commit. PRs
and other builds can read compatible entries. The job log shows the access mode.
sccache can count writes skipped in read-only mode as write errors. Quality
canary records cumulative statistics after lint and again after tests, including
JSON counters in its evidence artifact.

Native jobs separately cache prepared llama.cpp sources by upstream pin, complete
ordered patch queues and preparation recipe, and whisper.cpp sources by their
pin and preparation recipe. Existing preparation commands still validate or
reapply the selected inputs on every run. Explicit source overrides bypass the
corresponding source cache. Smoke jobs cache the immutable Qwen fixture using its
admission manifest and fetch recipe; model admission always verifies its size and
SHA-256, even after a cache hit. A supplied `SKIPPY_CI_MODEL` bypasses that cache.

The upgrade candidate and both supported-family passes restore command-runner
and compiler caches. Family passes may also reuse prepared sources. Each pass
still requires absent `target/llama-upgrade/native`,
`target/llama-upgrade/cargo` and evidence directories, builds independently and
executes the full qualification battery; those directories are never cached.

The hosted setup action installs full-SHA-pinned Just 1.59.0. The documentation
job additionally selects Node.js 22.23.5. Both hosted and native runners restore
Cargo dependencies, debug artifacts and bounded
sccache compiler results using the shared cache action. Rust follows
`rust-toolchain.toml`. Build agents must already provide Git, CMake, Ninja, a
native C/C++ toolchain, curl, and the platform linker selected by `scripts/`.
Linux runtime packaging also needs patchelf. Native binding/generator checks
need libclang and LLVM/Clang development headers and CMake packages; set
`SKIPPY_REWRITER_LLVM_PREFIX` to their installation. Native API quality checks
also need clang-format and clang-tidy. Windows requires Git Bash and the Visual
Studio C++ environment. The automation must fail when a required tool is
missing; it must not install system packages during a job.

Hosted image contents are external prerequisites, not guaranteed by a successful
workflow syntax check. If a hosted image lacks native development inputs,
provide a reviewed preprovisioned ephemeral image with the same command contract
before enabling the required check. Do not turn a missing tool into a skip.

The ordinary hardware runner jobs below use runners created for one job and
destroyed afterwards. Their runner group is repository-scoped; it must not
provide persistent host state, publication credentials, credentialed checkout,
or privileged network access to PR code. Required labels are `self-hosted`, `skippy-ephemeral`, the standard
OS/architecture label, and `metal`, `cuda12` or `cuda13`. CUDA runtime rows also require `runtime-image`, isolating exact-toolkit images
from family-certification runners. CUDA images carry the
exact toolkit from `targets.json` and a compatible driver/device. Toolkit-only
machines are insufficient. The large family battery additionally requests
`family-256g`; provision memory and device capacity for the largest admitted
model and concurrent baseline contexts, not merely the GGUF file size.

The JY inference ladder additionally permits trusted same-repository PRs from
verified repository collaborators, the configured upgrade publisher App, and
Dependabot's dependency-update branches to use native jobs on persistent
dedicated Sparks. Protected dispatch code verifies trust by collaborator
permission or immutable bot account ID before sending a pinned source SHA. Jobs use the standard JY account and its existing host permissions without publisher credentials,
fresh workspaces, read-only admitted models, exclusive machine reservations and
bounded leases. Clean up job processes and workspaces after every outcome;
quarantine an allocation whose cleanup fails. Fork and other untrusted PRs still
require isolated ephemeral execution. The `unconfined` capability is not itself
an admission failure; no separate job-account migration is required. Actions
only orchestrates these jobs, so the 6 GiB runner-container limit does not bound
model execution. Split jobs reserve both Sparks atomically. This policy does not
prove live JY configuration.

Qwen3 dense smoke preparation is explicit: `just ci-model-fetch`
resolves the immutable public model URL and verifies the family manifest's size
and SHA-256. A runner-provided `SKIPPY_CI_MODEL` is verified without downloading.
This command sets the path for subsequent Actions steps; locally export the path
before running `just ci-smoke`. Default `just test` does not download models.

Separate release GPU smoke jobs download the verified product archive and use
`RUNNER_TEMP` for extraction on the device runner. Size that filesystem for the
expanded archive and leave room in the workspace for the compressed archive
and a downloaded model if the image supplies none. These jobs consume a
prebuilt CLI and runtime and skip Cargo and Actions model cache restoration.

Inference smoke executes the bundled CLI and runtime, checks generated tokens
in a completion, and verifies graceful shutdown. Metal, CUDA and ROCm require
observed device selection and positive layer offload. Missing required fixtures
or devices fail the job. Compiler-only CUDA rows validate the extracted package's source, hashes,
runtime metadata and native dependency closure, then check CLI startup. This
artifact smoke is recorded separately from inference evidence.

## Artifact flow

`just ci-plan` validates the target matrix with `jq`. The package and
smoke commands use Python 3.9 or later. Release inventory uses Python
3.11 or later for TOML parsing. With uv installed, Justfile recipes run Python
on the interpreter `.python-version` names. Set `SKIPPY_PYTHON` to select
another. The shell scripts read it too. Both profiles validate the full
manifest. The short plan lists eight runtimes; the full plan adds seven
`full_only` rows: Linux ROCm and Vulkan with GPU inference and five Windows packages.
The three Windows CUDA/ROCm archives additionally require the two full-only Windows VM smoke jobs.
When package checks are selected, short CI builds and runs device smoke for macOS ARM64 Metal and Linux
ARM64 CUDA 13. The Linux x64 CUDA packages build in full CI and receive device
smoke during release validation.

When changing the full roster, land the workflow's package jobs and the
manifest together. Protected PR CI uses the short profile. Before landing,
rehearse the new archive jobs on hosted runners and check the proposed full
gate against the candidate's plan. Full CI and release validation use the
workflow and roster from the same protected revision.

1. Each platform's CPU job builds and verifies its CLI once using
   `just ci-host`. The build places ONNX Runtime's downloaded binaries under
   `RUNNER_TEMP` on Actions, on the same runner volume as the build. Inference
   PR jobs build their two CLIs locally because they do not run the CPU package jobs.
2. Each selected job calls `just ci-runtime` to retain the source-bound
   runtime directory and file receipt. `just ci-package` combines it with the
   shared CLI and compresses the final product. Smoke runs against the extracted
   archive. Standalone `just release-runtime-build` still archives by default.
3. Release-only device jobs download the exact compiler-only CUDA archives,
   run inference, and upload `release-device-evidence-*`. Release verification
   checks each result against the SHA-256 of the corresponding product archive.
   Linux ROCm supplies inference evidence in its product artifact, without a
   separate device job. Windows CUDA/ROCm jobs upload the same detached device evidence
   for their exact archives in nightly, full CI, upgrades and releases. Windows
   CPU and Vulkan supply archive smoke evidence.
4. Release verification prepares the complete asset directory once. The publisher
   checks its roster, hashes, and catalog against the separately transferred
   candidate receipt before promotion. Release notes identify Windows CPU and Vulkan as awaiting inference qualification.
5. The hosted CI gate reads the dependency results and the validated plan
   without checkout or Rust setup. Required work must pass and unselected work
   must report a skip.

Native runtime manifests retain the upstream pin, patch digest, ABI and backend
metadata. Product provenance hashes the complete file roster. Actions artifacts
are same-run transfer inputs, never cross-run cache authority. CI has no
publication or signing secrets.

## Cut a release

The **Release** workflow runs daily at 17:00 UTC with the next patch version and
skips a `main` that is already released; see [RELEASE.md](../RELEASE.md). For a
chosen version run `just release vX.Y.Z`, or dispatch **Release** from `main` in
GitHub Actions. For a rehearsal, run `just release vX.Y.Z true`. The canary stages a
temporary candidate and runs the full package, device, inference and docs
matrix. It leaves `main`, version tags, GitHub releases and deployed docs
untouched.

Stable releases draft with GitHub-generated notes against the newest stable tag
(`release_notes_base`, selected in admission) and the **release_notes** job
regroups the flat `## What's Changed` list into Keep a Changelog sections after
publication. Its gates never change the set of referenced pull requests or the
` by @<author>` credit. Pull request titles must satisfy Conventional Commits
because the repository squash-merges and the title becomes the commit subject
the classifier reads: the `Check commit convention` job in CI enforces the
title, `just check-commits` validates a local range, and `just hooks-install`
enables the local hook. See `.agents/skills/release-notes/SKILL.md`.

The workflow creates one version commit from the dispatched main SHA. The
commit updates workspace crate versions, internal path dependency pins and
`Cargo.lock`. The candidate ref under `release-candidates/` lets native
runners fetch the same SHA as hosted builds. The full matrix produces the
release manifest before the publisher receives any credentials.

Set up a repository-scoped release GitHub App with Contents write permission
and authorize it to fast-forward protected `main`. Configure the `release`
environment to accept deployments from `main`, with `SKIPPY_RELEASE_APP_ID` as
a variable and `SKIPPY_RELEASE_APP_PRIVATE_KEY` as a secret. The temporary
candidate namespace must be writable by the repository Actions token. Keep
the release tag deletion and non-fast-forward protections in place.

Without `SKIPPY_RELEASE_APP_ID` the publisher uses the built-in Actions token,
which cannot push to protected `main`. It then creates the tag only: the release
is the version commit one commit ahead of `main`, and `main` keeps its version.

With the App configured and once the candidate passes, the publisher advances `main` and creates the new
tag in one atomic push, then publishes the verified archives and deploys the
prebuilt docs. Main CI reuses the protected Release run's validation receipt
for that exact commit. An ordinary push without a matching receipt runs
ordinary CI.

If `main` moves before promotion, dispatch again from the new `main`. If
publication fails after promotion, rerun the failed jobs in the original run
while its artifacts remain available. This reuses the same commit, tag and
archives. Completed runs remove their temporary refs. Failed runs retain
theirs for retry and diagnosis.

## Llama upgrades

Issue [#12](https://github.com/Mesh-LLM/skippy/issues/12) tracks the simplified
upgrade pipeline. `llama-upgrade.yml` runs from protected main. It resolves an
immutable upstream SHA, prepares a digest-bound candidate bundle and calls
existing full CI once. That includes the native graph contracts, small synthetic
execution tests and existing package/device smoke. No additional real-model
inference, CPU family sweep, CUDA split battery or Spark dispatch runs inside
the upgrade workflow. The four established inference models retain their
separate PR/manual/nightly/release policy in `inference.yml`.

The workflow runs every evening at **20:17 Australia/Sydney**, including daylight
saving changes, and remains manually dispatchable. The read-only hosted resolver
selects the latest published llama.cpp release and compares its peeled commit to
`llama_cpp/upstream.txt`. If the pin matches, it reports that Skippy is already
current and stops before querying open upgrade PRs, publisher authentication,
native preparation, repair, full CI or PR publication. A changed pin follows the
existing verified-candidate publication flow. If one same-repository
`automation/llama-*` upgrade PR is still open, the resolver snapshots its current
head, branch, PR number and pin, and admits its collaborator or configured
publisher App author. Preparation carries that PR's allowlisted repair changes
onto current protected main with a three-way merge, selects the latest upstream
release and gives conflicts to the bounded repair session. This continues the
same PR across releases, including when yesterday's PR has not been merged, and
also rechecks a PR already on the selected release. Previous commits are retained
in `previous-pr.bundle` in the preparation recovery artifact.

The resulting direct-child candidate receives local verification and fresh full
CI before publication. The publisher checks the open PR still has the resolved
identity and pin, then replaces its branch with the exact successful candidate
using `--force-with-lease` against the observed old head and refreshes the title
and validation description. Concurrent edits or closure stop publication and
require fresh resolution; a retry after the publisher's own completed push can
finish refreshing the description. Non-upgrade changes on the old PR or multiple
open upgrade PRs fail for reconciliation instead of discarding work. If the
previous PR was merged or closed before resolution and a newer upstream release
exists, the pipeline creates a new PR. Main already current still stops first.

Preparation re-exports applied core/model commits so their patch preimages and
contexts match the selected upstream; generated shards stay compiler-owned.
It then independently replays the complete queue in a fresh Git repository
containing only upstream's reachable history and requires the same native SHA.
This catches queues that passed only because the preparation runner retained
old intermediate patch objects. `cold-replay.json` is retained in preparation
recovery evidence; failed replay status and mail patches reach the repair agent.
Patch application failure in the Quality canary's `Run just llama-prepare` step
is sent to candidate repair, while recognized network, disk and runner failures
remain infrastructure failures.

The successful path has one full CI pass. A failed candidate may receive one
agent repair followed by full CI on a fresh candidate. Preparation and repair
run directly on the native JY Linux runner in group
`jy-rnr_vfnz8k5p4yrh334` with labels `self-hosted`, `jy-linux-docker` and `Linux`.
The JY selection uses the Fleet-managed Linux container, whose baseline includes
GitHub CLI, Goose and LLVM/Clang 22. Fleet containers publish standard Linux
container labels; the selection's custom labels apply to its native listener.
Both Linux x64 and ARM64 machines can prepare CPU
candidates; compiler caches remain architecture-scoped. An x64-only selector
can leave preparation queued while the pool's ARM64 machines are idle.
Goose and its provider authentication come from that runner. These
jobs do not use the hosted CPU container, which would hide the runner
installation. Just remains pinned; GitHub CLI is checked with `gh --version`
and used directly from the managed image. Native prerequisites include
LLVM/Clang 22 under `/usr/lib/llvm-22`. A preflight checks the repair executable
and native tools before preparation. Use manual dispatch with `force_check=true`
to check the unchanged pin without opening
an upgrade PR; the previous `force_certify` and `suite` inputs are removed.

### Graph coverage

`model-fixtures.json` remains an input to existing synthetic graph contracts and
the normal small-model smoke. It grants no family support designation and no
longer drives a real-model upgrade battery. The graph checker validates every
registered architecture, trunk depth, activation width, MTP count and test mode
against the executable native CTest definitions. Missing, duplicate and stale
cases fail. Supplemental GLM cases must include both fixture generation and an
executable graph check.

`graph-coverage.json` configures special modes and supplemental source mappings
for existing regression tests. It contains no architecture coverage baseline or
allowlist. The checker reads the current upstream model factory and rewriter
report and records uncovered architectures and decoder builders. Upgrade
preparation also records changed uncovered builders. All of these gaps are
informational, including newly introduced architectures: missing a synthetic case
alone does not fail an upgrade or invoke repair. CI logs summarize gap counts,
and the retained report lists the names.

Existing graph-contract regressions, malformed integration reports, patch/rewrite
failures and compilation failures still block the upgrade and feed bounded
repair. Add synthetic cases for distinct split mechanisms and concrete
regressions as needed, rather than requiring a fixture for every upstream
addition. Cases require no real model download; a passing default shape does
not establish coverage of every metadata-dependent variant.

The graph check runs during preparation and `just llama-check`. Its report is
retained in CI artifacts, and preparation failures retain their graph report
alongside patch diagnostics. Ordinary offline automation tests reconstruct the
actual CTest table from the ordered core/model-support patches and validate the
registry without building llama.cpp or loading weights. Small synthetic numerical
tests remain in the native suite; they exercise execution and state behavior
that structural graph checks cannot prove.

These checks do not establish a measured 90% split success rate or universal
numerical correctness across upstream models, quantizations and backends.

### Preparation, repair and publication

Candidate preparation can be rehearsed from a clean checkout with the native
prerequisites and `SKIPPY_REWRITER_LLVM_PREFIX` set.

```sh
just automation-run upgrade resolve --upstream FULL_UPSTREAM_SHA --force-check false
just automation-run upgrade prepare FULL_UPSTREAM_SHA
```

Before changing revisions, preparation replays the protected current pin and
its ordered patch queue into the disposable native Git repository. Later patches
can reference file versions produced by earlier patches; a cold upstream clone
does not contain those intermediate merge bases. Seeding them makes three-way
replay possible. It does not resolve genuine upstream source conflicts or change
the selected target pin. An unchanged-pin rehearsal needs no seeding.

Preparation regenerates bindings and documentation and updates the portable
native source-recipe identity used by embedding consumers. Split planning uses
actual stage graphs, required tensors, activation boundaries and backend
compatibility. There is no family certification or experimental bypass.

New and continued upgrade PRs include the published llama.cpp release tag and
short upstream commit in their title, for example
`Upgrade llama.cpp to v1.1.1 (1579b0254527)`. The description links that release
and retains the full upstream and qualified candidate SHAs. The publisher matches
published release tags to the exact qualified commit, peeling annotated tags;
it does not label an older candidate with the newest release. Explicit commits
without a matching published release are labeled `unreleased commit`.
Metadata lookup failures stop publication before any push or PR edit.

On the JY workflow jobs, the default repair command is
`goose run --with-builtin developer --text`, with the diagnostic
prompt appended as one argument. The preparation step and both CI repair rounds
set `GOOSE_PROVIDER=custom_llama-upgrade`, `GOOSE_MODEL=z-ai/glm-5.3` and
`GOOSE_THINKING_EFFORT=high` in the step environment so they take precedence
over runner defaults. JY supplies Goose and the job-scoped profile for its
`llama-upgrade` model provider, configured with an OpenAI-compatible OpenRouter
endpoint. The repair controller sets model-specific `reasoning.effort=high`
in `config/custom_providers/custom_llama-upgrade.json`. Dynamic JY profiles
receive an entry for the selected model; a static profile missing it fails
before launching Goose. Provider credentials remain in JY.
`GOOSE_MODE=auto` keeps repair noninteractive and session naming is disabled.
The repository variable `SKIPPY_UPGRADE_REPAIR_COMMAND` may override the command
with a JSON argv array.
The preflight verifies the selected executable without opening an agent session.
Build, generation and repair subprocesses inherit the job environment, including
Goose configuration, JY's job-scoped `JIANYANG_GATEWAY_TOKEN`, GitHub Actions
command-file paths and the `ACTIONS_RUNTIME_TOKEN` used by sccache. Explicit
per-command overrides take precedence. Credentials are scoped by workflow jobs;
publication credentials are supplied only to the publisher. The packaged CLI
startup check explicitly clears library-loader overrides to verify that the
package works without host library paths.

The agent subprocess has an 11h30 limit (41,400 seconds), and both preparation
and repair jobs have a 23h50 limit (1,430 minutes). These match
[Mesh's upgrade budgets](https://github.com/Mesh-LLM/mesh-llm/blob/5be31fba855d3c9724ddc24a62f181036149338d/.github/workflows/llama-canary-family-pass.yml#L164).
The job deadline includes setup, regeneration and candidate export. Mesh also
allocates a separate 12-hour verification window inside its build job; Skippy
runs full CI in separate jobs after the candidate is frozen.

Preparation follows the [Mesh repair lifecycle](https://github.com/Mesh-LLM/mesh-llm/blob/37f1590cffa15e88c951a635ab42aa249b60ab73/scripts/llama-canary-agent-repair.sh#L752).
A unique named Goose session receives the first failure and resumes with exact
verification errors and per-command logs until preparation passes or the coding
window expires. Legacy Goose overrides containing `--no-session` are upgraded
to named sessions. Custom executable adapters receive the prompt each turn and
own any session persistence they require.

All turns share one 11h30 wall-clock coding window. Each returned turn receives
a fresh 12-hour verification window; the complete preparation/export process
is bounded at 23h40 inside the 23h50 job. Existing individual command limits
also apply. Verification runs real preparation, native builds, generation,
bindings, graph coverage and recipe generation before freezing the candidate.
Full CI then validates its exact SHA. A failed full CI candidate enters the same
preparation loop with its retained CI evidence before receiving fresh full CI.
Before either initial preparation or a returned repair can freeze its candidate,
the controller runs the same CPU `just lint`, `just test` and `just llama-check`
gates used by ordinary CI. These include Rust link checks and native graph
contract compilation/execution. They use the regenerated native tree, static
CPU libraries and one shared verification deadline. Every failure returns its
command and logs to the same named Goose session. These gates use offline
fixtures; they do not add a live-model inference battery.

Independent full CI can evaluate at most three candidates: the initial bundle,
then up to two repaired bundles. Both repair rounds reuse
`llama-upgrade-repair.yml`, restore the latest candidate and collect only the
preceding round's logs and evidence. Known runner/image failures, including a
missing NVML development header, stop source repair and record their reason in
`ci-failure.json`. Failures outside candidate build/test steps also stop repair.
The result controller selects exactly one successful full-CI candidate and its
matching artifact; no successful round, ambiguous success or an invalid source
identity prevents publication. Each repair job keeps the existing 11h30 coding,
12h verification and 23h40 outer budgets. Goose sessions are local to each JY
job; cross-job repair continues from the immutable bundle and CI diagnostics.
Failed-job log collection uses paginated `gh --jq` output supported by JY's
installed GitHub CLI. ANSI log output is enabled only when that CLI supports
the flag. Individual download failures are recorded in
`actions-log-collection.json`; available CI artifacts and logs still reach the
repair agent. Failure uploads include the original downloaded evidence even
when preparation has not started.

Every returned repair turn and final exit retains an explicitly unverified
source checkpoint outside the temporary checkout. It includes the outer diff,
untracked source files and native changes against the selected upstream,
including native commits not yet exported to patches. Missing native bases use
a full tracked-tree patch. Manifests record bases and heads; tracked patches and
untracked inputs each have a 256 MiB capture limit. Recovery errors are reported
without replacing the original outcome. Failure/cancellation uploads recovery
before verbose diagnostics. Successful local preparation also uploads its
unverified checkpoints so downstream CI failure does not discard recovery.
Hard runner loss can still prevent a final capture;
completed checkpoints remain available. These files are diagnostic recovery
inputs, never successful qualification evidence or publication authority.

Patch staging is rebuilt on every verification attempt. Preparation excludes
`.skippy-*` bookkeeping files from Git staging; repaired patch inputs touching
those files are rejected and returned to the session. Repair may change native
patch queues, generated bindings, API docs and the specific handwritten FFI
adapters `static_bindings.rs`, `dynamic.rs` and `llama_draft.rs`. These adapters
must follow upstream signature and C/C++ linkage changes for both static and
dynamic runtimes. Agent changes to policy, workflows,
fixtures, the selected pin, outer history or generated admission inputs fail.

The ABI identity covers consumed upstream C declarations as well as Skippy's
own API. Changes to structures (including by-value returns), callbacks and
function signatures require a distinct ABI version even when everything
compiles. Before the offline gates can freeze a candidate, the controller
compares the protected base's generated Skippy/llama/mtmd declarations with
the regenerated candidate. It conservatively requires an ABI bump for changed
declarations or constants, ignoring documentation, comments, whitespace and
the ABI version constants themselves. Private C++ changes still require
agent review; this comparison is not a full binary ABI analyzer.

Missing bumps fail verification with
`target/llama-regeneration/abi-compatibility.json`, retained with preparation
diagnostics and returned to the same repair session. The agent may update the
`ABI_VERSION_PATCH` literal in `crates/skippy-ffi/src/lib.rs`, the authoritative
native header through its ordered patch queue, and the FFI README. Other Rust
code in `lib.rs` remains protected, including when a frozen bundle is restored.
An existing bump is retained across repair turns. Bindings, API docs and recipe
identity are regenerated by the controller, and the existing build/tests check
native/Rust ABI agreement. A source-recipe hash alone does not protect callers
loading a runtime library with an incompatible ABI.

Run offline lifecycle regressions with `just ci-automation`. A live provider
rehearsal is explicit: set `SKIPPY_UPGRADE_REPAIR_COMMAND` to the installed Goose
argv and run `just upgrade-goose-rehearsal`. This checks two real agent turns,
session resumption, failure feedback and checkpoint capture; it does not qualify
a native upgrade or model.

The protected-main resolver selects the immutable upstream revision before any
native preparation. For a changed pin requiring validation, a separate hosted
publisher preflight checks the `SKIPPY_UPGRADE_APP_ID` Actions variable and
`SKIPPY_UPGRADE_APP_PRIVATE_KEY` Actions secret, then requests a repository-scoped
App token with Contents and Pull requests write permissions. Set the protected
`SKIPPY_UPGRADE_APP_BOT_ID` variable to the App bot account's numeric GitHub user ID
(not the App ID). The preflight checks that ID against the bot belonging to the
authenticated App's `app-slug` output. Missing settings,
an invalid key, a missing repository installation or insufficient App permissions
stop the run before Goose or native builds start. The preflight token is revoked
on job completion and is never passed to a build job. No-op runs and explicit
unchanged-pin force checks do not require publication credentials.

Configure those settings with an App installed on this repository before running
a changed-pin upgrade. Repository source cannot provision or recover its private
key. These settings are separate from JY's installed Goose/provider configuration.
Same-repository CI, inference admission and upgrade continuation verify the bot's
immutable account ID on the current PR. Bot admission is limited to upgrade
branches targeting main; collaborator admission and approved-fork controls remain
in place. Repository tokens do not need access to private `/apps/{slug}` metadata,
and no publisher credential is exposed to native jobs.
The final publisher requests a fresh scoped App token after full CI. Only the
preflight and publisher receive the private key; preparation, repair and CI do not.
The publisher verifies the immutable bundle's source and
requires its candidate SHA to match the one selected by the successful initial
or repaired full CI job before pushing and opening the PR. No staging refs,
upgrade-specific JY profiles or live-model receipts are needed.

## Bring-up evidence

Before requiring CI, execute a complete PR and main run and prove the summary
rejects a failed row. Then exercise a canary and a dispatched prerelease. Verify
all enabled bundles, private authenticated downloads, clean installation and
CPU/Metal/CUDA serving.
Exercise partial draft upload recovery and published-release overwrite refusal.
Keep source regeneration, bounded repair, full candidate CI and exact-commit PR
publication gates on scheduled llama upgrades. An already-current release must
finish at hosted resolution without entering those stages.

No hosted/hardware capacity or secret configuration is implied by these files.
