---
name: manage-ci
description: Maintain standalone Skippy CI, native hardware qualification, llama upgrades, and tagged releases.
---

# Skippy CI ownership

Read this file before inspecting or changing CI. This is the standalone Skippy
contract; no downstream product's workflow topology applies here.

- `.github/workflows/pr-checks.yml` owns the single intended required `PR checks`
  aggregate on the repository's selected Ubuntu runner. Protected-main code reads
  workflow/check/status results without executing candidate code or using lab
  credentials. Failures/cancellations fail it; pending or missing applicable work
  stays pending, as does a fork run GitHub holds for maintainer workflow approval; success/neutral/intentional skips pass except required inference
  qualification, whose plan, summary and complete protected PR roster must
  succeed in the latest run, using each job's latest execution (partial reruns
  may inherit successful jobs). Producer starts and
  completions re-evaluate reruns; latest exact-head results govern. Add new PR
  producer workflows to its event list. Activate the one-check branch rule only
  after the controller reaches main and its real aggregate is verified; preserve
  the previous two required checks until then, and retain all review protections.
  Acceptance criteria are also required: the live PR description must contain
  one `## Acceptance criteria` section with every task checked, including the
  standard tasks from the protected-main PR template. Missing, empty, duplicate,
  or incomplete sections fail. Comments and code examples are not evidence.
  Description edits re-evaluate the gate; re-read the live body before publishing
  success. This validates contributor declarations, not the truth of those
  declarations; retain CI and review requirements. Verified Dependabot
  dependency-update PRs (same-repository `dependabot/*` branch targeting `main`,
  authored by the Dependabot bot account ID `49699333`) are exempt because the
  bot cannot complete human contributor declarations.

- `.github/workflows/ci.yml` owns code checks and package builds. Declarative
  native paths trigger CI on automation, code, package or qualification inputs.
  Independent declarative PR filters select hosted offline automation, source
  checks, and Linux ARM64 CUDA 13 plus macOS ARM64 Metal package/device smoke.
  Qualification scripts and reporting do not select PR package builds. Reporting
  and offline check recipes belong in `ci/automation.just`; qualification controller
  and execution recipes belong in `ci/inference.just` and select the Spark ladder
  without package rebuilds. Include that file in qualification native cache identities.
  Root `Justfile` edits remain conservative build inputs. Test-support directories
  and named display modules avoid PR hardware; mixed production changes retain it.
  Keep shared Windows/build inputs conservative until platform validation replaces
  the coverage being removed. Main pushes retain conservative source
  checks. Inference, packaging and native main changes select both device
  smokes; native changes additionally select Graph Contracts and the Windows
  x64 CPU archive, so MSVC-only breaks fail on the merge push. Compare main
  changes since a verified successful ancestor main-push CI run so coalesced
  and failed pushes cannot hide untested inputs. If previous coverage cannot
  be verified, require both device smokes and Graph Contracts. The protected
  inference workflow starts without a native PR path filter and applies the
  protected YAML inference route to a complete, paginated PR diff before admission.
  Missing file coverage, API failures and changed PR identities fail closed.
  Only an explicit successful unrelated route can avoid the seven Spark configurations. Matching PRs automatically run
  qualification on each head without a label. Skipped admission or matrix jobs
  cannot satisfy qualification or `PR checks`; nightly and releases stay automatic. Main pushes
  do not start the Spark ladder. `PR checks` reads protected trigger paths and the same complete-diff inference
  route to determine which runs it expects. Hosted offline
  automation gates Quality canary and package jobs; Quality canary gates package
  jobs whenever source checks apply. Full CI
  runs Graph Contracts in parallel with sixteen package jobs.
  Each CPU job supplies a shared platform CLI to its backend jobs. Routine CI
  uses two device jobs and checks the three remaining CUDA archives on hosted
  compiler-image runners.
  Tagged releases add device smoke on those exact archives, including x64 CUDA 13.
  Windows ARM64 CPU is package-only in full CI and releases. Windows x64 CPU
  retains archive verification. Full CI additionally requires
  two native Windows VM smoke jobs: CUDA 12 and 13 share one guest; ROCm has one.
  Nightly, release and llama-upgrade callers reuse them. GPU manifest rows
  require source/archive-bound inference receipts. Short PR CI skips these jobs.
  Linux x64 ROCm builds and smokes on the native JY ROCm pool using
  the digest-pinned compiler container and the CPU job's verified CLI. Its
  inference evidence is embedded in the tested product; no separate smoke
  job or duplicate CLI build is needed. Restore candidate source before HIP
  preflight, retain BLAS device kernels, normalize cached numeric owners, and
  restore native workspace ownership after cache post hooks. The short plan
  validates the whole manifest and excludes the eight `full_only` packages
  independently of their smoke evidence policy. Vulkan Linux x64 and Windows x64 packages use pinned Vulkan SDK tooling.
  Full CI tests the exact Linux Vulkan archive on both existing x64 NVIDIA CUDA 13
  and AMD ROCm pools; both source- and archive-bound vendor receipts are required
  for release verification. NVIDIA uses the pool's existing GPU Actions container
  directly (no Docker socket), with `libegl1` for headless driver initialization.
  AMD uses the compiler job container with `/dev/dri` and RADV.
  Windows Vulkan retains archive-only evidence.
  The package jobs verify their toolchains.
  The lightweight CI gate checks the validated matrix and requires all applicable results.
- `.github/workflows/fork-native.yml` handles approved fork CI completion using
  protected code and the same CI/inference reusable workflows. The PR aggregate
  requires its actual admission/CI/inference jobs, not a fork-controlled job name.
  Its run title is the candidate SHA; GitHub records main in `workflow_run` run
  metadata. Keep aggregate wake routing and concurrency bound to that title.
- `.github/workflows/deny.yml` runs `just deny` against the RustSec advisory
  database (policy in `deny.toml`) for both the main and `skippy-api-rs`
  workspaces on pushes to main, on PRs that touch a manifest, a lockfile or
  `deny.toml`, and daily for newly published advisories. It builds cargo-deny on
  a GitHub-hosted runner instead of using a third-party action, and it is not a
  `PR checks` producer.
- `.github/workflows/docs.yml` directly validates `docs-site/**` changes on PRs
  and deploys to beta on protected-main pushes. The protected PR aggregate
  expects this workflow when docs paths match. Tagged release validation calls
  the same workflow to produce the production docs artifact.
- `.github/workflows/ci-images.yml` builds and qualifies the CPU, CUDA and ROCm
  compiler images without publication credentials. Protected-main publication
  pushes the exact tested image. The package jobs use the matching x86_64 or
  ARM64 CUDA image. Bootstrap image publication before changing consumers, and
  require actual device results for GPU qualification.
- `.github/workflows/release.yml` runs daily and on dispatch from protected main
  (a daily run takes the next patch version and skips an already released main), stages the
  version-only candidate, and calls the shared validation implementations on
  its exact SHA. Verification prepares release assets once; publication verifies
  their hashes against the candidate receipt without unpacking them again.
  Only the publisher can promote the verified commit and create its tag together.
  It cannot move an existing tag or publish an incomplete
  artifact matrix. Canary runs leave main, tags, and publication untouched.
  Stable publications draft with GitHub-generated notes from the newest stable
  base, and the release_notes job regroups them into Keep a Changelog sections
  without ever changing the referenced pull-request set; see
  `.agents/skills/release-notes/SKILL.md`.
- `.github/workflows/llama-upgrade.yml` keeps control on protected main, prepares
  an immutable candidate and runs existing full CI. It runs nightly at 20:17
  Australia/Sydney (including daylight saving) and on manual dispatch. Resolve
  the latest published release first; an unchanged immutable pin stops in the
  read-only hosted resolver before PR queries, publisher authentication or native
  work. If one same-repository automation upgrade PR is open, snapshot its
  branch, head and pin and admit its collaborator or configured publisher App
  author. Carry its allowlisted repairs onto current protected main with a
  three-way merge, select the latest upstream pin and return conflicts to the
  bounded repair session. Preserve the previous commits in the unverified
  preparation recovery bundle. Freeze a direct-child candidate and run fresh
  full CI even when the open PR already selects that upstream release. Publish
  the exact successful candidate to the same branch using an explicit lease on
  the observed old head, and refresh that PR's title and description. A changed
  or closed PR requires fresh resolution; never overwrite concurrent repairs.
  Multiple open upgrade PRs fail for reconciliation. If the previous PR was
  merged or closed, a newer upstream release creates a new PR.
  Only explicit manual `force_check=true` validates an unchanged pin and
  never publishes it. Graph contracts and
  small synthetic execution tests remain the architectural regression gate.
  There is no additional live-model CPU, CUDA or Spark upgrade battery.
  Registered synthetic cases must match their metadata and test modes. Uncovered
  architectures/builders, including new and changed ones, are informational and
  stay visible in the graph coverage report. Coverage gaps alone never fail an
  upgrade; existing contract regressions and actual integration failures do.
  Candidate preparation and repair run directly on the native JY Linux runner
  (`jy-rnr_vfnz8k5p4yrh334`, `jy-linux-docker`) with its installed Goose and
  provider authentication; do not move them into a hosted CPU container or
  onto Depot. The pool must use the Fleet-managed Linux container, whose
  baseline supplies Goose, GitHub CLI and LLVM/Clang 22. Use its standard
  Linux container labels; Fleet containers do not inherit custom pool labels.
  Both Linux x64 and ARM64 can prepare CPU candidates. Use the supplied GitHub
  CLI rather than installing a replacement in the workflow.
  Preparation and both repair rounds select JY provider `llama-upgrade`
  (`GOOSE_PROVIDER=custom_llama-upgrade`) and model `z-ai/glm-5.3` with high
  reasoning effort through its job-scoped OpenAI-compatible profile.
  The workflow defaults to noninteractive Goose and preflights its
  native tools. Build, generation and repair subprocesses inherit the job
  environment, including JY model configuration and compiler-cache access.
  Scope credentials in the workflow jobs; do not filter environment variable
  names or maintain per-tool credential exceptions in subprocess helpers.
  Match Mesh's upgrade budgets: 41,400 seconds (11h30) for the repair child
  and 1,430 minutes (23h50) for both preparation and repair jobs. The job
  deadline includes preparation and candidate export; full CI runs separately.
  Seed the protected current patch queue before replaying a new
  upstream revision so cold repositories have intermediate merge-base blobs.
  Use one named Goose session with verification feedback and a shared 11h30
  coding deadline. Each returned turn gets up to 12h verification, with a 23h40
  outer preparation deadline. Rebuild patch staging every turn, exclude native
  preparation stamps from Git staging and reject them in repaired patches.
  Checkpoint outer/native source before verification and on final exit, including
  committed native changes against upstream. Upload unverified recovery on
  failure/cancellation before verbose logs; never admit it as CI evidence.
  A repaired candidate receives fresh full CI.
  Re-export the applied core/model queue against the selected upstream before
  generating compiler-owned shards. Before freezing, replay the complete queue
  in a fresh repository fetched from upstream's reachable history only, without
  local clone objects or alternates, and require the identical prepared native
  SHA. Retain cold-replay evidence and failures with preparation diagnostics.
  Patch application failures in `Run just llama-prepare` are candidate failures
  and return to bounded source repair; recognized network/disk/runner failures
  still stop source repair.
  Every local verification pass must run the existing CPU `just lint`,
  `just test` and `just llama-check` gates against the same prepared native
  tree before freezing a candidate. Source failures return to the same Goose
  session while its budget remains. Full platform CI admits at most three
  candidate rounds; each repair restores the latest bundle and receives only
  that round's failure evidence. Recognized runner/image failures stop source
  repair with diagnostics. Retain unverified checkpoints on successful local
  preparation too, because subsequent independent CI can still fail. The
  shared repair job lives in `.github/workflows/llama-upgrade-repair.yml`.
  Log collection must support the installed JY GitHub CLI, record partial
  download failures and pass available CI evidence to repair. Preserve that
  evidence on failure even before preparation starts. Repair may update the
  exact handwritten FFI adapters static_bindings.rs, dynamic.rs and
  llama_draft.rs for upstream signature/linkage changes. Assess consumed
  upstream C layouts, by-value returns, callbacks and signatures as well as
  Skippy-owned exports. Changed generated FFI declarations require a distinct
  ABI identity before freezing, even when compilation passes. Verification
  compares the protected base's generated declarations with the regenerated
  candidate, ignoring docs/comments/spacing and the ABI constants themselves;
  its conservative guard reports changed files in abi-compatibility.json and
  returns missing bumps to the same repair session. It is not a complete
  binary ABI analysis; retain the native/Rust checks and review handwritten
  adapters too. The agent may change only the ABI_VERSION_PATCH literal in
  crates/skippy-ffi/src/lib.rs, alongside the native version header in the
  ordered queue and crates/skippy-ffi/README.md. Other edits to lib.rs are
  rejected for dirty repairs and frozen bundles. Keep an existing candidate's
  bump across repair turns; don't increment it on every turn. Recipe identity
  is not a substitute for runtime ABI checking. Other Rust sources and
  qualification policy stay outside the update allowlist.
  Resolve the immutable upstream revision in a read-only hosted job. Before
  changed-pin candidate preparation, a separate hosted preflight checks publisher
  settings and authenticates the repository-scoped App with Contents and Pull
  requests write permissions. Revoke that preflight token without passing it to
  builds; the final publisher requests a fresh token after full CI. Only these
  two jobs receive the App key. No-op and explicit unchanged-pin checks do not
  require publication credentials. The publisher can publish only the exact
  candidate selected by successful full CI. The four established inference
  models retain their separate PR/manual/nightly/release workflow.
- `ci/targets.json` owns five host definitions and sixteen runtime definitions.
  `ci/windows-gpu-smoke.md` documents the public Windows VM recipe, host profiles
  and native restoration contract. Missing AMD unload/task receipts or failed
  native restoration retain quarantine. Keep the temporary rehearsal workflow
  out of the merge tree and retire its historical entry and dispatch allowlists.
  `enabled_hosts` selects the active CI and release roster. Require the evidence
  declared for every release asset. Call out pending inference qualification
  for archive-only targets in the release notes.
  Keep CLI builds backend-neutral and build each host once. Package by copying
  exact verified producer outputs; keep same-job runtime producers as directories
  with file receipts, and archive only cross-job CLI inputs and final products.
  Consumers must not rebuild missing inputs.
- Keep workflow path routing declarative in YAML. Keep Just recipes and platform adapters thin. Use
  shell for orchestration and focused Python modules for structured build and
  qualification work under `scripts/`. PR lab-result comments use the focused Bash/gh/jq report
  script without Rust setup. Prefer shell for small CI checks, with Python as
  a fallback when structured parsing needs it.
- All builds use Just. Run Cargo serially within one checkout. Include both
  Rust workspaces, full crate tests, FFI contracts, and native API contracts.
- Ordinary tests are offline. Model admission is explicit and digest-bound.
  GPU qualification requires a real matching device; missing fixtures, devices,
  capacity, or evidence fail or queue, never become passing skips.
  Split qualification must bind readiness and acknowledged completion to its
  own JY formation/source/model/profile/role/attempt identities. Require both
  members' receipts and overlapping successful execution on the distinct
  reserved nodes; a listening port or a leader-only pass is insufficient.
- Split admission is established by actual native stage plans, tensor closures,
  activation frontiers, artifact identities and backend compatibility. Qualification
  records exact tested configurations. There is no architecture certification
  allowlist or experimental bypass. PR, nightly, release and upgrade use the same
  native admission requirements.
- Trusted same-repository PRs from repository collaborators may run as native
  JY jobs on persistent dedicated lab hardware, including DGX Sparks. Admission
  must verify the source repository and contributor's collaborator status using
  GitHub; a branch name or same-repository check alone is not a trust decision.
  The configured upgrade publisher App is also admitted on same-repository
  upgrade branches targeting main by its immutable bot account ID. Protected
  publisher preflight binds that configured ID to the authenticated App; native
  jobs receive no App credential. Dependabot dependency-update PRs are admitted
  on same-repository `dependabot/*` branches targeting main by Dependabot's
  immutable bot account ID `49699333`. Other bots are not admitted by branch
  name.
  Dispatch and admission policy run from protected code, never from PR source.
  Fork PRs enter native execution only through `fork-native.yml`, after the
  expected fork `pull_request` CI run succeeds under the repository's required
  `all_external_contributors` workflow-approval policy. Maintainers must review
  the complete candidate, including workflow/build changes, before approving:
  approval admits it to the same native trust boundary as a trusted branch.
  The protected controller checks producer path, repository, event, attempt,
  source and live PR identity, and repeats selected CI rather than trusting fork
  artifacts or test claims. Unapproved code remains on the isolated route.
  The fork's own `pull_request` run selects no automation, source or package
  checks: it is only the approval gate, and the controller runs each selected
  check once. A fork lint or test failure therefore appears after approval.
  Checkouts of the candidate in `ci.yml` set `allow-unsafe-pr-checkout` only
  when that controller supplied the PR; `actions/checkout` refuses fork code in
  a `workflow_run` workflow without it.
  Fork jobs receive no native lab dispatch or publication credentials.
- Trusted native PR jobs may use the standard JY account and its existing host
  permissions. Do not pass publication credentials or other jobs' secrets. Use a
  fresh source-pinned workspace, read-only admitted model inputs, exclusive JY
  machine reservations, bounded leases and process-tree/workspace cleanup on
  completion, failure and cancellation. JY's `unconfined` capability alone is
  not a rejection. No separate job-account migration is required.
  Cleanup failure quarantines the allocation until reconciled.
- Runner groups and dispatch credentials are repository-scoped. The Actions
  runner only orchestrates inference qualification; native JY jobs receive
  explicit model-sized resource budgets rather than the 6 GiB Actions-container
  limit. Split runs reserve both machines atomically. Publisher credentials
  remain separate from all build and inference jobs.
- Pin third-party actions by full commit SHA. Default permissions are read-only.
  Only release controller jobs may write the candidate refs. Release promotion
  and upgrade publication each use a scoped App credential. Do not expose
  publisher secrets to builds.
- Scheduled and manually dispatched nightly runs of the protected inference
  workflow use the same full matrix, collect public measurements and publish
  the public report. Publication is required for their final success; the
  trigger type must not disable it. PR and release profiles keep their own
  qualification contracts.
- Hugging Face and Actions share the measured inference-health report: changes
  over time, current values, complete standalone/split chart coverage and 1%
  tolerance. Reporting/admission-only edits must not reset unrelated benchmark
  histories. Recipe changes start new series; audited historical equivalence
  is explicit and configuration/workload-bound. Never fill missing data or
  describe an unmeasured workload as a performance regression.
- Each qualification leg records `outcome.json` as `passed`, `failed` (the
  candidate's verdict) or `infrastructure` (the lab stopped it unjudged: JY
  5xx/overload, sign-in, placement, blocked or unclaimed jobs, interruption).
  Retry sign-in and idempotent POSTs (keyed launches resent unchanged, cancels),
  honour `Retry-After`, and keep polling running jobs through outages. Only
  `failed` reports a regression. `inference-retry.yml` re-runs runs whose every
  non-passing leg is `infrastructure` (three attempts, 5/15 minute backoff,
  skipped when superseded); the status stays `pending` meanwhile. Outages never
  pass qualification.
- Native execution waits (five minutes) for free unified memory and an idle
  GPU before loading. A host that never becomes ready, or CUDA init running
  out of memory before any model allocation, exits 75 and is `infrastructure`.
- Native inference logs must stream into the Actions qualification step for every
  standalone/split attempt and be retained with its evidence, including failures.
  Treat candidate log text as data, never Actions commands. Report capture gaps
  without replacing the qualification verdict. User-facing reports link to
  Actions logs and saved artifacts, not an external lab console.
- `.github/workflows/inference-performance-nightly.yml` runs nightly and on
  dispatch from protected main. It calls `inference-performance.yml` once per
  lane of `ci/inference-performance-nightly.json`: one model on one pinned
  node, each node in one lane. Every lane measures the run's own head against
  the head of the last successful nightly, with llama.cpp's server at each
  commit's pin. The first night and a `rebaseline` dispatch measure main
  against itself; a night on an unmoved main measures nothing and passes. A
  failed night leaves the baseline at the last commit that passed. Its report
  job holds no credentials: it checks each job's evidence against its plan
  and compares the commits cell by cell at the 1% tolerance. The night
  fails for an unfinished lane, evidence that did not hold, or a Skippy
  regression whose rounds do not overlap the baseline's; a regression
  llama.cpp's own server shares after a pin move is reported as llama.cpp's.
  Never report an unmeasured cell as a regression. Its record job alone holds
  the MLflow tracking credentials, in the `inference-records` environment, and
  runs no candidate or measured code. Recording is required for the night's
  success. This repository's logs are public: never print the tracking
  server, the experiment or a run's address.
- The protected inference results-comment job alone receives pull-requests write
  permission for PR comments, plus read-only contents/actions. It receives no
  native dispatch credential and never executes candidate code.
- Cache keys bind source recipe, lockfile, toolchain, platform, and backend.
  Caches are accelerators, not artifact correctness or qualification evidence.
  Restore Cargo and compiler caches on native runners as well as hosted runners;
  image-provided tooling does not make fresh containers retain compiler outputs.
- Cancel in-progress validation only for superseded PRs. Main-push runs of
  `ci.yml` share one running slot and one pending slot. Newer pushes replace
  the pending run while the active run finishes. Release and upgrade concurrency
  must retain evidence and never cancel another release or an independent CI run.
- The code workflow's `CI` summary rejects failed, cancelled, or missing selected jobs;
  `PR checks` additionally covers the separate inference and image workflows.
  Upload diagnostic evidence on failure before cleanup.
- Runtime metadata includes the source SHA, llama pin, patch digest, ABI,
  architecture, backend, toolkit and file hashes. Signing, if configured, runs
  before final hashes. Preserve licenses and CUDA redistribution notices.

Before editing, inspect the affected workflows, Just commands, Rust owners,
target matrix and `ci/README.md`. Validate syntax, matrix consistency, relevant
Rust tests and the actual Just commands. Report unexecuted hardware checks and
unverified external runner/repository configuration explicitly. Never describe
workflow syntax validation as a successful build or hardware qualification.
