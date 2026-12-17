# Skippy contributor instructions

This private repository owns Skippy. Rust packages live under `crates/`;
the separate Rust facade workspace lives under `skippy-api-rs/`, and the C++
facade lives under `skippy_api/`.

Use Just for all builds. Prefer shell for CI orchestration and simple checks;
use Python for structured manifest parsing, artifact verification, and
qualification. Keep each command in a focused script under `scripts/`.
Honor supplied native source and dependency inputs without downloading replacements.

Run Cargo commands serially in each checkout. For changed Rust crates run
formatting, focused check, warning-denying all-target Clippy, and full tests
including integration and documentation tests. Never claim a build/test passed
until it exits successfully. Never silence new warnings without a documented
reason. Do not introduce generic utility modules or functions above configured
Clippy limits. Extract separable responsibilities from oversized files.

Comments and test names describe what the code is, not how it came to be.
Keep reviewer handles, review rounds, pointers to planning or review documents
that are not in the repository, and accounts of what a fixed bug "used to" do
out of source; that history belongs in the PR description. State the reason in
the comment itself, and link an issue only when a reader needs what it contains,
such as a contract or a recorded measurement. Name the repository unless it
is this one, as `Mesh-LLM/mesh-llm#2112` does. A comment should still make
sense in a fresh checkout a year from now, with no access to the PR or its
discussion.

Keep `llama_cpp/upstream.txt` and the ordered core, model-support, and generated
patch queues authoritative. ABI declarations, Rust bindings/version constants,
generated documentation, and native source-recipe identities must remain consistent.
Model-specific behavior belongs in model builders, not family-name branches in
shared stage machinery. Keep stage parity, state handoff, and graph contracts.

Read `.agents/skills/strong-types/SKILL.md` before giving a value in `crates/`
a type in place of a sentinel or a bare count. `skippy_api/AGENTS.md` and
`skippy_api/TYPE-RULES.md` hold the same rules for the C++ facade and the bridge.

Read `.agents/skills/skippy-scheduler/SKILL.md` before changing step scheduling,
load-time resource planning, or cache eviction/persistence policies.

Read `.agents/skills/manage-ci/SKILL.md` before CI work. PR and main use the same
CI implementation; tagged releases reuse it. Builds have no publication secrets.
Trusted same-repository PRs may use standard native JY jobs on persistent
hardware, with fresh source-pinned workspaces and no publication credentials.
The standard JY job account is accepted; no separate account migration is required.
Fork PRs may enter native execution after maintainer workflow approval through
the protected approved-fork controller; other untrusted work remains isolated.
See the CI skill for admission and cleanup requirements.

Write commit subjects in Conventional Commits v1.0.0
(`fix(serving): clamp prefill chunks to the admitted batch`). The repository
squash-merges, so the pull request title becomes the release entry and its
type decides the release-notes section; the `Check commit convention` CI job
enforces the title. Add a `Release-Notes: <Section>` trailer in the PR body
when the type cannot express the section, or `BREAKING CHANGE: <what>` for a
breaking change. `just check-commits` validates a range before you push. Run
`just hooks-install` once per clone so commits are
checked locally before CI sees them; see
`.agents/skills/release-notes/SKILL.md`.

Default tests are offline and use isolated temporary state. Model and hardware
qualification is explicit and cannot pass through missing-fixture/device skips.
Keep all third-party licenses and preserve wire/hash compatibility deliberately.
Never commit credentials. The extraction plan and progress ledger are under
`docs/design/`.

Read `.agents/skills/trace-history/SKILL.md` before proposing or building an
inference performance fix. It says how to find earlier runs' traces, turn them
into a step cost model with `scripts/trace-compare.py`, and write down a
predicted gain before the comparison job measures it.

For opt-in inference performance investigations, use the pinned InferenceKit
wrapper in `scripts/inferencekit.sh` and follow the public contributing guide
at `docs-site/content/contributing/index.mdx`. Record the exact workload,
hardware, model, baseline, quality evidence, and result before making a
performance claim. InferenceKit experiments do not replace Skippy's model and
hardware qualification.

Read `.agents/skills/gpu-counters/SKILL.md` before explaining a CUDA kernel's
time with Nsight Compute. The lab machines need root for the counters, and the
profiled program runs under that root as well, so profile only a build the
repository already admits to native jobs. A default profile describes a
cold-cache kernel.

## Pull requests

Use `.github/PULL_REQUEST_TEMPLATE.md` for PR descriptions, including when
creating a PR through an agent or CLI. Replace prompts with evidence from the
final diff; do not submit an empty template or only a list of changed files.
Keep descriptions current when the scope changes.
The required `PR checks` gate rejects missing or incomplete acceptance criteria;
verified Dependabot dependency-update PRs are exempt because the bot cannot
complete human contributor declarations.
Retain the template's standard criteria and check them only when satisfied;
additional criteria in that section must also be complete. Editing the PR
description re-evaluates the gate. Checkboxes do not replace CI or review.

- Give the PR a clear title describing the resulting capability or fix. Lead
  the description with the original problem and what users or maintainers can
  now do. For internal changes, explain the operational benefit.
- Include diagnostics or reproduction evidence and explain how the change
  addresses the cause. Link related issues, PRs, or failing runs when available;
  an issue is not required.
- For CLI changes, include example commands and representative output. Label
  illustrative output as such. For API changes, show the affected usage.
- Describe material architecture changes separately from the opening summary.
  Explain ABI, API, wire/hash, model/runtime, or artifact compatibility and any
  required migration when those contracts change.
- For GitHub Actions workflow changes, include before-and-after Mermaid diagrams
  for each affected workflow in the PR description. Compare the target branch
  with the final proposed change, and show triggers, job dependencies, artifact
  handoffs, and qualification or publication gates that change. Include shared
  composite action diagrams when their execution flow changes.
- Record the exact validation commands, relevant configuration/features, and
  observed results. Distinguish completed checks from failed, pending, or
  unrun checks, and give the reason for gaps. Keep validation separate from the
  problem and fix.
- Performance claims need a baseline and changed result, workload, model,
  hardware/backend, and evidence. Label estimates explicitly. State whether
  model or hardware qualification ran when relevant; offline tests or skipped
  fixtures/devices do not establish qualification.
- Keep the description proportionate to the change. Omit optional sections
  that do not apply; include screenshots for visual changes when relevant.
