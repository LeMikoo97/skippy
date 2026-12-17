# Contributing to Skippy

Install Rust, Just, CMake, Ninja, and the native toolchain for the
backend you are building. Repository commands run from the root:

```console
just build
just test
just lint
```

Use `just build cpu` for a portable CPU runtime. macOS defaults to Metal;
Linux and Windows default to CPU unless a backend is supplied. CUDA builds
require the matching pinned toolkit and architecture list.

On Windows, `just build cpu` defaults to the machine's architecture. To build
the Windows ARM64 CPU runtime and CLI from x64, run
`scripts/build-windows.ps1 -Backend cpu -TargetArch arm64`. Install the Rust
`aarch64-pc-windows-msvc` target and the Visual Studio ARM64 MSVC and LLVM
Clang components. The Windows build places its runtime beside the executable
in Cargo's `<target-dir>/<triple>/<profile>` directory. Full CI and tagged
releases package Windows ARM64 CPU builds and verify the archive inputs.

Default tests are offline. Model-backed and accelerator qualification use
explicit certification commands and immutable fixtures. Do not make default
tests depend on a network, writable home directory, or undeclared system tools.

## Commit messages

Commit subjects follow [Conventional Commits
v1.0.0](https://www.conventionalcommits.org/en/v1.0.0/):

```
<type>(<optional scope>)<optional !>: <description>
```

Install the hook that enforces it:

```console
just hooks-install          # sets core.hooksPath to scripts/hooks
just check-commits          # validates origin/main..HEAD
```

Git cannot activate a committed hook on clone — that would make `git clone` of
any repository arbitrary code execution — so the hook needs one local opt-in.
`just build` enables it for you on the first local development build, on every
platform, unless you have already pointed `core.hooksPath` somewhere yourself.
CI enforces the same rules regardless, so a clone that never builds is still
covered.

Valid types are `feat`, `fix`, `perf`, `security`, `revert`, `refactor`,
`style`, `test`, `build`, `deps`, `ci`, `chore`, and `docs`. This is not
bookkeeping: the release-notes job classifies each release entry from these
subjects, so the type decides which section a change appears under. `feat`
lands in Added, `fix` in Fixed, `perf` in Changed, `security` in Security, and
the tooling types collapse into a folded Internal section. A subject that is
not conventional cannot be classified and lands in "Other changes".

Two overrides exist. `BREAKING CHANGE: <what>` in the body (or `!` after the
type) moves the entry to Changed, whatever its type. `Release-Notes: <Section>`
in the body wins outright — reach for it when the type cannot express the
change, above all for a fix that closes a security exposure and belongs in
Security rather than Fixed.

Because the repository squash-merges, the PR title becomes the commit subject
on `main`. Give the PR the conventional title, not just the branch commits.

The hook is opt-in per clone, so CI is what actually enforces this: the
`Check commit convention` job rejects a pull request whose title is not
conventional. Branch commit subjects are not judged in CI — messy
work-in-progress subjects are fine, since only the title survives the squash.

See [`.agents/skills/release-notes/SKILL.md`](.agents/skills/release-notes/SKILL.md)
for how the release notes are regrouped and the judgement calls the agent
review pass makes.

The production Cargo workspace is rooted here. `skippy-api-rs/` is a separate
facade workspace and must be checked independently. Native source is prepared
from `llama_cpp/upstream.txt` plus the ordered patch queues under
`llama_cpp/patches/`.

Follow [AGENTS.md](AGENTS.md) and the relevant component README before changing
native ABI, release, or CI behavior.
