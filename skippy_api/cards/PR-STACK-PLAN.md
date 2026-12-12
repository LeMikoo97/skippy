# PR STACK PLAN — `feat/skippy-api-r1-r2` (`origin/main..HEAD`)

*Prepared against `origin/main` (`299e68ca`, merge-base `33618ce6`)..`HEAD` (`56aa93e9`, 83 commits including Wave R5-2) following [`pull-requests`](../../.agents/skills/pull-requests/SKILL.md): one end-to-end capability per PR, zero horizontal layer splits, short stacks (`<= 3` PRs deep per merge wave onto `main`), and explicit **Tested** / **Not tested** / **Left out** sections.*

> **Unmerged branch note:** `origin/main` has advanced `41` commits (`33618ce6..299e68ca`) since `feat/skippy-api-r1-r2` branched (notably `#359` Clef lane hold, `#409` Inkling 2 loop builders, `#352` ONNX/ANE serving, `#363` System One BigHead, `#386`/`#387`/`#388` PR #34 KV-slice/tiering, `#397` `cargo-deny`, and `#400` patch `0088`). Each wave must rebase onto updated `origin/main` as bottom PRs merge.
>
> **LOC note:** Approximate non-generated LOC below separates `code` (`skippy_api/`, `skippy-api-rs/`, `crates/`, `scripts/`, `Justfile`, excluding `.md`) from `llama_cpp/patches/` diff churn (`patch`) and `docs` (`.md`), while excluding `Cargo.lock`, `crates/skippy-ffi/src/bindings/`, `native-recipe.json`, `llama_cpp/patches/generated/`, and lockfiles. Where an end-to-end cutover (`skippy_api` + `skippy-api-rs` + `skippy-runtime` + `llama_cpp/patches` retirement) exceeds ~1,000 lines, it is kept together rather than split horizontally across layers, because a C++-only or `cxx`-only slice does nothing until the cutover lands.

---

## 1. Bottom-Line Stack Overview

Organised into **8 short merge waves** (max stack depth **3** onto `main`):

| Wave | PR | Branch Name | Base Branch | Capability Title | Approx. Non-Gen LOC (`code` / `patch` / `docs`) | Commit Range | CI / Publish-Order Status |
|---|---|---|---|---|---|---|---|
| **W1** | **PR 1** | `feat/skippy-api-gates-raii` | `main` | Restore `skippy_api` verify/tidy/ASan/A/B gates and wrap staged native handles in RAII | `1,396` / `0` / `52` | `c7b1350c..236c98bc` (`1–5`) | **Green** (`skippy-runtime` unchanged) |
| **W1** | **PR 2** | `feat/skippy-api-logit-argmax-perf` | `feat/skippy-api-gates-raii` | Add L1-tiled `logit_math`, vectorised `ArgmaxPlan`, and `causal_readout` baseline | `2,232` / `0` / `23` | `cfc17f6d..2891a9ed` (`6–9`) | **Green** (stacked on PR 1) |
| **W1** | **PR 3** | `feat/skippy-api-r1-single-closure` | `feat/skippy-api-logit-argmax-perf` | Add single-closure static seam, `dynamic-loader`, and host expert/rollback/causal readout (Wave R1) | `2,518` / `0` / `559` *(+`ci-crates` fix)* | `cb964929..6aaaf93d`, `f5b2e475` (`10–12, 14`) | **BLOCKED until §2 `ci-crates.py` fix lands** (first PR adding `skippy` to `skippy-runtime/Cargo.toml`) |
| **W2** | **PR 4** | `feat/skippy-api-r2-whisper-asr` | `main` *(post-W1)* | Cut Whisper ASR and miniaudio decoder over to `skippy_api` (`skippy_asr_*` `158 -> 147`) | `2,452` / `948` / `175` | `6b044dbc`, `4cd188ca` (`13, 15`) | **Green** (with §2 in `main`) |
| **W2** | **PR 5** | `feat/skippy-api-r3-clef-ngram-devices` | `feat/skippy-api-r2-whisper-asr` | Add OS platform seam, Clef planner, zero-copy N-gram cache, token logprobs, `TaskPool`, and devices (`147 -> 134`) | `5,727` / `1,860` / `893` | `c954244a..9506e17d` (`16–22`) | **Green** |
| **W2** | **PR 6** | `feat/skippy-api-r4-1-laya-package-vocab` | `feat/skippy-api-r3-clef-ngram-devices` | Cut Laya budget/pass packer, borrowed-model vocab tokenisation, and GGUF package writers over (`134 -> 118`) | `5,312` / `2,493` / `383` | `f2674408..9ebe7e0e` (`23–27`) | **Green** |
| **W3** | **PR 7** | `feat/skippy-api-r4-2-signals-system-one` | `main` *(post-W2)* | Cut generation signals, System One scoring, and sampling policy equivalence over (`118 -> 113`) | `4,084` / `891` / `259` | `59ffac52..cd07c406` (`28–32`) | **Green** |
| **W3** | **PR 8** | `feat/skippy-api-r4-3ab-workloads-stage-plan` | `feat/skippy-api-r4-2-signals-system-one` | Cut borrowed-context workloads, `StagePlanner`, and `SessionState` foundation over (`113 -> 103`) | `3,953` / `703` / `256` | `03884450..3a5e1bae` (`33–38`) | **Green** |
| **W3** | **PR 9** | `feat/skippy-api-r4-5-tracing-receipts` | `feat/skippy-api-r4-3ab-workloads-stage-plan` | Cut backend tracing, context logprobs, `batch_size`, and receipt recorder/replay over (`103 -> 86`) | `17,043` / `4,470` / `541` | `e163bf53..2cd0e76a` (`39–48`) | **Green** *(optional split: `9a` R4-5A + `9b` R4-5B)* |
| **W4** | **PR 10** | `feat/skippy-api-r4-3c1-stage-plan-events` | `main` *(post-W3)* | Cut `stage_plan` and lock-free `runtime_events` bus over (`86 -> 68`) | `16,159` / `3,377` / `424` | `3a8f8223..84840b70` (`49–56`) | **Green** |
| **W4** | **PR 11** | `feat/skippy-api-r4-4-kv-resident-prefix` | `feat/skippy-api-r4-3c1-stage-plan-events` | Cut KV-page/state export-import and resident prefix cache / checkpoint import over (`68 -> 46`) | `11,206` / `16,233` / `467` | `1194a85b..3acc044a` (`57–60`) | **Green** |
| **W4** | **PR 12** | `feat/skippy-api-r4-exec-verify-sampling` | `feat/skippy-api-r4-4-kv-resident-prefix` | Cut `ChatSampler`, `stage_execution`, `VerifyCheckpointPool`, and native MTP over (`46 -> 26`) | `28,243` / `16,868` / `968` | `5f1e0dad..05275ec8` (`61–68`) | **Green** |
| **W5** | **PR 13** | `refactor/skippy-api-r4-retire-final-abi` | `main` *(post-W4)* | Retire final `26` `skippy_*` bindings (`26 -> 0`) and `include/skippy/*` headers | `9,014` / `13,787` / `1,449` | `6ed2dd01` (`69`) | **Green** |
| **W5** | **PR 14** | `refactor/llama-relocate-skippy-internals` | `refactor/skippy-api-r4-retire-final-abi` | Relocate `src/skippy/*` internals and fold `R5-0`/`R5-1` test-only patches (`94 -> 87`) | `393` / `7,824` / `169` | `59589a53` (`70`) | **Green** |
| **W5** | **PR 15** | `fix/skippy-api-r4-review-guards` | `refactor/llama-relocate-skippy-internals` | Restore `ModelOpenEventQueue`, Inkling MTP capture, atomic verify rollback, and ABI fingerprint | `3,311` / `30` / `59` | `867f47d8` (`71`) | **Green** |
| **W6** | **PR 16** | `refactor/build-externalise-whisper` | `main` *(post-W5)* | Externalise `whisper.cpp` out-of-tree onto `ggml` (`R5-2`, `ms/0008` deleted, `87 -> 86`) | `~235` / `98` / `45` | `d31a0516` (`72`) + `c6d0be2c` (`I-1`) | **Green** |
| **W6** | **PR 17** | `refactor/skippy-api-externalise-laya` | `refactor/build-externalise-whisper` | Extract `laya` to `ggml`-direct `skippy_laya` and pure-C POD `laya_c.h` (`R5-3a`, `A3`) | `~1,800` / `2,407` / `8` | `9853d65a` (`73`) + `c6d0be2c` (`I-2`, `I-7`) | **Green** |
| **W6** | **PR 18** | `feat/skippy-api-track1-abi-tidy` | `refactor/skippy-api-externalise-laya` | Close Track 1 ABI/type/`QuiescedContext` guards and promote `WarningsAsErrors: '*'` | `~3,850` / `86` / `22` | `0981c753..f9a509e1` (`74–75`) + `c6d0be2c` (`I-6`, `M-2`) | **Green** |
| **W7** | **PR 19** | `feat/skippy-api-model-plugin-spi` | `main` *(post-W6)* | Add `llama_model_plugin_v1`, `llama_vocab_register_pre_tokenizer`, and `ChatParserRegistry` SPI | `~600` / `2,645` / `179` | `2b11727f..c6d0be2c` (`76–79` SPI hunks) | **Green** |
| **W7** | **PR 20** | `refactor/llama-r5-5-core-squash` | `feat/skippy-api-model-plugin-spi` | Squash `66` core patches into `20` atomic subsystem/upstream patches (`87 -> 41` total, byte-identical `.deps/llama.cpp` `HEAD^{tree}`) | `0` / `patch-reorg` / `~90` | `21a7df9a` (`R5-5`) | **Green** |
| **W7** | **PR 21** | `docs/llama-r5-4-upstream-prs` | `refactor/llama-r5-5-core-squash` | Stage and verify Batch 1–3 upstream `llama.cpp` PR queue (`11` verified patches + PR briefs in `skippy_api/upstream-prs/`) | `0` / `0` / `1,055` | `7507b4b6` (`R5-4`) | **Green** |
| **W8** | **PR 22** | `refactor/skippy-api-platform-r1b` | `main` *(post-W7)* | Extract build-selected `FileMapping` seam (`PLATFORM` Issue 1/3/4) and add `scripts/check-dynamic-stubs.py` gate (`R1b` Option 1) | `~590` / `0` / `~50` | `61cb15d8..56aa93e9` (`PLATFORM` / `R1b`) | **Green** |

---

## 2. `scripts/ci-crates.py` Publish-Order Gate Resolution

### Why PR 3 (`6aaaf93d`) Breaks Release Packaging & Publishing

`crates/skippy-runtime/Cargo.toml` is a crates.io-published workspace member (`publish = ["crates-io"]`, `version.workspace = true` = `0.80.0`), and `5` other `publish = ["crates-io"]` crates depend on it (`skippy-analytics`, `skippy-api`, `skippy-receipt-audit`, `skippy-scheduler`, `skippy-serving`). Adding:

```toml
skippy = { path = "../../skippy-api-rs/skippy", default-features = false, features = ["shared-stage-closure"] }
```

at `crates/skippy-runtime/Cargo.toml:27` fails **four** coupled release invariants simultaneously:

1. **`scripts/ci-crates.py:48-55` (`publish_order`) fails `just release-crates plan` / `package` / `publish` (`.github/workflows/release.yml:117,286`):**
   `publish_order()` inspects `metadata["workspace_members"]`, requires every workspace crate to declare `publish = []` or `publish = ["crates-io"]`, and checks every non-dev dependency that has `"path"`:
   ```python
   if path not in enabled or dependency["req"] not in {f"^{version}", f"={version}"}:
       raise ValueError(f"{name} needs a publishable, release-versioned {dependency['name']}")
   ```
   Because `skippy` (`skippy-api-rs/skippy/Cargo.toml`) lives in the nested workspace `skippy-api-rs/Cargo.toml` (`members = ["skippy-sys", "skippy"]`) with `version = "0.1.0"` and `publish = false`, and `crates/skippy-runtime/Cargo.toml:27` omits `version`, `plan()` raises:
   `ValueError: skippy-runtime needs a publishable, release-versioned skippy`.
2. **`cargo package --locked --registry crates-io` (called at `scripts/ci-crates.py:79`) fails directly:**
   Cargo refuses to package any crates.io-publishable crate (`skippy-runtime`) whose `[dependencies]` entry uses `path = ...` without `version = "..."` (and refuses publishing a crate whose non-dev dependency is `publish = false`).
3. **`scripts/lib/release_version.py:88-111` (`bump`) skips `skippy` and `skippy-sys`:**
   `bump()` only walks root `Cargo.toml` `[workspace].members` (`crates/*`, `tools/process-supervision`). Any crate outside root `workspace.members` retains a stale version (`0.1.0`) when `just release-version v0.80.1` runs.
4. **Out-of-crate `../../skippy_api` source root in `skippy-api-rs/skippy-sys/build.rs:60`:**
   `cargo package` tars only files inside `skippy-api-rs/skippy-sys/` and runs its verification build in `target/package/skippy-sys-<ver>/`, where `../../skippy_api` and `../../.deps/llama.cpp` do not exist.

### Exact Minimal Fix (Required Before PR 3 Merges)

**Recommended fix — Promote `skippy-sys` and `skippy` into the root publishable workspace (mirroring `tools/process-supervision`):**

1. **Unify workspace membership (`Cargo.toml`, `skippy-api-rs/Cargo.toml`, `Justfile`, `.github/workflows/ci.yml`):**
   - Add `"skippy-api-rs/skippy-sys"` and `"skippy-api-rs/skippy"` to root `Cargo.toml` `[workspace].members`.
   - Remove the nested `[workspace]` table from `skippy-api-rs/Cargo.toml` (Cargo forbids a member package from sitting under two `[workspace]` tables), and update `Justfile` (`--manifest-path skippy-api-rs/Cargo.toml`) to target `-p skippy -p skippy-sys` in the root workspace.
2. **Make `skippy-sys` and `skippy` release-versioned and crates.io-publishable:**
   - *(Verify crates.io name ownership first: `skippy` / `skippy-sys` vs `skippy-api-facade` / `skippy-api-sys` if `skippy` is already taken on crates.io; keep `package = "skippy-api-facade"` alias if renamed).*
   - In `skippy-api-rs/skippy-sys/Cargo.toml` and `skippy-api-rs/skippy/Cargo.toml`: switch `version`, `edition`, `license`, `repository` to `.workspace = true`, set `publish = ["crates-io"]`.
   - In `skippy-api-rs/skippy/Cargo.toml:20`: `skippy-sys = { path = "../skippy-sys", version = "0.80.0" }`.
   - In `crates/skippy-runtime/Cargo.toml:27`: `skippy = { path = "../../skippy-api-rs/skippy", version = "0.80.0", default-features = false, features = ["shared-stage-closure"] }`.
   - This makes both `scripts/lib/release_version.py` (`bump`) and `scripts/ci-crates.py:publish_order()` (`skippy-sys` -> `skippy` -> `skippy-runtime` -> `skippy-api` / `skippy-serving` / ...) pass without modifying `publish_order` logic.
3. **Make `cargo package` work for `skippy-sys` (`scripts/ci-crates.py:69-89` + `skippy-api-rs/skippy-sys/build.rs`):**
   - Bundle/symlink `skippy_api` inside `skippy-api-rs/skippy-sys/` (or relocate `skippy_api` under `skippy-api-rs/skippy-sys/cpp/skippy_api` with `Cargo.toml` `include`), and in `scripts/ci-crates.py:78-88` pass `SKIPPY_LLAMA_SOURCE_DIR` pointing at the prepared `.deps/llama.cpp` checkout (or `--no-verify` alongside an explicit `cargo check` preflight if headers live outside the `.crate`).
   - Add a `release_contracts.py` test confirming `skippy-sys` precedes `skippy` precedes `skippy-runtime` in `publish_order()`.

*(Alternative only if Mesh-LLM stops publishing the `skippy-*` SDK to crates.io during transition: set `publish = []` on `skippy-runtime`, `skippy-analytics`, `skippy-api`, `skippy-receipt-audit`, `skippy-scheduler`, and `skippy-serving`. Not recommended because `.github/workflows/release.yml` exists specifically to publish Mesh's Skippy dependencies.)*

---

## 3. Per-PR Specification & Ready-to-Paste PR Descriptions

### PR 1 — `feat/skippy-api-gates-raii` (`c7b1350c..236c98bc`)
- **Base:** `main` | **Commits:** `c7b1350c`, `535d1f61`, `21f76c64`, `1b878f7b`, `236c98bc`
- **What it adds:** Restores `skippy-api-verify`, `skippy-llama-api-tidy`, `skippy-api-asan`, `skippy-ab`, and `skippy-api-checkpoint` in `Justfile`, adds `SpanBufferExtentCheck`, and hardens `PlanLease`, `PreparedExport`, `ErrorSlot`, and `embed_batch` RAII lifetimes.
- **Why:** Establishes automated verify/tidy/ASan/A/B gates and eliminates stale-pointer and dropped-error defects before host cutovers begin.
- **Tested:** `just skippy-api-verify` passed at `236c98bc`.
- **Not tested:** Linux and Windows builds (macOS arm64 host only).
- **Left out:** Vectorised `ArgmaxPlan`/`logit_math` (PR 2) and `skippy-runtime` wiring (PR 3).

### PR 2 — `feat/skippy-api-logit-argmax-perf` (`cfc17f6d..2891a9ed`)
- **Base:** `feat/skippy-api-gates-raii` | **Commits:** `cfc17f6d`, `99540260`, `aaa3cace`, `2891a9ed`
- **What it adds:** Vectorised L1D-tiled `ArgmaxPlan::select_unique`, zero-alloc `causal_readout`, and L1-tiled single-pass `log_sum_exp` / `logit_entropy` (`Accelerate` on macOS, portable C++23 fallback elsewhere).
- **Tested:** Interleaved A/B (`15` reps, Apple Silicon arm64): `Argmax/Select/151936` **4.75×**, `LogSumExp` **1.87×**, `LogitEntropy` **2.54×**, all within `< 1e-6` / exact parity.
- **Not tested:** Non-Apple SIMD performance (`PLATFORM.md` Issue 2).
- **Left out:** `skippy-runtime` linking (PR 3).

### PR 3 — `feat/skippy-api-r1-single-closure` (`cb964929..6aaaf93d`, `f5b2e475` + §2 `ci-crates.py` fix)
- **Base:** `feat/skippy-api-logit-argmax-perf` | **Commits:** §2 workspace/publish fix + `cb964929`, `5703a364`, `6aaaf93d`, `f5b2e475`
- **What it adds:** Promotes `skippy-sys` & `skippy` into the publishable root workspace (§2) and connects `crates/skippy-runtime` to `skippy` across both `shared-stage-closure` (single `ggml` registration) and `dynamic-native-runtime` (`dynamic-loader`, 0 `LC_LOAD_DYLIB`).
- **What changed that a reviewer must act on:** Confirm crates.io ownership for `skippy` / `skippy-sys` and verify `just release-crates plan` passes.
- **Tested:** `just skippy-api-verify`, `single_closure_smoke`, `just skippy-cli-build` (`otool -L` 0 native dylibs), `embedding-consumer.py check`, and interleaved A/B parity (`causal_scores` 1.000×, `verify_rollback` 0.999×, `expert_placement` 1.004×, `sampling_argmax_select` 4.53×).
- **Not tested:** Linux GNU `ld` static link and Windows dynamic builds.
- **Left out:** `dynamic_stubs.cpp` verification gate (PR 22).

*(Wave 1 Merge Gate: merge PRs 1–3 into `main` before opening Wave 2.)*

### PR 4 — `feat/skippy-api-r2-whisper-asr` (`6b044dbc`, `4cd188ca`)
- **Base:** `main` (post-W1) | **Capability:** Cuts Whisper ASR + miniaudio decoder over to `skippy_api` (`skippy_asr_*` `158 -> 147`).

### PR 5 — `feat/skippy-api-r3-clef-ngram-devices` (`c954244a..9506e17d`)
- **Base:** `feat/skippy-api-r2-whisper-asr` | **Capability:** Adds OS platform seam (`PLATFORM.md`), Clef planner, zero-copy N-gram cache (`6.75×–23.5×`), `logit_math` token logprobs (`1.76×–1.83×`), `TaskPool`, and device discovery (`147 -> 134`).

### PR 6 — `feat/skippy-api-r4-1-laya-package-vocab` (`f2674408..9ebe7e0e`)
- **Base:** `feat/skippy-api-r3-clef-ngram-devices` | **Capability:** Cuts Laya pass packer, borrowed-model vocab tokenisation, and GGUF package writers over (`134 -> 118`).

*(Wave 2 Merge Gate: merge PRs 4–6 into `main` before opening Wave 3.)*

### PR 7 — `feat/skippy-api-r4-2-signals-system-one` (`59ffac52..cd07c406`)
- **Base:** `main` (post-W2) | **Capability:** Cuts generation signals, System One scoring, and sampling policy equivalence over (`118 -> 113`).

### PR 8 — `feat/skippy-api-r4-3ab-workloads-stage-plan` (`03884450..3a5e1bae`)
- **Base:** `feat/skippy-api-r4-2-signals-system-one` | **Capability:** Cuts borrowed-context workloads, `StagePlanner`, and `SessionState` foundation over (`113 -> 103`).

### PR 9 — `feat/skippy-api-r4-5-tracing-receipts` (`e163bf53..2cd0e76a`)
- **Base:** `feat/skippy-api-r4-3ab-workloads-stage-plan` | **Capability:** Cuts backend tracing, context logprobs, `batch_size`, and receipt recorder/replay over (`103 -> 86`).

*(Wave 3 Merge Gate: merge PRs 7–9 into `main` before opening Wave 4.)*

### PR 10 — `feat/skippy-api-r4-3c1-stage-plan-events` (`3a8f8223..84840b70`)
- **Base:** `main` (post-W3) | **Capability:** Cuts `stage_plan` and lock-free `runtime_events` bus over (`86 -> 68`).

### PR 11 — `feat/skippy-api-r4-4-kv-resident-prefix` (`1194a85b..3acc044a`)
- **Base:** `feat/skippy-api-r4-3c1-stage-plan-events` | **Capability:** Cuts KV-page/state export-import, resident prefix cache, `cpu_topology` platform seam, and T12 `ChatSampler` over (`68 -> 46`).

### PR 12 — `feat/skippy-api-r4-exec-verify-sampling` (`5f1e0dad..05275ec8`)
- **Base:** `feat/skippy-api-r4-4-kv-resident-prefix` | **Capability:** Cuts `ChatSampler`, `stage_execution`, `VerifyCheckpointPool`, and native MTP over (`46 -> 26`, patches `107 -> 99`).

*(Wave 4 Merge Gate: merge PRs 10–12 into `main` before opening Wave 5.)*

### PR 13 — `refactor/skippy-api-r4-retire-final-abi` (`6ed2dd01`)
- **Base:** `main` (post-W4) | **Capability:** Retires final `26` `skippy_*` bindings (`26 -> 0`) and deletes all `include/skippy/*` headers (`99 -> 94`).

### PR 14 — `refactor/llama-relocate-skippy-internals` (`59589a53`)
- **Base:** `refactor/skippy-api-r4-retire-final-abi` | **Capability:** Relocates `src/skippy/*` internals (`70 -> 0`) and folds `R5-0`/`R5-1` test-only patches (`94 -> 87`).

### PR 15 — `fix/skippy-api-r4-review-guards` (`867f47d8`)
- **Base:** `refactor/llama-relocate-skippy-internals` | **Capability:** Closes all Wave R4 Pro review findings (restores `ModelOpenEventQueue`, Inkling MTP capture, atomic verify rollback, 64-bit header ABI fingerprint, `DiffusionResetGuard`).

*(Wave 5 Merge Gate: merge PRs 13–15 into `main` before opening Wave 6.)*

### PR 16 — `refactor/build-externalise-whisper` (`d31a0516` + `c6d0be2c` `I-1`)
- **Base:** `main` (post-W5) | **Capability:** Deletes `ms/0008` and builds `whisper.cpp` out-of-tree onto `ggml` (`87 -> 86`).

### PR 17 — `refactor/skippy-api-externalise-laya` (`9853d65a` + `c6d0be2c` `I-2`, `I-7`)
- **Base:** `refactor/build-externalise-whisper` | **Capability:** Extracts `tools/laya/*` to `skippy_api/src/laya/` (`ggml`-direct) + pure-C POD `laya_c.h` (`A3`, `ms/0005` shrunk `-2,400` LOC).

### PR 18 — `feat/skippy-api-track1-abi-tidy` (`0981c753..f9a509e1` + `c6d0be2c` `I-6`, `M-2`)
- **Base:** `refactor/skippy-api-externalise-laya` | **Capability:** Closes Track 1 ABI/type/`QuiescedContext` guards (`20/20`) and promotes `WarningsAsErrors: '*'` across `skippy_api`.

*(Wave 6 Merge Gate: merge PRs 16–18 into `main` before opening Wave 7.)*

### PR 19 — `feat/skippy-api-model-plugin-spi` (`2b11727f..c6d0be2c` SPI hunks)
- **Base:** `main` (post-W6) | **Capability:** Adds `llama_model_plugin_v1` (`0066`), `llama_vocab_register_pre_tokenizer`, `ChatParserRegistry`, and `MODEL-PLUGIN-SPI.md`.

### PR 20 — `refactor/llama-r5-5-core-squash` (`21a7df9a`)
- **Base:** `feat/skippy-api-model-plugin-spi` | **Capability:** Squashes `66` core patches into `20` atomic subsystem/upstream patches (`87 -> 41` hand-maintained total) with exact byte-identical `.deps/llama.cpp` `HEAD^{tree}` (`8c8856212c43c7a515c40812609e8052b5c21510`).

### PR 21 — `docs/llama-r5-4-upstream-prs` (`7507b4b6`)
- **Base:** `refactor/llama-r5-5-core-squash` | **Capability:** Stages and CPU-verifies `11` non-proprietary upstream `llama.cpp` PRs against unpatched `918fe468d` in `skippy_api/upstream-prs/` and `skippy_api/UPSTREAM.md`.

*(Wave 7 Merge Gate: merge PRs 19–21 into `main` before opening Wave 8.)*

### PR 22 — `refactor/skippy-api-platform-r1b` (`61cb15d8..56aa93e9`)
- **Base:** `main` (post-W7) | **Capability:** Extracts build-selected `src/platform/file_mapping.{h,cpp}` (`PLATFORM.md` Issue 1/3/4, zero POSIX headers outside `src/platform/`) and wires `scripts/check-dynamic-stubs.py` into `just skippy-api-verify` (`R1b` Option 1).

---

## 4. Rebase / Merge Execution Commands

> **Push gate:** Stop before any `git push` until commit messages and branch state are explicitly reviewed and approved.

```bash
# 0. Refresh origin/main without disturbing the current checkout
git -C /Users/jaredwyles/src/skippy-api-r1-r2 fetch origin main

# --- WAVE 1 (Stack depth 3 onto origin/main) ---
git -C /Users/jaredwyles/src/skippy-api-r1-r2 worktree add ../wt-pr1 -b feat/skippy-api-gates-raii origin/main
git -C ../wt-pr1 cherry-pick c7b1350c^..236c98bc
# Verify PR 1: just skippy-api-verify

git -C /Users/jaredwyles/src/skippy-api-r1-r2 worktree add ../wt-pr2 -b feat/skippy-api-logit-argmax-perf feat/skippy-api-gates-raii
git -C ../wt-pr2 cherry-pick cfc17f6d^..2891a9ed
# Verify PR 2: just skippy-api-verify

git -C /Users/jaredwyles/src/skippy-api-r1-r2 worktree add ../wt-pr3 -b feat/skippy-api-r1-single-closure feat/skippy-api-logit-argmax-perf
# Apply §2 ci-crates.py / root-workspace commit BEFORE 6aaaf93d, then:
git -C ../wt-pr3 cherry-pick cb964929 5703a364 6aaaf93d f5b2e475
# Verify PR 3: just skippy-api-verify && just release-crates plan && just embedding-contract-check

# After Wave 1 merges into main, repeat the same 3-deep worktree pattern per wave:
# Wave 2: PR 4 (6b044dbc 4cd188ca) -> PR 5 (c954244a^..9506e17d) -> PR 6 (f2674408^..9ebe7e0e)
# Wave 3: PR 7 (59ffac52^..cd07c406) -> PR 8 (03884450^..3a5e1bae) -> PR 9 (e163bf53^..2cd0e76a)
# Wave 4: PR 10 (3a8f8223^..84840b70) -> PR 11 (1194a85b^..3acc044a) -> PR 12 (5f1e0dad^..05275ec8)
# Wave 5: PR 13 (6ed2dd01) -> PR 14 (59589a53) -> PR 15 (867f47d8)
# Wave 6: PR 16 (d31a0516 + I-1) -> PR 17 (9853d65a + I-2/I-7) -> PR 18 (0981c753..f9a509e1 + I-6/M-2)
# Wave 7: PR 19 (2b11727f..c6d0be2c SPI) -> PR 20 (21a7df9a) -> PR 21 (7507b4b6)
# Wave 8: PR 22 (61cb15d8 56aa93e9)
```
