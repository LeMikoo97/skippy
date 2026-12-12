# PR STACK PLAN — `feat/skippy-api-r1-r2` (`33618ce6..HEAD`)

*Prepared against `origin/main` (`ac6e9e40`, `49` commits ahead of merge-base `33618ce6`) and `HEAD` (`4ead104b`, `85` commits + the Wave R5-2 review fix commit) following [`pull-requests`](../../.agents/skills/pull-requests/SKILL.md): one end-to-end capability per PR, zero horizontal layer splits, short stacks (`<= 3` PRs deep per merge wave onto `main`), and explicit **Tested** / **Not tested** / **Left out** sections.*

> **Unmerged branch note:** `origin/main` has advanced `49` commits (`33618ce6..ac6e9e40`) since `feat/skippy-api-r1-r2` branched (notably `#359` Clef lane hold, `#409` Inkling 2 loop builders, `#352` ONNX/ANE serving, `#363` System One BigHead, `#386`/`#387`/`#388` PR #34 KV-slice/tiering, `#397` `cargo-deny`, `#400` patch `0088`, `#438` ONNX protobuf workspace publish, `#350` CLI Whisper serving, and `#428` `bindgen` `0.73.2`). Each wave must rebase onto updated `origin/main` as bottom PRs merge.
>
> **LOC note:** Approximate non-generated LOC below separates `code` (`skippy_api/`, `skippy-api-rs/`, `crates/`, `scripts/`, `Justfile`, excluding `.md`) from `llama_cpp/patches/` diff churn (`patch`) and `docs` (`.md`), while excluding `Cargo.lock`, `crates/skippy-ffi/src/bindings/`, `native-recipe.json`, `llama_cpp/patches/generated/`, and lockfiles. Where an end-to-end cutover (`skippy_api` + `skippy-api-rs` + `skippy-runtime` + `llama_cpp/patches` retirement) exceeds ~1,000 lines, it is kept together rather than split horizontally across layers, because a C++-only or `cxx`-only slice does nothing until the cutover lands.

---

## 1. Bottom-Line Stack Overview

Organised into **8 short merge waves** (max stack depth **3** onto `main`):

| Wave | PR | Branch Name | Base Branch | Capability Title | Approx. Non-Gen LOC (`code` / `patch` / `docs`) | Inclusive Commits (`A^..B` / explicit SHAs) | CI / Publish-Order Status |
|---|---|---|---|---|---|---|---|
| **W1** | **PR 1** | `feat/skippy-api-gates-raii` | `main` | Restore `skippy_api` verify/tidy/ASan/A/B gates and wrap staged native handles in RAII | `1,396` / `0` / `52` | `c7b1350c^..236c98bc` (`1–5`) | **Green** (`skippy-runtime` unchanged) |
| **W1** | **PR 2** | `feat/skippy-api-logit-argmax-perf` | `feat/skippy-api-gates-raii` | Add L1-tiled `logit_math`, vectorised `ArgmaxPlan`, and `causal_readout` baseline | `2,232` / `0` / `23` | `cfc17f6d^..2891a9ed` (`6–9`) | **Green** (stacked on PR 1) |
| **W1** | **PR 3** | `feat/skippy-api-r1-single-closure` | `feat/skippy-api-logit-argmax-perf` | Add single-closure static seam, `dynamic-loader`, and host expert/rollback/causal readout (Wave R1) | `2,518` / `0` / `559` *(+`ci-crates` fix)* | §2 fix + `cb964929^..6aaaf93d`, `f5b2e475` (`10–12, 14`) | **BLOCKED until §2 `ci-crates.py` fix lands** (first PR adding `skippy` to `skippy-runtime/Cargo.toml`) |
| **W2** | **PR 4** | `feat/skippy-api-r2-whisper-asr` | `main` *(post-W1)* | Cut Whisper ASR and miniaudio decoder over to `skippy_api` (`skippy_asr_*` `158 -> 147`) | `2,452` / `948` / `175` | `6b044dbc`, `4cd188ca` (`13, 15`) | **Green** (with §2 in `main`) |
| **W2** | **PR 5** | `feat/skippy-api-r3-clef-ngram-devices` | `feat/skippy-api-r2-whisper-asr` | Add OS platform seam, Clef planner, zero-copy N-gram cache, token logprobs, `TaskPool`, and devices (`147 -> 134`) | `5,727` / `1,860` / `893` | `c954244a^..9506e17d` (`16–22`) | **Green** |
| **W2** | **PR 6** | `feat/skippy-api-r4-1-laya-package-vocab` | `feat/skippy-api-r3-clef-ngram-devices` | Cut Laya budget/pass packer, borrowed-model vocab tokenisation, and GGUF package writers over (`134 -> 118`) | `5,312` / `2,493` / `383` | `f2674408^..9ebe7e0e` (`23–27`) | **Green** |
| **W3** | **PR 7** | `feat/skippy-api-r4-2-signals-system-one` | `main` *(post-W2)* | Cut generation signals, System One scoring, and sampling policy equivalence over (`118 -> 113`) | `4,084` / `891` / `259` | `59ffac52^..cd07c406` (`28–32`) | **Green** |
| **W3** | **PR 8** | `feat/skippy-api-r4-3ab-workloads-stage-plan` | `feat/skippy-api-r4-2-signals-system-one` | Cut borrowed-context workloads, `StagePlanner`, and `SessionState` foundation over (`113 -> 103`) | `3,953` / `703` / `256` | `03884450^..3a5e1bae` (`33–38`) | **Green** |
| **W3** | **PR 9** | `feat/skippy-api-r4-5-tracing-receipts` | `feat/skippy-api-r4-3ab-workloads-stage-plan` | Cut backend tracing, context logprobs, `batch_size`, and receipt recorder/replay over (`103 -> 86`) | `17,043` / `4,470` / `541` | `e163bf53^..2cd0e76a` (`39–48`) | **Green** *(optional split: `9a` R4-5A + `9b` R4-5B)* |
| **W4** | **PR 10** | `feat/skippy-api-r4-3c1-stage-plan-events` | `main` *(post-W3)* | Cut `stage_plan` and lock-free `runtime_events` bus over (`86 -> 68`) | `16,159` / `3,377` / `424` | `3a8f8223^..84840b70` (`49–56`) | **Green** |
| **W4** | **PR 11** | `feat/skippy-api-r4-4-kv-resident-prefix` | `feat/skippy-api-r4-3c1-stage-plan-events` | Cut KV-page/state export-import and resident prefix cache / checkpoint import over (`68 -> 46`) | `11,206` / `16,233` / `467` | `1194a85b^..3acc044a` (`57–60`) | **Green** |
| **W4** | **PR 12** | `feat/skippy-api-r4-exec-verify-sampling` | `feat/skippy-api-r4-4-kv-resident-prefix` | Cut `ChatSampler`, `stage_execution`, `VerifyCheckpointPool`, and native MTP over (`46 -> 26`) | `28,243` / `16,868` / `968` | `5f1e0dad^..05275ec8` (`61–68`) | **Green** |
| **W5** | **PR 13** | `refactor/skippy-api-r4-retire-final-abi` | `main` *(post-W4)* | Retire final `26` `skippy_*` bindings (`26 -> 0`) and `include/skippy/*` headers | `9,014` / `13,787` / `1,449` | `6ed2dd01` (`69`) | **Green** |
| **W5** | **PR 14** | `refactor/llama-relocate-skippy-internals` | `refactor/skippy-api-r4-retire-final-abi` | Relocate `src/skippy/*` internals and fold `R5-0`/`R5-1` test-only patches (`94 -> 87`) | `393` / `7,824` / `169` | `59589a53` (`70`) | **Green** |
| **W5** | **PR 15** | `fix/skippy-api-r4-review-guards` | `refactor/llama-relocate-skippy-internals` | Restore `ModelOpenEventQueue`, Inkling MTP capture, atomic verify rollback, and ABI fingerprint | `3,311` / `30` / `59` | `867f47d8` (`71`) | **Green** |
| **W6** | **PR 16** | `refactor/build-externalise-whisper` | `main` *(post-W5)* | Externalise `whisper.cpp` out-of-tree onto `ggml` (`R5-2`, `ms/0008` deleted, `87 -> 86`) | `~235` / `98` / `45` | `d31a0516` (`72`) + `c6d0be2c` (`I-1`) | **Green** |
| **W6** | **PR 17** | `refactor/skippy-api-externalise-laya` | `refactor/build-externalise-whisper` | Extract `laya` to `ggml`-direct `skippy_laya` and pure-C POD `laya_c.h` (`R5-3a`, `A3`) | `~1,800` / `2,407` / `8` | `9853d65a` (`73`) + `c6d0be2c` (`I-2`, `I-7`) | **Green** |
| **W6** | **PR 18** | `feat/skippy-api-track1-abi-tidy` | `refactor/skippy-api-externalise-laya` | Close Track 1 ABI/type/`QuiescedContext` guards and promote `WarningsAsErrors: '*'` | `~3,850` / `86` / `22` | `0981c753`, `f9a509e1` (`74–75`) + `c6d0be2c` (`I-6`, `M-2`) | **Green** |
| **W7** | **PR 19** | `feat/skippy-api-model-plugin-spi` | `main` *(post-W6)* | Add `llama_model_plugin_v1`, `llama_vocab_register_pre_tokenizer`, and `ChatParserRegistry` SPI | `~600` / `2,645` / `179` | `2b11727f`, `b80fb289`, `96b055d3` (`76–78`) + `c6d0be2c` SPI hunks | **Green** |
| **W7** | **PR 20** | `refactor/llama-r5-5-core-squash` | `feat/skippy-api-model-plugin-spi` | Squash `66` core patches into `20` atomic subsystem/upstream patches (`87 -> 41` total, byte-identical `.deps/llama.cpp` `HEAD^{tree}`) | `0` / `patch-reorg` / `~90` | `21a7df9a` (`80`, `R5-5`) + `RETIREMENT.md`/`KEEP-INTERNAL` M-11 hunks | **Green** |
| **W7** | **PR 21** | `docs/llama-r5-4-upstream-prs` | `refactor/llama-r5-5-core-squash` | Stage and verify Batch 1–3 upstream `llama.cpp` PR queue (`11` verified patches + PR briefs in `skippy_api/upstream-prs/`) | `0` / `0` / `1,055` | `7507b4b6`, `4ead104b` (`81, 85`, `R5-4`) + `UPSTREAM.md` M-10 hunk | **Green** |
| **W8** | **PR 22** | `refactor/skippy-api-file-mapping-seam` | `main` *(post-W7)* | Extract build-selected `FileMapping` platform seam (`PLATFORM` Issue 1/3) and UTF-8 `utf8_to_path` helper | `~270` / `0` / `~170` | `61cb15d8` (`82`) + Wave R5-2 `I-3`/`I-4`/`I-5`/`M-12` hunks | **Green** |
| **W8** | **PR 23** | `feat/ci-dynamic-stubs-gate` | `refactor/skippy-api-file-mapping-seam` | Add automated `scripts/check-dynamic-stubs.py` gate (`R1b` Option 1) and `dynamic-loader` verify build | `~330` / `0` / `~95` | `56aa93e9` (`83`) + Wave R5-2 `I-6`/`I-7`/`I-8`/`M-14` + `REVIEW-R5-WAVE2.md` | **Green** |

*(Branch planning commits `345af1f8` and the `PR-STACK-PLAN.md` update hunk sit outside the upstream PRs above, or can be dropped before opening PRs.)*

---

## 2. `scripts/ci-crates.py` Publish-Order Gate Resolution

### Why PR 3 (`6aaaf93d`) Breaks Release Packaging & Publishing

`crates/skippy-runtime/Cargo.toml` is a crates.io-published workspace member (`publish = ["crates-io"]`, `version.workspace = true` = `0.80.0`), and `5` other `publish = ["crates-io"]` crates depend on it (`skippy-analytics`, `skippy-api`, `skippy-receipt-audit`, `skippy-scheduler`, `skippy-serving`). Adding:

```toml
skippy = { path = "../../skippy-api-rs/skippy", default-features = false, features = ["shared-stage-closure"] }
```

at `crates/skippy-runtime/Cargo.toml:32` fails **five** coupled release invariants simultaneously:

1. **`scripts/ci-crates.py:48-55` (`publish_order`) fails `just release-crates plan` / `package` / `publish` (`.github/workflows/release.yml:117,286`):**
   `publish_order()` inspects `metadata["workspace_members"]`, requires every workspace crate to declare `publish = []` or `publish = ["crates-io"]`, and checks every non-dev dependency that has `"path"`:
   ```python
   if path not in enabled or dependency["req"] not in {f"^{version}", f"={version}"}:
       raise ValueError(f"{name} needs a publishable, release-versioned {dependency['name']}")
   ```
   Because `skippy` (`skippy-api-rs/skippy/Cargo.toml`) lives in the nested workspace `skippy-api-rs/Cargo.toml` (`members = ["skippy-sys", "skippy"]`) with `version = "0.1.0"` and `publish = false`, and `crates/skippy-runtime/Cargo.toml:32` omits `version`, `plan()` raises:
   `ValueError: skippy-runtime needs a publishable, release-versioned skippy`.
2. **`cargo package --locked --registry crates-io` (called at `scripts/ci-crates.py:79`) fails directly:**
   Cargo refuses to package any crates.io-publishable crate (`skippy-runtime`) whose `[dependencies]` entry uses `path = ...` without `version = "..."` (and refuses publishing a crate whose non-dev dependency is `publish = false`).
3. **`scripts/lib/release_version.py:88-111` (`bump`) skips `skippy` and `skippy-sys`:**
   `bump()` only walks root `Cargo.toml` `[workspace].members` (`crates/*`, `tools/process-supervision`). Any crate outside root `workspace.members` retains a stale version (`0.1.0`) when `just release-version v0.80.1` runs.
4. **Out-of-crate `../../skippy_api` source root in `skippy-api-rs/skippy-sys/build.rs:60`:**
   `cargo package` tars only files inside `skippy-api-rs/skippy-sys/` and runs its verification build in `target/package/skippy-sys-<ver>/`, where `../../skippy_api` and `../../.deps/llama.cpp` do not exist.
5. **`.github/workflows/release.yml:97-117` runs `just release-crates package` without `.deps/llama.cpp`:**
   The `verify` job in `.github/workflows/release.yml:97-117` checks out source, runs `./.github/actions/setup`, downloads release artifacts, and runs `just release-crates package release-artifacts/release-product-linux-x86_64-cpu` without calling `just llama-prepare`. With `skippy-sys` (`skippy-api-rs/skippy-sys/Cargo.toml:17`) and `skippy` (`skippy-api-rs/skippy/Cargo.toml:12`) defaulting to `default = []` (`LinkMode::Standalone` in `skippy-api-rs/skippy-sys/build.rs:62-68`), and `crates/skippy-runtime/Cargo.toml:32` enabling `skippy`'s `shared-stage-closure` feature, `locate_llama` panics on missing `.deps/llama.cpp/include/llama.h` during `cargo package` verification builds.

### Exact Minimal Fix (Required Before PR 3 Merges)

**Recommended fix — Promote `skippy-sys` and `skippy` into the root publishable workspace (mirroring `tools/process-supervision`):**

1. **Unify workspace membership (`Cargo.toml`, `skippy-api-rs/Cargo.toml`, `skippy-api-rs/Cargo.lock`, `.github/actions/cache/action.yml`, `.github/actions/sccache/action.yml`, `Justfile`):**
   - Add `"skippy-api-rs/skippy-sys"` and `"skippy-api-rs/skippy"` to root `Cargo.toml` `[workspace].members`.
   - Remove the nested `[workspace]` table from `skippy-api-rs/Cargo.toml` (Cargo forbids a member package from sitting under two `[workspace]` tables), delete `skippy-api-rs/Cargo.lock` (regenerating root `Cargo.lock`), remove the stale `skippy-api-rs/Cargo.lock` entries in `.github/actions/cache/action.yml:44,57,59` and `.github/actions/sccache/action.yml:95`, and update `Justfile` (`--manifest-path skippy-api-rs/Cargo.toml`) to target `-p skippy -p skippy-sys` in the root workspace.
2. **Make `skippy-sys` and `skippy` release-versioned and crates.io-publishable:**
   - *(Verify crates.io name ownership first: `skippy` / `skippy-sys` vs `skippy-api-facade` / `skippy-api-sys` if `skippy` is already taken on crates.io; keep `package = "skippy-api-facade"` alias if renamed).*
   - In `skippy-api-rs/skippy-sys/Cargo.toml` and `skippy-api-rs/skippy/Cargo.toml`: switch `version`, `edition`, `license`, `repository` to `.workspace = true`, set `publish = ["crates-io"]`.
   - Set `default = ["dynamic-loader"]` on `skippy-sys` (`skippy-api-rs/skippy-sys/Cargo.toml:17`) and `skippy` (`skippy-api-rs/skippy/Cargo.toml:12`) — mirroring `skippy-ffi`'s `default = ["dynamic-runtime"]` (`crates/skippy-ffi/Cargo.toml:13`) — so `cargo package` verification builds of `skippy-sys` and `skippy` fall back to `SKIPPY_SYS_CORE_ONLY` when `.deps/llama.cpp` headers are absent rather than panicking in `LinkMode::Standalone`.
   - In `skippy-api-rs/skippy/Cargo.toml:20`: `skippy-sys = { path = "../skippy-sys", version = "0.80.0" }`.
   - In `crates/skippy-runtime/Cargo.toml:32`: `skippy = { path = "../../skippy-api-rs/skippy", version = "0.80.0", default-features = false, features = ["shared-stage-closure"] }` (or switch `skippy-runtime`'s default to `dynamic-native-runtime` with an opt-in static feature, matching `skippy-ffi`'s `default = ["dynamic-runtime"]`).
   - This makes both `scripts/lib/release_version.py` (`bump`) and `scripts/ci-crates.py:publish_order()` (`skippy-sys` -> `skippy` -> `skippy-runtime` -> `skippy-api` / `skippy-serving` / ...) pass without modifying `publish_order` logic.
3. **Make `cargo package` work with and without `.deps/llama.cpp` (`.github/workflows/release.yml:97-117`, `scripts/ci-crates.py:69-89`, `skippy-api-rs/skippy-sys/build.rs`):**
   - Bundle/symlink `skippy_api` inside `skippy-api-rs/skippy-sys/` (or relocate `skippy_api` under `skippy-api-rs/skippy-sys/cpp/skippy_api` with `Cargo.toml` `include`), so `cargo package -p skippy-sys` is self-contained inside `target/package/skippy-sys-<ver>/`.
   - For `.github/workflows/release.yml:97-117`: **either** run `just llama-prepare` before `just release-crates package` in `verify` (and pass `SKIPPY_LLAMA_SOURCE_DIR` pointing at the prepared `.deps/llama.cpp` in `scripts/ci-crates.py:78-88` so `skippy-runtime`'s `shared-stage-closure` and `skippy-ffi`'s static verification build both have prepared headers), **or** keep `verify` free of `.deps/llama.cpp` by having `skippy-runtime` default to `dynamic-loader` (`default = ["dynamic-loader"]` on `skippy-sys`/`skippy`, `SKIPPY_SYS_CORE_ONLY` fallback when headers are absent).
   - Add a `release_contracts.py` test confirming `skippy-sys` precedes `skippy` precedes `skippy-runtime` in `publish_order()`.

*(Alternative only if Mesh-LLM stops publishing the `skippy-*` SDK to crates.io during transition: set `publish = []` on `skippy-runtime`, `skippy-analytics`, `skippy-api`, `skippy-receipt-audit`, `skippy-scheduler`, and `skippy-serving`. Not recommended because `.github/workflows/release.yml` exists specifically to publish Mesh's Skippy dependencies.)*

---

## 3. Per-PR Specification & Ready-to-Paste PR Descriptions

### PR 1 — `feat/skippy-api-gates-raii` (`c7b1350c^..236c98bc`)
- **Base:** `main` | **Commits:** `c7b1350c`, `535d1f61`, `21f76c64`, `1b878f7b`, `236c98bc`
- **What it adds:** Restores `skippy-api-verify`, `skippy-llama-api-tidy`, `skippy-api-asan`, `skippy-ab`, and `skippy-api-checkpoint` in `Justfile`, adds `SpanBufferExtentCheck`, and hardens `PlanLease`, `PreparedExport`, `ErrorSlot`, and `embed_batch` RAII lifetimes.
- **Why:** Establishes automated verify/tidy/ASan/A/B gates and eliminates stale-pointer and dropped-error defects before host cutovers begin.
- **Tested:** `just skippy-api-verify` passed at `236c98bc`.
- **Not tested:** Linux and Windows builds (macOS arm64 host only).
- **Left out:** Vectorised `ArgmaxPlan`/`logit_math` (PR 2) and `skippy-runtime` wiring (PR 3).

### PR 2 — `feat/skippy-api-logit-argmax-perf` (`cfc17f6d^..2891a9ed`)
- **Base:** `feat/skippy-api-gates-raii` | **Commits:** `cfc17f6d`, `99540260`, `aaa3cace`, `2891a9ed`
- **What it adds:** Vectorised L1D-tiled `ArgmaxPlan::select_unique`, zero-alloc `causal_readout`, and L1-tiled single-pass `log_sum_exp` / `logit_entropy` (`Accelerate` on macOS, portable C++23 fallback elsewhere).
- **Why:** Removes hot-path allocations and establishes verified speedup over the legacy host FFI before Wave R1/R3 cutovers.
- **Tested:** Interleaved A/B (`15` reps, Apple Silicon arm64): `Argmax/Select/151936` **4.75×**, `LogSumExp` **1.87×**, `LogitEntropy` **2.54×**, all within `< 1e-6` / exact parity.
- **Not tested:** Non-Apple SIMD performance (`PLATFORM.md` Issue 2).
- **Left out:** `skippy-runtime` linking (PR 3).

### PR 3 — `feat/skippy-api-r1-single-closure` (`cb964929^..6aaaf93d`, `f5b2e475` + §2 `ci-crates.py` fix)
- **Base:** `feat/skippy-api-logit-argmax-perf` | **Commits:** §2 workspace/publish fix + `cb964929`, `5703a364`, `6aaaf93d`, `f5b2e475`
- **What it adds:** Promotes `skippy-sys` & `skippy` into the publishable root workspace (§2) and connects `crates/skippy-runtime` to `skippy` across both `shared-stage-closure` (single `ggml` registration) and `dynamic-native-runtime` (`dynamic-loader`, 0 `LC_LOAD_DYLIB`).
- **Why:** Opens the single-closure Rust↔C++23 seam so subsequent PRs can migrate host capabilities off `skippy-ffi` incrementally.
- **What changed that a reviewer must act on:** Confirm crates.io ownership for `skippy` / `skippy-sys` and verify `just release-crates plan` and `just release-crates package` pass once §2 lands.
- **Tested:** *Pre-§2 baseline* (`6aaaf93d`/`f5b2e475`, macOS arm64): `just skippy-api-verify`, `single_closure_smoke`, `just skippy-cli-build` (`otool -L` 0 native dylibs), `embedding-consumer.py check`, and interleaved A/B parity (`causal_scores` 1.000×, `verify_rollback` 0.999×, `expert_placement` 1.004×, `sampling_argmax_select` 4.53×).
- **Not tested:** Re-running `just release-crates plan`, `just release-crates package`, `release_contracts.py`, and workspace gates **after** applying the §2 workspace/publish fix (required before merge); Linux GNU `ld` static link and Windows dynamic builds.
- **Left out:** `dynamic_stubs.cpp` verification gate (PR 23).

*(Wave 1 Merge Gate: merge PRs 1–3 into `main` before opening Wave 2.)*

### PR 4 — `feat/skippy-api-r2-whisper-asr` (`6b044dbc`, `4cd188ca`)
- **Base:** `main` (post-W1) | **Commits:** `6b044dbc`, `4cd188ca`
- **What it adds:** Ports Whisper ASR and `miniaudio` WAV decoding to `skippy_api` (`asr.{h,cpp}`, `llama/asr.{h,cpp}`) + `skippy-api-rs` and cuts `crates/skippy-runtime/src/speech_recognition.rs` over, retiring `11` `skippy_asr_*` bindings (`158 -> 147`).
- **Why:** Pilots end-to-end C ABI retirement on an isolated subsystem while preserving dynamic Whisper bundling and streaming caps.
- **Tested:** `just skippy-api-verify`, `just llama-check`, `just skippy-cli-build`, and workspace `cargo test` on macOS arm64.
- **Not tested:** Linux and Windows `asr.cpp` builds (`PLATFORM.md` Issue 5/6).
- **Left out:** Out-of-tree `whisper.cpp` build onto `ggml` (`R5-2`, PR 16).

### PR 5 — `feat/skippy-api-r3-clef-ngram-devices` (`c954244a^..9506e17d`)
- **Base:** `feat/skippy-api-r2-whisper-asr` | **Commits:** `c954244a`, `696c6e9d`, `3b8011af`, `d4e5311c`, `d2093809`, `79ed44b9`, `9506e17d`
- **What it adds:** Establishes the build-selected OS platform seam (`PLATFORM.md`), ports the Clef prompt planner, zero-copy N-gram cache, `logit_math` token logprobs, lock-free `TaskPool`, and backend device discovery, and retires `13` bindings (`147 -> 134`).
- **Why:** Moves prompt planning, N-gram matching, and logprob computation out of `llama_cpp/patches` into C++23 with measurable latency wins.
- **Tested:** `just skippy-api-verify`, `just llama-check`, and interleaved A/B on Apple Silicon arm64 (`ngram_cache` **6.75×–23.5×**, `token_logprobs` **1.76×–1.83×**).
- **Not tested:** Non-Apple SIMD `logit_tile` (`PLATFORM.md` Issue 2) and Linux/Windows builds.
- **Left out:** Laya, GGUF packaging, and vocab tokenisation (PR 6).

### PR 6 — `feat/skippy-api-r4-1-laya-package-vocab` (`f2674408^..9ebe7e0e`)
- **Base:** `feat/skippy-api-r3-clef-ngram-devices` | **Commits:** `f2674408`, `96ef269a`, `3eeef220`, `dfc5707d`, `9ebe7e0e`
- **What it adds:** Ports Laya budget validation and pass packing, borrowed-model vocab tokenisation, and GGUF model package inspection/part writers, cutting `skippy-runtime` over and retiring `16` bindings (`134 -> 118`).
- **Why:** Retires host-side Laya planning, GGUF packaging, and vocab C bindings onto `skippy_api`.
- **Tested:** `just skippy-api-verify`, `just llama-check`, `just skippy-cli-build`, and `skippy-api-rs` tests on macOS arm64.
- **Not tested:** Linux and Windows builds; non-ASCII Windows GGUF paths (`PLATFORM.md` Issue 6).
- **Left out:** Extracting `tools/laya` out of `llama.cpp` (PR 17).

*(Wave 2 Merge Gate: merge PRs 4–6 into `main` before opening Wave 3.)*

### PR 7 — `feat/skippy-api-r4-2-signals-system-one` (`59ffac52^..cd07c406`)
- **Base:** `main` (post-W2) | **Commits:** `59ffac52`, `941f381b`, `3126cc0f`, `02c85bd0`, `cd07c406`
- **What it adds:** Ports generation signals onto `logit_math`, System One slot validation and label scoring, and sampling policy equivalence/bias merging, retiring `5` bindings (`118 -> 113`).
- **Why:** Retires `skippy_system_one_*` and `FEATURE_SYSTEM_ONE` while preserving exact sampling/scoring parity.
- **Tested:** `just skippy-api-verify`, `just llama-check`, and `skippy-runtime` tests on macOS arm64.
- **Not tested:** Linux and Windows builds.
- **Left out:** Workloads, `StagePlanner`, and `SessionState` (PR 8).

### PR 8 — `feat/skippy-api-r4-3ab-workloads-stage-plan` (`03884450^..3a5e1bae`)
- **Base:** `feat/skippy-api-r4-2-signals-system-one` | **Commits:** `03884450`, `e9dbcd52`, `d22ca969`, `ccbe2e83`, `47cabfd7`, `3a5e1bae`
- **What it adds:** Adds borrowed-context embedding/rerank/encode workloads, `StagePlanner`/`plan_gguf_stages`, and the `SessionState` state-machine foundation, retiring `10` bindings (`113 -> 103`).
- **Why:** Replaces `skippy_workloads_*` and stage-planning C bindings with C++23 RAII owners and `cxx` bridges.
- **Tested:** `just skippy-api-verify`, `just llama-check`, and `skippy-api-rs` tests on macOS arm64.
- **Not tested:** Linux and Windows builds.
- **Left out:** Backend tracing, context logprobs, and receipts (PR 9).

### PR 9 — `feat/skippy-api-r4-5-tracing-receipts` (`e163bf53^..2cd0e76a`)
- **Base:** `feat/skippy-api-r4-3ab-workloads-stage-plan` | **Commits:** `e163bf53`, `74be472c`, `cc99fb2c`, `3f2ddd49`, `db9c8905`, `7754c32f`, `51458f1b`, `96f11ec7`, `5a658ea8`, `2cd0e76a`
- **What it adds:** Ports the lock-free runtime event bus, native backend tracing, context logprobs, and pure + native receipt recorder/replay (`103-op` layer classifier, digest planner), retiring `17` net bindings (`103 -> 86`, including `18` `skippy_*receipt*` bindings).
- **Why:** Moves tracing and receipt auditing/replay out of `llama.cpp` patches while keeping native graph classification intact.
- **Tested:** `just skippy-api-verify`, `just llama-check`, and `skippy-runtime` receipt/tracing tests on macOS arm64 *(optional split: `9a` R4-5A + `9b` R4-5B if diff review size requires it)*.
- **Not tested:** Linux and Windows builds.
- **Left out:** `stage_plan` and `runtime_events` cutover (PR 10).

*(Wave 3 Merge Gate: merge PRs 7–9 into `main` before opening Wave 4.)*

### PR 10 — `feat/skippy-api-r4-3c1-stage-plan-events` (`3a8f8223^..84840b70`)
- **Base:** `main` (post-W3) | **Commits:** `3a8f8223`, `36d3b73b`, `b0c63da3`, `94685e15`, `95c54979`, `fd6ffddc`, `8737d4b3`, `84840b70`
- **What it adds:** Adds pure/native checkpoint pool, resident prefix table, KV page descriptors, verify window tracker, activation frame layout, and `ChatSampler` foundation, and cuts `stage_plan` and `runtime_events` over (`86 -> 68`).
- **Why:** Decouples stage planning and lock-free runtime event delivery from `skippy-ffi`.
- **Tested:** `just skippy-api-verify`, `just llama-check`, and `runtime_events_native` tests on macOS arm64.
- **Not tested:** Linux and Windows builds.
- **Left out:** KV-page/state export-import and resident prefix cutover (PR 11).

### PR 11 — `feat/skippy-api-r4-4-kv-resident-prefix` (`1194a85b^..3acc044a`)
- **Base:** `feat/skippy-api-r4-3c1-stage-plan-events` | **Commits:** `1194a85b`, `9ef7947e`, `0dcc6ab0`, `3acc044a`
- **What it adds:** Unifies `ChatSampler` onto T12 specs, adds the `cpu_topology` platform seam and pure `stage_execution` planner, and cuts KV-page/state export-import and resident prefix cache / checkpoint import over (`68 -> 46`).
- **Why:** Retires `22` state/KV-page/resident-prefix/CacheGen bindings onto `skippy_api` and `skippy-api-rs`.
- **Tested:** `just skippy-api-verify`, `just llama-check`, and `skippy-runtime` KV/state tests on macOS arm64.
- **Not tested:** Linux (`linux_cpu_topology.cpp`) and Windows (`windows_cpu_topology.cpp`) builds.
- **Left out:** `stage_execution`, `VerifyCheckpointPool`, and native MTP cutover (PR 12).

### PR 12 — `feat/skippy-api-r4-exec-verify-sampling` (`5f1e0dad^..05275ec8`)
- **Base:** `feat/skippy-api-r4-4-kv-resident-prefix` | **Commits:** `5f1e0dad`, `decf9a0a`, `38616e99`, `67f0deec`, `ab258556`, `70db997d`, `e4ff060a`, `05275ec8`
- **What it adds:** Cuts `ChatSampler`, `stage_execution`, `VerifyCheckpointPool`, and native MTP draft/verify over to `skippy-api-rs`, retiring `20` bindings (`46 -> 26`) and deleting `8` patches (`107 -> 99`), plus Wave R5+ planning cards.
- **Why:** Completes host execution, sampling, and speculative verification migration off `skippy-ffi`.
- **Tested:** `just skippy-api-verify`, `just llama-check`, and `skippy-runtime` MTP/verify tests on macOS arm64.
- **Not tested:** Linux and Windows builds.
- **Left out:** Final `26` `skippy_*` bindings and `include/skippy/*` header retirement (PR 13).

*(Wave 4 Merge Gate: merge PRs 10–12 into `main` before opening Wave 5.)*

### PR 13 — `refactor/skippy-api-r4-retire-final-abi` (`6ed2dd01`)
- **Base:** `main` (post-W4) | **Commits:** `6ed2dd01`
- **What it adds:** Retires the final `26` `skippy_*` bindings (`26 -> 0`) and deletes all `include/skippy/*` headers onto upstream-prefixed `include/llama-{stage,state}.h` and `common/stage-chat.h` (`99 -> 94`).
- **Why:** Reaches the `0` `skippy_*` C ABI milestone so `skippy_api` and `skippy-api-rs` are the sole host runtime surface.
- **Tested:** `just skippy-api-verify`, `just llama-check`, `rg -c 'pub fn skippy_' crates/skippy-ffi/src/bindings/` (`0`), and `just embedding-contract-check` on macOS arm64.
- **Not tested:** Linux and Windows builds.
- **Left out:** Relocating `src/skippy/*` internals inside `llama_cpp/patches` (PR 14).

### PR 14 — `refactor/llama-relocate-skippy-internals` (`59589a53`)
- **Base:** `refactor/skippy-api-r4-retire-final-abi` | **Commits:** `59589a53`
- **What it adds:** Relocates `src/skippy/*` internals (`70 -> 0` files) to `src/llama-*` / `tests/stage/` and folds `R5-0`/`R5-1` test-only patches (`94 -> 87`).
- **Why:** Removes the `src/skippy/` namespace from `llama.cpp` and separates test-only churn from production fork patches.
- **Tested:** `just llama-prepare`, `just llama-check`, and `just skippy-api-verify` on macOS arm64.
- **Not tested:** Linux and Windows builds.
- **Left out:** Wave R4 Pro review guard hardening (PR 15).

### PR 15 — `fix/skippy-api-r4-review-guards` (`867f47d8`)
- **Base:** `refactor/llama-relocate-skippy-internals` | **Commits:** `867f47d8`
- **What it adds:** Closes all Wave R4 Pro review findings: restores `ModelOpenEventQueue`, Inkling MTP capture, atomic verify rollback, 64-bit header ABI fingerprint (`SKIPPY_EXPECTED_ABI_FINGERPRINT`), and `DiffusionResetGuard`.
- **Why:** Closes correctness, lifetime, and ABI-mismatch guards identified in the Wave R4 review before Wave R5 patch reduction.
- **Tested:** `just skippy-api-verify` and `just llama-check` on macOS arm64.
- **Not tested:** Linux and Windows builds.
- **Left out:** Out-of-tree `whisper.cpp` / `laya` extraction and Track 1 `WarningsAsErrors` (Wave 6).

*(Wave 5 Merge Gate: merge PRs 13–15 into `main` before opening Wave 6.)*

### PR 16 — `refactor/build-externalise-whisper` (`d31a0516` + `c6d0be2c` `I-1`)
- **Base:** `main` (post-W5) | **Commits:** `d31a0516` + `c6d0be2c` (`I-1` slice)
- **What it adds:** Deletes `ms/0008` and builds `whisper.cpp` out-of-tree against the built `ggml` targets in `scripts/build-llama.sh`, packaging sibling `libwhisper` in `scripts/package-native-runtime.sh` and linking fallback `libwhisper` dirs in `crates/skippy-ffi/build/native_link.rs` (`87 -> 86`).
- **Why:** Eliminates `WHOLE_ARCHIVE` inside `libllama` and keeps single-`ggml` linkage with zero runtime overhead.
- **Tested:** `just llama-prepare`, `just llama-check`, `just release-runtime-build`, and `just skippy-api-verify` on macOS arm64.
- **Not tested:** Linux ELF and Windows PE dynamic bundle loading for sibling `libwhisper`.
- **Left out:** Extracting `tools/laya` (PR 17).

### PR 17 — `refactor/skippy-api-externalise-laya` (`9853d65a` + `c6d0be2c` `I-2`, `I-7`)
- **Base:** `refactor/build-externalise-whisper` | **Commits:** `9853d65a` + `c6d0be2c` (`I-2`, `I-7` slices)
- **What it adds:** Extracts `tools/laya/*` into `skippy_api/src/laya/` (`skippy_laya`, `ggml`-direct) + pure-C POD `skippy_api/include/laya_c.h` (`A3`), shrinking `ms/0005` by ~2,400 LOC, validating all `laya_batch` interior pointers, and wiring `Skippy::Laya` into `skippy_api_tests`.
- **Why:** Removes ~2,400 lines of host Laya graph-building code from `llama_cpp/patches` with zero `llama_*` dependency.
- **Tested:** `just skippy-api-verify` (including `LayaCEncode.*` tests and `clang-tidy` `BoundaryIsolationCheck`), `just llama-prepare`, and `just llama-check` on macOS arm64.
- **Not tested:** Linux and Windows builds.
- **Left out:** Track 1 ABI/type/`QuiescedContext` guards and `WarningsAsErrors` (PR 18).

### PR 18 — `feat/skippy-api-track1-abi-tidy` (`0981c753`, `f9a509e1` + `c6d0be2c` `I-6`, `M-2`)
- **Base:** `refactor/skippy-api-externalise-laya` | **Commits:** `0981c753`, `f9a509e1` + `c6d0be2c` (`I-6`, `M-2` slices)
- **What it adds:** Closes Track 1 ABI/type/`QuiescedContext` guards (`20/20`), enforces `skippy-single-call-site` for `llama_*_seq_rm`, eliminates redundant `llama_synchronize` calls, fixes `NoRawPointerCheck` false positives, and promotes `WarningsAsErrors: '*'` across `skippy_api`.
- **Why:** Turns all previously demoted `clang-tidy` debt checks and `QuiescedContext` synchronise invariants into hard compile/lint errors.
- **Tested:** `just skippy-api-verify` (`WarningsAsErrors: '*'`, zero debt, ASan/UBSan + fuzzers, `skippy-api-rs` tests) on macOS arm64.
- **Not tested:** Linux and Windows builds.
- **Left out:** `llama_model_plugin_v1` SPI (PR 19).

*(Wave 6 Merge Gate: merge PRs 16–18 into `main` before opening Wave 7.)*

### PR 19 — `feat/skippy-api-model-plugin-spi` (`2b11727f`, `b80fb289`, `96b055d3` + `c6d0be2c` SPI hunks)
- **Base:** `main` (post-W6) | **Commits:** `2b11727f`, `b80fb289`, `96b055d3` + `c6d0be2c` (`B-1`, `B-2`, `I-3`, `I-4`, `I-5`, `M-3`, `M-4`, `REVIEW-R5-WAVE1.md`)
- **What it adds:** Adds `llama_model_plugin_v1` (`0066` / `0020` post-squash) with snapshot + tombstone unregistration safety, `llama_vocab_register_pre_tokenizer` with `override_builtin`, instance-owned `ChatParserRegistry`, `native-recipe.json` sync, and `MODEL-PLUGIN-SPI.md`.
- **Why:** Provides the plugin SPI needed to isolate custom/experimental model architectures and chat parsers from upstream `llama.cpp`.
- **Tested:** `just llama-prepare`, `just llama-check` (including `test-model-plugin` concurrent register/unregister & tombstone tests), and `just skippy-api-verify` on macOS arm64.
- **Not tested:** Linux and Windows builds.
- **Left out:** Core patch series squash (PR 20).

### PR 20 — `refactor/llama-r5-5-core-squash` (`21a7df9a` + `M-11` doc hunks)
- **Base:** `feat/skippy-api-model-plugin-spi` | **Commits:** `21a7df9a` + `RETIREMENT.md`/`KEEP-INTERNAL-REDUCTION.md` `M-11` hunks
- **What it adds:** Squashes `66` core patches into `20` atomic subsystem/upstream patches (`87 -> 41` hand-maintained total), preserving exact byte-identical `.deps/llama.cpp` `HEAD^{tree}` (`8c8856212c43c7a515c40812609e8052b5c21510`) and updating `RETIREMENT.md` / `KEEP-INTERNAL-REDUCTION.md`.
- **Why:** Collapses incremental fork history into 9 atomic subsystem series + 11 standalone upstream/SPI patches for clean rebases onto newer `llama.cpp`.
- **Tested:** `just llama-prepare` (`0` fuzz / `0` 3-way), `git -C .deps/llama.cpp rev-parse HEAD^{tree}` (`8c8856212c43c7a515c40812609e8052b5c21510`), and `just skippy-api-verify` on macOS arm64.
- **Not tested:** Linux and Windows builds.
- **Left out:** Batch 1–3 upstream `llama.cpp` PR queue staging (PR 21).

### PR 21 — `docs/llama-r5-4-upstream-prs` (`7507b4b6`, `4ead104b` + `M-10` `UPSTREAM.md` hunk)
- **Base:** `refactor/llama-r5-5-core-squash` | **Commits:** `7507b4b6`, `4ead104b` + `M-10` `UPSTREAM.md` hunk
- **What it adds:** Stages and CPU-verifies `11` non-proprietary upstream `llama.cpp` PRs (and documents `4` excluded candidates) against unpatched `918fe468d` in `skippy_api/upstream-prs/` and `skippy_api/UPSTREAM.md`, with post-`R5-5` source patch numbers and `RulesConsistency`-clean path citations.
- **Why:** Prepares clean, standalone upstream PR patches and briefs ready for `ggml-org/llama.cpp` submission without Skippy-internal symbols.
- **Tested:** `git apply --check` (`0` fuzz / `0` 3-way) onto `918fe468d`, upstream CPU compile (`llama-server` + `llama-cli`), `test-grammar-trigger-patterns`, `test-top-p-growth`, `test-chat`, and `RulesConsistency.CitedPathsExist` on macOS arm64.
- **Not tested:** CUDA (`03`, `05`), Metal (`04`, `08`), and Vulkan (`06`) upstream builds.
- **Left out:** Submitting PRs to `ggml-org/llama.cpp` and Batch 4–5 medium PRs (`R5-6`).

*(Wave 7 Merge Gate: merge PRs 19–21 into `main` before opening Wave 8.)*

### PR 22 — `refactor/skippy-api-file-mapping-seam` (`61cb15d8` + `I-3`/`I-4`/`I-5`/`M-12`)
- **Base:** `main` (post-W7) | **Commits:** `61cb15d8` + Wave R5-2 `I-3`/`I-4`/`I-5`/`M-12` hunks
- **What it adds:** Extracts the build-selected `skippy::platform::FileMapping` seam (`src/platform/file_mapping.h`, `posix_file_mapping.cpp` with `O_RDONLY | O_CLOEXEC`, `windows_file_mapping.cpp` with `FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE` and `GetFileType != FILE_TYPE_DISK` rejection), adds `utf8_to_path()` in `model_inventory.h` (zero `#ifdef` / zero POSIX headers outside `src/platform/`), and documents the GNU `ld` archive link-order invariant (`PLATFORM.md` Issues 1 & 3).
- **Why:** Eliminates unconditional POSIX headers from `model_inventory.h`, fixes Windows `CP_ACP` path decoding and named-pipe/share-mode hazards, and pins link-order invariants in build manifests.
- **Tested:** `just skippy-api-verify` (`InventoryParser.*`, `Sha256MatchesReferenceDigests`, ASan `fuzz_inventory` directory seed, `clang-tidy` `WarningsAsErrors: '*'`, and `rg` `#include <(fcntl|sys/|unistd)` / OS `#ifdef` gates) on macOS arm64.
- **Not tested:** Linux GNU `ld` link (`PLATFORM.md` Issue 3) and Windows MSVC/`clang-cl` compile & non-ASCII path test (`PLATFORM.md` Issues 1, 5, 6).
- **Left out:** Automated `dynamic_stubs.cpp` verification gate (PR 23).

### PR 23 — `feat/ci-dynamic-stubs-gate` (`56aa93e9` + `I-6`/`I-7`/`I-8`/`M-14` + `REVIEW-R5-WAVE2.md`)
- **Base:** `refactor/skippy-api-file-mapping-seam` | **Commits:** `56aa93e9` + Wave R5-2 `I-6`/`I-7`/`I-8`/`M-14` hunks + `REVIEW-R5-WAVE2.md`
- **What it adds:** Adds `scripts/check-dynamic-stubs.py` (`R1b` Option 1) checking zero duplicate stubs, exact `#include "..."` header coverage from `dynamic_stubs.cpp`, and 100% `nm -u` coverage across `libskippy_llama.a`, `libskippy_laya.a`, `libskippy_core.a`, and `bridge.cpp` / `events_bridge.cpp` / `receipts_bridge.cpp` objects, wired into `Justfile:skippy-api-verify` alongside `cargo check --manifest-path skippy-api-rs/Cargo.toml --locked --features skippy-sys/dynamic-loader`, plus `skippy_api/AGENTS.md` and `skippy_api/cards/REVIEW-R5-WAVE2.md`.
- **Why:** Guarantees `dynamic_stubs.cpp` never drifts from `libskippy_llama.a`, `libskippy_laya.a`, `skippy_core`, or the `cxx` bridge across `llama.cpp` bumps.
- **Tested:** Full `just skippy-api-verify` (`format`, `clang-tidy` `WarningsAsErrors: '*'`, `check-dynamic-stubs.py` on both `target/skippy-api-verify` and `skippy-api-rs/target` after `dynamic-loader` `cargo check`, `ctest` incl. `RulesConsistency`, ASan/UBSan + fuzzers, and `skippy-api-rs` tests) on macOS arm64.
- **Not tested:** Linux ELF and Windows PE builds of `check-dynamic-stubs.py`.
- **Left out:** Automated CI packaging (`scripts/ci-crates.py` §2 fix, landed in PR 3).

---

## 4. `c6d0be2c` Partition Across PRs 16–19 During Rebase

`c6d0be2c` (`fix(skippy-api,llama): close Wave R5 Pro review findings`) spans four Wave 6–7 capabilities. During rebase, apply each file subset cleanly to its owning PR (never cherry-pick `c6d0be2c` wholesale onto a single PR):

| Target PR | `c6d0be2c` Findings | Exact Paths to Extract (`git checkout c6d0be2c -- <paths>`) |
|---|---|---|
| **PR 16** (`refactor/build-externalise-whisper`) | `I-1` (`dynamic_whisper_dir` link search) | `crates/skippy-ffi/build/native_link.rs` |
| **PR 17** (`refactor/skippy-api-externalise-laya`) | `I-2` (`laya_batch` null checks, `Skippy::Laya` tests) + `I-7` (scoped `laya/.clang-tidy`) | `skippy_api/CMakeLists.txt`, `skippy_api/src/laya/.clang-tidy`, `skippy_api/src/laya/laya.cpp`, `skippy_api/tests/laya_test.cpp` |
| **PR 18** (`feat/skippy-api-track1-abi-tidy`) | `I-6` (`quiesced_diffusion_device_sample` + `skippy-single-call-site`) + `M-2` (single-quiesce export) | `skippy_api/include/llama/quiesced_context.h`, `skippy_api/src/llama/.clang-tidy`, `skippy_api/src/llama/kv_pages.cpp`, `skippy_api/benchmarks/ffi_vs_api_benchmark.cpp` |
| **PR 19** (`feat/skippy-api-model-plugin-spi`) | `B-1`, `B-2`, `I-3`, `I-4`, `I-5`, `M-3`, `M-4` (Model Plugin SPI + `REVIEW-R5-WAVE1.md`) | `llama_cpp/patches/0066-llama-add-model-plugin-registry-and-virtual-memory.patch`, `llama_cpp/patches/generated/0081-family-unmapped.patch`, `llama_cpp/patches/generated/series.json`, `crates/skippy-api/src/native-recipe.json`, `skippy_api/src/chat_parser_registry.cpp`, `skippy_api/cards/MODEL-PLUGIN-SPI.md`, `skippy_api/cards/REVIEW-R5-WAVE1.md` |

---

## 5. Rebase / Merge Execution Commands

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
git -C ../wt-pr3 cherry-pick cb964929^..6aaaf93d f5b2e475
# Verify PR 3: just skippy-api-verify && just release-crates plan && just embedding-contract-check

# After Wave 1 merges into main, repeat the same 3-deep worktree pattern per wave:
# Wave 2: PR 4 (6b044dbc 4cd188ca) -> PR 5 (c954244a^..9506e17d) -> PR 6 (f2674408^..9ebe7e0e)
# Wave 3: PR 7 (59ffac52^..cd07c406) -> PR 8 (03884450^..3a5e1bae) -> PR 9 (e163bf53^..2cd0e76a)
# Wave 4: PR 10 (3a8f8223^..84840b70) -> PR 11 (1194a85b^..3acc044a) -> PR 12 (5f1e0dad^..05275ec8)
# Wave 5: PR 13 (6ed2dd01) -> PR 14 (59589a53) -> PR 15 (867f47d8)
# Wave 6: PR 16 (d31a0516 + c6d0be2c I-1) -> PR 17 (9853d65a + c6d0be2c I-2/I-7) -> PR 18 (0981c753 f9a509e1 + c6d0be2c I-6/M-2)
# Wave 7: PR 19 (2b11727f b80fb289 96b055d3 + c6d0be2c SPI) -> PR 20 (21a7df9a + M-11) -> PR 21 (7507b4b6 4ead104b + M-10)
# Wave 8: PR 22 (61cb15d8 + I-3/I-4/I-5/M-12) -> PR 23 (56aa93e9 + I-6/I-7/I-8/M-14/REVIEW-R5-WAVE2)
```
