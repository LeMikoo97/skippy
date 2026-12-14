# LEAD REVIEW CARD — Wave R1 + R2 (`skippy_api` Single-Closure Seam & Whisper ASR Retirement)

*Executed by the **Lead Agent** (Antigravity) after each `zai-worker` turn and before any checkpoint commit on `feat/skippy-api-r1-r2`.*

## Scope
- **Wave A (parallel workers):** `R1-A` (`062463fa` facade contracts + `cxx` bridge + A/B rows), `R1-B` (single-closure static seam + `dynamic-loader` shim), `R2-A` (Whisper ASR + `miniaudio` C++23 port).
- **Wave B (serial worker):** `R2-B` (`speech_recognition.rs` cutover + `model_support/0009` shrink to build-only CMake + `skippy-ffi` bindgen regen + `native-recipe.json` + `RETIREMENT.md`).

---

## Phase 1 — Containment & Anti-Cheating (Every Worker Diff)
- [ ] `git -C <WT> status --short` and `git -C <WT> diff --name-only` stay strictly inside the card's allowed file list; zero stray untracked files.
- [ ] Phase A workers (`R1-A`, `R1-B`, `R2-A`) made **zero** edits under `llama_cpp/patches/` or `.deps/llama.cpp`.
- [ ] Zero bare `NOLINT(` (every suppression has `: reason`).
- [ ] Zero `std::mutex` / `std::lock_guard` / `std::unique_lock` in `skippy_api/` (`skippy-no-mutex`).
- [ ] Zero weakened/deleted assertions, zero skipped tests, zero new Python scripts.

---

## Phase 2 — Deep C++23, `cxx`, & Linker Audit

### 2A. C++23 Correctness & Lifetimes (`R1-A`, `R2-A`)
- [ ] Owning members declared **before** any views/spans into them (reverse destruction order).
- [ ] Move-only owners pairing handle/buffer + scalar length implement custom `noexcept` move with `std::exchange(..., 0)`.
- [ ] Every borrow-returning method is `&`-qualified with `&& = delete`.
- [ ] Every native handle (`skippy_error*`, `skippy_model*`, `skippy_session*`, `llama_context*`, `whisper_context*`, `whisper_state*`) is wrapped in RAII (`ErrorSlot` / `std::unique_ptr`) in the **same statement** it is created, before any throwing `std::string` allocation.
- [ ] Wave 1B RAII wrappers (`staged.cpp`) and Wave 2 vectorised `ArgmaxPlan` (`argmax_sampling.cpp`) / stack `causal_readout.cpp` are preserved intact when reconciling `062463fa`.
- [ ] `skippy-sys/cpp/bridge.cpp` wraps every `noexcept` method in `guarded<T>`, populates `.error = error_text(...)` on every failure struct, uses `tokens_as_native` (zero per-call `Vec`/`std::vector` copies), uses `rust::String::lossy`, allocates nothing in OOM arms, and uses `checked_mul` before sizing Rust output `Vec`s.

### 2B. R1 Single-Closure & Dynamic-Loader Invariants (`R1-B`)
- [ ] `SKIPPY_PREBUILT_LLAMA=OFF` default preserves standalone `skippy_api` CMake and `just skippy-api-verify` unchanged.
- [ ] Static mode (`not(feature = "dynamic-native-runtime")`, `skippy/shared-stage-closure`): `skippy-sys/build.rs` emits **zero** `llama`/`ggml`/`whisper` static archives; `crates/skippy-runtime` binds one static closure via `skippy-ffi/build/native_link.rs`; `cargo test -p skippy-runtime --test single_closure_smoke` passes on Metal & CPU with zero duplicate backend registration or linker warnings.
- [ ] Dynamic mode (`--features dynamic-native-runtime`, `skippy/dynamic-loader`):
  - `otool -L target/debug/skippy` (from `just skippy-cli-build`) shows **zero** `LC_LOAD_DYLIB` on `libllama` or `libggml`.
  - `cargo check --locked --offline -p skippy-api -p skippy-inference-api -p skippy-serving --features skippy-api/dynamic-native-runtime` succeeds offline without building `llama.cpp`.
  - `dynamic_stubs.cpp` stores resolved pointers in `std::atomic` (`release`/`acquire`), covers 100% of undefined `llama_*`/`ggml_*`/`skippy_*`/`whisper_*` symbols referenced by `libskippy_llama.a` (verified with `nm -u`), and prints a diagnostic + `std::abort()` rather than calling `nullptr` if invoked before runtime load.
  - Optional `whisper_*` symbols resolve cleanly so `asr_supported()` reports `false` when a dynamic bundle omits Whisper.

### 2C. R2 Whisper ASR & Patch-Retirement Invariants (`R2-A`, `R2-B`)
- [ ] Pure half (`include/asr.h`, `src/asr.cpp`) has zero `llama.h`, `whisper.h`, or `miniaudio.h` includes and passes `just skippy-api-asan` (`SKIPPY_BUILD_LLAMA=OFF`).
- [ ] Native half (`src/llama/asr.cpp`) uses `SYSTEM PRIVATE` includes for `vendor/miniaudio` and `whisper.h`, `SKIP_UNITY_BUILD_INCLUSION ON`, `std::atomic_flag` (never `std::mutex`) in `route_whisper_logs()`, `MA_MAX_FILTER_ORDER` resampling, 30-minute (`28,800,000` sample) streaming cap, and `catch_unwind` abort trampoline parity with legacy `speech_recognition.rs`.
- [ ] Shrunk `model_support/0009` keeps only the `SKIPPY_WHISPER_SOURCE_DIR` CMake block and links `whisper` via `$<IF:$<BOOL:${BUILD_SHARED_LIBS}>,$<LINK_LIBRARY:WHOLE_ARCHIVE,whisper>,whisper>` so `libllama.dylib` continues exporting `whisper_*` in dynamic bundles.
- [ ] `just llama-prepare` replays the full patch queue with zero errors/fuzz.
- [ ] `SKIPPY_FFI_BINDGEN=check cargo check -p skippy-ffi` and `just llama-check` pass; `crates/skippy-api/src/native-recipe.json` is updated in the same commit.
- [ ] `rg 'skippy_asr_|FEATURE_SPEECH_RECOGNITION' crates/ llama_cpp/patches/` returns **0** hits.
- [ ] `skippy_api/RETIREMENT.md` records `ms/0009` host ABI retired and `skippy-ffi` binding count updated (`158 -> 147`).

---

## Phase 3 — Lead Full Gates & Idle-Host Trace-Model A/B
- [ ] `just skippy-api-verify` (format, tidy plugin + `clang-tidy` incl. `bridge.cpp` + debt/NOLINT, CMake `ctest` incl. `RulesConsistency` 5/5, `skippy-api-asan` + fuzz corpora, `skippy-api-rs` `fmt`/`clippy`/`test`).
- [ ] Idle-host interleaved A/B (`--benchmark_repetitions=15 --benchmark_enable_random_interleaving=true`, `/tmp/skippy-bench.lock`):
  - `causal_scores`, `verify_rollback`, `sampling_argmax_select` against trace-selected hybrid recurrent `qwen35-4b` (`UnifiedReward-Edit-qwen35-4b.i1-IQ2_M.gguf`, 248k vocab + active Gated DeltaNet `n_rs_seq`).
  - `expert_placement` against routed-MoE `qwen2moe` fixture (`skippy-model-fixture-generator --arch qwen2moe --seed 1`, active `ffn_*_exps`).
- [ ] Workspace gates on final SHA: `just llama-check`, `cargo test --locked -p skippy-ffi -p skippy-runtime --no-default-features`, `just skippy-cli-build` + `otool -L`, `cargo check`/`clippy --locked --offline ... --features skippy-api/dynamic-native-runtime`.
- [ ] Every commit checkpointed via `just skippy-api-checkpoint`; **stop before `git push`**.

---

## Pre-Submit Review Report Template
```text
PRE-SUBMIT REVIEW @ <head-sha> (base: 2891a9ed, unpushed)

| Card | Commit | Gates (fmt/tidy/ctest/asan/rust) | C++23 & Linker Audit | Patch-Retire Gate | A/B Verdict | Status |
|---|---|---|---|---|---|---|
| ...  | ...    | ...                              | ...                  | ...               | ...         | ...    |
```
