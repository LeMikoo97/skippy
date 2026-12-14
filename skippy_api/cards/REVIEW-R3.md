# LEAD REVIEW CARD — Wave R3 (`skippy_api` Clef, N-gram, Devices, Logprobs, Task Pool & 13-Binding Patch Retirement)

*Executed by the **Lead Agent** (Antigravity) after each `zai-worker` turn and before any checkpoint commit on `feat/skippy-api-r1-r2`.*

## Scope
- **Wave A (parallel workers):**
  - `R3-A`: Pure C++23 Clef prompt planner (`include/clef.h`, `src/clef.cpp`, `tests/clef_test.cpp`).
  - `R3-B`: Pure C++23 zero-copy N-gram cache (`include/ngram_cache.h`, `src/ngram_cache.cpp`, `tests/ngram_cache_test.cpp`, `ngram_cache_draft` A/B) + Native backend device discovery (`include/llama/devices.h`, `src/llama/devices.cpp`) + `cxx` bindings + `dynamic_stubs.cpp` additions.
  - `R3-C`: Pure C++23 `logit_math`-backed per-token logprobs (`include/logprobs.h`, `src/logprobs.cpp`, `tests/logprobs_test.cpp`, `token_logprobs` A/B) + Lock-free C++23 task pool & sample executor (`include/task_pool.h`, `src/task_pool.cpp`, `include/sample_executor.h`, `tests/task_pool_test.cpp`) + `cxx` bindings.
- **Wave B (serial worker):**
  - `R3-D`: Shrink `model_support/0012` (778 → ~20 lines, exporting `extern "C" LLAMA_API bool llama_batch_ext_set_decision_order` in `include/llama.h`), remove `skippy_ngram_cache_*` from `0001`/`0005`, remove `skippy_backend_device_*` from `0001`/`0002` (and update `0013` test), add native `llama/clef.{h,cpp}` (`SKIPPY_USE_EXTERNAL_JINJA` seam) + `cxx` Clef bindings + `dynamic_stubs.cpp`, cut `crates/skippy-runtime/src/{clef,ngram,devices}.rs` over to `skippy` (`skippy-api-rs`), retire 13 `skippy-ffi` bindings (`147 -> 134`) + `FEATURE_CLEF_DECISIONS`, regenerate `bindings/skippy.rs` (LLVM 22 pin), `docs/native-api.md`, `native-recipe.json`, and `skippy_api/RETIREMENT.md`.

---

## Phase 1 — Containment & Anti-Cheating (Every Worker Diff)
- [ ] `git -C <WT> status --short` and `git -C <WT> diff --name-only` stay strictly inside the card's allowed file list; zero stray untracked files.
- [ ] Phase A workers (`R3-A`, `R3-B`, `R3-C`) made **zero** edits under `llama_cpp/patches/` or `crates/`.
- [ ] Zero bare `NOLINT(` (every suppression has `: reason`).
- [ ] Zero `std::mutex` / `std::lock_guard` / `std::unique_lock` in `skippy_api/` (`skippy-no-mutex`).
- [ ] Zero OS `#ifdef`s (`#ifdef _WIN32`, `#ifdef __APPLE__`, `#ifdef __linux__`) in `skippy_api/{include,src}`.
- [ ] Zero weakened/deleted assertions, zero skipped tests, zero new Python scripts.

---

## Phase 2 — Deep C++23, Type Safety, `cxx`, & Linker Audit

### 2A. C++23 Type Safety & Lifetimes (`R3-A`, `R3-B`, `R3-C`, `R3-D`)
- [ ] **T12 ("Strings are not types")**: no bare stringly-typed selectors or narrow-path helpers; bounded value types (`NgramWindow` `1..=4`, `TopLogprobCount` `0..=20`, `ClefOrder`, `ClefErrorCode`, `BackendDeviceType`, `BackendDeviceCap`) with private constructors and negative `static_assert`s.
- [ ] Owning members declared **before** any views/spans into them (reverse destruction order).
- [ ] Borrow-returning methods (`TokenLogprobs::top_entries()`, `ClefModel::info()`, etc.) are `&`-qualified with `&& = delete`.
- [ ] Native handles (`llama_model*`, `llama_context*`, `llama_batch_ext*`) wrapped in RAII in the same statement they are created.
- [ ] `NgramCache::draft_after` is `const` and performs **zero** `history_` vector copies (virtual view over `history_`, `continuation_prefix`, `draft`).
- [ ] `compute_token_logprobs` uses Wave 2's L1-tiled `skippy::log_sum_exp` (no 2-pass scalar loop) and matches `double` reference parity on extreme logits, `-inf` masks, NaN/`+inf` rejection, and tie-breaking.
- [ ] `TaskPool` uses C++23 `std::atomic` + `wait()`/`notify_all()` (zero `std::mutex`), honours `0041` helper-active-run invariant, lazily starts helpers, and propagates first task exception cleanly under ASAN/UBSAN.
- [ ] `skippy-sys/cpp/bridge.cpp` wraps every `noexcept` method in `guarded<T>`, populates `.error = error_text(...)`, uses `tokens_as_native` (zero per-call copies), uses `rust::String::lossy`, and allocates nothing in OOM arms.

### 2B. Single-Definition Jinja & Dynamic-Loader Invariants (`R3-B`, `R3-D`)
- [ ] `SKIPPY_USE_EXTERNAL_JINJA` defaults to `OFF` (standalone `skippy_api` & `dynamic-loader` build `skippy_clef_jinja` OBJECT sources); `skippy-sys/build.rs` sets `-DSKIPPY_USE_EXTERNAL_JINJA=ON` only when `shared-stage-closure` is enabled and `dynamic-loader` is disabled so `libllama-common.a` provides the single `jinja::*` definition in static builds.
- [ ] `dynamic_stubs.cpp` covers **100%** of undefined `ggml_*`/`llama_*`/`skippy_*`/`whisper_*` symbols referenced by `libskippy_llama.a` (verified with `nm -u`).
- [ ] `SKIPPY_SYS_CORE_ONLY=1` (`scripts/embedding-consumer.py check`) builds and passes with `NgramCache` and `compute_token_logprobs` available in core-only mode.

### 2C. 13-Binding Patch Retirement & Cutover Invariants (`R3-D`)
- [ ] Shrunk `model_support/0012` keeps only the `extern "C"` declaration of `enum llama_decision_order` + `llama_batch_ext_set_decision_order` in `include/llama.h` (removing duplicate from `src/llama-ext.h`); `nm -gU libllama.dylib` exports `_llama_batch_ext_set_decision_order` and **0** `skippy_clef_`, `skippy_ngram_cache_`, or `skippy_backend_device_` symbols.
- [ ] `just llama-prepare` replays the full patch queue with zero errors and zero fuzz.
- [ ] `crates/skippy-runtime/src/{clef.rs,ngram.rs,devices.rs}` have **0** `skippy_ffi` calls; `ClefModel` preserves `Send + Sync` (`std::sync::Mutex<skippy::ClefModel>`) and `DecisionError::InvalidRequest` mapping.
- [ ] `rg -m 20 'skippy_clef_|FEATURE_CLEF_DECISIONS|skippy_ngram_cache_|skippy_backend_device_' crates/ llama_cpp/patches/` returns **0** hits.
- [ ] `LIBCLANG_PATH=/opt/homebrew/opt/llvm@22/lib SKIPPY_FFI_BINDGEN=check cargo check -p skippy-ffi` passes; `docs/native-api.md`, `crates/skippy-api/src/native-recipe.json`, and `skippy_api/RETIREMENT.md` (`147 -> 134`) updated in the same commit.

---

## Phase 3 — Lead Full Gates & Idle-Host Trace-Model A/B
- [ ] `just skippy-api-verify` (format, tidy plugin + `clang-tidy` incl. `bridge.cpp` + debt/NOLINT, CMake `ctest` incl. `RulesConsistency`, `skippy-api-asan` + fuzz corpora, `skippy-api-rs` `fmt`/`clippy`/`test`).
- [ ] Idle-host interleaved A/B (`--benchmark_repetitions=15 --benchmark_enable_random_interleaving=true`, `/tmp/skippy-bench.lock`):
  - `token_logprobs` on trace-selected `qwen35-4b` (`UnifiedReward-Edit-qwen35-4b.i1-IQ2_M.gguf`, 248,320 vocab, `top_logprobs = 20`).
  - `ngram_cache_draft` on 4,096-token and 16,384-token histories.
- [ ] Workspace gates on final SHA: `just llama-check`, `cargo test --locked -p skippy-ffi -p skippy-runtime --no-default-features`, `just skippy-cli-build` + `otool -L` (`0` llama/ggml/whisper dylibs), `cargo check --locked --offline -p skippy-api -p skippy-inference-api -p skippy-serving --features skippy-api/dynamic-native-runtime`, `scripts/embedding-consumer.py check`.
- [ ] Every commit checkpointed via `just skippy-api-checkpoint`; **stop before `git push`**.

---

## Pre-Submit Review Report Template
```text
PRE-SUBMIT REVIEW @ <head-sha> (base: c954244a, unpushed)

| Card | Commit | Gates (fmt/tidy/ctest/asan/rust) | C++23 & Linker Audit | Patch-Retire Gate | A/B Verdict | Status |
|---|---|---|---|---|---|---|
| ...  | ...    | ...                              | ...                  | ...               | ...         | ...    |
```
