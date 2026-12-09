# LEAD REVIEW CARD — Wave R4 Slice 2 (`skippy_api` Signals, System One, Causal Readout, Sampling Policy & 5-Binding Patch Retirement)

*Executed by the **Lead Agent** (Antigravity) after each worker turn and before any checkpoint commit on `feat/skippy-api-r1-r2`.*

## Scope
- **Wave A (parallel workers, `flash_lite`):**
  - `R4-2A` (`flash_lite`): Pure + native generation signals (`include/signals.h`, `src/signals.cpp`, `include/llama/signals.h`, `src/llama/signals.cpp`, `tests/signals_test.cpp`) backed by Accelerate/tiled `skippy::logit_entropy` (`include/logit_math.h`) + `cxx` opaque `BorrowedLlamaContext` & Rust `skippy` bindings + `integration.rs` tests.
  - `R4-2B` (`flash_lite`): Pure C++23 System One slot validation and label softmax (`include/system_one.h`, `src/system_one.cpp`, `tests/system_one_test.cpp`).
  - `R4-2C` (`flash_lite`): Pure C++23 sampling policy equivalence, chain-reuse, and suppress/EOG bias-merging foundation (`include/sampling_policy.h`, `src/sampling_policy.cpp`, `tests/sampling_policy_test.cpp`).
- **Wave B (serial worker, `flash`):**
  - `R4-2D` (`flash`): Delete `model_support/0005`, shrink `model_support/0004` to `llama_diffusion_canvas_length` in `include/llama.h` + `src/models/diffusion-gemma.cpp`, remove `include/skippy/signals.h` & `signal_history` & `skippy_session_{last_token_signal,signal_window}` & `SKIPPY_FEATURE_GENERATION_SIGNALS` from `0001`/`0002`/`0007`/`0015`/`0020`/`ms/0010`/`ms/0026`, add `llama_model_has_causal_attn` in `0010` and remove `skippy_model_supports_causal_readout`, add native `llama/system_one.{h,cpp}` + update `llama/causal_readout.{h,cpp}` + `dynamic_stubs.cpp` + `cxx` bindings, cut `crates/skippy-runtime/src/{native.rs,session.rs,types.rs,...}` over to `skippy` (`skippy-api-rs`), retire 5 `skippy-ffi` bindings (`118 -> 113`) + `FEATURE_GENERATION_SIGNALS` + `FEATURE_SYSTEM_ONE`, regenerate `bindings/skippy.rs` (LLVM 22 pin), `docs/native-api.md`, `native-recipe.json`, and `skippy_api/RETIREMENT.md`.

---

## Phase 1 — Containment & Anti-Cheating (Every Worker Diff)
- [ ] `git -C <WT> status --short` and `git -C <WT> diff --name-only` stay strictly inside the card's allowed file list; zero stray untracked files.
- [ ] Phase A workers (`R4-2A`, `R4-2B`, `R4-2C`) made **zero** edits under `llama_cpp/patches/` or `crates/`.
- [ ] Zero bare `NOLINT(` (every suppression has `: reason`).
- [ ] Zero `std::mutex` / `std::lock_guard` / `std::unique_lock` / `std::condition_variable` in `skippy_api/` (`skippy-no-mutex`).
- [ ] Zero OS `#ifdef`s (`#ifdef _WIN32`, `#ifdef _MSC_VER`, `#ifdef __APPLE__`, `#ifdef __linux__`, `#ifdef _FILE_OFFSET_BITS`) in `skippy_api/{include,src}`.
- [ ] Zero weakened/deleted assertions, zero skipped tests, zero new Python scripts.

---

## Phase 2 — Deep C++23, Type Safety, `cxx`, & Linker Audit

### 2A. C++23 Type Safety & Lifetimes (`R4-2A`, `R4-2B`, `R4-2C`, `R4-2D`)
- [ ] **T12 ("Strings are not types")**: closed enums and bounded value types (`SignalError`, `SignalWindowSize` with private constructor + negative `static_assert`s, `SystemOneErrorCode`, `SystemOneReadPlan` with private constructor + negative `static_assert`, `MirostatMode`, `SamplingPolicyError`, `SamplingFlags`).
- [ ] Owning members declared **before** any views/spans into them (reverse destruction order); borrow-returning methods (`active_canvas_positions()`, `slots()`, etc.) are `&`-qualified with `&& = delete` (`SKIPPY_DELETE`).
- [ ] Native handles (`llama_batch`) and diffusion phase/SC state wrapped in RAII guards in the same scope they are acquired.
- [ ] `signals.cpp` delegates normaliser & Shannon entropy to `skippy::logit_entropy` (`include/logit_math.h`) and preserves exact legacy top-1/top-2 tie-breaking and window repetition semantics.
- [ ] `bridge.cpp` uses opaque `BorrowedLlamaModel` and `BorrowedLlamaContext` pointers across `cxx` (zero `reinterpret_cast` int-to-ptr), wraps every `noexcept` method in `guarded<T>`, uses `rust::String::lossy`, and allocates nothing in OOM arms.

### 2B. Dynamic-Loader & `SKIPPY_SYS_CORE_ONLY` Invariants (`R4-2A`, `R4-2D`)
- [ ] `dynamic_stubs.cpp` covers **100%** of undefined `ggml_*`/`gguf_*`/`llama_*`/`skippy_*`/`whisper_*`/`laya_c_*` symbols referenced by `libskippy_llama.a` (verified with `nm -u`).
- [ ] Optional `SKIPPY_SYS_DIFFUSION_ENTRY_POINTS` (`llama_diffusion_*`) + `skippy_sys_dynamic_diffusion_available()` and optional `llama_model_has_causal_attn` allow older external `libllama` binaries to bind cleanly and return `Unsupported`/`false`.
- [ ] `SKIPPY_SYS_CORE_ONLY=1` (`scripts/embedding-consumer.py check`) builds and passes cleanly.

### 2C. 5-Binding Patch Retirement & Cutover Invariants (`R4-2D`)
- [ ] `llama_cpp/patches/model_support/0005-skippy-query-diffusion-canvas-length.patch` is **deleted**.
- [ ] Shrunk `model_support/0004` removes `include/skippy/system_one.h`, `src/skippy/system_one.cpp`, `SKIPPY_FEATURE_SYSTEM_ONE`, and exports only `LLAMA_API int32_t llama_diffusion_canvas_length(const struct llama_model * model)`.
- [ ] `0001`/`0002`/`0007`/`0015`/`0020`/`ms/0010`/`ms/0026` remove `include/skippy/signals.h`, `signal_history`, `skippy_compute_token_signal*`, `skippy_record_signal`, `skippy_session_{last_token_signal,signal_window}`, and `SKIPPY_FEATURE_GENERATION_SIGNALS`.
- [ ] `0010` exports `LLAMA_API bool llama_model_has_causal_attn(const struct llama_model * model)` and removes `skippy_model_supports_causal_readout` from `include/skippy/execution.h`.
- [ ] Final `SKIPPY_ABI_VERSION_PATCH` in `include/skippy/common.h` remains `81`; `just llama-prepare` replays the full patch queue with **0 errors and 0 fuzz**.
- [ ] `nm -gU libllama.dylib` exports `_llama_diffusion_canvas_length` and `_llama_model_has_causal_attn`, and **0** retired symbols (`skippy_session_last_token_signal`, `skippy_session_signal_window`, `skippy_system_one_canvas_length`, `skippy_system_one_read`, `skippy_model_supports_causal_readout`).
- [ ] `rg -m 20 'skippy_session_last_token_signal|skippy_session_signal_window|skippy_system_one_canvas_length|skippy_system_one_read|skippy_model_supports_causal_readout|FEATURE_GENERATION_SIGNALS|FEATURE_SYSTEM_ONE' crates/ llama_cpp/patches/` returns **0** hits.
- [ ] `LIBCLANG_PATH=/opt/homebrew/opt/llvm@22/lib SKIPPY_FFI_BINDGEN=check cargo check -p skippy-ffi` passes (`113` bindings); `docs/native-api.md`, `crates/skippy-api/src/native-recipe.json`, and `skippy_api/RETIREMENT.md` (`118 -> 113` bindings, `112 -> 111` patches) updated in the same commit.

---

## Phase 3 — Lead Full Workspace Gates
- [ ] `LLAMA_STAGE_USE_SCCACHE=0 just skippy-api-checkpoint` on every commit (format, tidy plugin + `clang-tidy` incl. `bridge.cpp` + debt/NOLINT, CMake `ctest`, `skippy-api-asan`, `skippy-api-rs` `fmt`/`clippy`/`test`).
- [ ] `LIBCLANG_PATH=/opt/homebrew/opt/llvm@22/lib just llama-check` (Metal, `BypassSandbox: true` — wait for completion before running sandboxed `cargo`).
- [ ] `LLAMA_STAGE_USE_SCCACHE=0 cargo test --locked -p skippy-ffi -p skippy-runtime --no-default-features`.
- [ ] Real-model `qwen35-4b` signal parity tests (`mixed_prefill_decode_matches_serial_when_model_is_configured` and `legacy_batched_decode_preserves_lazy_token_signals_when_model_is_configured`).
- [ ] `LLAMA_STAGE_USE_SCCACHE=0 just skippy-cli-build` + `otool -L target/debug/skippy` (**0** llama/ggml/whisper dylibs).
- [ ] `LLAMA_STAGE_USE_SCCACHE=0 cargo check --locked --offline -p skippy-api -p skippy-inference-api -p skippy-serving --features skippy-api/dynamic-native-runtime`.
- [ ] `UV_CACHE_DIR=/tmp/uv-cache TMPDIR=/tmp uv run scripts/embedding-consumer.py check`.
- [ ] Fast-forward `feat/skippy-api-wave2-base` to match `feat/skippy-api-r1-r2`; **stop before `git push`**.

---

## Pre-Submit Review Report Template
```text
PRE-SUBMIT REVIEW @ <head-sha> (base: 9ebe7e0e, unpushed)

| Card | Model | Commit | Gates (fmt/tidy/ctest/asan/rust) | C++23 & Linker Audit | Patch-Retire Gate | Status |
|---|---|---|---|---|---|---|
| ...  | ...   | ...    | ...                              | ...                  | ...               | ...    |
```
