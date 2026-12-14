# LEAD REVIEW CARD — Wave R4 Slice 3A (`skippy_api` Borrowed Workloads, `StagePlanner` `cxx` Cutover, Session State Machine & 5-Binding Patch Retirement)

*Executed by the **Lead Agent** (Antigravity) after each worker turn and before any checkpoint commit on `feat/skippy-api-r1-r2`.*

## Scope
- **Wave A (parallel workers, `flash_lite`):**
  - `R4-3A-1` (`flash_lite`): Native borrowed-context workloads (`include/llama/workloads.h`, `src/llama/workloads.cpp`, `tests/workloads_test.cpp`) + `cxx` bindings + `dynamic_stubs.cpp` + Rust `skippy` API (`borrowed_model_workload_info`, `borrowed_session_{embed,rerank,encode_prompt}`).
  - `R4-3A-2` (`flash_lite`): Expose existing `skippy::llama::StagePlanner` / `StagePlanHandle` / `validate_chain` as a single synchronous `plan_gguf_stages(...)` call across `cxx` (`skippy-api-rs/skippy-sys` + `skippy-api-rs/skippy` + `integration.rs`).
  - `R4-3A-3` (`flash_lite`): Pure C++23 `SessionPosition`, `VerifyRollbackCounters`, and `SessionState` state machine (`include/session_state.h`, `src/session_state.cpp`, `tests/session_state_test.cpp`) ready for Slice 3B.
- **Wave B (serial worker, `flash`):**
  - `R4-3A-D` (`flash`): Add `LLAMA_API bool llama_model_has_classifier_head(const struct llama_model * model)` in `include/llama.h` + `src/llama-model.cpp`, delete `include/skippy/workloads.h`, `src/skippy/workloads.cpp`, `src/skippy/workloads_internal.h`, `src/skippy/rerank_template.h`, `SKIPPY_FEATURE_NON_CHAT_WORKLOADS`, switch `common/stage-chat.cpp:206` off `skippy_model_native_model` and delete `skippy_model_native_model`, update `staged.cpp`/`staged_model_probe.cpp`/`ffi_vs_api_benchmark.cpp`, cut `crates/skippy-runtime/src/{native.rs,session.rs,capability_probe.rs,stage_planning.rs}` over to `skippy` (`skippy-api-rs`), retire 5 `skippy-ffi` bindings (`113 -> 108`) + `FEATURE_NON_CHAT_WORKLOADS`, regenerate `bindings/skippy.rs` (LLVM 22 pin), `docs/native-api.md`, `native-recipe.json`, and `skippy_api/RETIREMENT.md`.

---

## Phase 1 — Containment & Anti-Cheating (Every Worker Diff)
- [ ] `git -C <WT> status --short` and `git -C <WT> diff --name-only` stay strictly inside the card's allowed file list; zero stray untracked files.
- [ ] Phase A workers (`R4-3A-1`, `R4-3A-2`, `R4-3A-3`) made **zero** edits under `llama_cpp/patches/` or `crates/`.
- [ ] Zero bare `NOLINT(` (every suppression has `: reason`).
- [ ] Zero `std::mutex` / `std::lock_guard` / `std::unique_lock` / `std::condition_variable` in `skippy_api/` (`skippy-no-mutex`).
- [ ] Zero OS `#ifdef`s (`#ifdef _WIN32`, `#ifdef _MSC_VER`, `#ifdef __APPLE__`, `#ifdef __linux__`) in `skippy_api/{include,src}`.
- [ ] Zero weakened/deleted assertions, zero skipped tests, zero new Python scripts.

---

## Phase 2 — Deep C++23, Type Safety, `cxx`, & Linker Audit

### 2A. C++23 Type Safety & Lifetimes (`R4-3A-1`, `R4-3A-2`, `R4-3A-3`, `R4-3A-D`)
- [ ] **T12 ("Strings are not types")**: closed enums and bounded value types (`BorrowedWorkloadErrorCode`, `SessionStateError`, `SessionPosition` with private ctor + negative `static_assert`s).
- [ ] Borrow-returning accessors (`token_history()`, `signal_history()`, `pending_logprobs()`) are `&`-qualified with `const&& SKIPPY_DELETE(...)`.
- [ ] `llama_batch` wrapped in RAII guard in `llama/workloads.cpp`; `StagePlanner` & `StagePlanHandle` stay RAII in `bridge.cpp`.
- [ ] `bridge.cpp` uses opaque `BorrowedLlamaModel` / `BorrowedLlamaContext`, wraps every `noexcept` method in `guarded<T>`, uses `rust::String::lossy`, and allocates nothing in OOM arms.

### 2B. Dynamic-Loader & `SKIPPY_SYS_CORE_ONLY` Invariants (`R4-3A-1`, `R4-3A-2`, `R4-3A-D`)
- [ ] `dynamic_stubs.cpp` covers **100%** of undefined `ggml_*`/`gguf_*`/`llama_*`/`skippy_*`/`whisper_*`/`laya_c_*` symbols referenced by `libskippy_llama.a` (verified with `nm -u`).
- [ ] `llama_model_has_classifier_head` is an optional atomic entry in `dynamic_stubs.cpp` (returns `false` on older external `libllama`).
- [ ] `SKIPPY_SYS_CORE_ONLY=1` (`scripts/embedding-consumer.py check`) builds and passes cleanly.

### 2C. 5-Binding Patch Retirement & Cutover Invariants (`R4-3A-D`)
- [ ] `include/skippy/workloads.h`, `src/skippy/workloads.cpp`, `src/skippy/workloads_internal.h`, `src/skippy/rerank_template.h`, `SKIPPY_FEATURE_NON_CHAT_WORKLOADS`, and `skippy_model_native_model` are removed from the patch queue.
- [ ] `LLAMA_API bool llama_model_has_classifier_head(const struct llama_model * model)` is exported by `libllama`.
- [ ] `just llama-prepare` replays the full patch queue with **0 errors and 0 fuzz**; `SKIPPY_ABI_VERSION_PATCH` remains `91`.
- [ ] `crates/skippy-runtime/src/stage_planning.rs` has **0** `skippy_stage_plan*` / `skippy_ffi` calls.
- [ ] `nm -gU libllama.dylib` exports `_llama_model_has_classifier_head` and **0** retired symbols (`skippy_model_workload_info_v1`, `skippy_session_embed`, `skippy_session_rerank`, `skippy_session_encode_prompt`, `skippy_model_native_model`).
- [ ] `rg -m 20 'skippy_model_workload_info_v1|skippy_session_embed|skippy_session_rerank|skippy_session_encode_prompt|skippy_model_native_model|FEATURE_NON_CHAT_WORKLOADS' crates/ llama_cpp/patches/` returns **0** hits.
- [ ] `LIBCLANG_PATH=/opt/homebrew/opt/llvm@22/lib SKIPPY_FFI_BINDGEN=check cargo check -p skippy-ffi` passes (`108` bindings); `docs/native-api.md`, `crates/skippy-api/src/native-recipe.json`, and `skippy_api/RETIREMENT.md` (`113 -> 108`) updated in the same commit.

---

## Phase 3 — Lead Full Workspace Gates
- [ ] `LLAMA_STAGE_USE_SCCACHE=0 just skippy-api-checkpoint` on every commit.
- [ ] `LIBCLANG_PATH=/opt/homebrew/opt/llvm@22/lib just llama-check` (Metal, `BypassSandbox: true` — wait for completion before running sandboxed `cargo`).
- [ ] `LLAMA_STAGE_USE_SCCACHE=0 cargo test --locked -p skippy-ffi -p skippy-runtime --no-default-features`.
- [ ] `LLAMA_STAGE_USE_SCCACHE=0 just skippy-cli-build` + `otool -L target/debug/skippy` (**0** llama/ggml/whisper dylibs).
- [ ] `LLAMA_STAGE_USE_SCCACHE=0 cargo check --locked --offline -p skippy-api -p skippy-inference-api -p skippy-serving --features skippy-api/dynamic-native-runtime`.
- [ ] `UV_CACHE_DIR=/tmp/uv-cache TMPDIR=/tmp uv run scripts/embedding-consumer.py check`.
- [ ] Fast-forward `feat/skippy-api-wave2-base` to match `feat/skippy-api-r1-r2`; **stop before `git push`**.

---

## Pre-Submit Review Report Template
```text
PRE-SUBMIT REVIEW @ <head-sha> (base: cd07c406, unpushed)

| Card | Model | Commit | Gates (fmt/tidy/ctest/asan/rust) | C++23 & Linker Audit | Patch-Retire Gate | Status |
|---|---|---|---|---|---|---|
| ...  | ...   | ...    | ...                              | ...                  | ...               | ...    |
```
