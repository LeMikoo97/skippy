# LEAD REVIEW CARD — Wave R4 Slice 5B (Receipts Runtime Cutover & 18-Binding Retirement)

*Executed by the Lead after Pass 1 (`R4-5B-Llama`) and Pass 2 (`R4-5B-Bridge`) before integrating into `feat/skippy-api-r1-r2`.*

---

## Phase 1 — Containment & Anti-Cheating
- [ ] `include/skippy/receipts.h` is deleted; `#include "skippy/receipts.h"` is removed from `include/skippy.h`.
- [ ] `include/llama-receipt.h` is valid C11 (`cc -std=c11 -fsyntax-only`) and C++17 (`c++ -std=c++17 -fsyntax-only`) with **zero** `skippy_model*`, `skippy_error*`, or `skippy_status` references.
- [ ] `struct skippy_model` (`src/skippy/runtime_types.h`), `model_loading.cpp`, and `model_lifecycle.cpp` carry **zero** receipt fields/hooks.
- [ ] `ms/0025` preserves `SKIPPY_ABI_VERSION_PATCH 89` in `include/skippy/common.h` and `SKIPPY_SAMPLING_FLAG_INDEXED_DRAW` in `include/skippy/sampling.h` (doc comment updated to `llama-receipt.h`); `just llama-prepare` applies with **0 fuzz and 0 3-way merges**.
- [ ] Deleted from `ms/0025` & `scripts/build-llama.sh`: `src/skippy/receipts_source.cpp`, `skippy_receipt_stored_row_error`, `SKIPPY_RECEIPT_SOURCE` cmake block in `llama.cpp/src/CMakeLists.txt`, `tests/skippy-receipt-storage.h`, `tests/test-skippy-receipt-classify.cpp`, `tests/test-skippy-receipt-draw.cpp`.
- [ ] **Zero** `std::mutex` / `std::lock_guard` / `std::unique_lock` / `std::condition_variable` in `skippy_api/` (`skippy-no-mutex`).
- [ ] **Zero** raw `for`/`while`/`do` loops in `skippy_api/` (`skippy-no-raw-loops`), **zero** bare `NOLINT(`, **zero** OS `#ifdef`s in `skippy_api/{include,src}`.
- [ ] `crates/skippy-ffi/src/receipts.rs` is deleted; all 18 `skippy_*receipt*` bindings are removed from `crates/skippy-ffi` (`103 -> 86`: `-18` receipt bindings, `+1` temporary `skippy_model_llama_context` retiring in Slice 3C).
- [ ] `rg -m 20 'skippy_.*receipt|skippy/receipts\.h' crates/ .deps/llama.cpp/include/` returns **0 matches**.

---

## Phase 2 — Safety, Performance, & ABI Audit
- [ ] **Zero-copy serving hot path preserved:** `RecordedUbatch` in `crates/skippy-runtime/src/native/receipts.rs` keeps borrowed native staging buffer pointers + `ReleaseGate` + `Condvar` (no per-ubatch tensor memcpy over `cxx`).
- [ ] **Drop-order safety (`StageModelInner::drop`):** `crates/skippy-runtime/src/native.rs` drops `dflash` / `dflash_capture`, uninstalls any installed receipt recorder on `llama_context*` (waiting for `ReleaseGate` if held), and drops/releases `self.receipt_scratch` **before** calling `skippy_model_free(self.raw, ptr::null_mut())`.
- [ ] **RAII & ownership:** `skippy::llama::ReceiptScratch` is move-only (`std::exchange(other.raw_, nullptr)`), owns `llama_receipt_scratch*`, and frees via `llama_receipt_scratch_free`.
- [ ] **Public Rust API compatibility:** `skippy::receipts::ReceiptMemoryEvent` is `#[repr(C)]` with `pub op, seq, seq_dst, p0, p1` (`#[derive(Clone, Copy, Debug)]`) and re-exported by `crates/skippy-runtime/src/native/receipts.rs`.
- [ ] **Runtime source identity:** `skippy::receipts::receipt_runtime_source()` returns `"llama.cpp <sha> patches <digest>"` when built against prepared `.deps/llama.cpp` and `"unknown"` under `SKIPPY_SYS_CORE_ONLY=1`.
- [ ] **100% dynamic stub coverage:** Every undefined `_?(ggml_|gguf_|llama_|skippy_|whisper_|laya_c_)` symbol in `libskippy_llama.a` (including all 18 `llama_receipt_*` symbols) is present in `skippy-api-rs/skippy-sys/cpp/dynamic_stubs.cpp` (verified via `nm -u`).
- [ ] **`SKIPPY_SYS_CORE_ONLY=1` & `dynamic-loader`:** Clean compilation with all `skippy_sys_receipt_*` returning typed `Unsupported` / `"unknown"`.
- [ ] **Docs & ledger updated:** `docs/native-api.md` regenerated via `scripts/generate-skippy-api-doc.py`; `skippy_api/RETIREMENT.md` reflects `86` bindings and Wave R4 Slice 5B completion.

---

## Phase 3 — Verification Gates (Serial in Main Worktree)
- [ ] `LLAMA_STAGE_USE_SCCACHE=0 cargo check --manifest-path skippy-api-rs/Cargo.toml`
- [ ] `LLAMA_STAGE_USE_SCCACHE=0 just skippy-api-checkpoint` (clang-format, clang-tidy, Debug+ASan & Release ctest, Rust fmt/clippy/test)
- [ ] Metal `LIBCLANG_PATH=/opt/homebrew/opt/llvm@22/lib just --justfile /Users/jaredwyles/src/skippy-api-r1-r2/justfile --working-directory /Users/jaredwyles/src/skippy-api-r1-r2 llama-check` (all CTests, deterministic shards, `skippy-ffi-bindgen-check` 86 bindings, C11+C++17 header check)
- [ ] `LIBCLANG_PATH=/opt/homebrew/opt/llvm@22/lib SKIPPY_FFI_BINDGEN=check cargo check --locked -p skippy-ffi --no-default-features`
- [ ] `LLAMA_STAGE_USE_SCCACHE=0 cargo test --locked -p skippy-ffi -p skippy-runtime --no-default-features`
- [ ] `LLAMA_STAGE_USE_SCCACHE=0 cargo test --locked -p skippy-receipts -p skippy-receipt-audit --no-default-features`
- [ ] `LLAMA_STAGE_USE_SCCACHE=0 cargo test --locked -p skippy-serving --lib receipts --no-default-features`
- [ ] `LLAMA_STAGE_USE_SCCACHE=0 just skippy-cli-build` + `otool -L target/debug/skippy` (0 llama/ggml/whisper dylibs)
- [ ] `dynamic-native-runtime` offline check + `UV_CACHE_DIR=/tmp/uv-cache TMPDIR=/tmp uv run scripts/embedding-consumer.py check`
- [ ] `nm -g` on built `libllama.a` exports `_llama_receipt_*` and 0 retired `_skippy_*receipt*` symbols
- [ ] Superseded Metal build cache pruned; `feat/skippy-api-wave2-base` fast-forwarded to `feat/skippy-api-r1-r2`; **NO `git push`**.
