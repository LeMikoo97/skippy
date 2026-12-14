# LEAD REVIEW CARD — Wave R4 Slice 1 (`skippy_api` Laya, Model Package, Vocab Tokenisation & 16-Binding Patch Retirement)

*Executed by the **Lead Agent** (Antigravity) after each worker turn and before any checkpoint commit on `feat/skippy-api-r1-r2`.*

## Scope
- **Wave A (parallel workers):**
  - `R4-1A` (`flash_lite`): Pure C++23 Laya sequence budget validation and greedy pass packer (`include/laya.h`, `src/laya.cpp`, `tests/laya_test.cpp`).
  - `R4-1B` (`flash`): Pure + native GGUF `model_package` inspection and part writers (`include/model_package.h`, `src/model_package.cpp`, `include/llama/model_package.h`, `src/llama/model_package.cpp`, `tests/model_package_test.cpp`) + `cxx` bindings + `gguf_*`/`ggml_*` `dynamic_stubs.cpp` entries.
  - `R4-1C` (`flash_lite`): Native borrowed-model vocab tokenisation (`include/vocab.h`, `include/llama/vocab.h`, `src/llama/vocab.cpp`, `tests/vocab_test.cpp`) + `cxx` opaque `BorrowedLlamaModel` bindings + `llama_vocab_is_eog` `dynamic_stubs.cpp` entry.
- **Wave B (serial worker):**
  - `R4-1D` (`flash`): Shrink `model_support/0006` (remove `include/skippy/laya.h`, `src/skippy/laya.cpp`, `SKIPPY_FEATURE_LAYA_DECISIONS`; add thin `extern "C" LLAMA_API` `laya_c_*` C ABI in `tools/laya/laya.{h,cpp}`), delete `include/skippy/model_package.h` & `src/skippy/model_package.cpp` from `0001`/`0002`/`0005` (replacing the single test call in `0006` `renamed_multishard_planning.cpp` with a local `gguf_*` helper), remove `skippy_{tokenize,detokenize,token_is_eog}` from `0001`/`0002`, add native `llama/laya.{h,cpp}` + optional `SKIPPY_SYS_LAYA_ENTRY_POINTS` + `cxx` Laya bindings, cut `crates/skippy-runtime/src/{laya.rs,gguf_writer.rs,native.rs}` over to `skippy` (`skippy-api-rs`), retire 16 `skippy-ffi` bindings (`134 -> 118`) + `FEATURE_LAYA_DECISIONS`, regenerate `bindings/skippy.rs` (LLVM 22 pin), `docs/native-api.md`, `native-recipe.json`, and `skippy_api/RETIREMENT.md`.

---

## Phase 1 — Containment & Anti-Cheating (Every Worker Diff)
- [ ] `git -C <WT> status --short` and `git -C <WT> diff --name-only` stay strictly inside the card's allowed file list; zero stray untracked files.
- [ ] Phase A workers (`R4-1A`, `R4-1B`, `R4-1C`) made **zero** edits under `llama_cpp/patches/` or `crates/`.
- [ ] Zero bare `NOLINT(` (every suppression has `: reason`).
- [ ] Zero `std::mutex` / `std::lock_guard` / `std::unique_lock` / `std::condition_variable` in `skippy_api/` (`skippy-no-mutex`).
- [ ] Zero OS `#ifdef`s (`#ifdef _WIN32`, `#ifdef _MSC_VER`, `#ifdef __APPLE__`, `#ifdef __linux__`, `#ifdef _FILE_OFFSET_BITS`) in `skippy_api/{include,src}`.
- [ ] Zero `std::regex` in `model_package`.
- [ ] Zero weakened/deleted assertions, zero skipped tests, zero new Python scripts.

---

## Phase 2 — Deep C++23, Type Safety, `cxx`, & Linker Audit

### 2A. C++23 Type Safety & Lifetimes (`R4-1A`, `R4-1B`, `R4-1C`, `R4-1D`)
- [ ] **T12 ("Strings are not types")**: closed enums and bounded value types (`LayaQuestionType`, `LayaSequenceBudget` with private constructor + negative `static_assert`s, `PackageTensorRole`, `PackageErrorCode`, `VocabErrorCode`).
- [ ] Owning members declared **before** any views/spans into them (reverse destruction order); borrow-returning methods (`tensors()`, `info()`, etc.) are `&`-qualified with `&& = delete`.
- [ ] Native handles (`gguf_context*`, `ggml_context*`, `laya_model*`, `laya_context*`) wrapped in RAII in the same statement they are created.
- [ ] `model_package` uses `std::filesystem::path` + `std::ifstream`/`std::ofstream` with `static_assert(sizeof(std::streamoff) >= 8)` (zero `#ifdef`, zero `ggml_fopen`, zero `std::regex`).
- [ ] `vocab.cpp` uses a single stack scratch buffer (`std::array<char, 128>`) with fallback only for pieces > 128 bytes (zero per-token heap allocations).
- [ ] `bridge.cpp` uses opaque `BorrowedLlamaModel` pointer across `cxx` (zero `reinterpret_cast` int-to-ptr), wraps every `noexcept` method in `guarded<T>`, uses `rust::String::lossy`, and allocates nothing in OOM arms.

### 2B. Dynamic-Loader & `SKIPPY_SYS_CORE_ONLY` Invariants (`R4-1B`, `R4-1C`, `R4-1D`)
- [ ] `dynamic_stubs.cpp` covers **100%** of undefined `ggml_*`/`gguf_*`/`llama_*`/`skippy_*`/`whisper_*`/`laya_c_*` symbols referenced by `libskippy_llama.a` (verified with `nm -u`).
- [ ] `SKIPPY_SYS_LAYA_ENTRY_POINTS` is optional with `skippy_sys_dynamic_laya_available()` matching `SKIPPY_SYS_WHISPER_ENTRY_POINTS`.
- [ ] `SKIPPY_SYS_CORE_ONLY=1` (`scripts/embedding-consumer.py check`) builds and passes cleanly.

### 2C. 16-Binding Patch Retirement & Cutover Invariants (`R4-1D`)
- [ ] Shrunk `model_support/0006` removes `include/skippy/laya.h`, `src/skippy/laya.cpp`, `SKIPPY_FEATURE_LAYA_DECISIONS`, and exports `laya_c_*` with `LLAMA_API` (`extern "C"`).
- [ ] `0001`/`0002`/`0005`/`0006` remove `model_package.{h,cpp}` and `skippy_{tokenize,detokenize,token_is_eog}`; `renamed_multishard_planning.cpp` uses a self-contained `gguf_*` test helper.
- [ ] `just llama-prepare` replays the full patch queue with **0 errors and 0 fuzz**.
- [ ] `nm -gU libllama.dylib` exports `_laya_c_*` and **0** retired symbols (`skippy_laya_*`, `skippy_model_info_*`, `skippy_write_gguf_*`, `skippy_tokenize`, `skippy_detokenize`, `skippy_token_is_eog`).
- [ ] `crates/skippy-runtime/src/{laya.rs,gguf_writer.rs}` have **0** `skippy_ffi` calls; `native.rs` has **0** `skippy_{tokenize,detokenize,token_is_eog}` calls; `LayaModel` preserves `Send + Sync` (`std::sync::Mutex<skippy::LayaModel>`).
- [ ] `rg -m 20 'skippy_laya_|FEATURE_LAYA_DECISIONS|skippy_model_info_|skippy_write_gguf_|skippy_tokenize\b|skippy_detokenize\b|skippy_token_is_eog\b' crates/ llama_cpp/patches/` returns **0** hits.
- [ ] `LIBCLANG_PATH=/opt/homebrew/opt/llvm@22/lib SKIPPY_FFI_BINDGEN=check cargo check -p skippy-ffi` passes; `docs/native-api.md`, `crates/skippy-api/src/native-recipe.json`, and `skippy_api/RETIREMENT.md` (`134 -> 118`) updated in the same commit.

---

## Phase 3 — Lead Full Workspace Gates
- [ ] `just skippy-api-checkpoint` on every commit (format, tidy plugin + `clang-tidy` incl. `bridge.cpp` + debt/NOLINT, CMake `ctest`, `skippy-api-asan`, `skippy-api-rs` `fmt`/`clippy`/`test`).
- [ ] `LIBCLANG_PATH=/opt/homebrew/opt/llvm@22/lib just llama-check` (Metal).
- [ ] `cargo test --locked -p skippy-ffi -p skippy-runtime --no-default-features`.
- [ ] `just skippy-cli-build` + `otool -L target/release/skippy` (**0** llama/ggml/whisper dylibs).
- [ ] `cargo check --locked --offline -p skippy-api -p skippy-inference-api -p skippy-serving --features skippy-api/dynamic-native-runtime`.
- [ ] `UV_CACHE_DIR=/tmp/uv-cache TMPDIR=/tmp uv run scripts/embedding-consumer.py check`.
- [ ] Fast-forward `feat/skippy-api-wave2-base` to match `feat/skippy-api-r1-r2`; **stop before `git push`**.

---

## Pre-Submit Review Report Template
```text
PRE-SUBMIT REVIEW @ <head-sha> (base: 9506e17d, unpushed)

| Card | Model | Commit | Gates (fmt/tidy/ctest/asan/rust) | C++23 & Linker Audit | Patch-Retire Gate | Status |
|---|---|---|---|---|---|---|
| ...  | ...   | ...    | ...                              | ...                  | ...               | ...    |
```
