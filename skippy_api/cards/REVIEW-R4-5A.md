# LEAD REVIEW CARD — Wave R4 Slice 5A (`skippy_api` Pure/Host Receipts Foundation)

*Executed by the **Slice 5 Lead** after each Phase A worker turn (`r4-5a1`, `r4-5a2`, `r4-5a3`).*

---

## Phase 1 — Containment & Anti-Cheating (Every Worktree Diff)
- [ ] `git -C <WT> status --short` and `git -C <WT> diff --name-only` stay strictly inside the card's allowed file list; zero stray untracked files.
- [ ] **Zero** edits under `llama_cpp/patches/` or `crates/`.
- [ ] **Zero** edits to `session_state`, `sampling`, `logprobs`, `events`, `tracing`, or `chat_template`.
- [ ] **Zero** bare `NOLINT(` (`grep -rn 'NOLINT(' ... | grep -v ': '` is empty).
- [ ] **Zero** `std::mutex` / `std::lock_guard` / `std::unique_lock` / `std::condition_variable` in `skippy_api/` (`skippy-no-mutex`).
- [ ] **Zero** OS `#ifdef`s (`#ifdef _WIN32`, `_MSC_VER`, `__APPLE__`, `__linux__`) in `skippy_api/{include,src}`.
- [ ] **Zero** `llama.h`, `ggml.h`, `ggml-backend.h`, `skippy/*.h`, or `(^|::)(llama_|ggml_|skippy_)` symbols in `skippy_api/{include,src,tests}/receipts*.{h,cpp}` (`skippy-boundary-isolation`).
- [ ] **Zero** weakened/deleted assertions, zero skipped tests, zero new Python scripts.

---

## Phase 2 — Deep C++23, Type Safety (T12), & Linker Audit

### 2A. `r4-5a1` (`receipts_draw`, `receipts_replay`)
- [ ] `ReceiptDrawSeed`, `ReceiptDrawIndex`, `ReceiptDrawUniform`, `ReceiptPosition`, `ReceiptLayerId` have private constructors, `make(...)` / validated factories, and negative `static_assert`s (`!is_default_constructible_v`, `!is_constructible_v<raw>`, `is_trivially_copyable_v`).
- [ ] Closed enums (`std::uint8_t`): `ReceiptDrawError`, `ReceiptTensorKind`, `ReceiptAttentionWindowKind`, `ReceiptMemoryOp`, `ReceiptReplayStepKind`, `ReceiptCaptureMode`, `ReceiptReplayError`.
- [ ] `receipt_draw_uniform` matches all 9 shared SplitMix64 vectors from `test-skippy-receipt-draw.cpp` / `crates/skippy-receipts/src/head/draw.rs` and masks index to 32 bits.
- [ ] `receipt_draw_pick` normalizes `.p` in place, walks candidates in `Token` ID order (both `<= 4096` sort and `> 4096` sparse table + fallback sort), handles masked `-INFINITY` candidates, and rejects empty spans.
- [ ] `ReceiptTurnStateTracker` uses zero mutexes, `&`-qualifies `reported_sequences()` with `const&& SKIPPY_DELETE(...)`, and matches `receipts_state.cpp` `Clear` / `SeqRm` / `SeqCp` / `StateRead` / `SeqKeep` transitions.

### 2B. `r4-5a2` (`receipts_values`, `receipts_layers`)
- [ ] `ReceiptTokenAxis`, `ReceiptTensorLayout`, `ReceiptGraphNodeId`, `ReceiptLayerNumber` have private constructors, `make(...)`, overflow-checked `element_count()` / `byte_span()`, and negative `static_assert`s.
- [ ] `ReceiptScalarType`, `ReceiptGraphOp`, `ReceiptClassifyErrorCode`, `ReceiptValueError` are closed enums.
- [ ] `read_columns_to_host`, `f16_bits_to_f32`, `bf16_bits_to_f32`, `clear_negative_zeros_f32`, and `coalesce_row_copies` contain zero raw loops (`skippy-no-raw-loops`), zero raw pointers (`skippy-no-raw-pointer`), and zero unchecked integer casts (`skippy-explicit-narrowing`).
- [ ] `classify_receipt_graph` preserves all 103-op table rules, `1%` unchecked weight fraction guard (`kMaxUncheckedWeightFraction = 0.01`), rotation views, router detection, recurrent state `left_slice` bounds, and every positive/refusal contract from `test-skippy-receipt-classify.cpp`.

### 2C. `r4-5a3` (`receipts_digest`, `llama/receipts`, `dynamic_stubs.cpp`)
- [ ] `ReceiptDigestAxis` has private constructor + `make` + negative `static_assert`s; `ReceiptDigestDescriptor` is `static_assert(sizeof == 64)` matching `ggml-cuda/receipt-digest.cuh`.
- [ ] `ReceiptDigestPlan` is move-only (resets scalar metadata on move), `&`-qualifies borrow views (`descriptors()`, `first_digests()`, `cells()`, `bases()`) with `const&& SKIPPY_DELETE(...)`, and passes ASan borrow tests.
- [ ] `include/llama/receipts.h` / `src/llama/receipts.cpp` wrap only public `llama.h` / `ggml.h` / `ggml-backend.h` APIs (`is_buffer_host_readable`, `lookup_receipt_digest_proc`, `measure_stored_row_error`, `receipt_runtime_source`), never swallowing error messages and never leaking raw owning pointers.
- [ ] `dynamic_stubs.cpp` covers **100%** of undefined `_?(ggml_|gguf_|llama_|skippy_|whisper_|laya_c_)` symbols referenced by `libskippy_llama.a` (verified via `nm -u`).
- [ ] `SKIPPY_SYS_CORE_ONLY=1` / `dynamic-loader` build check passes cleanly.

---

## Phase 3 — Verification & Disk Hygiene (Per Worktree)
- [ ] `LLAMA_STAGE_USE_SCCACHE=0 just skippy-api-verify` exits 0 in `<wt>` (format-check, clang-tidy plugin build + tidy, Debug CMake + `ctest`, `skippy-api-asan`, Rust `fmt`/`clippy`/`test`).
- [ ] Immediately delete `<wt>/target` and `<wt>/skippy-api-rs/target` after verification passes; verify `/System/Volumes/Data` free space stays `>= 10 GiB`.
