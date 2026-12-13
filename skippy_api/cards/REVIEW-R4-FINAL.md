# REVIEW CARD — Wave R4 Final Code Review Fixes & Track 1 Guards

Addresses all 12 findings from the `Pro Wave R4 Final Code Reviewer` pass alongside the high-ROI Track 1 ABI, type, and semantic guards from [LLAMA-UPGRADE-PATH.md](file:///Users/jaredwyles/src/skippy-card-r4-review-fixes/skippy_api/cards/LLAMA-UPGRADE-PATH.md).

## Part A — Blocking Findings (#1–#3)

1. **Blocking #1 — Native `ModelOpenEventQueue` delivery restored:**
   - Removed `#[cfg(test)]` gating on `ModelOpenEventReporterRegistration` (`crates/skippy-runtime/src/runtime_events/model_open_queue.rs`, `runtime_events.rs`) and removed `#[cfg(test)]` suppression in `StageModel::{open_with_events, open_from_parts_with_events}` (`crates/skippy-runtime/src/native.rs`).
   - Added `StagedOpenConfig::runtime_event_callback` / `runtime_event_user_data` (`skippy_api/include/llama/staged.h`, `staged.cpp`), bridged via `BorrowedRuntimeEventReporter` (`skippy-api-rs/skippy-sys`), and wired `llama_model_params::progress_callback` + phase/device/tokeniser callbacks into a lock-free `StagedOpenEventScope` plus `UnloadStarted`/`UnloadCompleted` emissions in `~StagedModel`.
   - Strengthened `crates/skippy-runtime/tests/runtime_events_native/model_open_checks.rs` and added `open_with_events_delivers_native_progress_and_load_events` in `crates/skippy-runtime/src/native/model_open_tests.rs`.

2. **Blocking #2 — `LLM_ARCH_INKLING` external-decode MTP capture & `kMtpInputEmbeddingIdentityBytes` packaging:**
   - Exported `model_is_inkling` (`skippy_api/include/llama/mtp.h`, `src/llama/mtp.cpp`), wired `llama_set_embeddings_nextn(mtp_ctx, true, false)` on draft attach, and updated `read_context_activation_frame` (`skippy_api/src/llama/stage_execution.cpp`) to drain `llama_context_take_external_mtp_embeddings` into an optional F32 `kMtpInputEmbeddingIdentityBytes` part on `ActivationFrame`s.
   - Enabled unwind-safe `ExternalMtpCaptureGuard` (`configure_external_mtp_capture`) around `eval_media` (with per-microbatch `take_external_mtp_embeddings` + `sync_mtp_target_inputs`) and `eval_media_frame` on Inkling (`crates/skippy-runtime/src/media.rs`).
   - Extracted `find_mtp_input_embedding_slice` in `activation.rs` (`prefill_chunk_frame_impl`, `prefill_chunk_frame_sampled_impl`, `decode_step_frame_sampled_mtp`) and fixed `session.rs` `sync_and_propose_mtp_after_step` so filtered terminal stages pass real `input_embeddings` instead of hitting `MtpSyncAction::NoOp`.

3. **Blocking #3 — Atomic `verify_tokens_frame_sampled` on failure:**
   - Replaced eager `host.tracker()` mutation prior to decode with RAII `PendingVerifyWindow` (`skippy_api/src/llama/verify_window.cpp`) that stages settlements and checkpoints in temporary storage, rolls back/recycles on early return or decode error, and commits only after `decode_stage_checked` succeeds.

## Part B — Important & Minor Findings (#4, #6–#12)

4. **Important #4 (`B5`):** Exact 64-bit ABI fingerprint computed at build time over the 9 `LLAMA_SKIPPY_ABI_HEADERS` matching `.deps/llama.cpp/src/CMakeLists.txt` in `crates/skippy-ffi/build.rs` (`EXPECTED_ABI_FINGERPRINT`) and `skippy-api-rs/skippy-sys/build.rs` (`SKIPPY_EXPECTED_ABI_FINGERPRINT`), enforced on load in `dynamic.rs`, `tests.rs`, and `dynamic_stubs.cpp`.
5. **Important #6 (Hot-path heap allocations):**
   - Added zero-copy `Token::from_i32_slice` (`skippy-api-rs/skippy/src/lib.rs`) with `const` size/align checks, replacing per-step `Vec<skippy::Token>` allocations across `session.rs`, `activation.rs`, `iteration_execution.rs`, and `kv_pages.rs`.
   - Reused `StageSession::scratch` across batch waves (`session.rs`, `activation.rs`, `iteration_execution.rs`) and reused `StageSession::mtp_embd_scratch`.
   - Exported recurrent state directly into `VerifyCheckpoint` capacity (`verify_window.cpp`) and reused `host.mtp_scratch()` for `suppress_mask` in `greedy_sample_context`.
6. **Important #7:** Reinstated unwind-safe `SpeechEmbeddingsGuard` `Drop` guard in `crates/skippy-runtime/src/media.rs`.
7. **Important #8:** Corrected stale concurrency comments in `native.rs`, `session.rs`, and `staged.h` (`llama_chat_templates_handle::mutex` and caller-owned per-context serialisation).
8. **Minor #9–#12:** Replaced raw `while` in `StagedLanePool::claim()` with atomic `fetch_or` (`staged.cpp`); privatised `BatchIterationPlan`/`ExportSlicePlan` constructors behind `friend` factories with move-only trait `static_assert`s (`stage_execution.h`); fixed `return fail_with(...)` (`verify_window.cpp`); added child-memory null checks in `used_attention_cells()` (`llama_cpp/patches/0039-*` + `native-recipe.json`).

## Part C — Track 1 ABI, Type & Semantic Guards

- **`A1`:** Per-field `offsetof`/`sizeof`/`alignof` `static_assert`s (`receipts_bridge.cpp`) and Rust `const` `size_of`/`offset_of!` assertions (`skippy-sys/src/receipts.rs`) across all 9 receipt structs.
- **`A2`:** Per-field `offsetof`/`offset_of!` assertions on `BorrowedCacheGenRecordV1` (`bridge.cpp`, `skippy-sys/src/lib.rs`) plus `sizeof`/`offsetof` pins on `llama_kv_page_component_desc` and `llama_kv_page_desc` (`kv_pages.cpp`).
- **`A4`:** `llama-state.h` `uint64_t token_start;` probe verified in `crates/skippy-ffi/build.rs`.
- **`B2`:** Added the missing `llama_*` symbols (`llama_get_embeddings_nextn`, `llama_set_embeddings_layer_inp`, `llama_get_embeddings_layer_inp`, `llama_model_target_layer_ids`, `llama_model_target_layer_ids_n`, `llama_model_dflash_selector_top_k`) to `bindgen/generator.rs` and regenerated `bindings/llama.rs`.
- **`B4`:** Moved `llama_model_has_causal_attn`, `llama_model_is_diffusion`, and `llama_model_has_classifier_head` into mandatory `SKIPPY_SYS_ENTRY_POINTS` (`dynamic_stubs.cpp`).
- **`C4`:** Returned `std::expected` from `arena_put` (`stage_planner.cpp`); made `to_native_pooling` exhaustive with no `default:` (`workloads.cpp`); replaced raw `static_cast<NativePooling>` in `backend.cpp`.
- **`S1` / `S2` / `S7` (partial):** Added `decode_checked()` / `DecodeStatus` (`skippy_api/include/llama/decode_checked.h`, used in `backend.cpp`, `workloads.cpp`, `system_one.cpp`), banned raw `llama_memory_seq_pos_max` in `skippy_api/src/llama/.clang-tidy`, and restored `causal_attn` in `DiffusionResetGuard` (`system_one.cpp`).
