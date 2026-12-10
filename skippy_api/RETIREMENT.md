# `llama_cpp/patches` Retirement Ledger

Snapshot at `origin/main` (`33618ce6`): **84** core patches (`llama_cpp/patches/*.patch`) + **27** `model_support` patches (`llama_cpp/patches/model_support/*.patch`) = **111 patches total** (zero unclassified; **112 -> 111** in R4-2D via deletion of `model_support/0005`), and **103** `skippy_*` bindings in `crates/skippy-ffi/src/bindings/skippy.rs` (158 at the snapshot; R2-B retired the 11 `skippy_asr_*` functions, R3-D retired the 13 Clef/N-gram/device functions: 6 `skippy_clef_*`, 5 `skippy_ngram_cache_*`, 2 `skippy_backend_device_*`, R4-1D retired 16 functions: 6 `skippy_laya_*`, 7 `skippy_model_info_*`/`skippy_write_gguf_*`, and 3 `skippy_{tokenize,detokenize,token_is_eog}`, R4-2D retired 5 functions: `skippy_session_last_token_signal`, `skippy_session_signal_window`, `skippy_system_one_canvas_length`, `skippy_system_one_read`, and `skippy_model_supports_causal_readout`, R4-3D retired 5 functions: `skippy_model_workload_info_v1`, `skippy_session_embed`, `skippy_session_rerank`, `skippy_session_encode_prompt`, and `skippy_model_native_model`, and R4-3B-D retired 5 functions: `skippy_set_native_span_callback`, `skippy_set_gpu_command_timing_callback`, `skippy_set_trace_tag`, `skippy_session_take_token_logprobs`, and `skippy_session_batch_size`).

Target end-state: `include/skippy/*` and `src/skippy/*` are completely removed from `llama_cpp/patches/`, leaving only `KEEP-LLAMA-INTERNAL` and `UPSTREAM-FIX` patches.

## Summary Counts

| Bucket | Core | `model_support` | Total | Disposition |
|---|---:|---:|---:|---|
| `RETIRE-FULL` | 19 | 4 | **23** | Touches only `include/skippy/*`, `src/skippy/*`, build/tests — delete patch after cutover |
| `RETIRE-HOST-HALF` | 25 | 10 | **35** | Mixes `src/skippy/*` host logic with `llama`/`ggml` hooks — move host half to `skippy_api`, shrink patch |
| `KEEP-LLAMA-INTERNAL` | 35 | 13 | **48** | Pure `llama`/`ggml`/Metal/CUDA/model-family internals — stays in `llama_cpp/patches/` |
| `UPSTREAM-FIX` | 5 | 0 | **5** | Standalone upstream `llama.cpp` fixes — stays until upstreamed |
| **Total** | **84** | **27** | **111** | Zero unclassified |

## Ordered Retirement Waves

| Wave | Scope | Patches Retired / Shrunk | Prerequisite |
|---|---|---|---|
| **R1** | Single-closure link seam (`skippy-api-rs` ↔ `skippy-ffi`) + `dynamic-loader` shim + rebase `origin/port/mesh-2907-facade-contracts` (`argmax_sampling.h`, `selected_log_probs.h`, `host_experts.h`, `llama/causal_readout.h`, `verify_rollback.h`) | Cutover seam (follow-up: `cards/R1b-redesign-dynamic-native-runtime.md`) | Wave 0 (`Justfile` + `.clang-tidy`) |
| **R2** | Pilot: Whisper ASR wrapper (`model_support/0009`) | Shrink `ms/0009` to build-only CMake; delete `skippy_asr_*` C ABI. **Done** (R2-B): `crates/skippy-runtime/src/speech_recognition.rs` calls `skippy-api-rs`, and `skippy-ffi` carries 147 bindings | Wave 0 + R1 (Phase B cutover) |
| **R3a** | Argmax + selected logits (`0013`, `0010`) | Delete `0013`, strip `0010` (`argmax_sampling.h`, `selected_log_probs.h` covered; **R4-2D**: removed `skippy_model_supports_causal_readout` from `0010`, added `llama_model_has_causal_attn`, and cut `native.rs`/`causal_readout.cpp` over to `skippy-api-rs`) | R1 |
| **R3b** | Per-token logprobs (`model_support/0009`, ex-`0010`) | **Done (R4-3B-D host half)**: `include/logprobs.h` + `include/logit_math.h` + `src/llama/logprobs.cpp` (`skippy_api` / `skippy-api-rs`); `skippy_session_take_token_logprobs`, `include/skippy/logprobs.h`, and `src/skippy/logprobs.cpp` retired from `ms/0009`; `session.rs`/`activation.rs` cut over to `skippy::SessionState` + `skippy::compute_context_token_logprobs` (`ms/0009` retains `SKIPPY_SAMPLING_FLAG_LOGPROBS`, `top_logprobs`, and `skippy_sampling_wants_logprobs`) | R1 + `logit_math` |
| **R3c** | System One & Clef (`ms/0004`, deleted `ms/0005`, `ms/0011` ex-`0012`) | **Done (R3-D Clef, R4-2D System One)**: shrunk `ms/0011` (ex-`0012`) to `llama_batch_ext_set_decision_order`; deleted `ms/0005` & shrunk `ms/0004` to `llama_diffusion_canvas_length`; retired `skippy_clef_*` (6), `skippy_system_one_*` (2), `FEATURE_CLEF_DECISIONS`, and `FEATURE_SYSTEM_ONE` (`native.rs` cut over to `skippy-api-rs`) | R1 |
| **R3d** | Task pool, batch sampling, N-gram & devices (`0037`, `0041`, `0023`, `0001`/`0002`/`0005`) | **N-gram & devices done (R3-D)**: `skippy_ngram_cache_*` (5) removed from `0001`/`0005`, `skippy_backend_device_*` (2) removed from `0001`/`0002`/`0005`/`0020`, `ngram.rs` & `devices.rs` cut over to `skippy-api-rs`. `task_pool.h` & `sample_executor.h` covered in R3-C; `0037`/`0041`/`0023` patch cutover stays for follow-up | R1 |
| **R4 Slice 1** | `workloads.cpp`, `tokenization.cpp`, `devices.cpp`, `events.cpp`, `model_package.cpp`, `ms/0005` (`laya`, ex-`0006`) | **Partial (R4-1D, R4-3D)**: retired `skippy_{tokenize,detokenize,token_is_eog}` from `0001`/`0002`, retired `model_package.{h,cpp}` from `0001`/`0002`/`0005`/core `0006` tests, and shrank `ms/0005` (ex-`0006`) to `tools/laya` C ABI (`134 -> 118` bindings; `laya.rs`, `gguf_writer.rs`, `native.rs` cut over to `skippy-api-rs`); `workloads.{h,cpp}` retired in R4-3D. `events.cpp` and chat-template helpers in `tokenization.cpp` remain | R1 |
| **R4 Slice 2** | `sampling*.cpp`, `chat_sampling.cpp`, `signals` | **Partial (R4-2D)**: retired `include/skippy/signals.h`, `SKIPPY_FEATURE_GENERATION_SIGNALS`, `signal_history`, `skippy_compute_token_signal*`, `skippy_record_signal`, and `skippy_session_{last_token_signal,signal_window}` from `0001`/`0002`/`0007`/`0015`/`0020`/`ms/0009`/`ms/0025`; `session.rs` & `types.rs` cut over to `skippy-api-rs` (`118 -> 113` bindings, `112 -> 111` patches). Remaining `sampling*.cpp` / `chat_sampling.cpp` cutover stays for follow-up | R1 + `logit_math` |
| **R4 Slice 3** | `stage_plan*.cpp`, `stage_execution_contract.cpp`, `model_source.cpp`, `workloads.cpp`, `tracing`, `logprobs` | **Partial (R4-3D, R4-3B-D)**: retired `include/skippy/workloads.h`, `src/skippy/{workloads.cpp,workloads_internal.h,rerank_template.h}`, `SKIPPY_FEATURE_NON_CHAT_WORKLOADS`, and 5 `skippy_*` bindings (`skippy_model_workload_info_v1`, `skippy_session_{embed,rerank,encode_prompt}`, `skippy_model_native_model`; `113 -> 108`); R4-3B-D retired `include/skippy/{tracing,logprobs}.h`, `src/skippy/{tracing,logprobs}.cpp`, `SKIPPY_FEATURE_NATIVE_TRACING`, and 5 `skippy_*` bindings (`skippy_set_{native_span_callback,gpu_command_timing_callback,trace_tag}`, `skippy_session_take_token_logprobs`, `skippy_session_batch_size`; `108 -> 103`), switched internal tracing to `include/llama.h` (`llama_trace_span`) + `src/llama-trace.cpp` hooked by `BackendTracingHost`, cut `native_tracing` over to `skippy::TraceCollector`, logprobs over to `skippy::SessionState` + `skippy::compute_context_token_logprobs`, and batch size over to `llama_n_batch`. Remaining `stage_plan*` / `stage_execution_contract` C ABI retirement stays for Slice 3 follow-up | R1 |
| **R4 Slice 4** | `speculative_decoding.cpp`, `verification.cpp`, resident prefix/checkpoint (`0020`, `0027`, `0028`, `0035`, `0064`–`0066`, `0072`) | Delete `0064`–`0065`, `0072`; shrink `0020`/`0035`/`0066` | R1 |
| **R4 Slice 5** | Receipt recorder/replay host half (`model_support/0026`) | Shrink `ms/0026` to `ggml` digest hooks | R1 |

## Core Patches (`llama_cpp/patches/*.patch` — 84)

| Patch | Bucket | `skippy_api` Destination / Notes | Live Rust Callers (`crates/skippy-runtime`) |
|---|---|---|---|
| `0001-feat-skippy-define-graph-derived-native-ABI.patch` | `RETIRE-HOST-HALF` | `include/{embed,rerank,encode,tokenize,sampling,stage_plan,llama/staged}.h` (`include/skippy/devices.h` & `skippy_ngram_cache_*` retired in R3-D; `include/skippy/model_package.h`, `SKIPPY_FEATURE_LAYA_DECISIONS`, and `skippy_{tokenize,detokenize,token_is_eog}` retired in R4-1D; `include/skippy/signals.h` & `SKIPPY_FEATURE_GENERATION_SIGNALS` retired in R4-2D; `include/skippy/workloads.h`, `SKIPPY_FEATURE_NON_CHAT_WORKLOADS`, and `skippy_model_native_model` retired in R4-3D; `skippy_session_batch_size` retired in R4-3B-D) | `session.rs`, `native.rs` |
| `0002-feat-skippy-realize-admitted-stages-from-live-graphs.patch` | `RETIRE-HOST-HALF` | `include/{embed,rerank,encode,tokenize,sampling,stage_plan,llama/staged}.h` (`src/skippy/devices.cpp` & its includes retired in R3-D; `src/skippy/model_package.cpp` and `skippy_{tokenize,detokenize,token_is_eog}` retired in R4-1D; `signal_history`, `skippy_compute_token_signal*`, `skippy_record_signal`, and `skippy_session_{last_token_signal,signal_window}` retired in R4-2D; `src/skippy/{workloads.cpp,workloads_internal.h,rerank_template.h}`, `SKIPPY_FEATURE_NON_CHAT_WORKLOADS`, and `skippy_model_native_model` retired in R4-3D; `skippy_session_batch_size` retired in R4-3B-D) | `session.rs`, `native.rs` |
| `0003-feat-llama-integrate-live-stage-planning-and-executi.patch` | `KEEP-LLAMA-INTERNAL` | — (feat(llama): integrate live stage planning and execution) | — |
| `0004-feat-models-expose-stage-independent-graph-semantics.patch` | `RETIRE-HOST-HALF` | `include/{embed,rerank,encode,tokenize,sampling,stage_plan,llama/staged}.h` | `crates/skippy-runtime` (via `skippy-ffi`) |
| `0005-build-skippy-wire-native-runtime-and-backend-support.patch` | `KEEP-LLAMA-INTERNAL` | — (build(skippy): wire native runtime and backend support; `skippy_ngram_cache_*`, `skippy/devices.cpp`, `skippy/model_package.cpp`, and `skippy/workloads.cpp` CMake entries removed; `common/stage-chat.cpp` uses `skippy_model_llama_model`) | — |
| `0006-test-skippy-cover-live-graph-and-state-contracts.patch` | `RETIRE-FULL` | `include/llama/resident_prefix.h` (`renamed_multishard_planning.cpp` switched to direct `gguf`/`ggml` metadata carrier in R4-1D; `test-skippy-rerank-template.cpp` removed & `runtime_events.cpp` inlined in R4-3D) | `native_mtp/`, `verification_batch.rs`, `resident_prefix.rs`, `kv_pages.rs` |
| `0007-fix-skippy-keep-native-MTP-state-across-verify-trims.patch` | `RETIRE-FULL` | `include/verify_rollback.h` (`origin/port/mesh-2907-facade-contracts`) | `crates/skippy-runtime` (via `skippy-ffi`) |
| `0008-fix-skippy-stop-re-attaching-backend-samplers-betwee.patch` | `RETIRE-FULL` | `include/llama/mtp.h` (new) | `crates/skippy-runtime` (via `skippy-ffi`) |
| `0009-server-use-a-secure-RNG-for-generated-IDs.patch` | `UPSTREAM-FIX` | — (server: use a secure RNG for generated IDs) | — |
| `0010-feat-skippy-read-selected-token-scores-in-causal-bat.patch` | `RETIRE-HOST-HALF` | `include/selected_log_probs.h`, `include/llama/causal_readout.h` (`skippy_model_supports_causal_readout` retired in R4-2D; exports `llama_model_has_causal_attn` and `llama_model_has_classifier_head` in `include/llama.h` & `src/llama-model.cpp`) | `tests.rs`, `verification_batch.rs` |
| `0011-grammar-match-literal-lazy-triggers-without-regex.patch` | `UPSTREAM-FIX` | — (grammar: match literal lazy triggers without regex) | — |
| `0012-feat-skippy-place-routed-experts-of-a-block-range-in.patch` | `RETIRE-FULL` | `include/host_experts.h` (`origin/port/mesh-2907-facade-contracts`) | `crates/skippy-runtime` (via `skippy-ffi`) |
| `0013-fix-skippy-take-the-argmax-path-for-temperature-0-ch.patch` | `RETIRE-FULL` | `include/argmax_sampling.h` (`origin/port/mesh-2907-facade-contracts`) | `tests.rs`, `verification_batch.rs` |
| `0014-skippy-size-recurrent-rollback-for-speculative-verif.patch` | `RETIRE-HOST-HALF` | `include/verify_rollback.h` (`origin/port/mesh-2907-facade-contracts`) | `crates/skippy-runtime` (via `skippy-ffi`) |
| `0015-skippy-roll-back-staged-verify-windows-in-place.patch` | `RETIRE-HOST-HALF` | `include/verify_rollback.h` (`origin/port/mesh-2907-facade-contracts`) | `native_mtp/`, `verification_batch.rs`, `resident_prefix.rs`, `kv_pages.rs` |
| `0016-skippy-report-which-layer-inputs-a-graph-publishes.patch` | `KEEP-LLAMA-INTERNAL` | — (skippy: report published layer inputs including head input) | — |
| `0017-skippy-retain-fatal-CUDA-diagnostics.patch` | `KEEP-LLAMA-INTERNAL` | — (skippy: retain fatal CUDA diagnostics during quiet device) | — |
| `0018-test-bound-synthetic-MiMo2-KV-geometry.patch` | `KEEP-LLAMA-INTERNAL` | — (test: bound MiMo2 KV geometry and derive fused MTP shape from) | — |
| `0019-skippy-release-temporary-MTP-planning-contexts.patch` | `RETIRE-FULL` | `include/llama/mtp.h` (new) | `crates/skippy-runtime` (via `skippy-ffi`) |
| `0020-skippy-restore-resident-prefixes-as-shared-cells-plu.patch` | `RETIRE-HOST-HALF` | `include/llama/resident_prefix.h` (new) | `resident_prefix.rs`, `kv_pages.rs` |
| `0021-skippy-open-models-without-rollback-snapshots-unless.patch` | `RETIRE-FULL` | `include/llama/` (host wrapper) | `crates/skippy-runtime` (via `skippy-ffi`) |
| `0022-skippy-report-native-trace-spans-and-GPU-command-tim.patch` | `KEEP-LLAMA-INTERNAL` | `include/llama/tracing.h` (**Host half retired in R4-3B-D**: `include/skippy/tracing.h`, `src/skippy/tracing.cpp`, `SKIPPY_FEATURE_NATIVE_TRACING`, and `skippy_set_{native_span_callback,gpu_command_timing_callback,trace_tag}` removed; `include/llama.h` `llama_trace_span` + `src/llama-trace.cpp` kept for `BackendTracingHost`) | `native_tracing.rs` (via `skippy::TraceCollector`) |
| `0023-skippy-sample-a-batch-s-requests-concurrently.patch` | `RETIRE-HOST-HALF` | `include/sampling.h`, `include/task_pool.h` (new) | `crates/skippy-runtime` (via `skippy-ffi`) |
| `0024-skippy-trace-K-V-row-list-runs.patch` | `KEEP-LLAMA-INTERNAL` | `include/llama/tracing.h` (uses `src/llama-trace.cpp` since R4-3B-D) | `native_tracing.rs` (via `skippy::TraceCollector`) |
| `0025-ggml-metal-read-consecutive-row-list-blocks-like-den.patch` | `KEEP-LLAMA-INTERNAL` | — (ggml-metal: read consecutive row-list blocks like dense) | — |
| `0026-llama-keep-a-sequence-s-unified-pool-cells-in-chunks.patch` | `KEEP-LLAMA-INTERNAL` | — (llama: keep a sequence's unified-pool cells in chunks) | — |
| `0027-ggml-metal-compile-a-gather-free-row-list-attention-.patch` | `KEEP-LLAMA-INTERNAL` | — (ggml-metal: compile a gather-free row-list attention variant) | — |
| `0028-ggml-metal-let-GGML_METAL_CAPTURE_DIR-choose-where-a.patch` | `KEEP-LLAMA-INTERNAL` | — (ggml-metal: let GGML_METAL_CAPTURE_DIR choose where a capture) | — |
| `0029-tests-per-call-cost-of-ordinary-vs-row-list-decode-a.patch` | `KEEP-LLAMA-INTERNAL` | — (tests: per-call cost of ordinary vs row-list decode attention) | — |
| `0030-llama-ggml-metal-start-every-row-list-run-on-an-atte.patch` | `KEEP-LLAMA-INTERNAL` | — (llama, ggml-metal: start every row-list run on an attention) | — |
| `0031-ggml-metal-GGML_METAL_ROWS_DEBUG-counts-the-row-atte.patch` | `KEEP-LLAMA-INTERNAL` | — (ggml-metal: GGML_METAL_ROWS_DEBUG counts the row-attention) | — |
| `0032-ggml-skippy-report-every-backend-buffer-s-life-as-a-.patch` | `KEEP-LLAMA-INTERNAL` | `include/llama/tracing.h` (`src/skippy/tracing.cpp` hunk retired in R4-3B-D; `ggml_backend_buffer_event` hooked directly by `BackendTracingHost`) | `native_tracing.rs` (via `skippy::TraceCollector`) |
| `0033-llama-zero-KV-pool-cells-as-the-high-water-mark-adva.patch` | `KEEP-LLAMA-INTERNAL` | — (llama: zero KV pool cells as the high-water mark advances,) | — |
| `0034-llama-give-the-pages-of-freed-KV-chunks-back-to-the-.patch` | `KEEP-LLAMA-INTERNAL` | — (llama: give the pages of freed KV chunks back to the kernel) | — |
| `0035-skippy-size-the-unified-KV-pool-and-choose-its-memor.patch` | `RETIRE-HOST-HALF` | `include/llama/resident_prefix.h` (new) | `crates/skippy-runtime` (via `skippy-ffi`) |
| `0036-llama-place-each-request-s-share-of-a-batch-together.patch` | `KEEP-LLAMA-INTERNAL` | — (llama: place each request's share of a batch together in the) | — |
| `0037-skippy-sample-a-wave-through-a-configurable-executor.patch` | `RETIRE-FULL` | `include/sampling.h`, `include/task_pool.h` (new) | `crates/skippy-runtime` (via `skippy-ffi`) |
| `0038-tests-check-row-list-attention-over-the-lists-a-unif.patch` | `KEEP-LLAMA-INTERNAL` | — (tests: check row-list attention over the lists a unified KV) | — |
| `0039-llama-reclaim-released-chunks-before-compaction-copi.patch` | `KEEP-LLAMA-INTERNAL` | — (llama: reclaim released chunks before compaction copies rows) | — |
| `0040-ggml-metal-check-every-row-list-entry-before-reading.patch` | `KEEP-LLAMA-INTERNAL` | — (ggml-metal: check every row-list entry before reading a block) | — |
| `0041-skippy-a-helper-takes-a-run-s-tasks-only-while-that-.patch` | `RETIRE-FULL` | `include/sampling.h`, `include/task_pool.h` (new) | `crates/skippy-runtime` (via `skippy-ffi`) |
| `0042-skippy-apply-the-KV-memory-options-to-every-attentio.patch` | `RETIRE-FULL` | `include/llama/` (host wrapper) | `crates/skippy-runtime` (via `skippy-ffi`) |
| `0043-test-skippy-restore-hybrid-checkpoint-components.patch` | `RETIRE-FULL` | `include/llama/` (host wrapper) | `crates/skippy-runtime` (via `skippy-ffi`) |
| `0044-test-skippy-admit-separate-resident-capability-components.patch` | `KEEP-LLAMA-INTERNAL` | — (test-skippy: admit separate resident capability components) | — |
| `0045-ggml-metal-classify-empty-command-buffers-as-other-work.patch` | `KEEP-LLAMA-INTERNAL` | — (ggml-metal: classify empty command buffers as other work) | — |
| `0046-skip-clearing-fully-overwritten-kv-import-chunks.patch` | `RETIRE-HOST-HALF` | `include/llama/` (host wrapper) | `crates/skippy-runtime` (via `skippy-ffi`) |
| `0047-test-align-fused-operation-diagnostics-with-upstream.patch` | `RETIRE-FULL` | `include/llama/` (host wrapper) | `crates/skippy-runtime` (via `skippy-ffi`) |
| `0048-cuda-initialize-devices-without-optional-nvml-headers.patch` | `UPSTREAM-FIX` | — (cuda: retain device initialization without optional NVML) | — |
| `0049-skippy-track-upstream-in-place-state-fill-effects.patch` | `RETIRE-FULL` | `include/llama/` (host wrapper) | `crates/skippy-runtime` (via `skippy-ffi`) |
| `0050-sampling-begin-each-logical-batch-transaction.patch` | `RETIRE-HOST-HALF` | `include/llama/` (host wrapper) | `crates/skippy-runtime` (via `skippy-ffi`) |
| `0051-lora-retain-the-primal-activation-for-adapter-deltas.patch` | `KEEP-LLAMA-INTERNAL` | — (lora: retain the primal activation for adapter deltas) | — |
| `0052-cachegen-import-only-into-empty-kv-cells.patch` | `KEEP-LLAMA-INTERNAL` | — (cachegen: import only into empty KV cells) | — |
| `0053-cache-restore-composite-attention-occupancy-reporting.patch` | `RETIRE-FULL` | `include/llama/resident_prefix.h` (new) | `resident_prefix.rs`, `kv_pages.rs` |
| `0054-test-expect-fill-in-recurrent-planning-proofs.patch` | `RETIRE-FULL` | `include/llama/` (host wrapper) | `crates/skippy-runtime` (via `skippy-ffi`) |
| `0055-skippy-preserve-loader-progress-and-position-contracts.patch` | `RETIRE-HOST-HALF` | `include/llama/{staged,model_graph}.h` (thin host hook) | `crates/skippy-runtime` (via `skippy-ffi`) |
| `0056-skippy-preserve-text-chat-parser-contract.patch` | `KEEP-LLAMA-INTERNAL` | — (skippy: keep the text chat bridge compatible with token-aware) | — |
| `0057-test-retain-cachegen-fixture-parameters.patch` | `KEEP-LLAMA-INTERNAL` | — (test: retain CacheGen fixture parameters through cache) | — |
| `0058-graph-preserve-registered-expert-scales.patch` | `RETIRE-HOST-HALF` | `include/llama/{staged,model_graph}.h` (thin host hook) | `crates/skippy-runtime` (via `skippy-ffi`) |
| `0059-graph-share-moe-routing-with-scaled-projections.patch` | `RETIRE-HOST-HALF` | `include/llama/{staged,model_graph}.h` (thin host hook) | `crates/skippy-runtime` (via `skippy-ffi`) |
| `0060-metal-trace-chunked-graph-submission.patch` | `KEEP-LLAMA-INTERNAL` | — (metal: trace command buffers in chunked graph submission) | — |
| `0061-test-pass-recurrent-replay-policy.patch` | `KEEP-LLAMA-INTERNAL` | — (test: pass recurrent replay policy in state round trip) | — |
| `0062-build-shorten-vulkan-shader-generator-paths.patch` | `UPSTREAM-FIX` | — (build: shorten Vulkan shader-generator build paths) | — |
| `0063-graph-preserve-lora-and-scaled-expert-projections.patch` | `RETIRE-HOST-HALF` | `include/llama/{staged,model_graph}.h` (thin host hook) | `crates/skippy-runtime` (via `skippy-ffi`) |
| `0064-skippy-time-resident-checkpoint-save-restore-and-dro.patch` | `RETIRE-FULL` | `include/llama/resident_prefix.h` (new) | `resident_prefix.rs`, `kv_pages.rs` |
| `0065-skippy-reuse-a-dropped-checkpoint-s-bytes-for-the-ne.patch` | `RETIRE-FULL` | `include/llama/resident_prefix.h` (new) | `resident_prefix.rs`, `kv_pages.rs` |
| `0066-skippy-pool-fixed-size-resident-checkpoint-buffers.patch` | `RETIRE-HOST-HALF` | `include/llama/resident_prefix.h` (new) | `resident_prefix.rs`, `kv_pages.rs` |
| `0067-llama-grow-top-p-s-sorted-prefix-in-steps.patch` | `UPSTREAM-FIX` | — (llama: grow top_p's sorted prefix in steps) | — |
| `0068-ggml-cuda-report-each-graph-compute-s-GPU-time-as-co.patch` | `KEEP-LLAMA-INTERNAL` | — (ggml-cuda: report each graph compute's GPU time as command) | — |
| `0069-ggml-cuda-report-copies-allocations-and-BLAS-setup-a.patch` | `KEEP-LLAMA-INTERNAL` | `include/llama/tracing.h` (`src/skippy/tracing.cpp` hunk retired in R4-3B-D) | `native_tracing.rs` (via `skippy::TraceCollector`) |
| `0070-llama-run-a-prompt-chunk-and-decodes-in-one-ubatch.patch` | `RETIRE-HOST-HALF` | `include/llama/{staged,model_graph}.h` (thin host hook) | `crates/skippy-runtime` (via `skippy-ffi`) |
| `0071-llama-let-recurrent-memory-hold-states-for-sequences.patch` | `RETIRE-HOST-HALF` | `include/llama/{staged,model_graph}.h` (thin host hook) | `native_mtp/`, `verification_batch.rs` |
| `0072-skippy-keep-resident-recurrent-checkpoints-in-shared.patch` | `RETIRE-FULL` | `include/llama/resident_prefix.h` (new) | `resident_prefix.rs`, `kv_pages.rs` |
| `0073-ggml-gated-delta-net-snapshots-at-chosen-tokens.patch` | `KEEP-LLAMA-INTERNAL` | — (ggml: gated delta net snapshots at chosen tokens) | — |
| `0074-ggml-cuda-gated-delta-net-snapshots-at-chosen-tokens.patch` | `KEEP-LLAMA-INTERNAL` | — (ggml-cuda: gated delta net snapshots at chosen tokens) | — |
| `0075-ggml-metal-gated-delta-net-snapshots-at-chosen-token.patch` | `KEEP-LLAMA-INTERNAL` | — (ggml-metal: gated delta net snapshots at chosen tokens) | — |
| `0076-llama-copy-requested-recurrent-states-out-of-the-pas.patch` | `RETIRE-HOST-HALF` | `include/llama/{staged,model_graph}.h` (thin host hook) | `crates/skippy-runtime` (via `skippy-ffi`) |
| `0077-llama-read-a-steady-decode-s-recurrent-states-where-.patch` | `RETIRE-HOST-HALF` | `include/llama/{staged,model_graph}.h` (thin host hook) | `crates/skippy-runtime` (via `skippy-ffi`) |
| `0078-common-sample-a-top-k-chain-from-its-largest-logits-.patch` | `RETIRE-HOST-HALF` | `include/llama/` (host wrapper) | `crates/skippy-runtime` (via `skippy-ffi`) |
| `0079-llama-read-a-steady-decode-s-conv-states-where-they-.patch` | `RETIRE-HOST-HALF` | `include/llama/{staged,model_graph}.h` (thin host hook) | `crates/skippy-runtime` (via `skippy-ffi`) |
| `0080-ggml-metal-convolve-a-decode-s-rows-in-full-threadgr.patch` | `KEEP-LLAMA-INTERNAL` | — (ggml-metal: convolve a decode's rows in full threadgroups) | — |
| `0081-ggml-ssm_conv_update-a-conv-step-that-also-returns-t.patch` | `KEEP-LLAMA-INTERNAL` | — (ggml: ssm_conv_update, a conv step that also returns the next) | — |
| `0082-ggml-cuda-ssm_conv_update-storing-its-next-states-in.patch` | `KEEP-LLAMA-INTERNAL` | — (ggml-cuda: ssm_conv_update, storing its next states in the) | — |
| `0083-ggml-metal-ssm_conv_update-storing-its-next-states-i.patch` | `KEEP-LLAMA-INTERNAL` | — (ggml-metal: ssm_conv_update, storing its next states in the) | — |
| `0084-llama-take-a-decode-s-conv-step-in-one-ssm_conv_upda.patch` | `KEEP-LLAMA-INTERNAL` | — (llama: take a decode's conv step in one ssm_conv_update) | — |

## `model_support` Patches (`llama_cpp/patches/model_support/*.patch` — 27)

| Patch | Bucket | `skippy_api` Destination / Notes | Live Rust Callers (`crates/skippy-runtime`) |
|---|---|---|---|
| `0001-models-add-inkling-family-support.patch` | `RETIRE-HOST-HALF` | `include/{embed,rerank,encode,tokenize,sampling,stage_plan,llama/staged}.h` | `session.rs`, `stage_planning.rs`, `native.rs` |
| `0002-fix-kimi-k3-name-residual-checkpoint-activation-port.patch` | `KEEP-LLAMA-INTERNAL` | — (fix(kimi-k3): name residual checkpoint activation ports) | — |
| `0003-llama-port-diffusiongemma-support.patch` | `KEEP-LLAMA-INTERNAL` | — (llama: port DiffusionGemma support) | — |
| `0004-skippy-add-diffusiongemma-system-one-reads.patch` | `RETIRE-HOST-HALF` | **Host half retired (R4-2D)**: `include/skippy/system_one.h`, `src/skippy/system_one.cpp`, `#include "skippy/system_one.h"`, `skippy/system_one.cpp` CMake entry, and `SKIPPY_FEATURE_SYSTEM_ONE` are gone (and sibling `0005-skippy-query-diffusion-canvas-length.patch` deleted); keeps only `llama_diffusion_canvas_length` in `include/llama.h` & `src/models/diffusion-gemma.cpp`. Destination: `include/system_one.h`, `src/system_one.cpp`, `include/llama/system_one.h`, `src/llama/system_one.cpp` (under `skippy_api/`), reached from `skippy-api-rs/skippy/src/lib.rs` | `native.rs`, `decision/` (through `skippy-api-rs`, no `skippy-ffi` symbol) |
| `0005-models-add-laya-decision-model-support.patch` | `RETIRE-HOST-HALF` | **Host half retired (R4-1D)** (renumbered from `0006` after `0005` deletion): `include/skippy/laya.h`, `src/skippy/laya.cpp`, `#include "skippy/laya.h"`, `skippy/laya.cpp` CMake entry, and `SKIPPY_FEATURE_LAYA_DECISIONS` are gone from the queue; the patch keeps `tools/laya/laya.{h,cpp}` compiled into `libllama` with `extern "C" LLAMA_API laya_c_*` entry points. Destination: `include/laya.h`, `src/laya.cpp`, `include/llama/laya.h`, `src/llama/laya.cpp` (under `skippy_api/`), reached from `skippy-api-rs/skippy/src/lib.rs` | `laya.rs` (through `skippy-api-rs`, no `skippy-ffi` symbol) |
| `0006-fix-muse-glimmer-parse-implicit-reasoning-continuati.patch` | `KEEP-LLAMA-INTERNAL` | — (fix(muse-glimmer): parse implicit reasoning continuations) | — |
| `0007-models-add-qwen3-moe-native-mtp.patch` | `KEEP-LLAMA-INTERNAL` | — (models: add Qwen3-MoE native MTP) | — |
| `0008-skippy-add-whisper-speech-recognition.patch` | `RETIRE-HOST-HALF` | **Host half retired (R2-B)**: `include/skippy/asr.h`, `src/skippy/asr.cpp`, `#include "skippy/asr.h"` and `SKIPPY_FEATURE_SPEECH_RECOGNITION` are gone from the queue; the patch keeps only the `SKIPPY_WHISPER_SOURCE_DIR` CMake hook, which `WHOLE_ARCHIVE`-links `whisper` into a shared `libllama` so it still exports `whisper_*`. Destination: `include/asr.h`, `src/asr.cpp`, `include/llama/asr.h`, `src/llama/asr.cpp` (under `skippy_api/`), reached from `skippy-api-rs/skippy/src/lib.rs` | `speech_recognition.rs` (through `skippy-api-rs`, no `skippy-ffi` symbol) |
| `0009-skippy-record-per-token-logprobs-while-sampling.patch` | `KEEP-LLAMA-INTERNAL` | **Host half retired (R4-3B-D)**: `include/skippy/logprobs.h`, `src/skippy/logprobs.cpp`, and `skippy_session_take_token_logprobs` retired; keeps `SKIPPY_SAMPLING_FLAG_LOGPROBS`, `top_logprobs`, and `skippy_sampling_wants_logprobs` so `llama.cpp` preserves host logits; host logprobs moved to `include/logprobs.h` + `include/llama/logprobs.h` + `session_state.h` (`skippy_api` / `skippy-api-rs`) | `session.rs`, `activation.rs` (via `skippy::SessionState` + `skippy::compute_context_token_logprobs`) |
| `0010-models-expose-glm5-next-stage-graph-semantics.patch` | `RETIRE-HOST-HALF` | `include/llama/` (host wrapper) | `crates/skippy-runtime` (via `skippy-ffi`) |
| `0011-skippy-add-clef-joint-decision-reads.patch` | `RETIRE-HOST-HALF` | **Host half retired (R3-D)**: `include/skippy/clef.h`, `src/skippy/clef.cpp`, `#include "skippy/clef.h"`, and `SKIPPY_FEATURE_CLEF_DECISIONS` are gone from the queue; the patch keeps only the `extern "C"` export of `enum llama_decision_order` + `llama_batch_ext_set_decision_order` in `include/llama.h`. Destination: `include/clef.h`, `src/clef.cpp`, `include/llama/clef.h`, `src/llama/clef.cpp` (under `skippy_api/`), reached from `skippy-api-rs/skippy/src/lib.rs` | `clef.rs` (through `skippy-api-rs`, no `skippy-ffi` symbol) |
| `0012-models-expose-metis16-delegated-pass-layers.patch` | `KEEP-LLAMA-INTERNAL` | — (models: expose Metis16 delegated pass layers) | — |
| `0013-test-skippy-cover-head-input-publication.patch` | `RETIRE-FULL` | `include/verify_rollback.h` (`origin/port/mesh-2907-facade-contracts`) | `crates/skippy-runtime` (via `skippy-ffi`) |
| `0014-models-add-laguna-dflash-drafts.patch` | `RETIRE-HOST-HALF` | `include/verify_rollback.h` (`origin/port/mesh-2907-facade-contracts`) | `crates/skippy-runtime` (via `skippy-ffi`) |
| `0015-models-add-dspine-block-parallel-drafter-support.patch` | `KEEP-LLAMA-INTERNAL` | — (dflash : add DSpine draft model support) | — |
| `0016-skippy-remove-callback-backed-checkpoint-serving.patch` | `RETIRE-HOST-HALF` | `include/llama/` (host wrapper) | `crates/skippy-runtime` (via `skippy-ffi`) |
| `0017-models-shape-dflash-inkling2-zonos3-builders-for-stage-proof.patch` | `KEEP-LLAMA-INTERNAL` | — (models: shape dflash inkling2 zonos3 builders for stage) | — |
| `0018-gemma4-register-shared-kv-pruning-inputs.patch` | `KEEP-LLAMA-INTERNAL` | — (gemma4: register request inputs for shared KV pruning) | — |
| `0019-minimax-m3-load-indexer-tensors-by-attention-role.patch` | `KEEP-LLAMA-INTERNAL` | — (minimax-m3: load indexer tensors by attention role) | — |
| `0020-inkling-preserve-media-aware-template-routing.patch` | `KEEP-LLAMA-INTERNAL` | — (inkling: preserve media-aware template routing) | — |
| `0021-dspine-populate-the-graph-owned-lattice-stash.patch` | `KEEP-LLAMA-INTERNAL` | — (dspine: populate the graph-owned lattice stash) | — |
| `0022-muse-glimmer-retain-token-aware-turn-boundaries.patch` | `KEEP-LLAMA-INTERNAL` | — (muse-glimmer: retain token-aware continuation and turn) | — |
| `0023-models-preserve-checkpoint-layouts-and-head-scales.patch` | `KEEP-LLAMA-INTERNAL` | — (models: preserve checkpoint layouts and head scales) | — |
| `0024-abi-distinguish-b12780-upstream-c-layouts.patch` | `RETIRE-FULL` | `include/llama/` (host wrapper) | `crates/skippy-runtime` (via `skippy-ffi`) |
| `0025-skippy-add-receipt-recorder-and-replay.patch` | `RETIRE-HOST-HALF` | `include/receipts.h` (new host half) | `crates/skippy-receipts` |
| `0026-skippy-reserve-resident-checkpoint-buffers-from-the.patch` | `RETIRE-FULL` | `include/llama/resident_prefix.h` (new) | `resident_prefix.rs`, `kv_pages.rs` |
| `0027-skippy-import-stage-checkpoints-whole-and-check-recurrent-imports.patch` | `RETIRE-FULL` | `include/llama/resident_prefix.h` (new) | `resident_prefix.rs`, `kv_pages.rs` |

## `skippy-ffi` Symbol Coverage (103 `skippy_*` bindings)

| Symbol | Current Coverage / Target Wave | Live Callers |
|---|---|---|
| `skippy_abi_features` | Wave R4 Slice 3 (`stage_plan` / `session` / `native`) | none (re-exported / unused) |
| `skippy_abi_version` | Wave R4 Slice 3 (`stage_plan` / `session` / `native`) | `artifact_plan_tests.rs`, `package.rs` |
| `skippy_apply_chat_template_json` | Wave R4 Slice 3 (`stage_plan` / `session` / `native`) | `native.rs` |
| `skippy_clear_runtime_event_reporter` | Wave R4 Slice 3 (`stage_plan` / `session` / `native`) | `runtime_event_reporter.rs`, `model_open_tests.rs` |
| `skippy_decode_batch_sampled` | Wave R3d / R4 Slice 2 | `session.rs` |
| `skippy_decode_step_frame_batch_sampled` | Wave R3d / R4 Slice 2 | `activation.rs` |
| `skippy_decode_step_frame_sampled` | Wave R3d / R4 Slice 2 | `activation.rs` |
| `skippy_decode_step_frame_sampled_mtp` | Wave R3d / R4 Slice 2 | `activation.rs` |
| `skippy_decode_step_sampled` | Wave R3d / R4 Slice 2 | `session.rs` |
| `skippy_decode_step_sampled_mtp` | Wave R3d / R4 Slice 2 | `session.rs` |
| `skippy_emit_device_event` | Wave R4 Slice 3 (`stage_plan` / `session` / `native`) | none (re-exported / unused) |
| `skippy_emit_diagnostic_event` | Wave R4 Slice 3 (`stage_plan` / `session` / `native`) | none (re-exported / unused) |
| `skippy_emit_kv_event` | Wave R4 Slice 3 (`stage_plan` / `session` / `native`) | `capability_probe.rs` |
| `skippy_emit_model_load_event_v2` | Wave R4 Slice 3 (`stage_plan` / `session` / `native`) | none (re-exported / unused) |
| `skippy_emit_unload_event` | Wave R4 Slice 3 (`stage_plan` / `session` / `native`) | none (re-exported / unused) |
| `skippy_error_free` | Covered (`skippy_api` `origin/main`) | `error.rs`, `receipts.rs` |
| `skippy_export_full_state` | Wave R4 Slice 3 (`stage_plan` / `session` / `native`) | `kv_pages.rs` |
| `skippy_export_kv_page` | Wave R4 Slice 4 | `kv_pages.rs` |
| `skippy_export_recurrent_state` | Wave R4 Slice 4 | `kv_pages.rs` |
| `skippy_export_state` | Wave R4 Slice 3 (`stage_plan` / `session` / `native`) | `kv_pages.rs` |
| `skippy_import_cachegen_kv_page_v1` | Wave R4 Slice 4 | `kv_pages.rs` |
| `skippy_import_checkpoint` | Wave R4 Slice 4 | `kv_pages.rs` |
| `skippy_import_full_state` | Wave R4 Slice 3 (`stage_plan` / `session` / `native`) | `kv_pages.rs` |
| `skippy_import_kv_page` | Wave R4 Slice 4 | `kv_pages.rs` |
| `skippy_import_recurrent_state` | Wave R4 Slice 4 | `kv_pages.rs` |
| `skippy_import_state` | Wave R4 Slice 3 (`stage_plan` / `session` / `native`) | `kv_pages.rs` |
| `skippy_iteration_batch_sampled` | Wave R3d / R4 Slice 2 | `span_components.rs`, `native_calls.rs`, `iteration_execution.rs` |
| `skippy_model_arm_receipt_state` | Wave R4 Slice 5 (`ms/0026`) | `receipts.rs` |
| `skippy_model_attach_mtp_draft_model` | Wave R4 Slice 3 (`stage_plan` / `session` / `native`) | `native.rs` |
| `skippy_model_checkpoint_parts` | Wave R4 Slice 4 | `native.rs` |
| `skippy_model_eval_receipt_entry` | Wave R4 Slice 5 (`ms/0026`) | `receipt_glue.rs` |
| `skippy_model_eval_receipt_glue` | Wave R4 Slice 5 (`ms/0026`) | `receipt_glue.rs` |
| `skippy_model_eval_receipt_region` | Wave R4 Slice 5 (`ms/0026`) | `receipt_glue.rs` |
| `skippy_model_flush_receipt_recorder` | Wave R4 Slice 5 (`ms/0026`) | `receipts.rs` |
| `skippy_model_free` | Covered (`skippy_api` `origin/main`) | `native.rs` |
| `skippy_model_input_activation_boundary` | Wave R4 Slice 3 (`stage_plan` / `session` / `native`) | `native.rs` |
| `skippy_model_kv_pool_cells` | Wave R4 Slice 3 (`stage_plan` / `session` / `native`) | `native.rs` |
| `skippy_model_llama_model` | Wave R4 Slice 3 (`stage_plan` / `session` / `native`) | `native.rs`, `media.rs`, `vocabulary.rs` |
| `skippy_model_memory_cache_capabilities` | Covered (`skippy_api` `origin/main`) | `native.rs` |
| `skippy_model_open` | Covered (`skippy_api` `origin/main`) | `speech_recognition.rs`, `logging.rs`, `native.rs`, `runtime_events.rs` (+2) |
| `skippy_model_open_from_parts` | Covered (`skippy_api` `origin/main`) | `runtime_events.rs`, `native.rs` |
| `skippy_model_open_from_parts_with_events` | Covered (`skippy_api` `origin/main`) | `runtime_events.rs`, `native.rs` |
| `skippy_model_open_with_events` | Covered (`skippy_api` `origin/main`) | `runtime_events.rs`, `native.rs` |
| `skippy_model_output_activation_boundary` | Wave R4 Slice 3 (`stage_plan` / `session` / `native`) | `native.rs` |
| `skippy_model_pin_receipt_cells` | Wave R4 Slice 5 (`ms/0026`) | `receipt_attention.rs` |
| `skippy_model_read_receipt_rows` | Wave R4 Slice 5 (`ms/0026`) | `receipt_attention.rs` |
| `skippy_model_receipt_kv_streams` | Wave R4 Slice 5 (`ms/0026`) | `receipt_attention.rs` |
| `skippy_model_release_receipt_scratch` | Wave R4 Slice 5 (`ms/0026`) | `receipts.rs` |
| `skippy_model_replay_receipt` | Wave R4 Slice 5 (`ms/0026`) | `receipts.rs` |
| `skippy_model_replay_receipt_anchored` | Wave R4 Slice 5 (`ms/0026`) | `receipts.rs` |
| `skippy_model_replay_receipt_committed` | Wave R4 Slice 5 (`ms/0026`) | `receipts.rs` |
| `skippy_model_reserve_resident_checkpoints` | Wave R4 Slice 4 | `native.rs` |
| `skippy_model_seed_receipt_replay` | Wave R4 Slice 5 (`ms/0026`) | `receipts.rs` |
| `skippy_model_seed_receipt_state` | Wave R4 Slice 5 (`ms/0026`) | `receipts.rs` |
| `skippy_model_set_receipt_recorder` | Wave R4 Slice 5 (`ms/0026`) | `receipts.rs` |
| `skippy_model_set_receipt_state_observer` | Wave R4 Slice 5 (`ms/0025`) | `receipts.rs` |
| `skippy_parse_chat_response_json` | Wave R4 Slice 3 (`stage_plan` / `session` / `native`) | `native.rs`, `README.md`, `qwen35_partial_tool_calls.txt`, `record_partial_tool_calls.cpp` |
| `skippy_prefill_chunk` | Wave R4 Slice 3 (`stage_plan` / `session` / `native`) | `activation.rs`, `native_timing.rs`, `session.rs` |
| `skippy_prefill_chunk_frame` | Wave R4 Slice 3 (`stage_plan` / `session` / `native`) | `activation.rs` |
| `skippy_prefill_chunk_frame_sampled` | Wave R3d / R4 Slice 2 | `activation.rs` |
| `skippy_prefill_chunk_frame_sampled_with_positions` | Wave R3d / R4 Slice 2 | `activation.rs` |
| `skippy_prefill_chunk_frame_with_positions` | Wave R4 Slice 3 (`stage_plan` / `session` / `native`) | `activation.rs` |
| `skippy_receipt_runtime_source` | Wave R4 Slice 5 (`ms/0026`) | `receipts.rs` |
| `skippy_receipt_stored_row_error` | Wave R4 Slice 5 (`ms/0026`) | `receipt_glue.rs` |
| `skippy_retire_verify_checkpoint` | Wave R4 Slice 4 | `session.rs` |
| `skippy_runtime_config_default` | Wave R4 Slice 3 (`stage_plan` / `session` / `native`) | none (re-exported / unused) |
| `skippy_session_begin_external_decode` | Wave R4 Slice 3 (`stage_plan` / `session` / `native`) | `dflash.rs`, `media.rs` |
| `skippy_session_configure_chat_sampling` | Wave R3d / R4 Slice 2 | `session.rs` |
| `skippy_session_copy_output_activation_frame` | Wave R4 Slice 3 (`stage_plan` / `session` / `native`) | `activation.rs` |
| `skippy_session_create` | Wave R4 Slice 3 (`stage_plan` / `session` / `native`) | `native.rs` |
| `skippy_session_create_from_resident_prefix` | Wave R4 Slice 4 | `native.rs` |
| `skippy_session_drop_sequence` | Wave R4 Slice 4 | `session.rs` |
| `skippy_session_end_external_decode` | Wave R4 Slice 3 (`stage_plan` / `session` / `native`) | `media.rs`, `dflash.rs`, `session.rs` |
| `skippy_session_export_resident_kv_page` | Wave R4 Slice 4 | `resident_prefix.rs` |
| `skippy_session_export_resident_recurrent_state` | Wave R4 Slice 4 | `resident_prefix.rs` |
| `skippy_session_free` | Wave R4 Slice 3 (`stage_plan` / `session` / `native`) | `session.rs`, `lane_lifecycle.rs`, `runtime_state.rs` |
| `skippy_session_llama_context` | Wave R4 Slice 3 (`stage_plan` / `session` / `native`) | `split.rs`, `session.rs`, `dflash.rs`, `media.rs` |
| `skippy_session_memory_used_cells` | Wave R4 Slice 4 | `session.rs` |
| `skippy_session_position` | Wave R4 Slice 3 (`stage_plan` / `session` / `native`) | `session.rs`, `media.rs` |
| `skippy_session_reset` | Wave R4 Slice 3 (`stage_plan` / `session` / `native`) | `session.rs` |
| `skippy_session_resident_prefix_bytes` | Wave R4 Slice 4 | `session.rs` |
| `skippy_session_restore_prefix` | Wave R4 Slice 4 | `session.rs` |
| `skippy_session_restore_token_history` | Wave R4 Slice 3 (`stage_plan` / `session` / `native`) | `session.rs` |
| `skippy_session_sample_current` | Wave R3d / R4 Slice 2 | `activation.rs` |
| `skippy_session_save_prefix` | Wave R4 Slice 4 | `session.rs` |
| `skippy_session_sequence_id` | Wave R4 Slice 3 (`stage_plan` / `session` / `native`) | `session.rs` |
| `skippy_session_set_position` | Wave R4 Slice 3 (`stage_plan` / `session` / `native`) | `media.rs`, `session.rs` |
| `skippy_session_verify_rollback_counts` | Ported (`origin/port/mesh-2907-facade-contracts`) | `session.rs` |
| `skippy_set_runtime_event_reporter` | Wave R4 Slice 3 (`stage_plan` / `session` / `native`) | `capability_probe.rs`, `runtime_event_reporter.rs`, `model_open_tests.rs` |
| `skippy_stage_plan_describe_v1` | Covered (`skippy-api-rs`, R4-3D cutover) | none (`stage_planning.rs` cut over to `skippy::plan_gguf_stages`) |
| `skippy_stage_plan_free` | Covered (`skippy-api-rs`, R4-3D cutover) | none (`stage_planning.rs` cut over to `skippy::plan_gguf_stages`) |
| `skippy_stage_plan_profile_at_v1` | Covered (`skippy-api-rs`, R4-3D cutover) | none (`stage_planning.rs` cut over to `skippy::plan_gguf_stages`) |
| `skippy_stage_plan_resident_tensor_at_v1` | Covered (`skippy-api-rs`, R4-3D cutover) | none (`stage_planning.rs` cut over to `skippy::plan_gguf_stages`) |
| `skippy_stage_plan_state_at_v1` | Covered (`skippy-api-rs`, R4-3D cutover) | none (re-exported / unused) |
| `skippy_stage_plan_string_v1` | Covered (`skippy-api-rs`, R4-3D cutover) | none (`stage_planning.rs` cut over to `skippy::plan_gguf_stages`) |
| `skippy_stage_plan_validate_chain_v1` | Covered (`skippy-api-rs`, R4-3D cutover) | none (`stage_planning.rs` cut over to `skippy::plan_gguf_stages`) |
| `skippy_stage_plan_value_at_v1` | Covered (`skippy-api-rs`, R4-3D cutover) | none (`stage_planning.rs` cut over to `skippy::plan_gguf_stages`) |
| `skippy_stage_planner_create_v1` | Covered (`skippy-api-rs`, R4-3D cutover) | none (`stage_planning.rs` cut over to `skippy::plan_gguf_stages`) |
| `skippy_stage_planner_free` | Covered (`skippy-api-rs`, R4-3D cutover) | none (`stage_planning.rs` cut over to `skippy::plan_gguf_stages`) |
| `skippy_stage_planner_realize_v1` | Covered (`skippy-api-rs`, R4-3D cutover) | none (`stage_planning.rs` cut over to `skippy::plan_gguf_stages`) |
| `skippy_trim_session` | Wave R4 Slice 3 (`stage_plan` / `session` / `native`) | `session.rs` |
| `skippy_verify_tokens` | Wave R4 Slice 3 (`stage_plan` / `session` / `native`) | `activation.rs`, `session.rs` |
| `skippy_verify_tokens_frame_sampled` | Wave R3d / R4 Slice 2 | `activation.rs` |
