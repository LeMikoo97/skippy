# `llama_cpp/patches` Retirement Ledger

Snapshot after `R5-2`: **65** core patches (`llama_cpp/patches/*.patch`) + **21** `model_support` patches (`llama_cpp/patches/model_support/*.patch`) = **86 hand-maintained patches total** (zero unclassified; `87 -> 86` via `ms/0008` Whisper CMake deleted in `R5-2`), **0** `skippy_*` bindings in `crates/skippy-ffi/src/bindings/`, and **0** files under `include/skippy*` or `src/skippy*` (all surviving internals relocated to `src/llama-trace-scope.h`, `src/llama-kv-rows-trace.{h,cpp}`, `src/llama-receipts/`, `src/llama-stage/`, and `tests/stage/`).

Target end-state reached for the C ABI surface: `include/skippy/*` and `src/skippy/*` are completely removed from `llama_cpp/patches/`, replaced by upstream-prefixed C11/C++17 entry points in `include/llama-{stage,state,stage-plan,receipt}.h` and `common/stage-chat.h`, leaving `skippy_api` and `skippy-api-rs` as the sole C++23/Rust host runtime over upstream `llama.cpp`.

## Summary Counts

| Bucket | Core | `model_support` | Total | Disposition |
|---|---:|---:|---:|---|
| `RETIRE-FULL` | 0 | 0 | **0** | Touches only `include/skippy/*`, `src/skippy/*`, build/tests — all retired/relocated |
| `RETIRE-HOST-HALF` | 21 | 7 | **28** | Thin C ABI / host hook kept (`include/llama-*.h`, `common/stage-chat.h`); host logic in `skippy_api` |
| `KEEP-LLAMA-INTERNAL` | 39 | 14 | **53** | Pure `llama`/`ggml`/Metal/CUDA/model-family/stage internals — stays in `llama_cpp/patches/` |
| `UPSTREAM-FIX` | 5 | 0 | **5** | Standalone upstream `llama.cpp` fixes — stays until upstreamed |
| **Total** | **65** | **21** | **86** | Zero unclassified |

## Ordered Retirement Waves

| Wave | Scope | Patches Retired / Shrunk | Prerequisite |
|---|---|---|---|
| **R1** | Single-closure link seam (`skippy-api-rs` ↔ `skippy-ffi`) + `dynamic-loader` shim + rebase `origin/port/mesh-2907-facade-contracts` (`argmax_sampling.h`, `selected_log_probs.h`, `host_experts.h`, `llama/causal_readout.h`, `verify_rollback.h`) | Cutover seam (follow-up: `cards/R1b-redesign-dynamic-native-runtime.md`) | Wave 0 (`Justfile` + `.clang-tidy`) |
| **R2** | Pilot: Whisper ASR wrapper (deleted `ms/0008` in `R5-2`) | **Done (`R2-B` + `R5-2`)**: `ms/0008` completely deleted (`whisper.cpp` built out-of-tree against `ggml` in `scripts/build-llama.sh`, packaged as sibling `libwhisper` in `package-native-runtime.sh`, 0 `WHOLE_ARCHIVE` inside `llama.cpp`); host wrapper in `skippy_api` (`asr.{h,cpp}`) & `skippy-api-rs` | `speech_recognition.rs` (via `skippy`) | Wave 0 + R1 (Phase B cutover) |
| **R3a** | Argmax + selected logits (`0013` deleted, `0008` ex-`0010`) | **Done (`R4-2D` + `R4-ExecVerify`)**: deleted `0013` (`skippy_sampling_argmax`), stripped `0008` (ex-`0010`) (`argmax_sampling.h`, `selected_log_probs.h` covered; `llama_model_has_causal_attn` exported in `include/llama.h` & `src/llama-model.cpp`) | R1 |
| **R3b** | Per-token logprobs (`model_support/0009` deleted) | **Done (R4-3B-D + `R4-ExecVerify`)**: `include/logprobs.h` + `include/logit_math.h` + `src/llama/logprobs.cpp` (`skippy_api` / `skippy-api-rs`); `skippy_session_take_token_logprobs`, `include/skippy/logprobs.h`, and `src/skippy/logprobs.cpp` retired in R4-3B-D; `model_support/0009` completely deleted in `R4-ExecVerify` | R1 + `logit_math` |
| **R3c** | System One & Clef (`ms/0004`, deleted `ms/0005`, `ms/0010` ex-`0011`/`0012`) | **Done (R3-D Clef, R4-2D System One)**: shrunk `ms/0010` (ex-`0012`) to `llama_batch_ext_set_decision_order`; deleted `ms/0005` & shrunk `ms/0004` to `llama_diffusion_canvas_length`; retired `skippy_clef_*` (6), `skippy_system_one_*` (2), `FEATURE_CLEF_DECISIONS`, and `FEATURE_SYSTEM_ONE` (`native.rs` cut over to `skippy-api-rs`) | R1 |
| **R3d** | Task pool, batch sampling, N-gram & devices (`0037`/`0041` deleted, `0019` ex-`0023`, `0001`/`0002`/`0005`) | **Done (`R3-D` + `R4-ExecVerify`)**: `skippy_ngram_cache_*` (5) & `skippy_backend_device_*` (2) removed in R3-D; `0037` & `0041` deleted and `skippy_*` execution/sampling entry points removed in `R4-ExecVerify` (host execution/sampling moved to `skippy_api` + `skippy-api-rs`) | R1 |
| **R4 Slice 1** | `workloads.cpp`, `tokenization.cpp`, `devices.cpp`, `events.cpp`, `model_package.cpp`, `ms/0005` (`laya`, ex-`0006`) | **Done (`R4-1D`, `R4-3D`, `R4-3C-1`, `R4-3C-3`)**: retired all `skippy_*` C ABI bindings including `skippy_{tokenize,detokenize,token_is_eog}`, `model_package.{h,cpp}`, `workloads.{h,cpp}`, `stage_plan.{h,cpp}`, `events.{h,cpp}`, and `skippy_{apply_chat_template,parse_chat_response}_json` (`common/stage-chat.h` exposes `llama_chat_json_*`) | R1 |
| **R4 Slice 2** | `sampling*.cpp`, `chat_sampling.cpp`, `signals`, execution (`0001`, `0002`, `0013` deleted) | **Done (`R4-2D` + `R4-ExecVerify`)**: retired `include/skippy/{signals,sampling,execution}.h`, `src/skippy/{sampling,sampling_argmax,execution}.cpp`, `src/skippy/sampling_argmax.h`, and all 13 sampling/prefill/decode/batch/export C bindings (`skippy_session_{configure_chat_sampling,sample_current,copy_output_activation_frame}`, `skippy_prefill_chunk*`, `skippy_decode_step*`, `skippy_decode_batch_sampled`, `skippy_iteration_batch_sampled`) onto `include/llama-stage.h` (`llama_decode_stage`, `llama_context_activation_export_{count,at}`, `llama_model_n_pos_per_embd`), `skippy_api`, `skippy-api-rs`, and `crates/skippy-runtime` | R1 + `logit_math` |
| **R4 Slice 3** | `stage_plan*.cpp`, `stage_execution_contract.cpp`, `model_source.cpp`, `workloads.cpp`, `tracing`, `logprobs`, model/session lifecycle | **Done (`R4-3D`, `R4-3B-D`, `R4-3C-1`, `R4-3C-3`)**: removed all remaining `include/skippy/*` and `src/skippy/*` files and all 26 final `skippy_*` C ABI bindings (`26 -> 0`) onto `include/llama-stage.h` (`llama_skippy_abi_{version,fingerprint}`, `llama_stage_graph_config*`, `llama_model_load_from_{file,parts}_stage`, `llama_init_from_model_stage`, `llama_context_get_{input,output}_activation_boundary`, `llama_kv_memory_config`, `llama_context_apply_kv_memory_config`) and `common/stage-chat.h` (`llama_chat_json_*`), cutting over `skippy_api`, `skippy-api-rs`, `skippy-ffi`, and `skippy-runtime` | R1 |
| **R4 Slice 4** | `speculative_decoding.cpp`, `verification.cpp`, resident prefix/checkpoint, verify window (`0007`/`0008`/`0015`/`0043` deleted, `0016` ex-`0020`, `0031` ex-`0035`, `0057` ex-`0064`, `0063` ex-`0070`) | **Done (4B-1 + 4B-2 + `R4-ExecVerify`)**: 4B-1 retired 13 memory/state/KV-page/CacheGen bindings (`68 -> 55`); 4B-2 retired 9 resident-prefix/checkpoint bindings (`55 -> 46`) and deleted 4 patches; `R4-ExecVerify` retired `include/skippy/speculative_decoding.h`, `src/skippy/{speculative_decoding,verification,state}.cpp`, and the 7 MTP/verify/trim bindings (`skippy_decode_step_sampled_mtp`, `skippy_decode_step_frame_sampled_mtp`, `skippy_verify_tokens`, `skippy_verify_tokens_frame_sampled`, `skippy_trim_session`, `skippy_retire_verify_checkpoint`, `skippy_session_verify_rollback_counts`), added `llama_{memory_needs_verify_checkpoint,verify_window_inplace_capacity,recurrent_seq_get_rolled_back_data}` (`llama-state.h`) and `llama_context_{set_,}mtp_context`, `llama_context_{set_external_mtp_capture,take_external_mtp_embeddings}` (`llama-stage.h`), deleted 8 patches (`107 -> 99`), and cut `skippy_api`, `skippy-api-rs`, and `crates/skippy-runtime` over (`46 -> 26` bindings) | R1 |
| **R4 Slice 5** | Receipt recorder/replay host half (`model_support/0024`, ex-`0025`/`0026`) | **Done (R4-5A + R4-5B)**: pure receipt core in `skippy_api/{include,src}/receipts_*`, native wrapper in `include/llama/receipts{,_runtime}.h` + `src/llama/receipts{,_runtime}.cpp`, and Rust bridge in `skippy-api-rs` (`skippy::receipts`); `ms/0024` decoupled onto `include/llama-receipt.h`; all 18 `skippy_*receipt*` bindings retired (`+1` temporary `skippy_model_llama_context` retiring in Wave 2 `3C-3`) | R1 |
| **R5+ (Post-R4)** | Path to version-bump `llama.cpp` upgrades (`cards/LLAMA-UPGRADE-PATH.md`, `cards/KEEP-INTERNAL-REDUCTION.md`, `cards/RECEIPT-AUDITING-PLUGIN.md`, `cards/R1b-redesign-dynamic-native-runtime.md`, `UPSTREAM.md`) | **Ready**: all `0` `skippy_*` bindings retired in `R4-3C-3`; next: close ABI/type/semantic guards, evict movable-out patches (`R5-1`..`R5-3`), upstream non-proprietary PRs (`R5-4`), squash subsystems (`R5-5`), and build uniform receipt-auditing plugin | Wave R4 (**0** `skippy_*` bindings) |

### Patches Deleted in `R5-2` (`1`: `87 -> 86`)

1. `model_support/0008-skippy-add-whisper-speech-recognition.patch` (externalised `whisper.cpp` out-of-tree against `ggml` in `scripts/build-llama.sh` and `package-native-runtime.sh`, removing `SKIPPY_WHISPER_SOURCE_DIR` and `WHOLE_ARCHIVE` from `src/CMakeLists.txt`; remaining `ms/0009..0022` renumbered to `ms/0008..0021`)

### Patches Deleted / Folded in `R4-Final + R5-0/R5-1` (`7`: `94 -> 87`)

1. Core `0013-test-bound-synthetic-MiMo2-KV-geometry.patch` (folded into `0006`)
2. Core `0022-tests-per-call-cost-of-ordinary-vs-row-list-decode-a.patch` (moved to `skippy_api/benchmarks/flash_attn_rows_perf.cpp`)
3. Core `0033-test-skippy-admit-separate-resident-capability-components.patch` (folded into `0006`)
4. Core `0046-test-retain-cachegen-fixture-parameters.patch` (folded into `0038` ex-`0041`)
5. Core `0050-test-pass-recurrent-replay-policy.patch` (folded into `0006`)
6. Core `0065-common-sample-a-top-k-chain-from-its-largest-logits-.patch` (deleted; zero remaining CTest or `skippy_api` callers)
7. `model_support/0015-skippy-remove-callback-backed-checkpoint-serving.patch` (folded into `0003`)

### Patches Deleted in `R4-3C-3` (`5`: `99 -> 94`)

1. Core `0010-feat-skippy-place-routed-experts-of-a-block-range-in.patch` (folded into `0001`/`0002` `llama_stage_graph_config`)
2. Core `0015-skippy-release-temporary-MTP-planning-contexts.patch` (folded into `0002`)
3. Core `0017-skippy-open-models-without-rollback-snapshots-unless.patch` (folded into `llama-stage.cpp` / `skippy_api`)
4. Core `0036-skippy-apply-the-KV-memory-options-to-every-attentio.patch` (moved to `llama_kv_memory_config` + `skippy_api`)
5. `model_support/0023-abi-distinguish-b12780-upstream-c-layouts.patch` (retired with `include/skippy/*`)

### Patches Deleted in `R4-ExecVerify` (`8`: `107 -> 99`)

1. Core `0007-fix-skippy-keep-native-MTP-state-across-verify-trims.patch` (host verify/MTP trim state moved to `skippy_api::VerifyWindowHost` + `MtpPrefixState`)
2. Core `0008-fix-skippy-stop-re-attaching-backend-samplers-betwee.patch` (backend sampler lifecycle moved to `skippy::llama::ChatSampler`)
3. Core `0013-fix-skippy-take-the-argmax-path-for-temperature-0-ch.patch` (argmax fast path moved to `skippy::llama::ChatSampler`; `src/skippy/sampling_argmax.h` deleted)
4. Core `0015-skippy-roll-back-staged-verify-windows-in-place.patch` (in-place verify window rollback moved to `skippy::llama::VerifyWindowHost` + `llama-state.h`)
5. Core `0037-skippy-sample-a-wave-through-a-configurable-executor.patch` (batch sampling wave executor moved to `skippy_api::sample_slots_across_executor`)
6. Core `0041-skippy-a-helper-takes-a-run-s-tasks-only-while-that-.patch` (scoped task runner moved to `skippy_api::TaskPool`)
7. Core `0043-test-skippy-restore-hybrid-checkpoint-components.patch` (covered by `skippy_api` `state_llama_test`)
8. `model_support/0009-skippy-record-per-token-logprobs-while-sampling.patch` (remaining `SKIPPY_SAMPLING_FLAG_LOGPROBS` / `top_logprobs` / host-logit retention obsolete once sampling moved to `skippy_api`)

## Core Patches (`llama_cpp/patches/*.patch` — 65)

After `R4-Final + R5-0/R5-1`, **65** core patches + **22** `model_support` patches = **87** hand-maintained patches remain on disk (`llama_cpp/patches/` and `llama_cpp/patches/model_support/`), with zero `include/skippy*` headers, zero `src/skippy*` files, and zero `skippy_*` C ABI bindings.

| Patch | Bucket | `skippy_api` Destination / Notes | Live Rust Callers (`crates/skippy-runtime`) |
|---|---|---|---|
| `0001-feat-skippy-define-graph-derived-native-ABI.patch` | `RETIRE-HOST-HALF` | `include/llama-{stage,state}.h` (`llama_skippy_abi_{version,fingerprint}`, `llama_stage_graph_config*`, `llama_model_load_from_{file,parts}_stage`, `llama_init_from_model_stage`, `llama_context_get_{input,output}_activation_boundary`, `llama_kv_memory_config`, `llama_context_apply_kv_memory_config`, `llama_decode_stage`, `llama_context_activation_export_{count,at}`, `llama_model_n_pos_per_embd`, `llama_context_{set_,}mtp_context`, `llama_context_{set_external_mtp_capture,take_external_mtp_embeddings}`) | `skippy-api-rs` / `skippy-runtime` (zero `skippy_*` bindings) |
| `0002-feat-skippy-realize-admitted-stages-from-live-graphs.patch` | `RETIRE-HOST-HALF` | `src/llama-stage.cpp` (`include/llama-stage.h` C API implementation; `include/skippy*` and `src/skippy*` completely removed) | `skippy-api-rs` / `skippy-runtime` |
| `0003-feat-llama-integrate-live-stage-planning-and-executi.patch` | `KEEP-LLAMA-INTERNAL` | — (`feat(llama)`: live stage planning, `llama_decode_stage`, external MTP capture, `mtp_context` pointer on `llama_context`, activation export views) (folded `ms/0015`) | — |
| `0004-feat-models-expose-stage-independent-graph-semantics.patch` | `RETIRE-HOST-HALF` | `include/llama/staged.h` (`llama.cpp` graph-build inputs & stage boundary metadata) | `native.rs` |
| `0005-build-skippy-wire-native-runtime-and-backend-support.patch` | `KEEP-LLAMA-INTERNAL` | — (`build(skippy)`: CMake targets; `common/stage-chat.{h,cpp}` exposes `llama_chat_json_*`; `src/skippy*` completely removed) | — |
| `0006-test-skippy-cover-live-graph-and-state-contracts.patch` | `KEEP-LLAMA-INTERNAL` | `tests/stage/*`, `tests/test-skippy-*` (folded `0013`, `0033`, `0050`) | — |
| `0007-server-use-a-secure-RNG-for-generated-IDs.patch` | `UPSTREAM-FIX` | — (`server: use a secure RNG for generated IDs`) | — |
| `0008-feat-skippy-read-selected-token-scores-in-causal-bat.patch` | `RETIRE-HOST-HALF` | `include/selected_log_probs.h`, `include/llama/causal_readout.h` (exports `llama_model_has_causal_attn` and `llama_model_has_classifier_head`) | `activation/iteration_execution.rs` (via `skippy`) |
| `0009-grammar-match-literal-lazy-triggers-without-regex.patch` | `UPSTREAM-FIX` | — (`grammar: match literal lazy triggers without regex`) | — |
| `0010-skippy-size-recurrent-rollback-for-speculative-verif.patch` | `RETIRE-HOST-HALF` | `include/verify_rollback.h`, `include/llama-state.h` (ex-`0011`; recurrent rollback sizing & `llama_recurrent_seq_get_rolled_back_data`) | `session.rs`, `activation.rs` (via `skippy::VerifyWindowHost`) |
| `0011-skippy-report-which-layer-inputs-a-graph-publishes.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0012`; `skippy: report published layer inputs including head input`) | — |
| `0012-skippy-retain-fatal-CUDA-diagnostics.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0013`; `skippy: retain fatal CUDA diagnostics during quiet device`) | — |
| `0013-skippy-restore-resident-prefixes-as-shared-cells-plu.patch` | `RETIRE-HOST-HALF` | **Host half retired (R4-4B-2)** (ex-`0016`): decoupled onto `include/llama-state.h`, `skippy::llama::ResidentPrefixCache`, and `skippy::state` | `native.rs`, `session.rs`, `resident_prefix.rs`, `kv_pages.rs` |
| `0014-skippy-report-native-trace-spans-and-GPU-command-tim.patch` | `KEEP-LLAMA-INTERNAL` | `include/llama/tracing.h` (ex-`0018`; `llama_trace_span` + `src/llama-trace.cpp` hooked by `BackendTracingHost`) | `native_tracing.rs` (via `skippy::TraceCollector`) |
| `0015-skippy-sample-a-batch-s-requests-concurrently.patch` | `RETIRE-HOST-HALF` | `include/sampling.h`, `include/task_pool.h` (ex-`0019`; remaining llama/common sampling context helpers) | `activation.rs` (via `skippy`) |
| `0016-skippy-trace-K-V-row-list-runs.patch` | `KEEP-LLAMA-INTERNAL` | `include/llama/tracing.h` (ex-`0020`; uses `src/llama-trace.cpp`) | `native_tracing.rs` (via `skippy::TraceCollector`) |
| `0017-ggml-metal-read-consecutive-row-list-blocks-like-den.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0021`; `ggml-metal: read consecutive row-list blocks like dense`) | — |
| `0018-llama-keep-a-sequence-s-unified-pool-cells-in-chunks.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0022`; `llama: keep a sequence's unified-pool cells in chunks`) | — |
| `0019-ggml-metal-compile-a-gather-free-row-list-attention-.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0023`; `ggml-metal: compile a gather-free row-list attention variant`) | — |
| `0020-ggml-metal-let-GGML_METAL_CAPTURE_DIR-choose-where-a.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0024`; `ggml-metal: let GGML_METAL_CAPTURE_DIR choose where a capture`) | — |
| `0021-llama-ggml-metal-start-every-row-list-run-on-an-atte.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0026`; `llama, ggml-metal: start every row-list run on an attention`) | — |
| `0022-ggml-metal-GGML_METAL_ROWS_DEBUG-counts-the-row-atte.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0027`; `ggml-metal: GGML_METAL_ROWS_DEBUG counts the row-attention`) | — |
| `0023-ggml-skippy-report-every-backend-buffer-s-life-as-a-.patch` | `KEEP-LLAMA-INTERNAL` | `include/llama/tracing.h` (ex-`0028`; `ggml_backend_buffer_event` hooked by `BackendTracingHost`) | `native_tracing.rs` (via `skippy::TraceCollector`) |
| `0024-llama-zero-KV-pool-cells-as-the-high-water-mark-adva.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0029`; `llama: zero KV pool cells as the high-water mark advances`) | — |
| `0025-llama-give-the-pages-of-freed-KV-chunks-back-to-the-.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0030`; `llama: give the pages of freed KV chunks back to the kernel`) | — |
| `0026-skippy-size-the-unified-KV-pool-and-choose-its-memor.patch` | `RETIRE-HOST-HALF` | `include/llama/resident_prefix.h` (ex-`0031`) | `native.rs` |
| `0027-llama-place-each-request-s-share-of-a-batch-together.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0032`; `llama: place each request's share of a batch together`) | — |
| `0028-tests-check-row-list-attention-over-the-lists-a-unif.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0033`; `tests: check row-list attention over the lists a unified KV`) | — |
| `0029-llama-reclaim-released-chunks-before-compaction-copi.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0034`; `llama: reclaim released chunks before compaction copies rows`) | — |
| `0030-ggml-metal-check-every-row-list-entry-before-reading.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0035`; `ggml-metal: check every row-list entry before reading a block`) | — |
| `0031-ggml-metal-classify-empty-command-buffers-as-other-work.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0038`; `ggml-metal: classify empty command buffers as other work`) | — |
| `0032-skip-clearing-fully-overwritten-kv-import-chunks.patch` | `RETIRE-HOST-HALF` | `include/llama/` (ex-`0039`; host wrapper) | `kv_pages.rs` |
| `0033-test-align-fused-operation-diagnostics-with-upstream.patch` | `KEEP-LLAMA-INTERNAL` | `tests/stage/*` / `src/llama-stage/` (ex-`0040`; host wrapper) | — |
| `0034-cuda-initialize-devices-without-optional-nvml-headers.patch` | `UPSTREAM-FIX` | — (ex-`0041`; `cuda: retain device initialization without optional NVML`) | — |
| `0035-skippy-track-upstream-in-place-state-fill-effects.patch` | `KEEP-LLAMA-INTERNAL` | `tests/stage/*` / `src/llama-stage/` (ex-`0042`; host wrapper) | — |
| `0036-sampling-begin-each-logical-batch-transaction.patch` | `RETIRE-HOST-HALF` | `include/llama/` (ex-`0043`; host wrapper) | — |
| `0037-lora-retain-the-primal-activation-for-adapter-deltas.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0044`; `lora: retain the primal activation for adapter deltas`) | — |
| `0038-cachegen-import-only-into-empty-kv-cells.patch` | `KEEP-LLAMA-INTERNAL` | — (folded `0046`; `cachegen: import only into empty KV cells`) | — |
| `0039-cache-restore-composite-attention-occupancy-reporting.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0046`; pure `src/llama-state.cpp` composite-attention occupancy reporting; 0 `skippy` hunks) | — |
| `0040-test-expect-fill-in-recurrent-planning-proofs.patch` | `KEEP-LLAMA-INTERNAL` | `tests/stage/*` / `src/llama-stage/` (ex-`0047`; host wrapper) | — |
| `0041-skippy-preserve-loader-progress-and-position-contracts.patch` | `RETIRE-HOST-HALF` | `include/llama/{staged,model_graph}.h` (ex-`0048`; thin host hook) | `native.rs` |
| `0042-skippy-preserve-text-chat-parser-contract.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0049`; `skippy: keep the text chat bridge compatible with token-aware`) | — |
| `0043-graph-preserve-registered-expert-scales.patch` | `RETIRE-HOST-HALF` | `include/llama/{staged,model_graph}.h` (ex-`0051`; thin host hook) | `native.rs` |
| `0044-graph-share-moe-routing-with-scaled-projections.patch` | `RETIRE-HOST-HALF` | `include/llama/{staged,model_graph}.h` (ex-`0052`; thin host hook) | `native.rs` |
| `0045-metal-trace-chunked-graph-submission.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0053`; `metal: trace command buffers in chunked graph submission`) | — |
| `0046-build-shorten-vulkan-shader-generator-paths.patch` | `UPSTREAM-FIX` | — (ex-`0055`; `build: shorten Vulkan shader-generator build paths`) | — |
| `0047-graph-preserve-lora-and-scaled-expert-projections.patch` | `RETIRE-HOST-HALF` | `include/llama/{staged,model_graph}.h` (ex-`0056`; thin host hook) | `native.rs` |
| `0048-skippy-pool-fixed-size-resident-checkpoint-buffers.patch` | `RETIRE-HOST-HALF` | **Host half retired (R4-4B-2)** (ex-`0057`): shrunk to `llama_context_pinned_host_buft`, `llama_recurrent_one_cell_size`, and `llama_recurrent_seq_write_exact` in `include/llama-state.h` & `src/llama-state.cpp`; `CheckpointPool` lives in `skippy_api` | `native.rs`, `session.rs` (via `skippy::ResidentPrefixCache`) |
| `0049-llama-grow-top-p-s-sorted-prefix-in-steps.patch` | `UPSTREAM-FIX` | — (ex-`0058`; `llama: grow top_p's sorted prefix in steps`) | — |
| `0050-ggml-cuda-report-each-graph-compute-s-GPU-time-as-co.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0059`; `ggml-cuda: report each graph compute's GPU time as command`) | — |
| `0051-ggml-cuda-report-copies-allocations-and-BLAS-setup-a.patch` | `KEEP-LLAMA-INTERNAL` | `include/llama/tracing.h` (ex-`0060`) | `native_tracing.rs` (via `skippy::TraceCollector`) |
| `0052-llama-run-a-prompt-chunk-and-decodes-in-one-ubatch.patch` | `RETIRE-HOST-HALF` | `include/llama/{staged,model_graph}.h` (ex-`0061`; thin host hook) | `session.rs`, `activation.rs` |
| `0053-llama-let-recurrent-memory-hold-states-for-sequences.patch` | `RETIRE-HOST-HALF` | `include/llama/{staged,model_graph}.h` (ex-`0062`; thin host hook) | `session.rs`, `kv_pages.rs` |
| `0054-skippy-keep-resident-recurrent-checkpoints-in-shared.patch` | `RETIRE-HOST-HALF` | **Host half retired (R4-4B-2)** (ex-`0063`): shrunk to `llama_context_resident_cell_capacity`, `llama_recurrent_seq_{can_share_cell,cp,rm}`, `llama_attention_seq_{cp,rm}`, `llama_context_kv_unified`, and `llama_memory_has_attention` in `include/llama-state.h` & `src/llama-state.cpp`; `ResidentCellBudget` lives in `skippy_api` | `native.rs`, `session.rs` (via `skippy::ResidentPrefixCache`) |
| `0055-ggml-gated-delta-net-snapshots-at-chosen-tokens.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0064`; `ggml: gated delta net snapshots at chosen tokens`) | — |
| `0056-ggml-cuda-gated-delta-net-snapshots-at-chosen-tokens.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0065`; `ggml-cuda: gated delta net snapshots at chosen tokens`) | — |
| `0057-ggml-metal-gated-delta-net-snapshots-at-chosen-token.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0066`; `ggml-metal: gated delta net snapshots at chosen tokens`) | — |
| `0058-llama-copy-requested-recurrent-states-out-of-the-pas.patch` | `RETIRE-HOST-HALF` | `include/llama/{staged,model_graph}.h` (ex-`0067`; thin host hook) | `session.rs`, `activation.rs` |
| `0059-llama-read-a-steady-decode-s-recurrent-states-where-.patch` | `RETIRE-HOST-HALF` | `include/llama/{staged,model_graph}.h` (ex-`0068`; thin host hook) | `session.rs`, `activation.rs` |
| `0060-llama-read-a-steady-decode-s-conv-states-where-they-.patch` | `RETIRE-HOST-HALF` | `include/llama/{staged,model_graph}.h` (ex-`0070`; thin host hook) | `session.rs`, `activation.rs` |
| `0061-ggml-metal-convolve-a-decode-s-rows-in-full-threadgr.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0071`; `ggml-metal: convolve a decode's rows in full threadgroups`) | — |
| `0062-ggml-ssm_conv_update-a-conv-step-that-also-returns-t.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0072`; `ggml: ssm_conv_update, a conv step that also returns the next`) | — |
| `0063-ggml-cuda-ssm_conv_update-storing-its-next-states-in.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0073`; `ggml-cuda: ssm_conv_update, storing its next states in the`) | — |
| `0064-ggml-metal-ssm_conv_update-storing-its-next-states-i.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0074`; `ggml-metal: ssm_conv_update, storing its next states in the`) | — |
| `0065-llama-take-a-decode-s-conv-step-in-one-ssm_conv_upda.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0075`; `llama: take a decode's conv step in one ssm_conv_update`) | — |

## `model_support` Patches (`llama_cpp/patches/model_support/*.patch` — 21)

| Patch | Bucket | `skippy_api` Destination / Notes | Live Rust Callers (`crates/skippy-runtime`) |
|---|---|---|---|
| `0001-models-add-inkling-family-support.patch` | `RETIRE-HOST-HALF` | `include/llama/{staged,stage_execution}.h` (`include/llama-stage.h` M-RoPE / external MTP helpers) | `session.rs`, `stage_planning.rs`, `native.rs` |
| `0002-fix-kimi-k3-name-residual-checkpoint-activation-port.patch` | `KEEP-LLAMA-INTERNAL` | — (`fix(kimi-k3)`: name residual checkpoint activation ports) | — |
| `0003-llama-port-diffusiongemma-support.patch` | `KEEP-LLAMA-INTERNAL` | — (`llama`: port DiffusionGemma support) | — |
| `0004-skippy-add-diffusiongemma-system-one-reads.patch` | `RETIRE-HOST-HALF` | **Host half retired (R4-2D)**: keeps only `llama_diffusion_canvas_length` in `include/llama.h` & `src/models/diffusion-gemma.cpp`. Destination: `skippy_api` (`system_one.{h,cpp}`) & `skippy-api-rs` | `native.rs`, `decision/` (via `skippy`) |
| `0005-models-add-laya-decision-model-support.patch` | `RETIRE-HOST-HALF` | **Host half retired (`R4-1D` + `R5-3a`)**: `tools/laya/*` extracted out of `llama.cpp` into `skippy_api/src/laya/` (`skippy_laya`, `ggml`-direct) with pure-C POD `skippy_api/include/laya_c.h` (`A3`); keeps only minimal `LLM_ARCH_LAYA` arch/quant mapping in `src/llama-arch.{h,cpp}` & `src/llama-model.cpp` (`llama-quantize`). Destination: `skippy_api` (`laya.{h,cpp}`, `src/laya/`, `include/laya_c.h`) & `skippy-api-rs` | `laya.rs` (via `skippy`) |
| `0006-fix-muse-glimmer-parse-implicit-reasoning-continuati.patch` | `KEEP-LLAMA-INTERNAL` | — (`fix(muse-glimmer)`: parse implicit reasoning continuations) | — |
| `0007-models-add-qwen3-moe-native-mtp.patch` | `KEEP-LLAMA-INTERNAL` | — (`models`: add Qwen3-MoE native MTP) | — |
| `0008-models-expose-glm5-next-stage-graph-semantics.patch` | `RETIRE-HOST-HALF` | `include/llama/` (ex-`0009`; host wrapper) | `native.rs` |
| `0009-skippy-add-clef-joint-decision-reads.patch` | `RETIRE-HOST-HALF` | **Host half retired (R3-D)** (ex-`0010`): keeps `enum llama_decision_order` + `llama_batch_ext_set_decision_order` in `include/llama.h`. Destination: `skippy_api` (`clef.{h,cpp}`) & `skippy-api-rs` | `clef.rs` (via `skippy`) |
| `0010-models-expose-metis16-delegated-pass-layers.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0011`; `models`: expose Metis16 delegated pass layers) | — |
| `0011-test-skippy-cover-head-input-publication.patch` | `KEEP-LLAMA-INTERNAL` | `tests/stage/graph_build_inputs.cpp`, `tests/stage/graph_contract_cases.cmake` (ex-`0012`) | — |
| `0012-models-add-laguna-dflash-drafts.patch` | `RETIRE-HOST-HALF` | `include/verify_rollback.h` (ex-`0013`) | `dflash.rs` |
| `0013-models-add-dspine-block-parallel-drafter-support.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0014`; `dflash`: add DSpine draft model support) | — |
| `0014-models-shape-dflash-inkling2-zonos3-builders-for-stage-proof.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0015`; `models`: shape dflash inkling2 zonos3 builders for stage) | — |
| `0015-gemma4-register-shared-kv-pruning-inputs.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0016`; `gemma4`: register request inputs for shared KV pruning) | — |
| `0016-minimax-m3-load-indexer-tensors-by-attention-role.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0017`; `minimax-m3`: load indexer tensors by attention role) | — |
| `0017-inkling-preserve-media-aware-template-routing.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0018`; `inkling`: preserve media-aware template routing) | — |
| `0018-dspine-populate-the-graph-owned-lattice-stash.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0019`; `dspine`: populate the graph-owned lattice stash) | — |
| `0019-muse-glimmer-retain-token-aware-turn-boundaries.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0020`; `muse-glimmer`: retain token-aware continuation and turn) | — |
| `0020-models-preserve-checkpoint-layouts-and-head-scales.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0021`; `models`: preserve checkpoint layouts and head scales) | — |
| `0021-skippy-add-receipt-recorder-and-replay.patch` | `RETIRE-HOST-HALF` | **Host half retired (R4-5B / `R4-3C-3`)** (ex-`0022`/`0024`): decoupled onto `include/llama-receipt.h`; host half moved to `skippy_api` (`receipts_*`, `llama/receipts{,_runtime}`) & `skippy-api-rs` (`skippy::receipts`) | `native/receipts*.rs` (via `skippy::receipts` + `StagedModel::llama_context()`) |

## `skippy-ffi` Symbol Coverage (`0` `skippy_*` bindings)

All 26 remaining `skippy_*` bindings (`skippy_abi_*`, `skippy_apply_chat_template_json`, `skippy_error_free`, `skippy_model_*`, `skippy_parse_chat_response_json`, `skippy_runtime_config_default`, `skippy_session_*`) were retired in `R4-3C-3` onto upstream-prefixed C11/C++17 entry points (`include/llama-stage.h`, `include/llama-state.h`, `common/stage-chat.h`), wrapped in C++23 by `skippy_api::llama::{StagedModel,StagedSession,ChatTemplates}` and exposed safely to Rust through `skippy-api-rs`. `rg -c 'pub fn skippy_' crates/skippy-ffi/src/bindings/` is **0**.
