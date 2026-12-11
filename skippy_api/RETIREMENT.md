# `llama_cpp/patches` Retirement Ledger

Snapshot after `R4-ExecVerify`: **75** core patches (`llama_cpp/patches/*.patch`) + **24** `model_support` patches (`llama_cpp/patches/model_support/*.patch`) = **99 hand-maintained patches total** (zero unclassified; **112 -> 111** in R4-2D via deletion of `model_support/0005`, **111 -> 107** in R4-4B-2 via deletion of core `0064`, `0065` and `model_support` `0026`, `0027`, and **107 -> 99** in `R4-ExecVerify` via deletion of core `0007`, `0008`, `0013`, `0015`, `0037`, `0041`, `0043` and `model_support/0009`), and **26** `skippy_*` bindings in `crates/skippy-ffi/src/bindings/skippy.rs` (158 at baseline; R2-B retired 11 `skippy_asr_*`, R3-D retired 13 Clef/N-gram/device functions, R4-1D retired 16 Laya/GGUF/tokenization functions, R4-2D retired 5 signal/System One/causal-readout functions, R4-3D retired 5 workload/native-model functions, R4-3B-D retired 5 tracing/logprobs/batch-size functions, R4-5B retired 18 receipt functions while adding temporary `skippy_model_llama_context`, R4-3C-1 retired 18 `stage_plan`/`event` functions -> 68, R4-4B-1 retired 13 memory/state/KV-page/CacheGen functions -> 55, R4-4B-2 retired 9 resident-prefix/checkpoint functions -> 46, and `R4-ExecVerify` retired 20 sampling/execution/MTP/verify/trim functions -> **26**).

Target end-state: `include/skippy/*` and `src/skippy/*` are completely removed from `llama_cpp/patches/`, leaving only `KEEP-LLAMA-INTERNAL` and `UPSTREAM-FIX` patches.

## Summary Counts

| Bucket | Core | `model_support` | Total | Disposition |
|---|---:|---:|---:|---|
| `RETIRE-FULL` | 8 | 2 | **10** | Touches only `include/skippy/*`, `src/skippy/*`, build/tests — delete patch after cutover |
| `RETIRE-HOST-HALF` | 22 | 9 | **31** | Mixes `src/skippy/*` host logic with `llama`/`ggml` hooks — move host half to `skippy_api`, shrink patch |
| `KEEP-LLAMA-INTERNAL` | 40 | 13 | **53** | Pure `llama`/`ggml`/Metal/CUDA/model-family internals — stays in `llama_cpp/patches/` |
| `UPSTREAM-FIX` | 5 | 0 | **5** | Standalone upstream `llama.cpp` fixes — stays until upstreamed |
| **Total** | **75** | **24** | **99** | Zero unclassified |

## Ordered Retirement Waves

| Wave | Scope | Patches Retired / Shrunk | Prerequisite |
|---|---|---|---|
| **R1** | Single-closure link seam (`skippy-api-rs` ↔ `skippy-ffi`) + `dynamic-loader` shim + rebase `origin/port/mesh-2907-facade-contracts` (`argmax_sampling.h`, `selected_log_probs.h`, `host_experts.h`, `llama/causal_readout.h`, `verify_rollback.h`) | Cutover seam (follow-up: `cards/R1b-redesign-dynamic-native-runtime.md`) | Wave 0 (`Justfile` + `.clang-tidy`) |
| **R2** | Pilot: Whisper ASR wrapper (`model_support/0008` ex-`0009`) | Shrink `ms/0008` to build-only CMake; delete `skippy_asr_*` C ABI. **Done** (R2-B): `crates/skippy-runtime/src/speech_recognition.rs` calls `skippy-api-rs`, and `skippy-ffi` carries 147 bindings | Wave 0 + R1 (Phase B cutover) |
| **R3a** | Argmax + selected logits (`0013` deleted, `0008` ex-`0010`) | **Done (`R4-2D` + `R4-ExecVerify`)**: deleted `0013` (`skippy_sampling_argmax`), stripped `0008` (ex-`0010`) (`argmax_sampling.h`, `selected_log_probs.h` covered; `llama_model_has_causal_attn` exported in `include/llama.h` & `src/llama-model.cpp`) | R1 |
| **R3b** | Per-token logprobs (`model_support/0009` deleted) | **Done (R4-3B-D + `R4-ExecVerify`)**: `include/logprobs.h` + `include/logit_math.h` + `src/llama/logprobs.cpp` (`skippy_api` / `skippy-api-rs`); `skippy_session_take_token_logprobs`, `include/skippy/logprobs.h`, and `src/skippy/logprobs.cpp` retired in R4-3B-D; `model_support/0009` completely deleted in `R4-ExecVerify` | R1 + `logit_math` |
| **R3c** | System One & Clef (`ms/0004`, deleted `ms/0005`, `ms/0010` ex-`0011`/`0012`) | **Done (R3-D Clef, R4-2D System One)**: shrunk `ms/0010` (ex-`0012`) to `llama_batch_ext_set_decision_order`; deleted `ms/0005` & shrunk `ms/0004` to `llama_diffusion_canvas_length`; retired `skippy_clef_*` (6), `skippy_system_one_*` (2), `FEATURE_CLEF_DECISIONS`, and `FEATURE_SYSTEM_ONE` (`native.rs` cut over to `skippy-api-rs`) | R1 |
| **R3d** | Task pool, batch sampling, N-gram & devices (`0037`/`0041` deleted, `0019` ex-`0023`, `0001`/`0002`/`0005`) | **Done (`R3-D` + `R4-ExecVerify`)**: `skippy_ngram_cache_*` (5) & `skippy_backend_device_*` (2) removed in R3-D; `0037` & `0041` deleted and `skippy_*` execution/sampling entry points removed in `R4-ExecVerify` (host execution/sampling moved to `skippy_api` + `skippy-api-rs`) | R1 |
| **R4 Slice 1** | `workloads.cpp`, `tokenization.cpp`, `devices.cpp`, `events.cpp`, `model_package.cpp`, `ms/0005` (`laya`, ex-`0006`) | **Partial (R4-1D, R4-3D, R4-3C-1)**: retired `skippy_{tokenize,detokenize,token_is_eog}`, `model_package.{h,cpp}`, `workloads.{h,cpp}`, `stage_plan.{h,cpp}`, `events.{h,cpp}` (`skippy_runtime_event_v1` remains for `model_open*_with_events` until Wave 2 `3C-3`), shrank `ms/0005` (`laya` C ABI). Chat-template helpers (`skippy_{apply_chat_template,parse_chat_response}_json`) remain for Wave 2 | R1 |
| **R4 Slice 2** | `sampling*.cpp`, `chat_sampling.cpp`, `signals`, execution (`0001`, `0002`, `0013` deleted) | **Done (`R4-2D` + `R4-ExecVerify`)**: retired `include/skippy/{signals,sampling,execution}.h`, `src/skippy/{sampling,sampling_argmax,execution}.cpp`, `src/skippy/sampling_argmax.h`, and all 13 sampling/prefill/decode/batch/export C bindings (`skippy_session_{configure_chat_sampling,sample_current,copy_output_activation_frame}`, `skippy_prefill_chunk*`, `skippy_decode_step*`, `skippy_decode_batch_sampled`, `skippy_iteration_batch_sampled`) onto `include/llama-stage.h` (`llama_decode_stage`, `llama_context_activation_export_{count,at}`, `llama_model_n_pos_per_embd`), `skippy_api`, `skippy-api-rs`, and `crates/skippy-runtime` | R1 + `logit_math` |
| **R4 Slice 3** | `stage_plan*.cpp`, `stage_execution_contract.cpp`, `model_source.cpp`, `workloads.cpp`, `tracing`, `logprobs` | **Partial (R4-3D, R4-3B-D, R4-3C-1)**: `workloads`, `tracing`, `logprobs`, and `stage_plan`/`event` C bindings retired (`113 -> 68`). Remaining session/model lifecycle (`skippy_session_*`, `skippy_model_*`, `skippy_apply_chat_template_json`, `skippy_parse_chat_response_json`, `skippy_runtime_config_default`, `skippy_abi_*`) stays for Wave 2 (`3C-3`) | R1 |
| **R4 Slice 4** | `speculative_decoding.cpp`, `verification.cpp`, resident prefix/checkpoint, verify window (`0007`/`0008`/`0015`/`0043` deleted, `0016` ex-`0020`, `0031` ex-`0035`, `0057` ex-`0064`, `0063` ex-`0070`) | **Done (4B-1 + 4B-2 + `R4-ExecVerify`)**: 4B-1 retired 13 memory/state/KV-page/CacheGen bindings (`68 -> 55`); 4B-2 retired 9 resident-prefix/checkpoint bindings (`55 -> 46`) and deleted 4 patches; `R4-ExecVerify` retired `include/skippy/speculative_decoding.h`, `src/skippy/{speculative_decoding,verification,state}.cpp`, and the 7 MTP/verify/trim bindings (`skippy_decode_step_sampled_mtp`, `skippy_decode_step_frame_sampled_mtp`, `skippy_verify_tokens`, `skippy_verify_tokens_frame_sampled`, `skippy_trim_session`, `skippy_retire_verify_checkpoint`, `skippy_session_verify_rollback_counts`), added `llama_{memory_needs_verify_checkpoint,verify_window_inplace_capacity,recurrent_seq_get_rolled_back_data}` (`llama-state.h`) and `llama_context_{set_,}mtp_context`, `llama_context_{set_external_mtp_capture,take_external_mtp_embeddings}` (`llama-stage.h`), deleted 8 patches (`107 -> 99`), and cut `skippy_api`, `skippy-api-rs`, and `crates/skippy-runtime` over (`46 -> 26` bindings) | R1 |
| **R4 Slice 5** | Receipt recorder/replay host half (`model_support/0024`, ex-`0025`/`0026`) | **Done (R4-5A + R4-5B)**: pure receipt core in `skippy_api/{include,src}/receipts_*`, native wrapper in `include/llama/receipts{,_runtime}.h` + `src/llama/receipts{,_runtime}.cpp`, and Rust bridge in `skippy-api-rs` (`skippy::receipts`); `ms/0024` decoupled onto `include/llama-receipt.h`; all 18 `skippy_*receipt*` bindings retired (`+1` temporary `skippy_model_llama_context` retiring in Wave 2 `3C-3`) | R1 |
| **R5+ (Post-R4)** | Path to version-bump `llama.cpp` upgrades (`cards/LLAMA-UPGRADE-PATH.md`, `cards/KEEP-INTERNAL-REDUCTION.md`, `cards/RECEIPT-AUDITING-PLUGIN.md`, `cards/R1b-redesign-dynamic-native-runtime.md`, `UPSTREAM.md`) | **Planned**: close ABI/type/semantic guards, evict movable-out patches (`R5-1`..`R5-3`), upstream non-proprietary PRs (`R5-4`), squash subsystems (`R5-5`), and build uniform receipt-auditing plugin | Wave R4 (`0` `skippy_*` bindings) |

### Patches Deleted in `R4-ExecVerify` (`8`: `107 -> 99`)

1. Core `0007-fix-skippy-keep-native-MTP-state-across-verify-trims.patch` (host verify/MTP trim state moved to `skippy_api::VerifyWindowHost` + `MtpPrefixState`)
2. Core `0008-fix-skippy-stop-re-attaching-backend-samplers-betwee.patch` (backend sampler lifecycle moved to `skippy::llama::ChatSampler`)
3. Core `0013-fix-skippy-take-the-argmax-path-for-temperature-0-ch.patch` (argmax fast path moved to `skippy::llama::ChatSampler`; `src/skippy/sampling_argmax.h` deleted)
4. Core `0015-skippy-roll-back-staged-verify-windows-in-place.patch` (in-place verify window rollback moved to `skippy::llama::VerifyWindowHost` + `llama-state.h`)
5. Core `0037-skippy-sample-a-wave-through-a-configurable-executor.patch` (batch sampling wave executor moved to `skippy_api::sample_slots_across_executor`)
6. Core `0041-skippy-a-helper-takes-a-run-s-tasks-only-while-that-.patch` (scoped task runner moved to `skippy_api::TaskPool`)
7. Core `0043-test-skippy-restore-hybrid-checkpoint-components.patch` (covered by `skippy_api` `state_llama_test`)
8. `model_support/0009-skippy-record-per-token-logprobs-while-sampling.patch` (remaining `SKIPPY_SAMPLING_FLAG_LOGPROBS` / `top_logprobs` / host-logit retention obsolete once sampling moved to `skippy_api`)

## Core Patches (`llama_cpp/patches/*.patch` — 75)

| Patch | Bucket | `skippy_api` Destination / Notes | Live Rust Callers (`crates/skippy-runtime`) |
|---|---|---|---|
| `0001-feat-skippy-define-graph-derived-native-ABI.patch` | `RETIRE-HOST-HALF` | `include/llama-{stage,state}.h` & `include/skippy/{common,events,runtime,runtime_config}.h` (`include/skippy/{execution,sampling,speculative_decoding,state,stage_plan,workloads,signals,model_package,devices}.h` & 20 execution/sampling/MTP/verify/trim bindings retired across R3-D..`R4-ExecVerify`; `include/llama-stage.h` adds `llama_decode_stage`, `llama_context_activation_export_{count,at}`, `llama_model_n_pos_per_embd`, `llama_context_{set_,}mtp_context`, `llama_context_{set_external_mtp_capture,take_external_mtp_embeddings}`) | `session.rs`, `native.rs` |
| `0002-feat-skippy-realize-admitted-stages-from-live-graphs.patch` | `RETIRE-HOST-HALF` | `src/llama-stage.cpp` & `src/skippy/{chat_templates,model_lifecycle,model_loading,runtime_events,session}.cpp` (`src/skippy/{execution,sampling,speculative_decoding,state,verification,workloads,stage_plan,events,model_package,devices}.cpp` retired across R3-D..`R4-ExecVerify`) | `session.rs`, `native.rs` |
| `0003-feat-llama-integrate-live-stage-planning-and-executi.patch` | `KEEP-LLAMA-INTERNAL` | — (`feat(llama)`: live stage planning, `llama_decode_stage`, external MTP capture, `mtp_context` pointer on `llama_context`, activation export views) | — |
| `0004-feat-models-expose-stage-independent-graph-semantics.patch` | `RETIRE-HOST-HALF` | `include/llama/staged.h` (`llama.cpp` graph-build inputs & stage boundary metadata) | `native.rs` (via `skippy-ffi`) |
| `0005-build-skippy-wire-native-runtime-and-backend-support.patch` | `KEEP-LLAMA-INTERNAL` | — (`build(skippy)`: CMake targets; `src/skippy/{execution,sampling,speculative_decoding,state,verification,workloads,model_package,devices,events}.cpp` entries removed, `llama-{stage,state}.cpp` added; `common/stage-chat.cpp` uses `skippy_model_llama_model`) | — |
| `0006-test-skippy-cover-live-graph-and-state-contracts.patch` | `RETIRE-FULL` | `skippy_api/tests/` (`tests/skippy/` reduced to kept C++ ABI/internal contract fixtures; `test_sampling`, `test_chat_sampling`, `test_speculative_decoding`, `test_verify_rollback` retired in `R4-ExecVerify`) | `native.rs`, `kv_pages.rs` |
| `0007-server-use-a-secure-RNG-for-generated-IDs.patch` | `UPSTREAM-FIX` | — (ex-`0009`; `server: use a secure RNG for generated IDs`) | — |
| `0008-feat-skippy-read-selected-token-scores-in-causal-bat.patch` | `RETIRE-HOST-HALF` | `include/selected_log_probs.h`, `include/llama/causal_readout.h` (ex-`0010`; `skippy_model_supports_causal_readout` retired in R4-2D; exports `llama_model_has_causal_attn` and `llama_model_has_classifier_head`) | `activation/iteration_execution.rs` (via `skippy`) |
| `0009-grammar-match-literal-lazy-triggers-without-regex.patch` | `UPSTREAM-FIX` | — (ex-`0011`; `grammar: match literal lazy triggers without regex`) | — |
| `0010-feat-skippy-place-routed-experts-of-a-block-range-in.patch` | `RETIRE-FULL` | `include/host_experts.h` (ex-`0012`) | `native.rs` (via `skippy-ffi`) |
| `0011-skippy-size-recurrent-rollback-for-speculative-verif.patch` | `RETIRE-HOST-HALF` | `include/verify_rollback.h`, `include/llama-state.h` (ex-`0014`; recurrent rollback sizing & `llama_recurrent_seq_get_rolled_back_data`) | `session.rs`, `activation.rs` (via `skippy::VerifyWindowHost`) |
| `0012-skippy-report-which-layer-inputs-a-graph-publishes.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0016`; `skippy: report published layer inputs including head input`) | — |
| `0013-skippy-retain-fatal-CUDA-diagnostics.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0017`; `skippy: retain fatal CUDA diagnostics during quiet device`) | — |
| `0014-test-bound-synthetic-MiMo2-KV-geometry.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0018`; `test: bound MiMo2 KV geometry and derive fused MTP shape from`) | — |
| `0015-skippy-release-temporary-MTP-planning-contexts.patch` | `RETIRE-FULL` | `include/llama/mtp.h` (ex-`0019`) | `native.rs` (via `skippy-ffi`) |
| `0016-skippy-restore-resident-prefixes-as-shared-cells-plu.patch` | `RETIRE-HOST-HALF` | **Host half retired (R4-4B-2)** (ex-`0020`): decoupled onto `include/llama-state.h`, `skippy::llama::ResidentPrefixCache`, and `skippy::state` | `native.rs`, `session.rs`, `resident_prefix.rs`, `kv_pages.rs` |
| `0017-skippy-open-models-without-rollback-snapshots-unless.patch` | `RETIRE-FULL` | `include/llama/` (ex-`0021`; host wrapper) | `native.rs` (via `skippy-ffi`) |
| `0018-skippy-report-native-trace-spans-and-GPU-command-tim.patch` | `KEEP-LLAMA-INTERNAL` | `include/llama/tracing.h` (ex-`0022`; `llama_trace_span` + `src/llama-trace.cpp` hooked by `BackendTracingHost`) | `native_tracing.rs` (via `skippy::TraceCollector`) |
| `0019-skippy-sample-a-batch-s-requests-concurrently.patch` | `RETIRE-HOST-HALF` | `include/sampling.h`, `include/task_pool.h` (ex-`0023`; remaining llama/common sampling context helpers) | `activation.rs` (via `skippy`) |
| `0020-skippy-trace-K-V-row-list-runs.patch` | `KEEP-LLAMA-INTERNAL` | `include/llama/tracing.h` (ex-`0024`; uses `src/llama-trace.cpp`) | `native_tracing.rs` (via `skippy::TraceCollector`) |
| `0021-ggml-metal-read-consecutive-row-list-blocks-like-den.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0025`; `ggml-metal: read consecutive row-list blocks like dense`) | — |
| `0022-llama-keep-a-sequence-s-unified-pool-cells-in-chunks.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0026`; `llama: keep a sequence's unified-pool cells in chunks`) | — |
| `0023-ggml-metal-compile-a-gather-free-row-list-attention-.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0027`; `ggml-metal: compile a gather-free row-list attention variant`) | — |
| `0024-ggml-metal-let-GGML_METAL_CAPTURE_DIR-choose-where-a.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0028`; `ggml-metal: let GGML_METAL_CAPTURE_DIR choose where a capture`) | — |
| `0025-tests-per-call-cost-of-ordinary-vs-row-list-decode-a.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0029`; `tests: per-call cost of ordinary vs row-list decode attention`) | — |
| `0026-llama-ggml-metal-start-every-row-list-run-on-an-atte.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0030`; `llama, ggml-metal: start every row-list run on an attention`) | — |
| `0027-ggml-metal-GGML_METAL_ROWS_DEBUG-counts-the-row-atte.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0031`; `ggml-metal: GGML_METAL_ROWS_DEBUG counts the row-attention`) | — |
| `0028-ggml-skippy-report-every-backend-buffer-s-life-as-a-.patch` | `KEEP-LLAMA-INTERNAL` | `include/llama/tracing.h` (ex-`0032`; `ggml_backend_buffer_event` hooked by `BackendTracingHost`) | `native_tracing.rs` (via `skippy::TraceCollector`) |
| `0029-llama-zero-KV-pool-cells-as-the-high-water-mark-adva.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0033`; `llama: zero KV pool cells as the high-water mark advances`) | — |
| `0030-llama-give-the-pages-of-freed-KV-chunks-back-to-the-.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0034`; `llama: give the pages of freed KV chunks back to the kernel`) | — |
| `0031-skippy-size-the-unified-KV-pool-and-choose-its-memor.patch` | `RETIRE-HOST-HALF` | `include/llama/resident_prefix.h` (ex-`0035`) | `native.rs` (via `skippy-ffi`) |
| `0032-llama-place-each-request-s-share-of-a-batch-together.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0036`; `llama: place each request's share of a batch together`) | — |
| `0033-tests-check-row-list-attention-over-the-lists-a-unif.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0038`; `tests: check row-list attention over the lists a unified KV`) | — |
| `0034-llama-reclaim-released-chunks-before-compaction-copi.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0039`; `llama: reclaim released chunks before compaction copies rows`) | — |
| `0035-ggml-metal-check-every-row-list-entry-before-reading.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0040`; `ggml-metal: check every row-list entry before reading a block`) | — |
| `0036-skippy-apply-the-KV-memory-options-to-every-attentio.patch` | `RETIRE-FULL` | `include/llama/` (ex-`0042`; host wrapper) | `native.rs` (via `skippy-ffi`) |
| `0037-test-skippy-admit-separate-resident-capability-components.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0044`; `test-skippy: admit separate resident capability components`) | — |
| `0038-ggml-metal-classify-empty-command-buffers-as-other-work.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0045`; `ggml-metal: classify empty command buffers as other work`) | — |
| `0039-skip-clearing-fully-overwritten-kv-import-chunks.patch` | `RETIRE-HOST-HALF` | `include/llama/` (ex-`0046`; host wrapper) | `kv_pages.rs` |
| `0040-test-align-fused-operation-diagnostics-with-upstream.patch` | `RETIRE-FULL` | `include/llama/` (ex-`0047`; host wrapper) | — |
| `0041-cuda-initialize-devices-without-optional-nvml-headers.patch` | `UPSTREAM-FIX` | — (ex-`0048`; `cuda: retain device initialization without optional NVML`) | — |
| `0042-skippy-track-upstream-in-place-state-fill-effects.patch` | `RETIRE-FULL` | `include/llama/` (ex-`0049`; host wrapper) | — |
| `0043-sampling-begin-each-logical-batch-transaction.patch` | `RETIRE-HOST-HALF` | `include/llama/` (ex-`0050`; host wrapper; `skippy_batch_begin` removed from `execution.cpp`) | — |
| `0044-lora-retain-the-primal-activation-for-adapter-deltas.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0051`; `lora: retain the primal activation for adapter deltas`) | — |
| `0045-cachegen-import-only-into-empty-kv-cells.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0052`; `cachegen: import only into empty KV cells`) | — |
| `0046-cache-restore-composite-attention-occupancy-reporting.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0053`; pure `src/llama-state.cpp` composite-attention occupancy reporting; 0 `skippy` hunks) | — |
| `0047-test-expect-fill-in-recurrent-planning-proofs.patch` | `RETIRE-FULL` | `include/llama/` (ex-`0054`; host wrapper) | — |
| `0048-skippy-preserve-loader-progress-and-position-contracts.patch` | `RETIRE-HOST-HALF` | `include/llama/{staged,model_graph}.h` (ex-`0055`; thin host hook) | `native.rs` |
| `0049-skippy-preserve-text-chat-parser-contract.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0056`; `skippy: keep the text chat bridge compatible with token-aware`) | — |
| `0050-test-retain-cachegen-fixture-parameters.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0057`; `test: retain CacheGen fixture parameters through cache`) | — |
| `0051-graph-preserve-registered-expert-scales.patch` | `RETIRE-HOST-HALF` | `include/llama/{staged,model_graph}.h` (ex-`0058`; thin host hook) | `native.rs` |
| `0052-graph-share-moe-routing-with-scaled-projections.patch` | `RETIRE-HOST-HALF` | `include/llama/{staged,model_graph}.h` (ex-`0059`; thin host hook) | `native.rs` |
| `0053-metal-trace-chunked-graph-submission.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0060`; `metal: trace command buffers in chunked graph submission`) | — |
| `0054-test-pass-recurrent-replay-policy.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0061`; `test: pass recurrent replay policy in state round trip`) | — |
| `0055-build-shorten-vulkan-shader-generator-paths.patch` | `UPSTREAM-FIX` | — (ex-`0062`; `build: shorten Vulkan shader-generator build paths`) | — |
| `0056-graph-preserve-lora-and-scaled-expert-projections.patch` | `RETIRE-HOST-HALF` | `include/llama/{staged,model_graph}.h` (ex-`0063`; thin host hook) | `native.rs` |
| `0057-skippy-pool-fixed-size-resident-checkpoint-buffers.patch` | `RETIRE-HOST-HALF` | **Host half retired (R4-4B-2)** (ex-`0064`, prev `0066`): shrunk to `llama_context_pinned_host_buft`, `llama_recurrent_one_cell_size`, and `llama_recurrent_seq_write_exact` in `include/llama-state.h` & `src/llama-state.cpp`; `CheckpointPool` lives in `skippy_api` | `native.rs`, `session.rs` (via `skippy::ResidentPrefixCache`) |
| `0058-llama-grow-top-p-s-sorted-prefix-in-steps.patch` | `UPSTREAM-FIX` | — (ex-`0065`; `llama: grow top_p's sorted prefix in steps`) | — |
| `0059-ggml-cuda-report-each-graph-compute-s-GPU-time-as-co.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0066`; `ggml-cuda: report each graph compute's GPU time as command`) | — |
| `0060-ggml-cuda-report-copies-allocations-and-BLAS-setup-a.patch` | `KEEP-LLAMA-INTERNAL` | `include/llama/tracing.h` (ex-`0067`; `src/skippy/tracing.cpp` hunk retired in R4-3B-D) | `native_tracing.rs` (via `skippy::TraceCollector`) |
| `0061-llama-run-a-prompt-chunk-and-decodes-in-one-ubatch.patch` | `RETIRE-HOST-HALF` | `include/llama/{staged,model_graph}.h` (ex-`0068`; thin host hook) | `session.rs`, `activation.rs` |
| `0062-llama-let-recurrent-memory-hold-states-for-sequences.patch` | `RETIRE-HOST-HALF` | `include/llama/{staged,model_graph}.h` (ex-`0069`; thin host hook) | `session.rs`, `kv_pages.rs` |
| `0063-skippy-keep-resident-recurrent-checkpoints-in-shared.patch` | `RETIRE-HOST-HALF` | **Host half retired (R4-4B-2)** (ex-`0070`, prev `0072`): shrunk to `llama_context_resident_cell_capacity`, `llama_recurrent_seq_{can_share_cell,cp,rm}`, `llama_attention_seq_{cp,rm}`, `llama_context_kv_unified`, and `llama_memory_has_attention` in `include/llama-state.h` & `src/llama-state.cpp`; `ResidentCellBudget` lives in `skippy_api` | `native.rs`, `session.rs` (via `skippy::ResidentPrefixCache`) |
| `0064-ggml-gated-delta-net-snapshots-at-chosen-tokens.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0071`; `ggml: gated delta net snapshots at chosen tokens`) | — |
| `0065-ggml-cuda-gated-delta-net-snapshots-at-chosen-tokens.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0072`; `ggml-cuda: gated delta net snapshots at chosen tokens`) | — |
| `0066-ggml-metal-gated-delta-net-snapshots-at-chosen-token.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0073`; `ggml-metal: gated delta net snapshots at chosen tokens`) | — |
| `0067-llama-copy-requested-recurrent-states-out-of-the-pas.patch` | `RETIRE-HOST-HALF` | `include/llama/{staged,model_graph}.h` (ex-`0074`; thin host hook) | `session.rs`, `activation.rs` |
| `0068-llama-read-a-steady-decode-s-recurrent-states-where-.patch` | `RETIRE-HOST-HALF` | `include/llama/{staged,model_graph}.h` (ex-`0075`; thin host hook) | `session.rs`, `activation.rs` |
| `0069-common-sample-a-top-k-chain-from-its-largest-logits-.patch` | `RETIRE-HOST-HALF` | `include/llama/` (ex-`0076`; host wrapper) | `session.rs`, `activation.rs` (via `skippy`) |
| `0070-llama-read-a-steady-decode-s-conv-states-where-they-.patch` | `RETIRE-HOST-HALF` | `include/llama/{staged,model_graph}.h` (ex-`0077`; thin host hook) | `session.rs`, `activation.rs` |
| `0071-ggml-metal-convolve-a-decode-s-rows-in-full-threadgr.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0078`; `ggml-metal: convolve a decode's rows in full threadgroups`) | — |
| `0072-ggml-ssm_conv_update-a-conv-step-that-also-returns-t.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0079`; `ggml: ssm_conv_update, a conv step that also returns the next`) | — |
| `0073-ggml-cuda-ssm_conv_update-storing-its-next-states-in.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0080`; `ggml-cuda: ssm_conv_update, storing its next states in the`) | — |
| `0074-ggml-metal-ssm_conv_update-storing-its-next-states-i.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0081`; `ggml-metal: ssm_conv_update, storing its next states in the`) | — |
| `0075-llama-take-a-decode-s-conv-step-in-one-ssm_conv_upda.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0082`; `llama: take a decode's conv step in one ssm_conv_update`) | — |

## `model_support` Patches (`llama_cpp/patches/model_support/*.patch` — 24)

| Patch | Bucket | `skippy_api` Destination / Notes | Live Rust Callers (`crates/skippy-runtime`) |
|---|---|---|---|
| `0001-models-add-inkling-family-support.patch` | `RETIRE-HOST-HALF` | `include/llama/{staged,stage_execution}.h` (`include/llama-stage.h` M-RoPE / external MTP helpers) | `session.rs`, `stage_planning.rs`, `native.rs` |
| `0002-fix-kimi-k3-name-residual-checkpoint-activation-port.patch` | `KEEP-LLAMA-INTERNAL` | — (`fix(kimi-k3)`: name residual checkpoint activation ports) | — |
| `0003-llama-port-diffusiongemma-support.patch` | `KEEP-LLAMA-INTERNAL` | — (`llama`: port DiffusionGemma support) | — |
| `0004-skippy-add-diffusiongemma-system-one-reads.patch` | `RETIRE-HOST-HALF` | **Host half retired (R4-2D)**: keeps only `llama_diffusion_canvas_length` in `include/llama.h` & `src/models/diffusion-gemma.cpp`. Destination: `skippy_api` (`system_one.{h,cpp}`) & `skippy-api-rs` | `native.rs`, `decision/` (via `skippy`) |
| `0005-models-add-laya-decision-model-support.patch` | `RETIRE-HOST-HALF` | **Host half retired (R4-1D)** (prev `0006`): keeps `tools/laya/laya.{h,cpp}` with `extern "C" LLAMA_API laya_c_*`. Destination: `skippy_api` (`laya.{h,cpp}`) & `skippy-api-rs` | `laya.rs` (via `skippy`) |
| `0006-fix-muse-glimmer-parse-implicit-reasoning-continuati.patch` | `KEEP-LLAMA-INTERNAL` | — (`fix(muse-glimmer)`: parse implicit reasoning continuations) | — |
| `0007-models-add-qwen3-moe-native-mtp.patch` | `KEEP-LLAMA-INTERNAL` | — (`models`: add Qwen3-MoE native MTP) | — |
| `0008-skippy-add-whisper-speech-recognition.patch` | `RETIRE-HOST-HALF` | **Host half retired (R2-B)**: keeps `SKIPPY_WHISPER_SOURCE_DIR` CMake hook. Destination: `skippy_api` (`asr.{h,cpp}`) & `skippy-api-rs` | `speech_recognition.rs` (via `skippy`) |
| `0009-models-expose-glm5-next-stage-graph-semantics.patch` | `RETIRE-HOST-HALF` | `include/llama/` (ex-`0010`; host wrapper) | `native.rs` (via `skippy-ffi`) |
| `0010-skippy-add-clef-joint-decision-reads.patch` | `RETIRE-HOST-HALF` | **Host half retired (R3-D)** (ex-`0011`): keeps `enum llama_decision_order` + `llama_batch_ext_set_decision_order` in `include/llama.h`. Destination: `skippy_api` (`clef.{h,cpp}`) & `skippy-api-rs` | `clef.rs` (via `skippy`) |
| `0011-models-expose-metis16-delegated-pass-layers.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0012`; `models`: expose Metis16 delegated pass layers) | — |
| `0012-test-skippy-cover-head-input-publication.patch` | `RETIRE-FULL` | `include/verify_rollback.h` (ex-`0013`) | — |
| `0013-models-add-laguna-dflash-drafts.patch` | `RETIRE-HOST-HALF` | `include/verify_rollback.h` (ex-`0014`) | `dflash.rs` |
| `0014-models-add-dspine-block-parallel-drafter-support.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0015`; `dflash`: add DSpine draft model support) | — |
| `0015-skippy-remove-callback-backed-checkpoint-serving.patch` | `RETIRE-HOST-HALF` | `include/llama/` (ex-`0016`; host wrapper) | `kv_pages.rs` |
| `0016-models-shape-dflash-inkling2-zonos3-builders-for-stage-proof.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0017`; `models`: shape dflash inkling2 zonos3 builders for stage) | — |
| `0017-gemma4-register-shared-kv-pruning-inputs.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0018`; `gemma4`: register request inputs for shared KV pruning) | — |
| `0018-minimax-m3-load-indexer-tensors-by-attention-role.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0019`; `minimax-m3`: load indexer tensors by attention role) | — |
| `0019-inkling-preserve-media-aware-template-routing.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0020`; `inkling`: preserve media-aware template routing) | — |
| `0020-dspine-populate-the-graph-owned-lattice-stash.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0021`; `dspine`: populate the graph-owned lattice stash) | — |
| `0021-muse-glimmer-retain-token-aware-turn-boundaries.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0022`; `muse-glimmer`: retain token-aware continuation and turn) | — |
| `0022-models-preserve-checkpoint-layouts-and-head-scales.patch` | `KEEP-LLAMA-INTERNAL` | — (ex-`0023`; `models`: preserve checkpoint layouts and head scales) | — |
| `0023-abi-distinguish-b12780-upstream-c-layouts.patch` | `RETIRE-FULL` | `include/llama/` (ex-`0024`; host wrapper) | — |
| `0024-skippy-add-receipt-recorder-and-replay.patch` | `RETIRE-HOST-HALF` | **Host half retired (R4-5B)** (ex-`0025`, prev `0026`): decoupled onto `include/llama-receipt.h`; host half moved to `skippy_api` (`receipts_*`, `llama/receipts{,_runtime}`) & `skippy-api-rs` (`skippy::receipts`) | `native/receipts*.rs` (via `skippy::receipts` + temporary `skippy_model_llama_context`) |

## `skippy-ffi` Symbol Coverage (26 `skippy_*` bindings)

| Symbol | Target Wave | Live Callers |
|---|---|---|
| `skippy_abi_features` | Wave 2 (`3C-3`) | none (re-exported / unused) |
| `skippy_abi_version` | Wave 2 (`3C-3`) | `artifact_plan_tests.rs`, `package.rs` |
| `skippy_apply_chat_template_json` | Wave 2 (`3C-3`) | `native.rs` |
| `skippy_error_free` | Covered (`skippy_api`) | `error.rs`, `receipts.rs` |
| `skippy_model_attach_mtp_draft_model` | Wave 2 (`3C-3`) | `native.rs` |
| `skippy_model_free` | Covered (`skippy_api`) | `native.rs` |
| `skippy_model_input_activation_boundary` | Wave 2 (`3C-3`) | `native.rs` |
| `skippy_model_llama_context` | Wave 2 (`3C-3`) | `native.rs`, `native/receipts.rs`, `native/receipt_attention.rs`, `native/receipt_glue.rs` |
| `skippy_model_llama_model` | Wave 2 (`3C-3`) | `native.rs`, `media.rs`, `vocabulary.rs` |
| `skippy_model_open` | Covered (`skippy_api`) | `speech_recognition.rs`, `logging.rs`, `native.rs`, `runtime_events.rs`, `serving/telemetry/` |
| `skippy_model_open_from_parts` | Covered (`skippy_api`) | `runtime_events.rs`, `native.rs` |
| `skippy_model_open_from_parts_with_events` | Covered (`skippy_api`) | `runtime_events.rs`, `native.rs` |
| `skippy_model_open_with_events` | Covered (`skippy_api`) | `runtime_events.rs`, `native.rs` |
| `skippy_model_output_activation_boundary` | Wave 2 (`3C-3`) | `native.rs` |
| `skippy_parse_chat_response_json` | Wave 2 (`3C-3`) | `native.rs`, `README.md`, `qwen35_partial_tool_calls.txt`, `record_partial_tool_calls.cpp` |
| `skippy_runtime_config_default` | Wave 2 (`3C-3`) | none (re-exported / unused) |
| `skippy_session_begin_external_decode` | Wave 2 (`3C-3`) | `dflash.rs`, `media.rs` |
| `skippy_session_create` | Wave 2 (`3C-3`) | `native.rs` |
| `skippy_session_end_external_decode` | Wave 2 (`3C-3`) | `media.rs`, `dflash.rs`, `session.rs` |
| `skippy_session_free` | Wave 2 (`3C-3`) | `session.rs`, `lane_lifecycle.rs`, `runtime_state.rs` |
| `skippy_session_llama_context` | Wave 2 (`3C-3`) | `split.rs`, `session.rs`, `kv_pages.rs`, `dflash.rs`, `media.rs`, `activation.rs`, `iteration_execution.rs` |
| `skippy_session_position` | Wave 2 (`3C-3`) | `session.rs`, `kv_pages.rs`, `media.rs` |
| `skippy_session_reset` | Wave 2 (`3C-3`) | `session.rs` |
| `skippy_session_restore_token_history` | Wave 2 (`3C-3`) | `session.rs`, `kv_pages.rs` |
| `skippy_session_sequence_id` | Wave 2 (`3C-3`) | `session.rs` |
| `skippy_session_set_position` | Wave 2 (`3C-3`) | `media.rs`, `session.rs`, `kv_pages.rs`, `activation.rs`, `iteration_execution.rs` |
