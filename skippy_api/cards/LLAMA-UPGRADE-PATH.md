# DESIGN & HARDENING CARD — Path to Version-Bump `llama.cpp` Upgrades (Wave R5+)

*Spawned during Wave R4 (`feat/skippy-api-r1-r2`, audited at `0dcc6ab0` and updated for `5f1e0dad`: `107` hand-maintained patches, `46` `skippy-ffi` bindings). Records why retiring `include/skippy/*` and `src/skippy/*` alone does not make `llama.cpp` an unpatched dependency, every silent ABI/type/semantic blind spot across the boundary, and the three-track path toward version-bump upgrades resolved by fixing miscompiles.*

## Context

Even once Wave R4 reaches **0** `skippy_*` C ABI bindings and **0** files under `include/skippy/*` or `src/skippy/*`, `llama_cpp/patches/` will still carry **~88 hand-maintained patches** (`35` shrunk `RETIRE-HOST-HALF` hooks + `48` `KEEP-LLAMA-INTERNAL` + `5` `UPSTREAM-FIX`) **plus `81` generated `src/models/*.cpp` shards** (`llama_cpp/patches/generated/`). That cuts per-bump merge surface by roughly **40–50%** compared to `origin/main` because host orchestration no longer rebases on every pin bump, but upgrades remain moderate-high effort until the engine/model surface and silent boundary holes are addressed.

### Upgrade Difficulty Across Three Regimes

| Dimension | Regime 1: `origin/main` (`33618ce6`) | Regime 2: Post-Wave R4 (Current Branch Target) | Regime 3: True Unpatched Upstream Dep |
|---|---|---|---|
| **Patch Surface** | 112 hand-maintained patches + 81 generated shards; touches `include/skippy/*` & `src/skippy/*` | ~88 hand-maintained patches + 81 generated shards; 0 `include/skippy/*` or `src/skippy/*` | 0 patches; `llama.cpp` as submodule/package |
| **Where Upstream Breaks You** | Internal `llama` refactors **and** host orchestration (`sampling.cpp`, `stage_plan.cpp`, `receipts*.cpp`, `resident_prefix.cpp`) break together | Internal `llama`/`ggml`/`src/models` refactors + thin C seam implementations (`llama-state.cpp`, `llama-receipt`, `llama-stage-plan`) | Only public `include/llama.h` + `ggml.h` + `mtmd.h` ABI changes (compile errors + ABI/semantic drift) |
| **Realistic Engineering Cost per Bump** | **High** (multi-day human + LLM repair) | **Moderate-High** (~40–50% fewer conflict hunks; still gated by KV/Metal/CUDA/`src/models` rewrites) | **Low** (hours, assuming Track 1 type/ABI gates catch drift) |

### Ranked Conflict Hotspots on an Upstream Bump (Highest → Lowest)

1. **`0003` + `0004` + 81 `generated/*.patch`** (`src/models/*.cpp`, `src/llama-context.*`, `src/llama-graph.*`, `src/llama-model.*`): `scripts/tools/skippy-stage-rewriter/main.cpp` parses every `src/models/*.cpp` via Clang LibTooling and refuses unrecognised loops/activation chains.
2. **KV / Recurrent / Hybrid Memory Internals** (`0026`, `0033`, `0034`, `0036`, `0039`, `0068`, `0069`, `0074`, `ms/0025`, `src/llama-state.cpp`): `0003` adds +1,727 LOC to `src/llama-kv-cache.cpp`, and `src/llama-state.cpp` `dynamic_cast`s across 7 internal memory classes.
3. **`ggml-metal` & `ggml-cuda` Kernels & Command Timing** (`0025`, `0027`, `0060`, `0066`, `0067`, `0071`–`0073`, `0078`–`0082`, `ms/0025`): deep edits in `ggml-metal-device.m`, `ggml-metal-ops.cpp`, `ggml-cuda.cu`, `gated_delta_net.cu`, `ssm-conv.cu`, `fa_vec_common.metal`, `ssm.metal`, plus `ggml/include/ggml-rpc.h`.
4. **`common/chat.cpp`, `common/sampling.cpp`, `common/parsers/*`** (`0002`, `0005`, `0056`, `0076`, `ms/0020`, `ms/0022`): internal `common/` has no upstream stability guarantee.
5. **`llama_context` / `llama_batch` / `llama_sampler_i` & `include/llama.h` ABI** (`0003`, `0022`, `0023`, `ms/0024`).

---

## Track 1 — Close High-ROI ABI, Type, and Semantic Blind Spots

These items close every known **compiles-cleanly / fails-silently** hole across the C++ ↔ Rust ↔ `llama.cpp` boundary so an upstream bump surfaces as a compile error, lint failure, or load-time ABI rejection rather than silent corruption.

### Imminent Wave R4 Blocker

- [x] **`A4` — Retarget `crates/skippy-ffi/build.rs` mutation probe & header anchors:** `crates/skippy-ffi/build.rs:108,212,271` hardcodes `include/skippy.h`, `include/skippy/common.h`, and `include/skippy/state.h` (`uint64_t token_start;`). Retarget onto `llama_kv_page_desc` in `include/llama-state.h` and `include/llama.h` before deleting `include/skippy/`, and generate `llama-state.h` / `llama-receipt.h` bindings via `bindgen`.

### C Struct Layout & ABI Pins

- [x] **`A1` — Pin the 9 hand-written `#[repr(C)]` receipt structs:** `skippy-api-rs/skippy-sys/src/receipts.rs:51-183` (`ReceiptMemoryEvent`, `ReceiptTensor`, `ReceiptAttention`, `ReceiptUbatch`, `ReceiptReplayStep`, `ReceiptAnchor`, `ReceiptGlueValue`, `ReceiptGlueRequest`, `ReceiptStageInput`) mirror `include/llama-receipt.h` across raw `extern "C"` (`receipts_bridge.cpp:194-375`) with zero `sizeof`/`alignof`/`offsetof` assertions. Generate via `bindgen` or assert `sizeof`, `alignof`, and per-field `offsetof` (matching `events_bridge.cpp:67-113`), and add `abi_version` + `struct_size` to all 9 `llama_receipt_*` structs. *(Closed: `sizeof`/`alignof`/`offsetof` pins in `receipts_bridge.cpp` & `receipts.rs`, `LLAMA_RECEIPT_STRUCT_ABI_VERSION` + `abi_version`/`struct_size` wire headers on all 9 structs, producer population in `src/llama-receipts/*`, and fail-closed validation in `src/llama-receipts/*`, `receipts_bridge.cpp`, and `skippy-runtime`.)*
- [x] **`A2` — Complete layout pin on `BorrowedCacheGenRecordV1` & `llama_kv_page_desc`:** `skippy-sys/cpp/bridge.cpp:4120-4121` asserts `sizeof`/`alignof` against `llama_cachegen_record_v1` but not per-field `offsetof`, and `skippy-sys/src/lib.rs:1857-1878` lacks `offset_of!` asserts. Add per-field `offsetof` `static_assert`s in C++ and Rust `const { assert!(offset_of!(...) == ...) }`, and assert `sizeof(llama_kv_page_desc)` in `kv_pages.cpp`.
- [x] **`A3` — Pure-C POD header for `laya_batch`:** `skippy_api/include/laya_c.h` defines pure-C POD `laya_batch` and `laya_c_hparams` (no C++ default member initialisers) and `laya_c_*`, verified with `static_assert(std::is_standard_layout_v<laya_batch> && std::is_trivially_copyable_v<laya_batch>)` in `skippy_api/src/laya/laya.cpp`, `skippy_api/src/llama/laya.cpp`, and `skippy_api/tests/laya_test.cpp`. (`tools/laya/*` extracted out of `llama.cpp` into `skippy_api/src/laya/` as `skippy_laya` in `R5-3a`.)

### Header-Derived Dynamic Dispatch & ABI Fingerprint

*(Coordinates with `cards/R1b-redesign-dynamic-native-runtime.md`.)*

- [x] **`B1` — Eliminate hand-written `extern "C"` signatures in `dynamic.rs` & `llama_draft.rs`:** Derive every `Library::get` signature in `crates/skippy-ffi/src/dynamic.rs:166-258,266-299,393-404` and `llama_draft.rs:105-144` directly from `bindings::{llama,mtmd,skippy}::<fn_name>` (or from a single header-generated stub closure per `R1b` Option 1).
- [x] **`B2` — Add 7 hand-declared functions in `static_bindings.rs` to bindgen:** Add `llama_set_embeddings_nextn`, `llama_get_embeddings_nextn`, `llama_set_embeddings_layer_inp`, `llama_get_embeddings_layer_inp`, `llama_model_target_layer_ids`, `llama_model_target_layer_ids_n`, and `llama_model_dflash_selector_top_k` (`crates/skippy-ffi/src/static_bindings.rs:369-377`) to `bindgen/generator.rs` `allowlist_function`.
- [x] **`B3` — Remove hardcoded C++ mangled `llama_layer_inp_published`:** Promote `llama_layer_inp_published` to `extern "C"` in `include/llama.h`, bindgen-generate it, and delete `_Z25llama_layer_inp_publishedP13llama_contextj` / `?llama_layer_inp_published@@YA_NPEAUllama_context@@I@Z` from `static_bindings.rs:384-394` and `dynamic.rs:465-468`.
- [x] **`B4` — Fail-closed mandatory bindings in `dynamic_stubs.cpp`:** Move `llama_model_has_causal_attn`, `llama_model_is_diffusion`, and `llama_model_has_classifier_head` (`skippy-api-rs/skippy-sys/cpp/dynamic_stubs.cpp:748-760`) into the mandatory bind table instead of silently returning `false` on missing symbols.
- [x] **`B5` — Build-time header ABI fingerprint:** Export `llama_skippy_abi_fingerprint()` computed at build time from all consumed public headers and verify exact equality in `skippy_sys_bind_dynamic_symbols` (`dynamic_stubs.cpp:812-847`), replacing `skippy_abi_version()` before Slice 3C-3 retires it. Replace `std::mem::transmute(log_callback)` at `static_bindings.rs:200`. *(Fingerprint computed & verified in `skippy-ffi` and `skippy-sys`; `log_callback` transmute removed in `B1`.)*

### Strong Boundary Types

- [x] **`C1` — Typed diffusion phase:** Replace bare `int phase` (`0`/`1`/`2`) in `llama_diffusion_set_phase` (`include/llama.h:642`, `system_one.cpp:33,206,230`) with `enum llama_diffusion_phase` in `include/llama.h` and a closed `enum class DiffusionPhase` wrapper.
- [x] **`C2` — Eliminated duplicated raw integer enum/flag tables:** Generate Rust constants for `llama-{receipt,state,stage-plan}.h` via `bindgen` (or `static_assert` parity in the C++ bridge) instead of hand-duplicated `pub const` tables in `skippy-sys/src/receipts.rs:6-40` and `skippy/src/state.rs:6-25`; parse into `std::expected<TypedEnum, Error>` at the boundary (extending `SizedGgmlType::parse` to `receipts` & `kv_pages`).
- [x] **`C3` — Ban raw `-1` sentinels across sequence/position APIs:** Wrap `SequenceId` (`>= 0`) and `TokenPosition` (`>= 0`) with explicit `AllSequences` / `UnboundedEnd` tagged variants before calling `llama_memory_seq_rm` (`verify_window.cpp:341`, `llama-receipt.h:183,197,210,241`, `llama-state.h:150-157`).
- [x] **`C4` — Eliminate silent narrowing & default fallbacks:** Return `std::expected` from `arena_put` instead of `.value_or(0)` (`stage_planner.cpp:101-106`); make `to_native_pooling` exhaustive with no `default:` arm under `-Werror=switch` (`workloads.cpp:33-43`); remove unchecked `static_cast<NativePooling>` (`backend.cpp:629`).

### Semantic & Lint Hardening

- [x] **`S1` — Checked `llama_decode` wrapper:** Parse `llama_decode` return codes into closed `enum class DecodeStatus { Ok, KvSlotExhausted, Aborted, Failed }` inside a single `decode_checked()` wrapper (replacing `status != 0` in `backend.cpp:364`, `workloads.cpp:182`, `system_one.cpp:220,249`) and ban raw calls via `skippy-single-call-site`.
- [x] **`S2` — Ban direct `llama_memory_seq_pos_max`:** Add `llama_memory_seq_pos_max` to `skippy-single-call-site` so hybrid/ISWA callers must go through `llama_attention_seq_pos_max` / `llama_recurrent_seq_pos_max`.
- [x] **`S3` — Pin `llama_sampler_i` vtable size & fuzz NaN logits:** Add `static_assert(sizeof(llama_sampler_i) == ...)` and ASan property tests feeding `NaN`/`±inf` through `ChatSampler::sample_ith` (`chat_sampling.cpp:345-358,496-508,1013-1065`).
- [x] **`S4` — Canary GGUF metadata key assumptions:** Cross-check `model_pooling_type` (`backend.cpp:98`) and `ClassifierHead::detect` (`classifier_head.h:27`) against loaded `llama_model` fields on real GGUF fixtures in CI.
- [x] **`S5` — Versioned state wire header:** Prefix `llama_state_seq_{get,set}_data_ext` blobs (`kv_pages.cpp:845,871,920,1134,1170`) with a Skippy wire header carrying pin/schema version + golden round-trip fixture test, mixing `llama_skippy_abi_fingerprint()` into `abi_tag` so `llama.cpp` header ABI drift invalidates stale blobs.
- [x] **`S6` — `QuiescedContext` typestate:** Introduce a `QuiescedContext` typestate token returned only by `quiesce(llama_context&)` and required by memory-clear, `llama_state_seq_get_data_ext`, `llama_kv_page_export`, `llama_diffusion_device_sample`, and `llama_set_sampler(..., nullptr)` wrappers; ban raw calls via `skippy-single-call-site`.
- [x] **`S7` — Promote `WarningsAsErrors: '*'` & fix `DiffusionResetGuard`:** Burn down findings from the 7 demoted custom checks in `skippy_api/.clang-tidy:55` and promote `WarningsAsErrors: '*'`; ~~restore `causal_attn` in `DiffusionResetGuard` (`system_one.cpp:26-45,322`)~~ *(done in R4-Final; `WarningsAsErrors: '*'` promoted)*.

---

## Track 2 — Upstream the ~15 Non-Proprietary PRs & Reduce `KEEP-LLAMA-INTERNAL`

Cross-reference `skippy_api/UPSTREAM.md`, the exhaustive patch-by-patch reduction plan in `skippy_api/cards/KEEP-INTERNAL-REDUCTION.md` (`R5-0`..`R5-6`), and the uniform receipt-auditing plugin plan in `skippy_api/cards/RECEIPT-AUDITING-PLUGIN.md`:

- **Standalone `UPSTREAM-FIX` patches (5):**
  - `0009` — server: use a secure RNG for generated IDs
  - `0011` — grammar: match literal lazy triggers without regex
  - `0048` — cuda: initialise devices without optional NVML headers
  - `0062` — build: shorten Vulkan shader-generator build paths
  - `0065` (ex-`0067`) — llama: grow `top_p`'s sorted prefix in steps
- **General-purpose `KEEP-LLAMA-INTERNAL` fixes & thin read-only accessors (~10):**
  - `0017` (retain fatal CUDA diagnostics), `0028` (`GGML_METAL_CAPTURE_DIR`), `0045` (classify empty Metal command buffers), `0051` (LoRA primal activation retention), `0076` (ex-`0078`, top-k chain sampling from largest logits)
  - Public C accessors: `llama_model_has_causal_attn` & `llama_model_has_classifier_head` (`0010`), `llama_model_load_from_parts` (`0003`), `llama_diffusion_canvas_length` (`ms/0004`), `llama_batch_ext_set_decision_order` (`ms/0011`, upstream PR #29831), `ggml_backend_buffer_has_memset` (`0032`/`0052`)

---

## Track 3 — Architecture Decision Gate (Remaining ~73 Engine/Model Patches + 81 Generated Shards)

After Wave R4 and Track 2, two non-upstreamable layers remain:

1. **Custom / proprietary model architectures & parser workarounds (~18 patches):** `ms/0001` & `ms/0020` (`inkling`), `ms/0002` (`kimi-k3`), `ms/0003` & `ms/0004` (`diffusiongemma`), `ms/0005` (`laya`), `ms/0006` & `ms/0022` (`muse-glimmer`), `ms/0007` (`qwen3-moe` native MTP), `ms/0010` (`glm5-next`), `ms/0011` (`clef`), `ms/0012` (`metis16`), `ms/0014` (`laguna`), `ms/0015` & `ms/0021` (`dspine`), `ms/0017` (`dflash`/`inkling2`/`zonos3`), `ms/0018` (`gemma4` shared KV pruning), `ms/0019` (`minimax-m3`), `ms/0023` (checkpoint layouts/head scales), `0018` (`MiMo2`), `0056` (`common/chat.cpp`).
2. **Core engine internals (~35+ patches + 81 `generated/*.patch` shards):** live stage-sliced execution & LibTooling AST rewriter (`0003`, `0004`, `0016`, `0055`, `0058`, `0059`, `0063`, `0068`, `ms/0016`, `generated/*`), chunked unified KV pool & Metal row-list attention (`0025`–`0036`, `0038`–`0040`, `0046`, `0052`, `0053`), GDN/SSM-conv kernels & rollback (`0014`, `0015`, `0061`, `0069`, `0071`–`0075`, `0077`–`0082`), GPU command timing & receipt digests (`0022`, `0024`, `0032`, `0060`, `0066`, `0067`, `ms/0025`), and thin C seams (`include/llama-{state,stage-plan,receipt}.h`).

### Decision to Settle After Wave R4

- **Option A — Thin internal fork behind Track 1 ABI guards:** Accept carrying a focused internal `llama.cpp` fork for proprietary models + stage-slicing/KV-pool/receipts, relying on Track 1 (`bindgen`, `offsetof`, `llama_skippy_abi_fingerprint()`, `QuiescedContext`, `WarningsAsErrors: '*'`) so every upstream rebase breaks loudly at compile or load time instead of silently.
- **Option B — Upstream extension SPIs:** Design and negotiate upstream `ggml-org/llama.cpp` extension points (out-of-tree `llm_graph_builder` / model-builder registry — see the 4-tier `llama_model_plugin_v1` / `ChatParserRegistry` architecture in `skippy_api/cards/MODEL-PLUGIN-SPI.md`, `llama_memory` row-export/cell-pinning SPI, custom `ggml` backend op registration) so `llama.cpp` can become an unpatched dependency.
