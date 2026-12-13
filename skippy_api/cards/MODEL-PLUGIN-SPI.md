# DESIGN CARD — 4-Tier Model Plugin SPI (`ggml`-Direct, `llama_model_plugin_v1`, Vocab/Chat, `mtmd`)

*Authored on `w5/model-plugin-spi` against `.deps/llama.cpp` (`0065` + `0066` + `model_support/0001..0022` + `generated/0001..0081`). Companion to `cards/KEEP-INTERNAL-REDUCTION.md`, `cards/LLAMA-UPGRADE-PATH.md`, and `cards/RECEIPT-AUDITING-PLUGIN.md`.*

## Context & Goal

Retaining custom/proprietary model families and parser workarounds inside `llama_cpp/patches/model_support/` forces every upstream `llama.cpp` pin bump to rebase enum tables, `switch (arch)` dispatch, `llama-vocab` branches, `common/chat.cpp`, and `skippy-stage-rewriter` annotations. Rather than forcing every workload through one mechanism, the SPI splits out-of-tree model support into **four tiers** matched to the actual `.deps/llama.cpp` dependency boundary each model uses.

> **Decision A3 note:** No existing `llama_cpp/patches/model_support/*.patch` is deleted or modified until team review; `0066-llama-add-model-plugin-registry-and-virtual-memory.patch` and `skippy_api::ChatParserRegistry` lay the registry seams first so model families can migrate incrementally once approved.

---

## Architecture Overview (4 Tiers)

| Tier | Boundary / Registry | Keying | What It Eliminates from Fork Patches | Current Status |
|---|---|---|---|---|
| **Tier 0** | `ggml` + `gguf` direct (standalone library/target) | Separate entrypoint / C API | Whole model family (`src/models/*`, `tools/*`, CMake coupling into `libllama`) | Ready for `whisper.cpp`, `laya`; evaluated below for `diffusion-gemma` |
| **Tier 1** | `llama_model_plugin_v1` (`include/llama-model-plugin.h`) | `general.architecture` string | `enum llm_arch` edits, 13 of 15 `switch (arch)` dispatch sites, shared `llama_hparams` / `LLM_TENSOR_*` fields, `generated/*.patch` shards | Implemented in `0066` + verified via `test-model-plugin` |
| **Tier 2a** | `llama_vocab_register_pre_tokenizer` (`include/llama-model-plugin.h`) | `tokenizer.ggml.pre` string | `enum llm_vocab_pre_type` edits & hardcoded branches in `src/llama-vocab.cpp` | Implemented in `0066` + verified via `test-model-plugin` |
| **Tier 2b** | `skippy::ChatParserRegistry` (`skippy_api/include/chat_parser_registry.h`) | `ChatFormatId` / template matcher | Custom template/output parsers in `llama.cpp/common/chat.cpp` | Implemented in `skippy_api` + ASan tested |
| **Tier 3** | `mtmd_projector_plugin_v1` *(conditional)* | `clip.projector_type` (`KEY_PROJ_TYPE`) | `PROJECTOR_TYPE_INKLING*` branches across `tools/mtmd/*` | Conditional on Monday (`inkling` v1 retention) |

---

## Tier 0 — `ggml`-Direct Standalone (`whisper.cpp`, `laya`, `diffusion-gemma` Comparison)

Models that do not share KV cache management, batch scheduling, or Transformer block builders with `llama.cpp` belong outside `libllama` entirely, linked directly against `libggml` / `libggml-base`:

- **`whisper.cpp` (`ms/0008`, 69 patch lines):** Currently linked via `WHOLE_ARCHIVE` into `libllama`. Building `libwhisper` out-of-tree against `libggml` removes `ms/0008` with zero runtime overhead and a single shared `ggml` backend/allocator.
- **`tools/laya` (`ms/0005`, 2,465 patch lines):** `tools/laya/laya.h` makes **0** `llama_*` inference, graph, or batch calls; it uses only `ggml` and `gguf`. Moving `laya` into `skippy_api` (after cleaning `laya_batch` to pure-C POD per Track 1 `A3`) removes `ms/0005` completely.

### Evidence-Backed Comparison: `diffusion-gemma` on Tier 1 (`llama_model_plugin_v1`) vs Tier 0 (`ggml`-Direct)

`src/models/diffusion-gemma.cpp` (858 lines; `ms/0003` + `ms/0004`, 3,679 patch lines total across `diffusion-gemma`, CUDA diffusion sampling, and host glue) sits on the boundary between Tier 0 and Tier 1:

| Dimension | Tier 1 (`llama_model_plugin_v1` in `skippy_models/`) | Tier 0 (`ggml`-Direct Standalone) |
|---|---|---|
| **Graph & Gemma4 primitive reuse** | Directly calls `gemma4-common.h` (`gemma4_build_q`, `gemma4_build_kv`, `gemma4_build_ffn_moe`) and `llm_graph_context` (`build_inp_embd`, `build_attn`, `build_lora_mm`, `dg_ensure_pkv_store` on `model.dev_layer(0)`). Avoids duplicating ~500+ LOC of Gemma4 Q/KV/MoE graph construction. | Must vendor or duplicate Gemma4 Q/K/V/RoPE/MoE graph builders and backend scheduling glue outside `llama.cpp`. |
| **Memory & context lifecycle** | Overrides virtual `llama_model::create_memory(...)` to return `nullptr` (or a prompt-KV-only store) and uses `llama_context` backend scheduling (`ggml_backend_sched`) for Flash Attention and multi-device placement. | Requires its own `ggml_backend_sched` graph allocator, KV/PKV lifetime management, and GGUF loader plumbing. |
| **Diffusion sampling & CUDA kernel** | `ggml/src/ggml-cuda/diffusion-sampling.cu` (`ggml_cuda_diffusion_sample`) and phase APIs (`llama_diffusion_pkv_bytes_per_token`, `llama_diffusion_set_phase`, `llama_diffusion_canvas_length`) remain custom until `ggml-cuda` exposes an out-of-tree custom-op hook or device sampling moves to `skippy_api` CUDA kernels. | Owns `diffusion-sampling.cu` and phase state completely outside `llama.cpp`, eliminating `ms/0003` / `ms/0004` CUDA/public-API hunks from `llama_cpp/patches/`. |
| **Recommendation** | **Prefer Tier 1** while `diffusion-gemma` shares Gemma4 block weights/builders (`gemma4-common.h` + `llm_graph_context`) and `llama_model` loading; move custom `diffusion-sampling.cu` out only if `ggml-cuda` patch cost justifies an out-of-tree CUDA stream op (matching `RECEIPT-AUDITING-PLUGIN.md` Seam 2). | Choose Tier 0 only if `diffusion-gemma` diverges from `gemma4-common.h` or drops `llama_context` / `llama_batch` integration. |

---

## Tier 1 — `llama_model_plugin_v1` (Compile-Time Out-of-Tree Architecture SPI)

### Why Compile-Time Linkage Beats a Binary-Stable C ABI `dlopen` Shim

`llama_model_plugin_v1` intentionally defines a **compile-time** C++ extension boundary (plugins compiled in e.g. `skippy_models/` against `llama.cpp` internal headers and rebuilt on each `llama.cpp` pin bump), rather than a binary-stable C ABI `dlopen` plugin over `llm_graph_context`:

1. **`llm_graph_context` is a high-churn internal C++ builder:** Model graphs call dozens of non-trivial C++ helpers (`build_inp_embd`, `build_inp_pos`, `build_attn`, `build_attn_mha`, `build_norm`, `build_lora_mm`, `build_moe_ffn`, `gemma4_build_*`) passing `ggml_tensor *` and `llm_graph_params` directly. Wrapping every helper in a versioned C vtable would duplicate hundreds of signatures on hot graph-construction paths without preventing semantic breakage across pin bumps.
2. **Compile-time C++ inheritance fails loudly:** Out-of-tree subclasses of `llama_model_base` (via `llama_model_plugin_desc::create_model`) inherit `llama_model::load_hparams`, `load_tensors`, `create_memory`, and `build_graph`, so any upstream signature or `hparams` change turns into an immediate compiler error when rebuilding `skippy_models/` on a bump, while adding **0** indirection overhead at inference time.
3. **ABI fingerprint isolation:** `include/llama-model-plugin.h` is intentionally **excluded** from `LLAMA_SKIPPY_ABI_HEADERS` in `src/CMakeLists.txt` (which feeds `llama_skippy_abi_fingerprint()` and Rust `bindgen` pins in `skippy-sys` / `skippy-ffi`), keeping the Rust host runtime decoupled from `llama.cpp` model-plugin registration internals.

### Registry, Precedence & 13 Plugin-Wired `switch (arch)` Sites

Defined in `include/llama-model-plugin.h` and `src/llama-model-plugin.{h,cpp}` (`src/llama-model-plugin-internal.h` for internal snapshot lookup helpers):

- **Versioned descriptor (`llama_model_plugin_desc`):** Carries `abi_version` (`LLAMA_MODEL_PLUGIN_ABI_VERSION == 1u`), `struct_size` (`sizeof(llama_model_plugin_desc)`), `arch_name` (`general.architecture` string), `override_builtin`, `struct llama_model_capabilities caps`, `create_model` factory (`llama_model * (*)(const llama_model_params *)`), and optional `quant_role` callback (`enum llama_model_quant_role`, receiving `LLAMA_FTYPE_ALL_F32` during eligibility checks).
- **Thread-safe registry & UAF-free lookup:** `llama_register_model_plugin`, `llama_unregister_model_plugin`, and `llama_find_model_plugin(arch_name, out)` validate `abi_version`, exact `struct_size`, non-empty `arch_name`, and non-null `create_model`, rejecting duplicates. Unregistered entries retire into a process-lifetime tombstone vector so `out->arch_name` remains valid across concurrent unregistration.
- **`override_builtin` precedence:**
  - During `llama_model_mapping` (`src/llama-model.cpp`), an out-of-tree plugin whose `arch_name` matches a built-in architecture only replaces the built-in `llama_model` factory and capability dispatch when `override_builtin == true`; otherwise built-in architectures retain precedence.
  - Internal snapshot lookup (`llama_copy_model_plugin` via `llama_find_model_plugin_effective` and `llama_find_model_plugin_override` in `src/llama-arch.cpp`) copies the descriptor and `arch_name` under `shared_lock` and respects `override_builtin` consistently even where only `llm_arch` is passed.
- **13 `switch (arch)` sites wired to plugins (of 15 total across `llama-arch.cpp`, `llama-model.cpp`, and `llama-context.cpp`):**
  - `7` wired in `src/llama-arch.cpp` (`llm_arch_is_recurrent`, `llm_arch_is_hybrid`, `llm_arch_is_diffusion`, `llm_arch_supports_rs_rollback`, `llm_arch_supports_mixed_batch`, `llm_arch_supports_sm_tensor`, `llama_arch_supports_save`). `llm_arch_mmid_down_bf16` is intentionally not plugin-wired yet.
  - `5` wired in `src/llama-model.cpp` (`llama_model_mapping` via `llama_model_create`, `llama_model::create_memory`, `llama_model_rope_type`, `llama_model_has_encoder`, `llama_model_has_decoder`). The `prism.hadamard` quantisation check is intentionally not plugin-wired yet.
  - `1` wired in `src/llama-context.cpp` (single-sequence worst-case reserve heuristic, plus `reserve_single_seq_worst_case` and `wants_mtp_ctx_other` checks).
- **Virtual `llama_model::create_memory(...)`:** Made `virtual` on `llama_model`, keeping the existing built-in `switch (arch)` as the base fallback while letting plugins return custom `llama_memory_i *` (or `nullptr` for non-KV architectures).
- **Plugin-private `Hparams` + `LayerTensors` via string-keyed APIs:**
  - Subclasses of `llama_model_base` store family-specific fields privately on the derived `llama_model` and layer structs, reading metadata via string-keyed `llama_model_loader::get_key<T>(const std::string &, ...)` / `get_arr<T>(const std::string &, ...)` (explicitly instantiated in `src/llama-model-loader.cpp` for `libllama` shared-library linkage) and allocating weights via string-keyed `llama_model_loader::create_tensor(..., const std::string & tensor_name, llm_tensor_layer, ggml_op, bid, ...)`.
  - No edits to `enum llm_arch`, `enum llm_kv`, `enum llm_tensor`, or shared `struct llama_hparams` are required.
- **`quant_role` callback (`src/llama-quant.cpp`):** Plugins classify custom weight tensors into `LLAMA_MODEL_QUANT_ROLE_DEFAULT`, `NO_QUANTIZE`, `MIN_Q8_0`, or `KEEP_SOURCE_TYPE` without adding `LLM_TENSOR_*` cases to `llama-quant.cpp`.
- **`fold_kq_bias_into_mask` capability flag (`src/llama-graph.cpp`):** Checked in `build_attn_mha` alongside built-in `LLM_ARCH_INKLING`, letting out-of-tree Flash-Attention models opt into dense KQ-bias mask folding declaratively.
- **Direct `begin_block` / `end_block` stage annotations (`0` `generated/*.patch` shards):** Out-of-tree `llm_graph_context` subclasses call `begin_block(inpL, il)` and `end_block(inpL, il)` directly (backed by `src/llama-stage/block_boundaries.h`) instead of relying on `scripts/tools/skippy-stage-rewriter` to generate `llama_cpp/patches/generated/*.patch` shards.

---

## Tier 2 — Pre-Tokenizer & Host-Side Chat Parser Registries

### Tier 2a: `llama_vocab_register_pre_tokenizer` (`llama.cpp` Side)

Custom models frequently require a bespoke BPE regex pre-tokenisation list and flags (`byte_encode`, `clean_spaces`, `ignore_merges`, `add_bos`, `add_space_prefix`, `escape_whitespaces`, `clear_special_bos`).

- `llama_vocab_pre_desc` (`LLAMA_VOCAB_PRE_ABI_VERSION == 1u`, carrying `override_builtin`) registers a named `pre_name` via `llama_vocab_register_pre_tokenizer` / `llama_vocab_unregister_pre_tokenizer`.
- `src/llama-vocab.cpp` checks `llama_vocab_lookup_registered_pre_tokenizer(tokenizer_pre, ...)` before built-in `tokenizer_pre` branches when `override_builtin == true`, and otherwise falls back to registered pre-tokenisers after built-in branches, bypassing `enum llm_vocab_pre_type` additions cleanly while keeping custom regexes isolated per vocab instance.

### Tier 2b: `skippy::ChatParserRegistry` (Host Side, Outside `common/chat.cpp`)

Custom chat template rendering and output parsing (reasoning tags, tool-call delimiters) belong in `skippy_api` rather than `llama.cpp/common/chat.cpp`:

- **File:** `skippy_api/include/chat_parser_registry.h` & `skippy_api/src/chat_parser_registry.cpp`.
- **Ownership & type safety:** Move-only, instance-owned `ChatParserRegistry` (no process-wide mutable state, no internal mutexes, no raw pointers or raw loops). Uses validated `ChatFormatId::make(...)`, closed `enum class ChatParserError`, `std::expected<..., ChatParserFailure>`, and `SKIPPY_DELETE` on rvalue `ChatFormatId::view() const&&`.
- **Operations:** `register_parser`, `unregister_parser`, `contains`, `match_template`, `render`, `parse`, and `parse_for_template`.

---

## Tier 3 — Multimodal Projector SPI *(Conditional on Monday)*

`tools/mtmd/` dispatches multimodal projectors by `KEY_PROJ_TYPE` (`"clip.projector_type"` at `tools/mtmd/mtmd-impl.h:35`), currently switching across `PROJECTOR_TYPE_INKLING` (`"inkling"`) and `PROJECTOR_TYPE_INKLING2V` (`"inkling2v"`) in `mtmd-impl.h`, `mtmd.cpp`, `mtmd-subcontext.cpp`, `mtmd-graph.cpp`, and `mtmd-model.cpp`.

- **Condition:** Only introduce `mtmd_projector_plugin_v1` (keyed by `clip.projector_type` string, matching Tier 1's compile-time C++ model plugin pattern) **if `inkling` v1 stays** after Monday triage; otherwise upstream/deprecate `inkling` directly and avoid adding a fifth SPI surface.
