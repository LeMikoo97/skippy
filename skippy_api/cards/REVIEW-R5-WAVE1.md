# REVIEW CARD — Wave R5 Code Review Fixes (`skippy_api`, `skippy-ffi`, `llama.cpp` `0066`)

Addresses all 2 Blocking, 7 Important, and Minor 2/3/4 findings from `Pro Wave R5 Code Reviewer` against `feat/skippy-api-r1-r2` (`96b055d3`).

## Blocking Findings

1. **B-1 (`crates/skippy-api/src/native-recipe.json`):**
   - Regenerated `crates/skippy-api/src/native-recipe.json` via `scripts/lib/native_recipe.py` (`write_native_recipe`) after finalising all `llama_cpp/patches/0066-llama-add-model-plugin-registry-and-virtual-memory.patch` edits and re-running `just llama-prepare`, keeping the packaged `patch_queue_sha256` synchronised with the active patch queue and `.deps/llama.cpp/.skippy-patch-digest`.

2. **B-2 (`llama_cpp/patches/0066-llama-add-model-plugin-registry-and-virtual-memory.patch` — UAF / data race on `llama_find_model_plugin` vs `llama_unregister_model_plugin`):**
   - Changed `llama_find_model_plugin` in `include/llama-model-plugin.h` and `src/llama-model-plugin.cpp` to `bool llama_find_model_plugin(const char * arch_name, struct llama_model_plugin_desc * out)` so callers receive a value copy under `std::shared_mutex` (`std::shared_lock`) rather than an interior pointer into the registry map.
   - Retired unregistered `std::unique_ptr<registered_model_plugin>` entries into a process-lifetime `tombstones` vector in `llama_unregister_model_plugin`, keeping `out->arch_name` valid for the process lifetime even across concurrent unregistration.
   - Added internal `llama_copy_model_plugin(const char * arch_name, llama_model_plugin_desc & out, std::string & out_arch_name)` in `src/llama-model-plugin-internal.h` / `src/llama-model-plugin.cpp` and migrated `src/llama-arch.cpp` and `src/llama-model.cpp` (`llama_model_create`) to snapshot descriptors under lock before reading capabilities or factories.
   - Updated `tests/test-model-plugin.cpp` to verify post-unregister `arch_name` tombstone lifetime and multi-threaded concurrent lookup vs register/unregister stability.

## Important Findings

1. **I-1 (`crates/skippy-ffi/build/native_link.rs`):**
   - Replaced `dynamic_whisper_present` with `dynamic_whisper_dir`, which returns the directory containing `libwhisper` (either `lib_dir` or fallback `build_dir/whisper/{bin,src}`). When dynamic link mode resolves `libwhisper` in a fallback directory other than `lib_dir`, `link_main` now emits `cargo:rustc-link-search=native=<dir>` before `cargo:rustc-link-lib=dylib=whisper`.

2. **I-2 (`skippy_api/src/laya/laya.cpp`, `skippy_api/CMakeLists.txt`, `skippy_api/tests/laya_test.cpp`):**
   - Validated all 7 interior pointers of `laya_batch` (`tokens`, `positions`, `seq_id`, `qtype`, `marker_pos`, `marker_mask`, `seq_start`) for non-null in `laya_c_encode` before calling `laya_encode`, and gated `out_act_logits == nullptr` rejection on `n_act > 0`.
   - Wired `Skippy::Laya` and `SKIPPY_HAS_LAYA=1` into `skippy_api_tests` when `SKIPPY_BUILD_LLAMA=ON`, and added `LayaCEncode.RejectsNullInteriorBatchPointersWithoutCrashing` in `skippy_api/tests/laya_test.cpp`.

3. **I-3 (`0066` — `include/llama-model-plugin.h`, `src/llama-model-plugin-internal.h`, `src/llama-model-plugin.cpp`, `src/llama-vocab.cpp`, `tests/test-model-plugin.cpp`):**
   - Added `bool override_builtin` to `struct llama_vocab_pre_desc` (matching `llama_model_plugin_desc`) and `llama_vocab_pre_resolved`.
   - Updated `src/llama-vocab.cpp` so registered pre-tokenisers only override built-in `tokenizer_pre` branches when `override_builtin == true`, otherwise acting as a fallback after built-in branches.
   - Added `test_vocab_override_builtin_precedence` in `tests/test-model-plugin.cpp` covering both `override_builtin == false` (built-in `"gpt-2"` wins) and `override_builtin == true` (registered custom regex wins).

4. **I-4 (`0066` — `src/llama-quant.cpp`, `src/llama-model.cpp`):**
   - Aligned `src/llama-quant.cpp` (`llama_model_quantize_impl`) with `src/llama.cpp` by checking `model->plugin_desc == nullptr && dynamic_cast<llama_model_base *>(model) == nullptr` before `GGML_ABORT`.
   - Returned `false` immediately when `model == nullptr` in `llama_model_is_recurrent`, `llama_model_is_hybrid`, and `llama_model_is_diffusion` (`src/llama-model.cpp`).
   - Guarded `desc != nullptr && desc->architecture != nullptr` in `llama_quant_model_from_metadata` (`src/llama-quant.cpp`) before calling `llm_arch_from_string`.

5. **I-5 (`skippy_api/cards/MODEL-PLUGIN-SPI.md`):**
   - Reconciled the Tier 1 documentation to state `13` plugin-wired `switch (arch)` sites (of `15` total across `src/llama-arch.cpp`, `src/llama-model.cpp`, and `src/llama-context.cpp`): `7` wired in `src/llama-arch.cpp` (noting `llm_arch_mmid_down_bf16` is intentionally not plugin-wired yet), `5` wired in `src/llama-model.cpp` (noting the `prism.hadamard` quantisation check is intentionally not plugin-wired yet), and `1` wired in `src/llama-context.cpp`. Updated Tier 1/2a registry descriptions to match `llama_find_model_plugin` snapshot/tombstone semantics, `llama_copy_model_plugin`, `quant_role` eligibility `ftype`, and `llama_vocab_pre_desc::override_builtin`.

6. **I-6 (`skippy_api/include/llama/quiesced_context.h`, `skippy_api/src/llama/.clang-tidy`, `skippy_api/benchmarks/ffi_vs_api_benchmark.cpp`):**
   - Verified `llama_get_model(&quiesced.native()) == &model` in `quiesced_diffusion_device_sample`, returning `false` on mismatch.
   - Added `llama_memory_seq_rm`, `llama_attention_seq_rm`, and `llama_recurrent_seq_rm` to `skippy-single-call-site` in `skippy_api/src/llama/.clang-tidy` with `quiesced_memory_seq_rm`, `quiesced_attention_seq_rm`, and `quiesced_recurrent_seq_rm` as `AllowedCallers`.
   - Updated `skippy_api/benchmarks/ffi_vs_api_benchmark.cpp` to call `skippy::llama::quiesced_memory_seq_rm` instead of raw `llama_memory_seq_rm`.

7. **I-7 (`skippy_api/src/laya/laya.cpp`, `skippy_api/src/laya/.clang-tidy`):**
   - Removed the file-wide `NOLINTBEGIN(skippy-no-raw-pointer)` / `NOLINTEND(skippy-no-raw-pointer)` pair from `skippy_api/src/laya/laya.cpp` and added `skippy-no-raw-pointer.AllowedFiles: 'src/laya/laya\.cpp$'` in `skippy_api/src/laya/.clang-tidy` with an explicit justification for the isolated `ggml`/`gguf` graph builder and C-ABI shim.

## Minor Findings

- **M-1 (`skippy_api/include/state_wire.h`, `skippy_api/src/llama/kv_pages.cpp`, `skippy_api/tests/kv_page_test.cpp`, `skippy_api/tests/state_llama_test.cpp`):** Mixed `llama_skippy_abi_fingerprint()` with the `LLAMA_SKIPPY_ABI_VERSION_{MAJOR,MINOR,PATCH}` tuple via `skippy::compose_state_wire_abi_tag` in `kv_pages.cpp` so any `llama.cpp` header ABI drift automatically invalidates stale state wire blobs even if the version tuple stays unchanged.
- **M-2 (`skippy_api/include/llama/quiesced_context.h`, `skippy_api/src/llama/kv_pages.cpp`):** Removed the redundant `llama_synchronize` inside `quiesced_memory_clear` (annotated with `// NOLINTNEXTLINE(skippy-preceded-by): QuiescedContext typestate proves llama_synchronize ran in quiesce()`), and refactored `borrowed_state_size` / `borrowed_export_state_into` / `borrowed_export_state` around shared `quiesced_state_size_bytes` and `quiesced_export_state_into` helpers so `borrowed_export_state` synchronises once with a single `QuiescedContext`.
- **M-3 (`skippy_api/src/chat_parser_registry.cpp`):** Replaced the two-pass `match_template` + `parse` in `ChatParserRegistry::parse_for_template` with a single-pass `std::ranges::find_if` invoking `it->parse(request)` directly without copying `ChatFormatId`.
- **M-4 (`0066` — `include/llama-model-plugin.h`):** Documented that `llama_model_plugin_quant_role_fn` receives `LLAMA_FTYPE_ALL_F32` (and `requested_type = tensor->type`) during eligibility checks.
