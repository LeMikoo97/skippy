# LEAD REVIEW CARD — Wave R4 Slice 3C (`skippy_api` Phase A Foundation & Phase B Cutover Spec)

*Executed by **Slice 3C Lead** for Phase A audit (`r4-3c1`, `r4-3c2`, `r4-3c3`) and by **Main Lead** for Phase B cutover (`3C-1`, `3C-2`, `3C-3`).*

## Scope
- **Phase A (parallel workers):**
  - `R4-3C-1` (`flash_lite`): Pure C++23 activation frame layout, packed stride overflow validation, frontier verification, and batch compatibility (`include/activation_layout.h`, `src/activation_layout.cpp`, `tests/activation_layout_test.cpp`).
  - `R4-3C-2` (`flash_lite`): Pure C++23 runtime load configuration validation + chat-sampling chain policy planner (`include/model_load_config.h`, `src/model_load_config.cpp`, `include/chat_sampling.h`, `src/chat_sampling.cpp`, `tests/model_load_config_test.cpp`, `tests/chat_sampling_test.cpp`).
  - `R4-3C-3` (`flash`): Native `skippy::llama::ChatSampler` over public `llama.h` sampler chains + `ArgmaxPlan` + indexed receipt draw (`include/llama/chat_sampling.h`, `src/llama/chat_sampling.cpp`, `tests/chat_sampling_llama_test.cpp`, `skippy-api-rs/skippy-sys/cpp/dynamic_stubs.cpp`).
- **Phase B (serial cutover by Main Lead):**
  - `3C-1`: Retire 11 `skippy_stage_plan*` bindings + 7 runtime event bindings (`86 -> 68`).
  - `3C-2`: Cut chat/batch sampling & execution over (`11` sampling + prefill bindings).
  - `3C-3`: Cut `StageModel` / `StageSession` / chat templates / ABI helpers + temporary `skippy_model_llama_context` over (remaining core bindings).

---

## Phase 1 — Containment & Anti-Cheating (Every Phase A Worker Diff)
- [ ] `git -C <WT> status --short` and `git -C <WT> diff --name-only` stay strictly inside the card's file allowlist; zero stray untracked files.
- [ ] Phase A workers (`r4-3c1`, `r4-3c2`, `r4-3c3`) made **zero** edits under `llama_cpp/patches/`, `crates/`, `skippy-api-rs/skippy-sys/cpp/bridge.{h,cpp}`, or `skippy-api-rs/skippy/src/lib.rs`.
- [ ] Zero bare `NOLINT(` (`grep -rn 'NOLINT(' ... | grep -v ': '` is empty).
- [ ] Zero `std::mutex` / `std::lock_guard` / `std::unique_lock` / `std::condition_variable` in `skippy_api/` (`skippy-no-mutex`).
- [ ] Zero OS `#ifdef`s (`_WIN32`, `_MSC_VER`, `__APPLE__`, `__linux__`, `_FILE_OFFSET_BITS`) in `skippy_api/{include,src}`.
- [ ] Zero raw `for`/`while`/`do` loops in `skippy_api/` (`skippy-no-raw-loops`).
- [ ] Zero `.value()` calls on `std::expected`/`std::optional` (`skippy-no-throwing-accessor`).
- [ ] Zero `llama.h` / `ggml.h` / `ggml-backend.h` / `skippy/*.h` includes or symbols in pure `r4-3c1` and `r4-3c2` files (`skippy-boundary-isolation`).
- [ ] Zero weakened/deleted assertions, zero skipped tests, zero new Python scripts.

---

## Phase 2 — Deep C++23, Type Safety (T12), & Linker Audit

### 2A. `r4-3c1` (`activation_layout`)
- [ ] T12 strong types with private constructors, `make(...)` / `from_bytes(...)`, and negative `static_assert`s (`!is_default_constructible_v`, `!is_constructible_v<raw>`): `ActivationIdentity`, `ActivationPartRank`, `TokenAxis`, `ActivationBlockSpec`.
- [ ] `ActivationLayoutError` is a closed `enum class : std::uint8_t`.
- [ ] Borrow-returning views (`ActivationIdentity::as_bytes()`, `ActivationBoundarySpec::parts()`, `ActivationFrameDescriptor::parts()`) are `&`-qualified with `const&& SKIPPY_DELETE(...)` and pinned by concept probes.
- [ ] `compute_packed_part_strides`, `plan_output_activation_frame`, and `compute_batch_token_offsets` check every multiplication/addition against `uint64_t`/`int32_t` overflow and zero-block / unaligned-width inputs.
- [ ] `validate_activation_frame_input` checks duplicate identities, contiguous zero-gap/zero-overlap part packing covering `payload_bytes`, required vs optional frontier parts, sequence/token counts, and source-stage token-only rejection.

### 2B. `r4-3c2` (`model_load_config`, `chat_sampling`)
- [ ] Closed enums (`std::uint8_t`): `TristateOverride`, `ModelLoadMode`, `MtpSourceMode`, `ModelSplitMode`, `FileLoadMethod`, `LoadConfigError`, `GrammarTriggerKind`, `ChatSamplingError`, `BackendSamplerStatus`.
- [ ] T12 strong types with private constructors, `make(...)`, and negative `static_assert`s: `HostExpertRange` (`0 <= start < end`, `end - start <= 4096`), `LaneCount` (`>= 1`), `ContextTokensPerLane` (`>= 1`), `RecurrentRollbackDepth` (`0..64`), `SelectedBackendDevice`, `ReasoningBudget`, `PromptGeneratedBoundary`.
- [ ] `compute_total_context_tokens` rejects `uint32_t` overflow; `validate_stage_load_inputs` rejects empty/duplicate residents or frontier identities/bindings.
- [ ] `validate_chat_sampling_plan` rejects `grammar` + `ignore_eos`, finite reasoning budget when `supports_thinking` lacks non-empty start/end tags, invalid mirostat mode, and out-of-range DRY sequence breakers; `BackendSamplerState` enforces one-shot retirement (`Retired` never transitions back to `Attached`).
- [ ] Zero `llama.h`/`ggml.h`/`nlohmann::json` dependencies in `model_load_config.{h,cpp}` and `chat_sampling.{h,cpp}`.

### 2C. `r4-3c3` (`llama/chat_sampling`, `dynamic_stubs.cpp`)
- [ ] `LlamaSamplerDeleter` + `std::unique_ptr<llama_sampler, LlamaSamplerDeleter>` RAII ownership in `ChatSampler` (move-only, copy-deleted, `noexcept` destructible, `std::exchange` on move where scalar state tracks ownership).
- [ ] Uses public `llama.h` APIs (`llama_sampler_*`, `llama_set_sampler`, `llama_get_sampled_*`, `llama_vocab_get_suppress_tokens`, `llama_synchronize`, `llama_get_logits_ith`) — zero `common/sampling.h` or private `llama-*.h` includes.
- [ ] Custom indexed-draw terminal sampler delegates via `skippy::receipt_draw_pick` (`receipts_draw.h`); `ArgmaxPlan` fast path checks `selects_argmax` and handles `-INFINITY` / `NaN` safely without accepting rejected tokens.
- [ ] `dynamic_stubs.cpp` covers **100%** of undefined `_?(ggml_|gguf_|llama_|skippy_|whisper_|laya_c_)` symbols referenced by `libskippy_llama.a` (verified via `nm -u`).
- [ ] `cargo check --manifest-path skippy-api-rs/Cargo.toml --features skippy-sys/dynamic-loader` and `SKIPPY_SYS_CORE_ONLY=1` (`scripts/embedding-consumer.py check`) pass cleanly.

---

## Phase 3 — Verification & Disk Hygiene (Per Worktree)
- [ ] `LLAMA_STAGE_USE_SCCACHE=0 just skippy-api-verify` exits 0 in every Phase A worktree (format, tidy plugin + checks, Debug CMake + `ctest`, `skippy-api-asan`, Rust `fmt`/`clippy`/`test`).
- [ ] Immediately delete `<wt>/target` and `<wt>/skippy-api-rs/target` after verification passes; verify `/System/Volumes/Data` stays `>= 15 GiB` free.

---

## Phase 4 — Phase B Cutover Checklist (Main Lead Serial Execution)
- [ ] `3C-1`: `crates/skippy-api/src/stage_admission/native.rs` has **0** `skippy_stage_plan*` calls; `include/skippy/{stage_plan,events}.h` and `src/skippy/{stage_plan,events}.cpp` retired (`86 -> 68`).
- [ ] `3C-2`: `chat_sampling` + `stage_execution` + `iteration_batch` cut over in `crates/skippy-runtime`; sampling & frame execution bindings retired.
- [ ] `3C-3`: `StageModel` / `StageSession` / chat templates / `skippy_abi_*` / `skippy_runtime_config_default` / temporary `skippy_model_llama_context` / `skippy_error_free` retired; `bindings/skippy.rs`, `docs/native-api.md`, `native-recipe.json`, and `skippy_api/RETIREMENT.md` updated.
