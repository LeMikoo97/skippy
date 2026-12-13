# LEAD REVIEW CARD — Wave R4 Slice 3B (`skippy_api` Events, Tracing, Context Logprobs, `SessionState` `cxx` Seam & 12-Binding Patch Retirement)

*Executed by **Slice 3B Lead** for Phase A audit (`r4-3b1`, `r4-3b2`, `r4-3b3`) and by **Main Lead** for Phase B cutover (`r4-3b-d`).*

## Scope
- **Phase A (parallel workers):**
  - `R4-3B-1` (`flash_lite`): Pure C++23 lock-free runtime event bus & bounded ring (`include/events.h`, `src/events.cpp`, `tests/events_test.cpp`).
  - `R4-3B-2` (`flash`): Pure + native + `cxx` backend tracing (`include/tracing.h`, `src/tracing.cpp`, `include/llama/tracing.h`, `src/llama/tracing.cpp`, `tests/tracing_test.cpp` + `skippy-api-rs` tracing bindings + `dynamic_stubs.cpp`).
  - `R4-3B-3` (`flash`): Borrowed-context per-token logprobs + `SessionState` `cxx` seam (`include/llama/logprobs.h`, `src/llama/logprobs.cpp`, `tests/context_logprobs_test.cpp` + `skippy-api-rs` `compute_context_token_logprobs` & `SessionState` bindings).
- **Phase B (serial cutover by Main Lead, `r4-3b-d`):**
  - Merge `r4-3b1` -> `r4-3b2` -> `r4-3b3`, connect `events` + `tracing` callbacks (`llama_set_runtime_event_callback` / `llama_set_trace_span_callback` or internal hooks), delete `model_support/0009`, retire `include/skippy/{events,tracing,logprobs}.h` and `src/skippy/{events,tracing,logprobs}.cpp` (`108 -> 96` `skippy-ffi` bindings), cut `crates/skippy-runtime` over to `skippy-api-rs`.

---

## Phase 1 — Containment & Anti-Cheating (Every Phase A Worker Diff)
- [ ] `git -C <WT> status --short` and `git -C <WT> diff --name-only` stay strictly inside the card's file allowlist; zero stray untracked files.
- [ ] Phase A workers (`r4-3b1`, `r4-3b2`, `r4-3b3`) made **zero** edits under `llama_cpp/patches/` or `crates/` (and zero receipt edits).
- [ ] Zero bare `NOLINT(` (every suppression has `: reason`).
- [ ] Zero `std::mutex` / `std::lock_guard` / `std::unique_lock` / `std::condition_variable` in `skippy_api/` (`skippy-no-mutex`).
- [ ] Zero OS `#ifdef`s (`_WIN32`, `_MSC_VER`, `__APPLE__`, `__linux__`, `_FILE_OFFSET_BITS`) in `skippy_api/{include,src}`.
- [ ] Zero weakened/deleted assertions, zero skipped tests, zero new Python scripts.

---

## Phase 2 — Deep C++23, Type Safety, `cxx`, & Linker Audit

### 2A. C++23 Type Safety & Lifetimes
- [ ] **T12 ("Strings are not types")**: closed enums and bounded value types with private ctors + negative `static_assert`s:
  - `r4-3b1`: `EventCategory`, `EventKind`, `EventEmitterKind`, `EventProgressUnit`, `EventFailureCode`, `EventBusError`, `EventDetail`, `RuntimeEventReporter`, `RuntimeEventRecord`, bounded `parse_*` helpers.
  - `r4-3b2`: `SpanId`, `TraceTag`, `GpuOpClass`, `TracingStatus`, `SpanText`, `NativeSpanRecord`, `GpuCommandTimingRecord`.
  - `r4-3b3`: `LogprobError`, `TopLogprobCount`, `SessionPosition`, `SessionStateError`.
- [ ] Borrow-returning accessors (`as_view()`, `token_history()`, etc.) are `&`-qualified with `const&& SKIPPY_DELETE(...)`; zero `.value()` calls (`skippy-no-throwing-accessor`); zero raw loops (`skippy-no-raw-loops`).
- [ ] Zero `bugprone-easily-swappable-parameters` findings (named parameter structs or distinct strong types).
- [ ] `r4-3b1` and `r4-3b2` lock-free rings and quiescence have zero data races under ASan + multi-threaded stress tests.
- [ ] `bridge.cpp` uses opaque `BorrowedLlamaModel` / `BorrowedLlamaContext` pointers (zero int-to-ptr casts), wraps every `noexcept` bridge method in `guarded<T>`, uses `rust::String::lossy`, and allocates nothing in OOM arms.
- [ ] `skippy-api-rs/skippy/src/lib.rs` `unsafe impl Send`/`Sync` matches the C++ header threading declarations verbatim (`SessionState` = `Send` only; `TraceCollector` = `Send + Sync` if lock-free or `Send` behind serialiser).

### 2B. Dynamic-Loader & `SKIPPY_SYS_CORE_ONLY` Invariants (`r4-3b2`, `r4-3b3`)
- [ ] `dynamic_stubs.cpp` covers **100%** of undefined `ggml_*`/`gguf_*`/`llama_*`/`skippy_*`/`whisper_*`/`laya_c_*` symbols referenced by `libskippy_llama.a` (verified with `nm -u`).
- [ ] `ggml_backend_set_buffer_event_callback` is an optional atomic target in `dynamic_stubs.cpp` (older runtimes without `0032` bind cleanly).
- [ ] `SKIPPY_SYS_CORE_ONLY=1` (`UV_CACHE_DIR=/tmp/uv-cache TMPDIR=/tmp uv run scripts/embedding-consumer.py check`) builds and passes cleanly; `SessionState` continues working under `SKIPPY_SYS_CORE_ONLY`, while `enable_backend_tracing` and `compute_context_token_logprobs` return `Unsupported`.

### 2C. Per-Worktree Verification & Disk Hygiene
- [ ] `LLAMA_STAGE_USE_SCCACHE=0 just skippy-api-verify` passes cleanly in every Phase A worktree.
- [ ] Immediately after verification passes in `<WT>`, `<WT>/target` and `<WT>/skippy-api-rs/target` are deleted so `/System/Volumes/Data` stays well above 10 GiB free.

---

## Phase 3 — Phase B Cutover Targets (Main Lead Serial Execution, `r4-3b-d`)
- [ ] Delete `llama_cpp/patches/model_support/0009-skippy-record-per-token-logprobs-while-sampling.patch`.
- [ ] Shrink `0022`/`0024`/`0032`/`0069` & remove `include/skippy/{events,tracing,logprobs}.h` and `src/skippy/{events,tracing,logprobs}.cpp` (`108 -> 96` bindings: `skippy_set_runtime_event_reporter`, `skippy_clear_runtime_event_reporter`, `skippy_emit_{model_load_event_v2,kv_event,device_event,diagnostic_event,unload_event}`, `skippy_set_native_span_callback`, `skippy_set_gpu_command_timing_callback`, `skippy_set_trace_tag`, `skippy_session_take_token_logprobs`, `skippy_session_batch_size`).
- [ ] Update `crates/skippy-runtime/src/{runtime_event_reporter.rs,native_tracing.rs,capability_probe.rs,session.rs,activation.rs,media.rs}` + regenerate `bindings/skippy.rs`, `docs/native-api.md`, `native-recipe.json`, `skippy_api/RETIREMENT.md`.
