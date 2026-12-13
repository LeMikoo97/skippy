# LEAD REVIEW CARD — Wave R4 Slice 4A (`skippy_api` Resident Prefix, KV Pages, State Export/Import, & Speculative Verify Rollback)

*Executed by **Slice 4 Lead** during Phase A audit (`r4-4a1`, `r4-4a2`, `r4-4a3`) and before Main Lead integration onto `feat/skippy-api-r1-r2`.*

---

## Phase 1 — Containment & Anti-Cheating (Every Phase A Worktree Diff)
- [ ] `git -C <WT> status --short` and `git -C <WT> diff --name-only` stay strictly inside the card's file allowlist; zero stray untracked files.
- [ ] **Zero** edits under `llama_cpp/patches/`, `crates/`, `skippy-api-rs/skippy-sys/cpp/bridge.{h,cpp}`, or `skippy-api-rs/skippy/src/lib.rs`.
- [ ] **Zero** bare `NOLINT(` (`grep -rn 'NOLINT(' skippy_api/include skippy_api/src skippy_api/tools skippy-api-rs/skippy-sys/cpp | grep -v ': '` is empty).
- [ ] **Zero** `std::mutex` / `std::lock_guard` / `std::unique_lock` / `std::condition_variable` / `std::shared_mutex` in `skippy_api/` (`skippy-no-mutex`).
- [ ] **Zero** OS `#ifdef`s (`_WIN32`, `_MSC_VER`, `__APPLE__`, `__linux__`) in `skippy_api/{include,src}`.
- [ ] **Zero** `llama.h`, `ggml.h`, `ggml-backend.h`, `.deps/llama.cpp/include/skippy/*.h`, or `(^|::)(llama_|ggml_|skippy_)` native symbols in pure files (`include/{checkpoint_pool,kv_page,verify_window}.h`, `src/{checkpoint_pool,kv_page,verify_window}.cpp`, `tests/{checkpoint_pool,kv_page,verify_window}_test.cpp`).
- [ ] **Zero** weakened/deleted assertions, zero skipped tests, zero new Python scripts.

---

## Phase 2 — Deep C++23, Type Safety (T12), & Linker Audit

### 2A. `r4-4a1` (`checkpoint_pool.*`)
- [ ] T12 strong types with private constructors, `make(...)` factories, and negative `static_assert`s (`!is_default_constructible_v`, `!is_constructible_v<raw>`, `is_trivially_copyable_v`): `CacheSeqId`, `LaneBound`, `CheckpointByteCount`, `MemoryCacheCapabilities`, `CheckpointPartMask`.
- [ ] Closed `enum class : std::uint8_t`: `CheckpointPoolError`, `MemoryCacheCapabilityBit`, `CheckpointPartBit`.
- [ ] `CheckpointBuffer` is move-only, uses `__cpp_lib_smart_ptr_for_overwrite` feature test + `uses_new_fallback`, holds `std::unique_ptr<std::byte[]>` or `std::unique_ptr<Backing>` (zero raw pointers), and `&`-qualifies `bytes()` with `const&& SKIPPY_DELETE(...)`.
- [ ] `CheckpointPool` uses a lock-free atomic bitmask (`std::atomic<std::uint64_t>` with `static_assert(is_always_lock_free)`), zero mutexes, and zero raw loops (`skippy-no-raw-loops`).
- [ ] `ResidentPrefixTable` is move-only (`*not thread-affine; serialise calls*`), zero mutexes, `&`-qualifies borrowed token views with `const&& SKIPPY_DELETE(...)`, and passes ASan borrow + multi-thread pool stress tests.

### 2B. `r4-4a2` (`kv_page.*`, `verify_window.*`)
- [ ] T12 strong types with private constructors, `make(...)` factories, overflow-checked ranges, and negative `static_assert`s: `KvTokenRange`, `KvLayerRange`, `PayloadSlice`, `KvPageGeometry`, `KvPageComponent`, `KvPageDescriptor`, `CacheGenRecordLayout`, `CheckpointEnvelope`, `VerifyWindowBounds`, `VerifyRollbackEligibility`.
- [ ] Closed `enum class : std::uint8_t`: `KvPageError`, `KvPageCodec`, `KvPageComponentRole`, `KvPageFlagBit`, `CacheGenRecordKind`, `VerifyWindowError`, `VerifyWindowMode`.
- [ ] `KvPageDescriptor::validate_composite` enforces all 12 ISWA composite layout invariants; `CheckpointEnvelope::validate_for_import` enforces `carried == needed`, fresh session (`n_past == 0`), and KV page end == `token_count`.
- [ ] `VerifyWindowTracker` enforces `kMaxVerifyCheckpoints = 64` and `kMaxPooledCheckpoints = 2`, preserves recycled buffer capacity, handles in-place vs checkpointed rollback transitions, blocks trim past `inplace_window_.token_start`, and `&`-qualifies `find_restore_checkpoint` with `const&& SKIPPY_DELETE(...)`.
- [ ] Zero raw loops, zero raw pointers, zero `.value()` calls (`skippy-no-throwing-accessor`), zero `bugprone-easily-swappable-parameters` findings.

### 2C. `r4-4a3` (`llama/resident_prefix.*`, `llama/kv_pages.*`, `llama/verify_window.*`, `dynamic_stubs.cpp`)
- [ ] All 27 assigned Slice 4 bindings have typed C++23 wrappers in `include/llama/{resident_prefix,kv_pages,verify_window}.h` with move-only RAII (`ErrorSlot`, `GgmlPinnedBuffer`), `std::expected<..., StateFailure>`, and zero leaked `skippy_error*` or `ggml_backend_buffer_t`.
- [ ] Zero `skippy-single-call-site` violations (never calls `llama_n_ctx` directly), zero `skippy-no-mutex`, zero `skippy-no-raw-loops`, zero `skippy-explicit-narrowing`, zero `bugprone-easily-swappable-parameters`.
- [ ] `CMakeLists.txt` adds `tests/state_llama_test.cpp` to `skippy_api_llama_tests` AND excludes it in the `NOT SKIPPY_BUILD_LLAMA` orphan-guard regex so `just skippy-api-asan` passes.
- [ ] **100% dynamic stub coverage:** Every undefined `_?(ggml_|gguf_|llama_|skippy_|whisper_|laya_c_)` symbol in `libskippy_llama.a` is defined in `skippy-api-rs/skippy-sys/cpp/dynamic_stubs.cpp` (verified via `nm -u`).
- [ ] **`SKIPPY_SYS_CORE_ONLY=1` clean:** `UV_CACHE_DIR=/tmp/uv-cache TMPDIR=/tmp uv run scripts/embedding-consumer.py check` passes cleanly.

---

## Phase 3 — Verification & Disk Hygiene (Per Worktree)
- [ ] At most **2** card builds run concurrently (`<= 2` active `just skippy-api-verify` runs).
- [ ] `LLAMA_STAGE_USE_SCCACHE=0 just skippy-api-verify` exits 0 in every worktree (`r4-4a1`, `r4-4a2`, `r4-4a3`).
- [ ] Each card is left as one clean, verified commit on `wyles/skippy-card-r4-4a<N>` (NO `git push`, NO edits to `/Users/jaredwyles/src/skippy-api-r1-r2`).
- [ ] `<wt>/target` and `<wt>/skippy-api-rs/target` deleted immediately after verification passes; `df -h /System/Volumes/Data` stays `>= 15 GiB` free.
