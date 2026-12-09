# DESIGN & REFACTOR CARD R1b — Redesign `dynamic-native-runtime` Packaging & Link Architecture

*Follow-up card spawned during Wave R1 (`feat/skippy-api-r1-r2`) to replace the transitional `dynamic_stubs.cpp` symbol-table shim with a durable `dynamic-native-runtime` architecture.*

## Why
In Wave R1, `crates/skippy-runtime` gained two co-linking modes so host capabilities can migrate incrementally from `llama_cpp/patches` (`skippy-ffi`) to `skippy_api` (`skippy-api-rs`) without breaking `just skippy-cli-build` or `just embedding-contract-check`:
1. **Static builds (`not(feature = "dynamic-native-runtime")`):** `skippy-sys/shared-stage-closure` compiles `skippy_core` + `skippy_llama` + `bridge.cpp` against `.deps/llama.cpp` headers and links directly against `skippy-ffi`'s single `.deps/llama-build` static closure.
2. **Dynamic runtime builds (`--features dynamic-native-runtime`):** `skippy-cli` and `skippy-api` boot without any `LC_LOAD_DYLIB` / `DT_NEEDED` on `libllama`/`libggml` so `skippy runtime install` can download a backend-specific runtime bundle (`metal`, `cuda`, `rocm`, `vulkan`, `cpu`) and `dlopen` it via `libloading`. To keep `skippy_llama` working after `src/skippy/*.cpp` patches are deleted, R1 introduced `skippy-api-rs/skippy-sys/cpp/dynamic_stubs.cpp` — an `extern "C"` atomic function-pointer shim populated from `skippy_ffi::dynamic` on `load_native_runtime_libraries`.

That shim is intentionally transitional:
- Maintaining two parallel `dlsym` tables (`crates/skippy-ffi/src/dynamic.rs` and `skippy-api-rs/skippy-sys/cpp/dynamic_stubs.cpp`) duplicates symbol maintenance as Waves R3–R4 migrate more capabilities.
- As `llama_cpp/patches` shrinks toward `KEEP-LLAMA-INTERNAL` + `UPSTREAM-FIX`, `skippy-ffi`'s 158-symbol `skippy_*` table disappears and only upstream `llama_*` / `ggml_*` / `mtmd_*` / `whisper_*` symbols remain in the downloadable backend bundle.

## Design Options to Settle Before Coding
1. **Single generated C import table for `llama`/`ggml`/`mtmd`/`whisper` (owned by `skippy-sys`, retiring `skippy-ffi/src/dynamic.rs`):**
   - Generate the `extern "C"` dispatch table automatically at build time from the exact undefined symbol set of `libskippy_llama.a` (or a checked-in symbol manifest verified by a `ctest`/CI gate), eliminating hand-maintained stubs while preserving backend-selectable `dlopen` bundles (`metal`/`cuda`/`rocm`/`vulkan`/`cpu`) and zero `LC_LOAD_DYLIB` at launch.
2. **Packaged `libskippy_api` inside `dist/native-runtimes` (`scripts/package-native-runtime.sh`):**
   - Compile `skippy_llama` into the downloadable runtime bundle behind a versioned C ABI boundary so `skippy-cli` loads one versioned bundle without per-symbol `llama_*` indirection. (Trade-off: re-introduces a C ABI boundary between Rust and `skippy_api` instead of `cxx`.)
3. **Backend-specific static binaries (retire `dynamic-native-runtime`):**
   - Ship per-backend binaries (`skippy-metal`, `skippy-cuda`, `skippy-cpu`) linked statically against the single closure, removing `libloading` and `package-native-runtime.sh` entirely. (Trade-off: impacts `skippy runtime install` and `embedding-consumer` dynamic embedding contracts.)

## Scope When Executed
- **Files (tentative, finalised once option is chosen):**
  - `skippy-api-rs/skippy-sys/{build.rs,cpp/dynamic_stubs.cpp}`
  - `crates/skippy-ffi/src/{dynamic.rs,dynamic_library.rs,native_symbol.rs}`
  - `crates/skippy-runtime/{Cargo.toml,src/lib.rs}`
  - `scripts/package-native-runtime.sh`
  - `scripts/embedding-consumer.py`
  - `skippy_api/AGENTS.md`

## Done When
- Only **one** dynamic-loading mechanism exists across the workspace (no parallel `skippy-ffi` + `dynamic_stubs.cpp` hand-maintained symbol tables).
- `just skippy-cli-build`, `just release-runtime-build`, `just embedding-contract-check`, and `just skippy-api-verify` all pass on macOS Metal, Linux CPU/CUDA, and Windows.
- `skippy_api/AGENTS.md` records the permanent link and packaging contract.
