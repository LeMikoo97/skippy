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

## Landed by R1-B (the transitional shim this card retires)

- `skippy_api/CMakeLists.txt`: `SKIPPY_PREBUILT_LLAMA` (default `OFF`) compiles
  `skippy_llama` against prepared llama.cpp headers without `add_subdirectory`.
- `skippy-api-rs/skippy-sys`: features `shared-stage-closure` (link only
  `skippy_llama` + `skippy_core`; llama.cpp comes from skippy-ffi's closure) and
  `dynamic-loader` (link no llama.cpp; `cpp/dynamic_stubs.cpp` defines the 61
  entry points `libskippy_llama.a` leaves undefined behind atomic function
  pointers; without a prepared checkout the bridge is `SKIPPY_SYS_CORE_ONLY`).
  Both package manifests carry literal `version`/`edition`/`rust-version`/
  `publish`: Cargo resolves a path dependency's `*.workspace = true` against
  the *depending* workspace root, so the nested workspace here cannot be
  inherited from once the root workspace depends on it.
- `crates/skippy-ffi`: `lookup_loaded_symbol` (untyped address, last library
  first). `crates/skippy-runtime`: depends on `skippy`, wraps
  `load_native_runtime_librar*` to bind after load, and
  `tests/single_closure_smoke.rs` drives both consumers in one process.

## Findings to settle before this card's redesign is chosen

- **`scripts/ci-crates.py` rejects the new dependency.** `skippy-runtime` is
  `publish = ["crates-io"]` at `0.80.0`; `publish_order` requires every path
  dependency of a publishable member to be a publishable, release-versioned
  (`^0.80.0`) member, and `skippy` (`skippy-api-rs`, `0.1.0`, `publish =
  false`, unversioned path) is none of those: `plan()` raises `skippy-runtime
  needs a publishable, release-versioned skippy`, and `cargo package` of
  `skippy-runtime` rejects an unversioned path dependency outside the package.
  Release packaging needs either a publishable, release-versioned `skippy`
  crate or the dependency moved behind a shape `ci-crates.py` accepts.
- **`scripts/embedding-consumer.py` stages git-tracked files only** (`git
  ls-files -co --exclude-standard`), so no `.deps/llama.cpp` reaches the
  fixture. `skippy-sys/build.rs` takes the `SKIPPY_SYS_CORE_ONLY` path there:
  skippy_core only, the skippy_api facade reports every workload unsupported.
  The fixture job now needs `cmake`, a C++23 compiler and libclang (cxx's
  `include!` parsing) where it needed none; its lock review passes because the
  root `Cargo.lock` carries `skippy`, `skippy-sys`, `cxx`, `cxx-build`,
  `cxxbridge-cmd`, `cxxbridge-flags`, `cxxbridge-macro`, `link-cplusplus` and
  `scratch`. Setting `SKIPPY_LLAMA_SOURCE_DIR` to a prepared checkout for the
  fixture build restores the full dynamic bridge there.
- **Every root-workspace build now compiles `skippy-sys`** (`cargo clippy
  --workspace`, `cargo test --workspace`, `just lint`): CMake for
  `skippy_core` + `skippy_llama`, cxx with libclang, and outside
  `dynamic-loader` the prepared `.deps/llama.cpp` headers.
- **Link order is an implicit invariant** — moved to
  `skippy_api/cards/PLATFORM.md` (issue 3), with the `Cargo.toml` and
  `build.rs` anchors and the GNU `ld` contract: the Linux single-pass link of
  `shared-stage-closure` is platform-linker qualification, not packaging.
- **`skippy-quantize` loads through `skippy_ffi::load_native_runtime_libraries`
  directly** (three sites), bypassing `skippy-runtime`'s binding wrapper. It
  makes no skippy_api call, so the stubs stay unbound and untouched; a crate
  that adds one after a direct skippy-ffi load must bind explicitly
  (`skippy::bind_dynamic_runtime`) or load through `skippy_runtime`.

## Done When
- Only **one** dynamic-loading mechanism exists across the workspace (no parallel `skippy-ffi` + `dynamic_stubs.cpp` hand-maintained symbol tables).
- `just skippy-cli-build`, `just release-runtime-build`, `just embedding-contract-check`, and `just skippy-api-verify` pass on macOS Metal. The Linux CPU/CUDA and Windows runs are tracked in `skippy_api/cards/PLATFORM.md` (issue 5): they are blocked on the platform-linkage and bundle-export issues recorded there, not on this card's packaging.
- `skippy_api/AGENTS.md` records the permanent link and packaging contract.
