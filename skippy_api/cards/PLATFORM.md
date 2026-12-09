# DESIGN CARD PLATFORM — The Platform Seam of the `skippy_api` Façade

*Spawned during Wave R1 (`feat/skippy-api-r1-r2`) when the `logit_math` tile
kernel was cut out of `src/logit_math.cpp`. Records what platform hygiene has
landed, and everything cross-OS that this checkout could not verify locally —
so a platform issue is never dropped silently when it is moved out of the
source or out of another card.*

## The rule this card enforces

**The OS is selected by the build, never by an `#ifdef` in a shared source.**
`skippy_api/src/` and `skippy_api/include/` carry no `#ifdef __APPLE__`,
`_WIN32` or `__linux__`. A platform difference becomes a seam: one header
declaring the operation with typed parameters, one implementation file per
platform, and the selection in `skippy_api/CMakeLists.txt` (`if(APPLE)` /
`else()`, `if(WIN32)`). Compile definitions such as `NOMINMAX` are
`target_compile_definitions`, never a `#define` in a source. The gate is one
command:

```bash
rg -n '#if.*(__APPLE__|_WIN32|__linux__)' skippy_api/src skippy_api/include   # 0 hits
```

Rust build scripts (`skippy-api-rs/skippy-sys/build.rs`) select on
`CARGO_CFG_TARGET_OS` the same way — in the build, not in C++.

## Already landed (the seam established here)

Verified on macOS 27.0 arm64 (Apple clang through the kache shims; Homebrew LLVM
23.1.4 supplies `clang-format` and `clang-tidy`). Nothing here was compiled or
run on Linux or Windows.

- **Build-selected `logit_tile` module.**
  - `skippy_api/src/platform/logit_tile.h:31` declares
    `skippy::platform::fill_logit_tile(values, TileShift, TileBuffers)`;
    `:35` declares `fill_logit_tile_portable`. The shift and the two output
    buffers are the typed aggregates `TileShift { row_max; shift_floor; }` and
    `TileBuffers { shifted; exp; }` rather than five positional parameters:
    `.clang-tidy` runs `bugprone-easily-swappable-parameters` with
    `MinimumLength: 2`, which rejects two adjacent `float`s and two adjacent
    `std::span<float>`s as errors.
  - `skippy_api/src/platform/portable_logit_tile.cpp:13` — pure C++23
    (`ranges::transform`, `max`, `exp`); compiled into `skippy_core` on every
    OS, so the default kernel never has an undefined symbol.
  - `skippy_api/src/platform/apple_logit_tile.cpp:13` — `vDSP_vsadd`,
    `vDSP_vthr`, `vvexpf`; compiled only under `if(APPLE)`
    (`CMakeLists.txt:84-86`); no `#ifdef __APPLE__` in the file.
  - `skippy_api/src/platform/default_logit_tile.cpp:9` — forwards to the
    portable kernel; compiled under `else()` (`CMakeLists.txt:87`), which is
    what Linux, Windows and the core-only bridge (`SKIPPY_SYS_CORE_ONLY`)
    build.
  - `skippy_api/src/logit_math.cpp:133` (`PortableKernel`) and `:145`
    (`PlatformKernel`) call the seam; the `AccelerateKernel` struct and the
    `ActiveKernel` alias are gone. The `-framework Accelerate` link stays
    `PUBLIC` on `skippy_core` (`CMakeLists.txt:113-117`) because the
    `apple_logit_tile.cpp` member lives in the archive.
  - `CMakeLists.txt:529-535`: the orphan guard lists exactly the selected
    platform file, so the other OS's file is not reported as "outside every
    target".
- **Windows `NOMINMAX` moved out of the source.** The `#if defined(_WIN32)`
  && !defined(NOMINMAX)` block is gone from `skippy_api/src/llama/asr.cpp`;
  `CMakeLists.txt:172-177` gives `skippy_llama` `NOMINMAX` and
  `WIN32_LEAN_AND_MEAN`, and `skippy-api-rs/skippy-sys/build.rs:173-178`
  gives the cxx bridge (`bridge.cpp`, `dynamic_stubs.cpp`) `NOMINMAX` when
  `CARGO_CFG_TARGET_OS == "windows"`.
- **Tidy gate checks what the build compiled.** `Justfile:281-300`
  (`skippy-llama-api-tidy`) takes its `src/` and `tools/` sources from
  `$build_path/compile_commands.json` (`jq -r '.[].file' | grep
  '/skippy_api/(src|tools)/.*\.cpp$'`) plus the fuzzers, instead of a bare
  `find src tools fuzz`: the unselected OS file under `src/platform/` has no
  compile command and would fail for the wrong reason. An empty selection
  fails the recipe. `skippy-api-format-check` already covers
  `src/platform/*.{h,cpp}` through its recursive `find skippy_api/src`.

Evidence for "landed" (all exit 0 unless stated): the `rg` above returns 0
hits; `just skippy-api-format-check`; `just skippy-llama-api-tidy` (the
selected set contains `apple_logit_tile.cpp` and `portable_logit_tile.cpp`
and not `default_logit_tile.cpp`); a focused
`cmake -S skippy_api -B target/platform-focused -G Ninja -DSKIPPY_BUILD_LLAMA=OFF
-DSKIPPY_API_BUILD_TESTS=ON` build and `ctest` (313 passed, the two
pre-existing skips); `LogitMath.EveryPathMatchesTheScalarReferenceAndTheTwoPassOracle`
exercises the Accelerate member through the seam; the non-Apple selection
(`default_logit_tile.cpp` + `portable_logit_tile.cpp` + `logit_math.cpp`)
compiles under `-std=c++23 -Wall -Wextra -Wpedantic -Werror` and links and
runs with no Accelerate reference at all; `cargo test --manifest-path
skippy-api-rs/Cargo.toml --locked` (66 tests) after `skippy-sys` rebuilt
`skippy_core` and `skippy_llama` through the seam.

## Deferred — cross-OS, toolchain or dependency-blocked

Each issue names where it lives, how it fails, the contract a fix must keep,
and when it is done. Nothing below was executed on the platform it concerns.

### Issue 1 — POSIX-only `probe::Mapping` blocks `skippy_llama` on Windows

- **Where.** `skippy_api/include/llama/model_inventory.h:35-38` includes
  `<fcntl.h>`, `<sys/mman.h>`, `<sys/stat.h>` and `<unistd.h>`
  unconditionally; `Mapping` (`:82-138`) calls `::open` (`:86`), `::fstat`
  (`:89`), `::mmap` (`:92`) and `::munmap` (`:113`, `:120`). Every
  translation unit that includes the header compiles it: `src/llama/*.cpp`,
  `tests/inventory_parser_test.cpp` and the tools.
- **Failure mode.** None of the four headers exists in the Windows SDK, so
  `skippy_llama` — and the mocked test target — fails at configure/compile
  time on Windows. Linux and macOS are unaffected. This is the last reason
  the façade cannot be configured on Windows at all.
- **Design contract.** Cut `Mapping` along the same seam: a new header under
  `src/platform/` (proposed name `file_mapping.h`; it does not exist yet)
  declaring a read-only whole-file mapping
  with today's observable behaviour — `valid()`, `data()`, `size()`,
  move-only with the `adopt` hand-off — and two implementation files chosen by
  CMake. `posix_file_mapping.cpp` keeps `::open`/`::fstat`/`::mmap`/`::munmap`
  verbatim; `windows_file_mapping.cpp` opens with
  `CreateFileW(path.c_str(), …)` (no `FILE_FLAG_BACKUP_SEMANTICS`, so a
  directory fails the open and stays invalid), reads the size with
  `GetFileInformationByHandleEx`, maps with
  `CreateFileMappingW(PAGE_READONLY)` + `MapViewOfFile(FILE_MAP_READ)` and
  releases with `UnmapViewOfFile` + `CloseHandle`. The path it receives is the
  `const std::filesystem::path&` that T12 (`skippy_api/docs/TYPE_DESIGN.md`)
  gives every façade path API — converted from UTF-8 `char8_t` once in
  `skippy-api-rs/skippy-sys/cpp/bridge.cpp` — so its native `wchar_t` is
  already UTF-16 and `CreateFileW(path.c_str(), …)` and
  `std::filesystem::file_size(path)` work directly, without a leaf helper.
  Two behaviours are pinned
  by existing tests and must survive the cut: a zero-byte file is a valid
  mapping (`valid() && size() == 0 && data() == nullptr`,
  `sha256_of` digests it as the empty digest), and a directory is rejected
  (`skippy_api/fuzz/corpus/fuzz_inventory/seed_crash_directory`, replayed by
  `just skippy-api-asan`). The implementation file joins `skippy_core` — the
  mocked tests link only `Skippy::Core` and a file mapping has no llama
  dependency — and the orphan guard lists the selected file as it does for
  `logit_tile`.
- **Done when.** `skippy_api` configures and builds with
  `-DSKIPPY_BUILD_LLAMA=ON` on Windows (MSVC and clang-cl) and Linux;
  `InventoryParser.*`, `Sha256MatchesReferenceDigests` and the directory seed
  behave identically on all three OSes;
  `rg -n '#include <(fcntl|sys/)' skippy_api/include skippy_api/src` hits
  only the POSIX implementation file (proposed `posix_file_mapping.cpp`,
  under `src/platform/`); and the `rg` gate above still
  returns 0 hits.

### Issue 2 — Non-Apple SIMD `logit_tile` backend (today: scalar `std::exp`)

- **Where.** `skippy_api/src/platform/default_logit_tile.cpp:9-11`
  forwards to `fill_logit_tile_portable`, which runs two `ranges::transform`
  passes with scalar `std::exp` over each 4,096-float tile.
- **Failure mode.** Not a failure, a measured gap. On macOS the Accelerate
  member gives `log_sum_exp` 1.87× and `logit_entropy` 2.54× over the scalar
  paths at 128k–256k logits (`skippy_api/benchmarks/README.md`, "Wave 2
  pure-CPU & Accelerate A/B results", arm64 @ `aaa3cace`); Linux and Windows
  get the scalar number. Blocked here by hardware (no Linux x86_64 or
  aarch64 host in this checkout's reach) and by a dependency decision:
  `skippy_core` has no third-party dependency today.
- **Design contract.** The seam is the drop-in point and nothing else moves:
  a new `src/platform/<isa>_logit_tile.cpp` selected by CMake
  (`CMAKE_SYSTEM_PROCESSOR`, a `SKIPPY_*` option), or a new body in
  `default_logit_tile.cpp`. `logit_math.cpp` and the accuracy contract do not
  change — `LogitMath.EveryPathMatchesTheScalarReferenceAndTheTwoPassOracle`
  must still hold every path within 1e-6 of the double reference (1.5e-6 in
  the adversarial cancellation case), the float32 shift stays the precision
  floor, and `-104.0F` stays the mask floor. Candidates: Google Highway
  `hwy::contrib::math::Exp` (runtime dispatch, one source, Apache-2.0, new
  dependency), SLEEF (MIT, new dependency), or per-ISA AVX2 / AVX-512 /
  NEON intrinsics as one seam file each (no dependency, most code, one file
  per ISA in the build selection). Decide on measurement, not preference.
- **Done when.** An interleaved A/B on Linux x86_64 *and* Linux aarch64 is
  recorded in `benchmarks/README.md` — `skippy_api_benchmarks
  --benchmark_filter='LogSumExp|LogitEntropy'
  --benchmark_repetitions=15 --benchmark_enable_random_interleaving=true`,
  reading `_min` (AGENTS.md: medians of five lie on fixed-cost rows) — with
  the scalar baseline and the changed number for both cases at 128k and 256k
  on both ISAs, each `parity` or better; `LogitMath.*` passes; the chosen
  backend's licence is in the third-party notices; and `src/platform/` still
  carries no OS `#ifdef`.

### Issue 3 — Linux single-pass GNU `ld` archive link order

*Migrated from `cards/R1b-redesign-dynamic-native-runtime.md` ("Link order is
an implicit invariant").*

- **Where.** `crates/skippy-runtime/Cargo.toml:25` lists `skippy-ffi` before
  `:27` `skippy`; `skippy-api-rs/skippy-sys/build.rs:146-156` orders the
  archives inside the `skippy_sys` rlib (`skippy_llama`, `skippy_core`, then
  `whisper`, `llama`, `ggml*` in Standalone mode);
  `crates/skippy-ffi/build/native_link.rs:197-207` orders skippy-ffi's
  (`llama`, `whisper`, `ggml`).
- **Failure mode.** Static archives travel inside rlibs and rustc emits the
  rlibs in reverse load order of the crate graph. In the static
  `shared-stage-closure` build, `libskippy_llama.a` (in `skippy_sys`'s rlib)
  references `llama_*`/`ggml_*`, defined only in `skippy_ffi`'s rlib
  (`libllama`, `libggml*`). A single-pass linker (GNU `ld`) resolves archives
  in command-line order, so `skippy_sys`'s rlib must precede `skippy_ffi`'s —
  which it does only because `crates/skippy-runtime/src/lib.rs` resolves
  `skippy_ffi` before `skippy`. Reorder the two `Cargo.toml` lines and Linux
  with plain `ld` fails to link `skippy-cli` with undefined references to
  `llama_model_load_from_file` and the rest, while `ld64`, `lld` and `mold`
  keep linking and hide the regression. Unverified: this checkout builds on
  macOS only.
- **Design contract.** The invariant is "the dependent archive precedes its
  dependency on the link line, within each rlib and across rlibs". Keep the
  `Cargo.toml` order, keep `build.rs`'s `skippy_llama → whisper → llama →
  ggml*` order, and comment both where the order lives (not in
  `skippy_api/AGENTS.md` alone). Any hardening belongs in the build: either a
  Linux CI link with `SKIPPY_LD=ld` (not `mold`) so the regression fails a
  job rather than a user, or `-Wl,--start-group … --end-group` around the
  native archives emitted from `build.rs` on `CARGO_CFG_TARGET_OS != "macos"`
  (ld64's equivalent is `-force_load`, already what patch 0009 relies on) —
  never a linker flag in C++.
- **Done when.** `just skippy-cli-build` (static, `shared-stage-closure`)
  links on Linux with GNU `ld` as the linker in the Linux CI job;
  `crates/skippy-runtime/tests/single_closure_smoke.rs` passes there; the two `Cargo.toml` lines
  and `build.rs:146-156` carry the comment naming the invariant; and that CI
  job is the gate that fails if the order is changed.

### Issue 4 — Linux ELF and Windows PE `WHOLE_ARCHIVE` Whisper bundle export parity

- **Where.** `llama_cpp/patches/model_support/0009-skippy-add-whisper-speech-recognition.patch:55-61`:
  a shared `llama` target links whisper through
  `$<IF:$<BOOL:${BUILD_SHARED_LIBS}>,$<LINK_LIBRARY:WHOLE_ARCHIVE,whisper>,whisper>`
  because no member of `llama` references whisper and a linker taking only
  what is needed would export no `whisper_*` entry point.
  `crates/skippy-ffi/build/native_link.rs:197-207` links the static closure;
  `skippy-api-rs/skippy-sys/build.rs:183-189` compiles `dynamic_stubs.cpp`,
  which binds the `whisper_*` stubs from the bundle after load (optional: a
  runtime without speech recognition binds none and `asr_supported()` stays
  false).
- **Failure mode.** macOS is verified: the dynamic Metal bundle
  `.deps/llama-build/build-stage-abi-dynamic-metal-8669fb89dccd/bin/libllama.dylib`
  exports `137` `_whisper_*` symbols (`nm -gU … | rg -c ' _whisper_'`; 246
  `_llama_*` beside them) because `ld64` honours `-force_load`. Linux:
  `WHOLE_ARCHIVE` becomes `-Wl,--whole-archive libwhisper.a
  -Wl,--no-whole-archive` under GNU `ld`/`lld`/`mold` — plausible, unverified
  — and ELF visibility is a second hazard: `.deps/whisper.cpp/include/whisper.h:19-30`
  makes `WHISPER_API` empty unless `WHISPER_SHARED` is defined, and the patch
  builds whisper `STATIC` (`BUILD_SHARED_LIBS OFF`), so the exports exist only
  through default visibility; a bundle built `-fvisibility=hidden` would
  export none. Windows has the same `WHISPER_API` problem with no default
  visibility to fall back on: `/WHOLEARCHIVE:whisper.lib` puts the members in
  `llama.dll` but nothing marks them `__declspec(dllexport)`, so
  `skippy::bind_dynamic_runtime` fails to bind `whisper_init_from_file_with_params_no_state`
  and the load is refused.
- **Design contract.** Whatever the OS, the bundle exports the complete
  `whisper_*` C ABI that `dynamic_stubs.cpp` names — the same set macOS
  exports today. On Linux: confirm default visibility reaches the whisper
  members (or set `CMAKE_CXX_VISIBILITY_PRESET default` / `WHISPER_SHARED`-style
  visibility attributes on the whisper target in the patch). On Windows: an
  explicit export mechanism in the patch — a generated `.def` from the stub
  table, `CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS` on the shared `llama` target, or
  `/EXPORT:` directives — because static members carry no dllexport. The
  export list stays the single source of truth on both sides:
  `dynamic_stubs.cpp`'s `X(whisper_…)` rows. This is `llama_cpp/patches`
  work (AGENTS.md: never modify llama.cpp from the façade), landed as its own
  patch or an update to 0009 with its ABI note.
- **Done when.** `libllama.so` (Linux CPU and CUDA) and `llama.dll` (Windows)
  built by `scripts/package-native-runtime.sh` / `scripts/build-windows.ps1`
  each export at least the 137 `whisper_*` symbols
  (`nm -D --defined-only libllama.so | rg -c ' whisper_'`;
  `dumpbin /exports llama.dll | rg -c whisper_`); a CI check counts them on
  every OS; `skippy::bind_dynamic_runtime` binds every optional whisper stub
  and `asr_supported()` is true after load on all three; and the ASR
  end-to-end tests pass against each bundle.

### Issue 5 — Non-Apple standalone GPU/OpenMP system-library linkage and the multi-OS CI matrix

*Migrated from `cards/R1b-redesign-dynamic-native-runtime.md` (`Done When`,
multi-OS qualification).*

- **Where.** `skippy-api-rs/skippy-sys/build.rs:149-158` links the Standalone
  closure; `:255-259` (`link_accelerate`) and `:261-288`
  (`link_system_dependencies`) propagate system libraries — the Metal
  frameworks when `ggml-metal` is in the build, and the OpenMP runtime read
  from `CMakeCache.txt` (`OpenMP_CXX_LIB_NAMES`). `:173-178` is the Windows
  `NOMINMAX` define landed here; `CMakeLists.txt:172-177` adds
  `WIN32_LEAN_AND_MEAN` to `skippy_llama`.
- **Failure mode.** Linux CUDA/ROCm/Vulkan builds need `libcudart`/`libroc*`,
  `libvulkan`, `libstdc++`, `libm`, `libdl`, `libpthread` and the OpenMP
  runtime on the final executable's link line, and build-script rpaths and
  link arguments do not propagate to a downstream executable
  (`skippy_api/AGENTS.md`, Rust): today only OpenMP is propagated, so a
  Standalone GPU build links nowhere or fails at load. On Windows nothing has
  ever been compiled: `WIN32_LEAN_AND_MEAN` must leave miniaudio
  (`MA_NO_DEVICE_IO`), whisper.cpp and ggml's headers compiling in the
  `src/llama/asr.cpp` translation unit, and `NOMINMAX` must reach every
  translation unit that includes `windows.h` through them.
- **Design contract.** `crates/skippy-ffi/build/native_link.rs` already
  resolves the CUDA/ROCm/Vulkan system libraries for skippy-ffi's closure;
  the Standalone mode of `skippy-sys` either mirrors that from the same CMake
  cache (selection keyed on `CARGO_CFG_TARGET_OS` and the cache, never on a
  C++ `#ifdef`) or stops being a separate closure and shares skippy-ffi's,
  as `shared-stage-closure` does. Qualification is the four recipes on three
  platforms: `just skippy-api-verify`, `just skippy-cli-build`,
  `just release-runtime-build`, `just embedding-contract-check` on Linux CPU,
  Linux CUDA and Windows; the `embedding-consumer` fixture additionally
  needs a non-ASCII path on Windows once Issue 6 is settled.
- **Done when.** Those four recipes pass in CI on Linux CPU, Linux CUDA and
  Windows (with the ASR translation unit compiling under `WIN32_LEAN_AND_MEAN`
  and `NOMINMAX`, shown by a Windows `asr` end-to-end test);
  `crates/skippy-runtime/tests/single_closure_smoke.rs` links on all three; and the GPU system
  libraries are listed by the `build.rs` that links them, with a comment
  naming the executable-link rule they satisfy.

### Issue 6 — Windows narrow `const char*` path boundary into upstream `llama.cpp` / `whisper.cpp`

- **Where.** `skippy_api/src/llama/backend.cpp:530`
  (`llama_model_load_from_file(config.path.c_str(), params)`),
  `skippy_api/src/llama/asr.cpp:352`
  (`whisper_init_from_file_with_params_no_state(model_path.c_str(), params)`),
  and `skippy_api/include/llama/model_inventory.h:86` (`::open(path.c_str())`,
  Issue 1). Per T12 (`skippy_api/docs/TYPE_DESIGN.md`) the façade's path APIs
  take `const std::filesystem::path&`, converted from UTF-8 `char8_t` once in
  `skippy-api-rs/skippy-sys/cpp/bridge.cpp`, so `std::filesystem::file_size(path)`
  and `CreateFileW(path.c_str(), …)` (issue 1) work over `wchar_t` directly;
  the native loaders keep taking narrow bytes.
- **Failure mode.** On Windows the CRT decodes a narrow path in the ANSI code
  page unless the process opts into UTF-8. The inventory would then parse a
  non-ASCII model path (a `std::filesystem::path` under T12, once Issue 1
  lands) while
  the loader fails to open the same file — an inconsistent failure that
  surfaces as a model-load error with a path the user can see is right.
  Unobservable on macOS and Linux (UTF-8 everywhere).
- **What the pinned sources already do (read, not executed).** llama.cpp's
  loader opens through `ggml_fopen` (`.deps/llama.cpp/ggml/src/ggml.c:616`),
  which converts the UTF-8 name with `ggml_mbstowcs` and calls `_wfopen`
  under `#ifdef _WIN32` — so `llama_model_load_from_file` should accept UTF-8
  on Windows with any toolchain. whisper.cpp's
  `whisper_init_from_file_with_params_no_state`
  (`.deps/whisper.cpp/src/whisper.cpp:3737-3746`) converts with
  `std::wstring_convert<std::codecvt_utf8<wchar_t>>` only under
  `#ifdef _MSC_VER`; any other Windows toolchain takes the narrow
  `std::ifstream(path_model)`. Neither has been run here.
- **Design contract.** The façade keeps passing UTF-8 bytes to the C ABI
  (`std::string::c_str()` of a UTF-8 `std::string`); the contract to verify
  is "the pinned runtime decodes `const char*` as UTF-8 on Windows". If
  whisper.cpp fails that for a non-MSVC toolchain, the fix is upstream-shaped
  and belongs in `llama_cpp/patches` as its own patch (widen the `_MSC_VER`
  guard to `_WIN32`, as ggml's `ggml_fopen` already does) with an ABI note —
  recorded in `UPSTREAM.md` with the evidence, not worked around in the
  façade. Setting a UTF-8 active code page is an executable concern (an
  application manifest on `skippy-cli`), not a library one, and is not the
  fix.
- **Done when.** On Windows, `skippy-api-rs/skippy/tests/end_to_end.rs` loads
  an embedding model and a Whisper model from a directory with non-ASCII
  characters, under MSVC and under the Windows LLVM toolchain CI uses; or the
  gap is recorded in `UPSTREAM.md` and `README.md`'s "not covered" section
  with the toolchain it applies to.

## Cross-references (kept where they belong)

- `skippy_api/UPSTREAM.md` keeps the upstream `ggml-metal` items — the
  ~0.83 ms per-decode fixed dispatch cost and narrow-matrix GPU occupancy —
  and points here for the non-Apple `logit_tile` backend (Issue 2).
- `skippy_api/cards/R1b-redesign-dynamic-native-runtime.md` keeps the
  workspace packaging work (`scripts/ci-crates.py`, the publishable
  `skippy` crate) and the single dynamic-loader architecture, and points here
  for Issues 3 and 5.
- `skippy_api/AGENTS.md` carries the rule itself (the OS is selected by the
  build) so the next session does not reintroduce an `#ifdef`; this card
  carries the deferred work.
