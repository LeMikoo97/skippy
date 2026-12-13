# REVIEW CARD — Wave R5-2 Code Review Fixes (`skippy_api`, `check-dynamic-stubs.py`, `Justfile`, `PR-STACK-PLAN.md`, docs)

Addresses all 2 Blocking, all 7 Important, and Minor 10/11/12/14 findings from `Pro Wave R5-2 Code Reviewer` against `feat/skippy-api-r1-r2` (`4ead104b`).

## Blocking Findings

1. **B-1 (`skippy_api/cards/PR-STACK-PLAN.md`):**
   - Replaced all exclusive `A..B` commit ranges across the stack overview table (`§1`), per-PR headings (`§3`), and rebase command block (`§5`) with inclusive `A^..B` ranges or explicit commit lists (`61cb15d8`, `56aa93e9`, `0981c753`, `f9a509e1`, `2b11727f`, `b80fb289`, `96b055d3`).
   - Folded `4ead104b` (`UPSTREAM.md` path backtick fix) into PR 21 (`7507b4b6`, `4ead104b`).
   - Added `§4` detailing the exact file-by-file partition of `c6d0be2c` across PRs 16–19 (`I-1`, `I-2`/`I-7`, `I-6`/`M-2`, and SPI hunks).
   - Updated the header to `origin/main` (`ac6e9e40`, `49` commits ahead of `33618ce6`) and `HEAD` (`4ead104b`, `85` commits + the Wave R5-2 review fix commit).

2. **B-2 (`skippy_api/cards/PR-STACK-PLAN.md` §2):**
   - Fixed the stale line citation `:27` -> `:32` for `crates/skippy-runtime/Cargo.toml` across all three references in `§2`.
   - Documented deleting `skippy-api-rs/Cargo.lock` and updating `.github/actions/cache/action.yml:44,57,59` (plus `.github/actions/sccache/action.yml:95`) when removing `[workspace]` from `skippy-api-rs/Cargo.toml`.
   - Addressed `.github/workflows/release.yml:97-117` (`just release-crates package` running without `.deps/llama.cpp`) alongside `skippy-sys` / `skippy` default `LinkMode::Standalone` and `skippy-runtime` `shared-stage-closure`: specified setting `default = ["dynamic-loader"]` on `skippy-sys` and `skippy` (mirroring `skippy-ffi`'s `default = ["dynamic-runtime"]`) with `SKIPPY_SYS_CORE_ONLY` fallback when headers are absent, and running `just llama-prepare` before `just release-crates package` in `release.yml`'s `verify` job (or aligning `skippy-runtime`'s default feature).

## Important Findings

3. **I-3 (`skippy_api/src/platform/windows_file_mapping.cpp`):**
   - Added `// NOLINTNEXTLINE(skippy-no-raw-pointer): Win32 HANDLE parameter` directly above `explicit HandleGuard(HANDLE h) noexcept : handle(h) {}`.

4. **I-4 (`skippy_api/src/platform/windows_file_mapping.cpp`):**
   - Added `if (::GetFileType(file.handle) != FILE_TYPE_DISK) return false;` immediately after `if (!file.valid()) return false;` so named pipes and other non-regular files are rejected before the zero-byte early return.

5. **I-5 (`skippy_api/include/llama/model_inventory.h`, `skippy_api/cards/PLATFORM.md`):**
   - Added inline `utf8_to_path(std::string_view)` using `std::u8string` and `std::bit_cast<char8_t>` (zero raw casts, zero `clang-tidy` warnings) and routed `file_stamp`, `read_inventory`, `sha256_of`, and `model_architecture` through it when passing UTF-8 `std::string` paths to `std::filesystem` and `Mapping(...)`, preventing Windows `CP_ACP` decoding.
   - Updated `skippy_api/cards/PLATFORM.md` Issue 6 to remove the stale `model_inventory.h:86` (`::open(path.c_str())`) citation and reflect `utf8_to_path()` + `FileMapping`, and updated Issue 1 for `O_RDONLY | O_CLOEXEC`, `FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE`, and `GetFileType`.

6. **I-6 (`Justfile`, `scripts/check-dynamic-stubs.py`):**
   - Added `cargo check --manifest-path skippy-api-rs/Cargo.toml --locked --features skippy-sys/dynamic-loader` to `Justfile:skippy-api-verify`, followed by `uv run scripts/check-dynamic-stubs.py --build-dir skippy-api-rs/target --require-archives` so `skippy_clef_jinja`, `bridge.cpp`, and `dynamic_stubs.cpp` are compiled and checked together on every verify run.
   - Extended `scripts/check-dynamic-stubs.py` to scan `libskippy_core.a` (catching any native symbol leak into `skippy_core`) and `bridge.cpp` / `events_bridge.cpp` / `receipts_bridge.cpp` object files when present in the build/output directory.

7. **I-7 (`scripts/check-dynamic-stubs.py`):**
   - Restricted `collect_header_text` to the headers actually `#include "..."`'d by `dynamic_stubs.cpp` (resolved under `.deps/llama.cpp/{include,ggml/include,tools/mtmd,common}` and `.deps/whisper.cpp/include`, with `whisper.h` optional when absent), eliminating false negatives from un-included `common/*.hpp` headers.

8. **I-8 (`scripts/check-dynamic-stubs.py`):**
   - Tightened `EXTERN_C_STUB_RE` so it only matches function definitions (`\([^;{}]*\{`, rejecting `;` forward declarations) and handles optional attributes such as `[[noreturn]]` and `noexcept`.
   - Guarded `MACHO_PREFIXED_SYMBOL` leading-`_` stripping with `sys.platform == "darwin"`.

9. **I-9 (`skippy_api/cards/PR-STACK-PLAN.md`):**
   - Split PR 22 into **PR 22 (`FileMapping` platform seam + link-order comments, `61cb15d8`)** and **PR 23 (`check-dynamic-stubs.py` gate `R1b` Option 1, `56aa93e9`)**, removing the stale Issue 4 claim (already covered in PR 16).
   - Added concise **What it adds / Why / Tested / Not tested / Left out** sections to every PR from PR 4 through PR 23, and clarified that PR 3's recorded test run predates the un-applied `§2` workspace/publish fix.

## Minor Findings

- **M-10 (`skippy_api/UPSTREAM.md`):** Updated pre-`R5-5` source patch numbers (`0007`->`0002`, `0009`->`0003`, `0012`->`0004`, `0020`->`0005`, `0034`->`0006`, `0046`->`0014`, `0049`->`0015`, `0061`->`0018`, `0008`->`0001`, `0031`->`0008`, `0037`->`0012`, `0004`->`0001`, `0014`->`0007`) and prepared SHA `a9e6689b0` -> `90f04abc4`, keeping `RulesConsistency.CitedPathsExist` passing with zero backticks on upstream-only paths.
- **M-11 (`skippy_api/RETIREMENT.md`, `skippy_api/cards/KEEP-INTERNAL-REDUCTION.md`):** Updated the stale `R5-1..R5-5` `"next"` note in `RETIREMENT.md`, recorded `R5-4`'s `11` staged + `4` excluded counts in `KEEP-INTERNAL-REDUCTION.md`, and updated `0068` -> `0016` (`S5a`).
- **M-12 (`skippy_api/src/platform/posix_file_mapping.cpp`, `skippy_api/src/platform/windows_file_mapping.cpp`):** Switched POSIX `::open` to `O_RDONLY | O_CLOEXEC` and Windows `::CreateFileW` sharing to `FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE`.
- **M-14 (`scripts/check-dynamic-stubs.py`):** Fixed `--require-archives` help text to `"Fail if either libskippy_llama.a or libskippy_laya.a is missing"` and updated `_select_build_dirs` so each target root selects only the newest build directory when `--build-dir` is omitted (and when pointing at a Cargo `target/` root).
