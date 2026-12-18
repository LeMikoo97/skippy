# macOS's python3 is 3.9, older than the 3.12 the report tooling and the AIPerf
# lock target; with uv installed, use the interpreter .python-version names.
automation_python := env("SKIPPY_PYTHON", `command -v uv >/dev/null 2>&1 && test -f .python-version && uv python find 2>/dev/null || command -v python3`)
llama_dir := env("SKIPPY_LLAMA_DIR", ".deps/llama.cpp")
macos_target := env("MACOSX_DEPLOYMENT_TARGET", "")
export MACOSX_DEPLOYMENT_TARGET := if macos_target == "" { trim(read(justfile_directory() / "scripts/lib/macos-deployment-target.txt")) } else { macos_target }

default: build

import "ci/automation.just"
import "ci/inference.just"

docs-install:
    @npm ci --prefix docs-site

docs-dev:
    @npm --prefix docs-site run dev

docs-build:
    @npm --prefix docs-site run build

docs-deploy:
    @npm --prefix docs-site run deploy

docs-publish:
    @npm --prefix docs-site run deploy:prebuilt

docs-publish-beta:
    @npm --prefix docs-site run deploy:prebuilt:beta

[positional-arguments]
automation-run *args:
    @bash scripts/automation-run.sh "$@"

[private]
[unix]
with-lld *command:
    #!/usr/bin/env bash
    set -euo pipefail
    scripts/cargo-linker --skippy-probe >/dev/null
    exec {{ command }}

[private]
[windows]
with-lld *command:
    @{{ command }}

[unix]
build backend="" cuda_arch="" rocm_arch="":
    @scripts/build-development-product.sh --backend "{{ backend }}" --cuda-arch "{{ cuda_arch }}" --rocm-arch "{{ rocm_arch }}"

[windows]
build backend="" cuda_arch="" rocm_arch="":
    @powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build-windows.ps1 -Backend "{{ backend }}" -CudaArch "{{ cuda_arch }}" -RocmArch "{{ rocm_arch }}"

skippy: build

skippy-cli-build:
    @cargo build --locked -p skippy-cli --features dynamic-native-runtime

skippy-cli-release-build target="":
    @cargo build --release --locked -p skippy-cli --features dynamic-native-runtime {{ if target == "" { "" } else { "--target " + quote(target) } }}

[positional-arguments]
dflash-ane-convert draft target out embeddings *args:
    #!/usr/bin/env bash
    set -euo pipefail
    exec cargo run --locked -p skippy-ane --bin skippy-ane-convert -- --draft "$1" --target "$2" --out "$3" --embeddings-out "$4" "${@:5}"

[unix]
release-runtime-build backend="" target="":
    #!/usr/bin/env bash
    set -euo pipefail
    selected="{{ backend }}"
    if [[ -z "$selected" ]]; then
      if [[ "$(uname -s)" == Darwin ]]; then selected=metal; else selected=cpu; fi
    fi
    args=(--build --backend "$selected")
    [[ -n "{{ target }}" ]] && args+=(--target "{{ target }}")
    scripts/package-native-runtime.sh "${args[@]}"

[windows]
release-runtime-build backend="cpu" target="":
    @powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build-windows.ps1 -Backend "{{ backend }}" -Target "{{ target }}" -BuildProfile release -RuntimeOnly

release-build backend="" target="":
    @just release-runtime-build "{{ backend }}" "{{ target }}"
    @just skippy-cli-release-build "{{ target }}"

package-builder-release-build backend="cpu":
    @just release-runtime-build "{{ backend }}"
    @just with-lld cargo build --release --locked -p skippy-package-builder

snapshot-promoter-release-build:
    @just with-lld cargo build --release --locked -p skippy-model-package --bin promote-layer-package-snapshot

model-publisher-release-build:
    @just with-lld cargo build --release --locked -p skippy-model-package --bin model-package-publish

layer-job-helper-release-build:
    @just with-lld cargo build --release --locked -p skippy-model-package --bin model-package-layer-job

format:
    @cargo fmt --all

embedding-contract-check:
    @cargo fmt -p skippy-api -p skippy-inference-api -p skippy-serving --check
    @cargo check --locked --offline -p skippy-api -p skippy-inference-api -p skippy-serving --features skippy-api/dynamic-native-runtime
    @cargo clippy --locked --offline -p skippy-api -p skippy-inference-api -p skippy-serving --features skippy-api/dynamic-native-runtime --all-targets -- -D warnings
    @cargo test --locked --offline -p skippy-api -p skippy-inference-api --features skippy-api/dynamic-native-runtime
    @cargo test --locked --offline -p skippy-serving --features dynamic-native-runtime --lib embedded::tests
    @cargo test --locked --offline -p skippy-serving --features dynamic-native-runtime --lib readiness::tests
    @python3 scripts/embedding-consumer.py check

[positional-arguments]
embedding-serving-test bundle_root:
    @SKIPPY_NATIVE_RUNTIME_BUNDLE_DIR="$1" cargo test --locked --offline -p skippy-serving --features dynamic-native-runtime

[positional-arguments]
embedding-consumer-check *args:
    @python3 scripts/embedding-consumer.py check "$@"

[positional-arguments]
embedding-consumer-qualify *args:
    @python3 scripts/embedding-consumer.py qualify "$@"

lint: llama-prepare
    @cargo fmt --all --check
    @cargo clippy --workspace --all-targets -- -D warnings

# Dependency advisories (needs cargo-deny).
deny:
    @cargo deny check advisories

test: skippy-api-test
    @cargo test --workspace --no-default-features

# Run cargo test only for crates with uncommitted or branch changes.
[positional-arguments]
test-changed base="HEAD":
    #!/usr/bin/env bash
    set -euo pipefail
    changed="$(mktemp "${TMPDIR:-/tmp}/skippy-test-changed.XXXXXX")"
    trap 'rm -f "$changed"' EXIT
    # Accept both a positional revision and base=<revision>.
    git diff --name-only "${1#base=}" -- crates/ > "$changed"
    git ls-files --others --exclude-standard -- crates/ >> "$changed"
    sort -u -o "$changed" "$changed"
    crates=()
    while IFS= read -r path; do
      case "$path" in
        crates/*/*)
          pkg="${path#crates/}"
          pkg="${pkg%%/*}"
          if [[ -f "crates/$pkg/Cargo.toml" ]]; then
            crates+=("-p" "$pkg")
          fi
          ;;
      esac
    done < "$changed"
    if (( ${#crates[@]} == 0 )); then
      echo "test-changed: no changed crates under crates/"
      exit 0
    fi
    cargo test "${crates[@]}"

# Re-run only failed/incomplete tests from the latest recorded nextest run.
test-rerun:
    @NEXTEST_EXPERIMENTAL_RECORD=1 cargo nextest run -R latest

llama-prepare:
    @scripts/prepare-llama.sh pinned

llama-build: llama-prepare
    @scripts/build-llama.sh

# Includes placement, released-page compaction, sampling-pool, and row-list
# operator regressions. Accelerator qualification selects its backend explicitly.
native-full-replay backend="cpu": llama-prepare
    @LLAMA_STAGE_BACKEND="{{ backend }}" LLAMA_STAGE_FULL_REPLAY=ON scripts/build-llama.sh

cache-reuse-smoke base_url model prompt_file output wave="4":
    @cargo run --locked -p skippy-correctness -- open-ai-cache-reuse --base-url "{{ base_url }}" --model "{{ model }}" --prompt-file "{{ prompt_file }}" --wave "{{ wave }}" > "{{ output }}"

kv-matrix-build native_lib_dir: llama-prepare
    #!/usr/bin/env bash
    set -euo pipefail
    source_dir="$(cd "{{ llama_dir }}" && pwd)"
    cmake -S evals/kv-validation/native -B target/kv-validation -G Ninja \
      -DCMAKE_BUILD_TYPE=Release -DNATIVE_SOURCE="$source_dir" \
      -DNATIVE_LIB_DIR="{{ native_lib_dir }}"
    cmake --build target/kv-validation --parallel

skippy-ffi-bindgen-check: llama-prepare
    @SKIPPY_FFI_BINDGEN=check SKIPPY_FFI_BINDGEN_SELFTEST=1 cargo check -p skippy-ffi

skippy-ffi-bindgen: llama-prepare
    @SKIPPY_FFI_BINDGEN=regen cargo check --locked -p skippy-ffi

skippy-api-test:
    #!/usr/bin/env bash
    set -euo pipefail
    build_dir="${SKIPPY_API_BUILD_DIR:-${SKIPPY_LLAMA_API_BUILD_DIR:-target/skippy-api-build}}"
    cmake -S skippy_api -B "$build_dir" -G Ninja \
      -DCMAKE_BUILD_TYPE=Debug \
      -DSKIPPY_BUILD_LLAMA=OFF \
      -DSKIPPY_API_BUILD_TESTS=ON \
      -DSKIPPY_LINK_COMPILE_COMMANDS=ON
    cmake --build "$build_dir" --parallel
    ctest --test-dir "$build_dir" --parallel --output-on-failure --no-tests=error --stop-on-failure

skippy-api-format-check:
    #!/usr/bin/env bash
    set -euo pipefail
    cf="${SKIPPY_CLANG_FORMAT:-}"
    if [[ -z "$cf" && -n "${SKIPPY_LLVM_PREFIX:-}" && -x "$SKIPPY_LLVM_PREFIX/bin/clang-format" ]]; then
      cf="$SKIPPY_LLVM_PREFIX/bin/clang-format"
    fi
    if [[ -z "$cf" && -x /opt/homebrew/opt/llvm/bin/clang-format ]]; then
      cf=/opt/homebrew/opt/llvm/bin/clang-format
    fi
    if [[ -z "$cf" ]]; then cf="$(command -v clang-format || true)"; fi
    if [[ -z "$cf" ]]; then
      printf '%s\n' 'clang-format not found; set SKIPPY_CLANG_FORMAT' >&2
      exit 1
    fi
    "$cf" --version
    files=()
    while IFS= read -r f; do
      files+=("$f")
    done < <(find \
      skippy_api/include skippy_api/src skippy_api/tests \
      skippy_api/benchmarks skippy_api/tools skippy_api/tidy/checks \
      skippy_api/fuzz skippy-api-rs/skippy-sys/cpp \
      -type f \( -name '*.h' -o -name '*.hpp' -o -name '*.cpp' \) | sort)
    "$cf" --dry-run --Werror "${files[@]}"

# Build the out-of-tree clang-tidy module in tidy/. The plugin must match the
# LLVM that owns the clang-tidy binary, so both come from the same prefix.
[unix]
skippy-tidy-plugin-build:
    #!/usr/bin/env bash
    set -euo pipefail
    llvm="${SKIPPY_LLVM_PREFIX:-}"
    if [[ -z "$llvm" ]]; then llvm="${SKIPPY_REWRITER_LLVM_PREFIX:-/opt/homebrew/opt/llvm}"; fi
    if [[ ! -x "$llvm/bin/clang-tidy" && -x "$(command -v clang-tidy || true)" ]]; then
      llvm="$(dirname "$(dirname "$(command -v clang-tidy)")")"
    fi
    cmake_args=(
      -S skippy_api/tidy
      -B target/skippy-tidy
      -G Ninja
      -DCMAKE_BUILD_TYPE=Release
    )
    if [[ -d "$llvm/lib/cmake/clang" ]]; then
      cmake_args+=(-DClang_DIR="$llvm/lib/cmake/clang")
    fi
    if [[ -x "$llvm/bin/clang++" ]]; then
      cmake_args+=(-DCMAKE_CXX_COMPILER="$llvm/bin/clang++")
    fi
    cmake "${cmake_args[@]}"
    cmake --build target/skippy-tidy --parallel
    ctest --test-dir target/skippy-tidy --output-on-failure --no-tests=error

[positional-arguments]
skippy-llama-api-tidy *CHECKS="":
    #!/usr/bin/env bash
    set -euo pipefail
    repo_root="$(pwd)"
    build_dir="${SKIPPY_LLAMA_API_TIDY_BUILD_DIR:-target/skippy-llama-api-tidy}"
    case "$build_dir" in
      /*) build_path="$build_dir" ;;
      *) build_path="$repo_root/$build_dir" ;;
    esac
    llvm="${SKIPPY_LLVM_PREFIX:-}"
    if [[ -z "$llvm" ]]; then llvm="${SKIPPY_REWRITER_LLVM_PREFIX:-/opt/homebrew/opt/llvm}"; fi
    tidy="${SKIPPY_CLANG_TIDY:-$llvm/bin/clang-tidy}"
    if [[ ! -x "$tidy" ]]; then tidy="$(command -v clang-tidy || true)"; fi
    if [[ -z "$tidy" ]]; then
      printf '%s\n' 'clang-tidy not found; set SKIPPY_CLANG_TIDY to its path' >&2
      exit 1
    fi
    plugin="$repo_root/target/skippy-tidy/SkippyTidyChecks.so"
    if [[ ! -f "$plugin" && -f "$repo_root/target/skippy-tidy/SkippyTidyChecks.dylib" ]]; then
      plugin="$repo_root/target/skippy-tidy/SkippyTidyChecks.dylib"
    fi
    if [[ ! -f "$plugin" ]]; then
      printf '%s\n' "plugin missing: $plugin (run: just skippy-tidy-plugin-build)" >&2
      exit 1
    fi
    # Prove the plugin is live in THIS binary before trusting the run.
    if ! "$tidy" --load="$plugin" -checks='-*,skippy-no-mutex' -list-checks 2>/dev/null \
      | grep -q 'skippy-no-mutex'; then
      printf '%s\n' "plugin failed to load in $tidy: $plugin" >&2
      exit 1
    fi
    cargo_target="${CARGO_TARGET_DIR:-target}"
    find_cxxbridge() {
      local hit
      hit="$(find "$cargo_target" -path '*/cxxbridge/include' -type d -exec ls -td {} + 2>/dev/null | head -1 || true)"
      if [[ -n "$hit" ]]; then
        printf '%s\n' "$hit"
        return
      fi
      find "$cargo_target" -maxdepth 3 -path '*/cxxbridge' -type d -exec ls -td {} + 2>/dev/null | head -1 || true
    }
    cxxbridge_dir="$(find_cxxbridge)"
    if [[ -z "$cxxbridge_dir" ]]; then
      cargo check --locked -p skippy -p skippy-sys
      cxxbridge_dir="$(find_cxxbridge)"
    fi
    load_args=(--load="$plugin")
    checks="${1:-}"
    if [[ $# -gt 0 ]]; then shift; fi
    check_args=()
    wae_args=()
    if [[ -n "$checks" ]]; then
      if [[ "$checks" == -* ]]; then
        check_args=("-checks=$checks")
      else
        check_args=("-checks=-*,$checks")
      fi
      wae_args=(--warnings-as-errors="$checks")
    fi
    tidy_cxx="$llvm/bin/clang++"
    if [[ ! -x "$tidy_cxx" ]]; then tidy_cxx="$(command -v clang++ || true)"; fi
    if [[ -z "$tidy_cxx" ]]; then
      printf '%s\n' 'clang++ not found for skippy-llama-api-tidy compile_commands.json' >&2
      exit 1
    fi
    cmake -S skippy_api -B "$build_dir" -G Ninja \
      -DCMAKE_BUILD_TYPE=Debug \
      -DCMAKE_CXX_COMPILER="$tidy_cxx" \
      -DSKIPPY_API_BUILD_TESTS=OFF \
      -DSKIPPY_API_BUILD_BENCHMARKS=OFF \
      -DSKIPPY_API_BUILD_FUZZERS=ON \
      -DSKIPPY_API_BUILD_PLANNER_PROBE=ON \
      -DSKIPPY_LINK_COMPILE_COMMANDS=OFF \
      -DSKIPPY_LLAMA_SOURCE_DIR="{{absolute_path(llama_dir)}}"
    # Only the sources this configure compiled. src/platform/ holds one file
    # per OS and CMake selects exactly one, so a bare `find src` would hand
    # clang-tidy the unselected ones with no compile command to read; fuzzers,
    # probes, and core/llama sources all carry real compile commands.
    selected_sources=()
    while IFS= read -r source; do
      selected_sources+=("$source")
    done < <(jq -r '.[].file' "$build_path/compile_commands.json" \
      | grep -E '/skippy_api/(src|tools|fuzz)/.*\.cpp$' | sort -u)
    if [[ ${#selected_sources[@]} -eq 0 ]]; then
      printf '%s\n' "no skippy_api src/, tools/, or fuzz/ sources in $build_path/compile_commands.json" >&2
      exit 1
    fi
    if ! printf '%s\n' "${selected_sources[@]}" | grep -q '/skippy_api/fuzz/'; then
      printf '%s\n' "fuzz/*.cpp missing from $build_path/compile_commands.json" >&2
      exit 1
    fi
    log="$build_path/tidy-gate.log"
    : > "$log"
    cd skippy_api
    "$tidy" -p "$build_path" ${check_args[@]+"${check_args[@]}"} ${wae_args[@]+"${wae_args[@]}"} \
      "${load_args[@]+"${load_args[@]}"}" \
      "${selected_sources[@]}" 2>&1 | tee -a "$log"
    cd "$repo_root"
    cxx_include="$(find "${CARGO_HOME:-$HOME/.cargo}/registry/src" -maxdepth 4 -path '*/cxx-*/include' -type d | sort -V | tail -1)"
    if [[ -z "$cxx_include" ]]; then
      printf '%s\n' 'cxx include directory not found under Cargo registry; run cargo fetch/check first' >&2
      exit 1
    fi
    "$tidy" ${check_args[@]+"${check_args[@]}"} ${wae_args[@]+"${wae_args[@]}"} \
      "${load_args[@]+"${load_args[@]}"}" \
      skippy-api-rs/skippy-sys/cpp/bridge.cpp -- \
      -std=c++2b \
      -I skippy-api-rs \
      -I skippy_api/include \
      -I "{{llama_dir}}/include" \
      -I "{{llama_dir}}/ggml/include" \
      -I "$cxxbridge_dir" \
      -I "$cxx_include" 2>&1 | tee -a "$log"
    if grep -q 'Compile command not found' "$log"; then
      printf '%s\n' 'clang-tidy ran without a compile command (missing compile_commands.json entry):' >&2
      grep -n 'Compile command not found' "$log" >&2
      exit 1
    fi
    if [[ -z "$checks" && -f "$repo_root/skippy_api/tidy/debt.txt" ]]; then
      debt="$repo_root/skippy_api/tidy/debt.txt"
      observed="$({ grep -E ': warning: .*\[[a-z0-9.,-]+\]$' "$log" || true; } \
        | sort -u | sed -E 's/.*\[([a-z0-9.-]+)[^]]*\]$/\1/' | sort | uniq -c \
        | awk '{print $2, $1}')"
      # Each recorded count is a ceiling, not an exact expectation. clang-tidy
      # versions differ in how many findings a check emits (CI pins LLVM 22,
      # while a newer Homebrew LLVM reports one more skippy-explicit-narrowing),
      # so only a count above the ceiling fails; a lower count is reported as
      # debt paid down and the ceiling can be lowered in the same commit.
      drift="$(awk '
        FILENAME == ARGV[1] {
          if (NF >= 2 && $0 !~ /^[[:space:]]*#/) recorded[$1] = $2
          next
        }
        NF >= 2 { seen[$1] = $2 }
        END {
          for (c in seen) {
            limit = (c in recorded) ? recorded[c] : 0
            if (seen[c] > limit) printf "over %s %d %d\n", c, seen[c], limit
            else if (seen[c] < limit) printf "under %s %d %d\n", c, seen[c], limit
          }
          for (c in recorded) if (!(c in seen)) printf "under %s 0 %d\n", c, recorded[c]
        }' "$debt" <(printf '%s\n' "$observed"))"
      over="$(awk '$1 == "over" { print $2 " " $3 " > recorded " $4 }' <<< "$drift")"
      paid="$(awk '$1 == "under" { print $2 " " $3 " < recorded " $4 }' <<< "$drift")"
      if [[ -n "$over" ]]; then
        printf '%s\n' 'tidy debt exceeds skippy_api/tidy/debt.txt:' "$over" \
          'Pay the new findings, or raise the recorded ceiling in the same commit.' >&2
        exit 1
      fi
      if [[ -n "$paid" ]]; then
        printf '%s\n' 'tidy debt is below the recorded ceiling; lower skippy_api/tidy/debt.txt in the same commit:' "$paid" >&2
      fi
    fi
    bare=$(grep -rnE 'NOLINT(NEXTLINE)?\(' skippy_api/include skippy_api/src skippy_api/tools skippy_api/fuzz skippy-api-rs/skippy-sys/cpp --include='*.h' --include='*.cpp' | grep -v ': ' || true)
    if [[ -n "$bare" ]]; then
      printf '%s\n' 'bare NOLINT (a NOLINT carries a reason):' "$bare" >&2
      exit 1
    fi

skippy-api-asan:
    #!/usr/bin/env bash
    set -euo pipefail
    build_dir="${SKIPPY_API_ASAN_BUILD_DIR:-target/skippy-api-asan}"
    cxx="${SKIPPY_ASAN_CXX:-}"
    if [[ -z "$cxx" && -n "${SKIPPY_LLVM_PREFIX:-}" && -x "$SKIPPY_LLVM_PREFIX/bin/clang++" ]]; then
      cxx="$SKIPPY_LLVM_PREFIX/bin/clang++"
    fi
    if [[ -z "$cxx" && -x /opt/homebrew/opt/llvm/bin/clang++ ]]; then
      cxx=/opt/homebrew/opt/llvm/bin/clang++
    fi
    if [[ -z "$cxx" ]]; then cxx="$(command -v clang++ || command -v c++ || true)"; fi
    build_fuzzers=OFF
    if [[ -d skippy_api/fuzz/corpus && -n "$cxx" ]] && ! "$cxx" --version 2>/dev/null | grep -qi 'Apple clang'; then
      if "$cxx" --version 2>/dev/null | grep -qi 'clang'; then
        build_fuzzers=ON
      fi
    fi
    cmake_args=(
      -S skippy_api
      -B "$build_dir"
      -G Ninja
      -DCMAKE_BUILD_TYPE=Debug
      -DSKIPPY_BUILD_LLAMA=OFF
      -DSKIPPY_API_BUILD_TESTS=ON
      -DSKIPPY_API_BUILD_FUZZERS="$build_fuzzers"
      -DSKIPPY_LINK_COMPILE_COMMANDS=OFF
      -DSKIPPY_SANITIZERS="address;undefined"
      -DCMAKE_CXX_FLAGS="-D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_DEBUG -D_GLIBCXX_ASSERTIONS"
    )
    if [[ -n "$cxx" ]]; then
      cmake_args+=(-DCMAKE_CXX_COMPILER="$cxx")
    fi
    cmake "${cmake_args[@]}"
    cmake --build "$build_dir" --parallel
    ctest --test-dir "$build_dir" --output-on-failure --no-tests=error --stop-on-failure
    if [[ "$build_fuzzers" == "ON" ]]; then
      for target in fuzz_inventory fuzz_arena_slice fuzz_stage_plan_chain; do
        if [[ -x "$build_dir/$target" && -d "skippy_api/fuzz/corpus/$target" ]]; then
          echo "Replaying fuzz corpus: $target"
          "$build_dir/$target" -runs=0 "skippy_api/fuzz/corpus/$target"
        fi
      done
    fi

[positional-arguments]
skippy-api-verify embed_model="" rerank_model="":
    #!/usr/bin/env bash
    set -euo pipefail
    just skippy-api-format-check
    just skippy-tidy-plugin-build
    just skippy-llama-api-tidy
    build_dir="${SKIPPY_API_VERIFY_BUILD_DIR:-target/skippy-api-verify}"
    cmake -S skippy_api -B "$build_dir" -G Ninja \
      -DCMAKE_BUILD_TYPE=Debug \
      -DSKIPPY_BUILD_LLAMA=ON \
      -DSKIPPY_LLAMA_SOURCE_DIR="{{absolute_path(llama_dir)}}" \
      -DSKIPPY_API_BUILD_TESTS=ON \
      -DSKIPPY_API_BUILD_BENCHMARKS=ON \
      -DSKIPPY_API_BUILD_FFI_BENCHMARKS=ON \
      -DSKIPPY_API_BUILD_PLANNER_PROBE=ON \
      -DSKIPPY_LINK_COMPILE_COMMANDS=OFF
    cmake --build "$build_dir" --parallel
    ctest --test-dir "$build_dir" --output-on-failure --no-tests=error --stop-on-failure
    just skippy-api-asan
    cargo fmt -p skippy -p skippy-sys -- --check
    cargo clippy --locked -p skippy -p skippy-sys --all-targets -- -D warnings
    if [[ -n "{{embed_model}}" ]]; then export SKIPPY_TEST_MODEL="{{embed_model}}"; fi
    if [[ -n "{{rerank_model}}" ]]; then export SKIPPY_TEST_RERANKER="{{rerank_model}}"; fi
    cargo test --locked -p skippy -p skippy-sys

[positional-arguments]
skippy-llama-api-ffi-bench model="" *args:
    #!/usr/bin/env bash
    set -euo pipefail
    build_dir="${SKIPPY_FFI_BENCH_BUILD_DIR:-target/skippy-llama-api-ffi-bench}"
    cmake -S skippy_api -B "$build_dir" -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DSKIPPY_BUILD_LLAMA=ON \
      -DSKIPPY_LLAMA_SOURCE_DIR="{{absolute_path(llama_dir)}}" \
      -DSKIPPY_API_BUILD_TESTS=OFF \
      -DSKIPPY_API_BUILD_BENCHMARKS=ON \
      -DSKIPPY_API_BUILD_FFI_BENCHMARKS=ON \
      -DSKIPPY_LINK_COMPILE_COMMANDS=OFF
    cmake --build "$build_dir" --parallel
    model="${1:-}"
    if [[ $# -gt 0 ]]; then shift; fi
    if [[ -n "$model" ]]; then export SKIPPY_BENCH_MODEL="$model"; fi
    "$build_dir/skippy_api_ffi_benchmarks" --benchmark_enable_random_interleaving=true --benchmark_repetitions=9 "$@"

[positional-arguments]
skippy-ab case="" model="":
    #!/usr/bin/env bash
    set -euo pipefail
    manifest="skippy_api/benchmarks/cases.txt"
    if [[ -z "{{case}}" ]]; then
      grep -Ev '^[[:space:]]*(#|$)' "$manifest"
      exit 0
    fi
    row="$(awk -F'\t' -v c="{{case}}" '!/^[[:space:]]*#/ && NF >= 5 && $3 == c { print; exit }' "$manifest")"
    if [[ -z "$row" ]]; then
      printf '%s\n' "unknown benchmark case: {{case}}" >&2
      exit 1
    fi
    IFS=$'\t' read -r patch class name filter acceptance note <<< "$row"
    if [[ "$acceptance" == "pending" || "$acceptance" == "blocked-upstream" ]]; then
      printf 'case=%s acceptance=%s note=%s\n' "$name" "$acceptance" "${note:-}"
      exit 0
    fi
    if [[ -z "{{model}}" ]]; then
      printf '%s\n' "usage: just skippy-ab {{case}} <model.gguf>" >&2
      exit 1
    fi
    build_dir="${SKIPPY_FFI_BENCH_BUILD_DIR:-target/skippy-llama-api-ffi-bench}"
    cmake -S skippy_api -B "$build_dir" -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DSKIPPY_BUILD_LLAMA=ON \
      -DSKIPPY_LLAMA_SOURCE_DIR="{{absolute_path(llama_dir)}}" \
      -DSKIPPY_API_BUILD_TESTS=OFF \
      -DSKIPPY_API_BUILD_BENCHMARKS=ON \
      -DSKIPPY_API_BUILD_FFI_BENCHMARKS=ON \
      -DSKIPPY_LINK_COMPILE_COMMANDS=OFF
    cmake --build "$build_dir" --parallel
    out_json="$build_dir/ab-{{case}}.json"
    out_log="$build_dir/ab-{{case}}.log"
    rm -f "$out_json" "$out_log"
    "{{ automation_python }}" -c '
    import fcntl, os, subprocess, sys
    lock = open("/tmp/skippy-bench.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    env = dict(os.environ, SKIPPY_BENCH_MODEL=sys.argv[2])
    cmd = [sys.argv[1], f"--benchmark_filter={sys.argv[3]}", "--benchmark_repetitions=15", "--benchmark_enable_random_interleaving=true", "--benchmark_format=json", f"--benchmark_out={sys.argv[4]}"]
    with open(sys.argv[5], "w") as logf:
        rc = subprocess.call(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT)
    sys.exit(rc)
    ' "$build_dir/skippy_api_ffi_benchmarks" "{{model}}" "$filter" "$out_json" "$out_log"
    if [[ ! -s "$out_json" ]]; then
      cat "$out_log" >&2 || true
      printf '%s\n' "benchmark produced empty JSON output: $out_json" >&2
      exit 1
    fi
    jq -e '.benchmarks | length > 0' "$out_json" >/dev/null
    printf 'acceptance=%s json=%s log=%s\n' "$acceptance" "$out_json" "$out_log"

[positional-arguments]
skippy-llama-api-planner-probe model *args:
    #!/usr/bin/env bash
    set -euo pipefail
    build_dir="${SKIPPY_PLANNER_PROBE_BUILD_DIR:-target/skippy-llama-api-planner-probe}"
    cmake -S skippy_api -B "$build_dir" -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DSKIPPY_BUILD_LLAMA=ON \
      -DSKIPPY_LLAMA_SOURCE_DIR="{{absolute_path(llama_dir)}}" \
      -DSKIPPY_API_BUILD_TESTS=OFF \
      -DSKIPPY_API_BUILD_BENCHMARKS=OFF \
      -DSKIPPY_API_BUILD_PLANNER_PROBE=ON \
      -DSKIPPY_LINK_COMPILE_COMMANDS=OFF
    cmake --build "$build_dir" --parallel
    model="$1"
    shift
    "$build_dir/skippy_api_planner_probe" "$model" "$@"

[positional-arguments]
skippy-api-checkpoint message embed_model="" rerank_model="":
    #!/usr/bin/env bash
    set -euo pipefail
    if git diff --cached --quiet; then
      printf '%s\n' 'nothing staged to commit' >&2
      exit 1
    fi
    unstaged="$(git diff --name-only)"
    untracked="$(git ls-files --others --exclude-standard)"
    if [[ -n "$unstaged" || -n "$untracked" ]]; then
      printf '%s\n' 'refusing checkpoint with unstaged or untracked files:' >&2
      [[ -n "$unstaged" ]] && printf '%s\n' "$unstaged" >&2
      [[ -n "$untracked" ]] && printf '%s\n' "$untracked" >&2
      exit 1
    fi
    just skippy-api-verify "{{embed_model}}" "{{rerank_model}}"
    git commit -m "{{message}}"

llama-check: skippy-ffi-bindgen-check
    #!/usr/bin/env bash
    set -euo pipefail
    scripts/check-skippy-public-headers.sh
    backend=cpu
    if [[ "$(uname -s)" == Darwin ]]; then backend=metal; fi
    export LLAMA_STAGE_BACKEND="$backend"
    export LLAMA_STAGE_BUILD_TESTS=ON
    scripts/build-llama.sh --build-only
    build_dir="$(scripts/build-llama.sh --print-build-dir)"
    LLAMA_STAGE_BUILD_DIR="$build_dir" scripts/check-skippy-generated-family-patch.sh
    just automation-run automation native-generator contracts api-doc --check

ci-plan:
    @bash scripts/ci-plan.sh

process-supervision-test:
    @cargo test --locked -p skippy-subprocess

# Memory-tier and prefill-compute benchmark (tools/tierbench) for one backend.
[unix]
tierbench backend="" cuda_arch="" rocm_arch="":
    @scripts/build-tierbench.sh --backend "{{ backend }}" --cuda-arch "{{ cuda_arch }}" --rocm-arch "{{ rocm_arch }}"

# Fast CI-safe smoke checks for the L3/SLC cache-residency regression suite.
cache-residency-ci *args:
    @cargo test --locked -p skippy-scheduler --no-default-features --test cache_residency_regression -- {{ args }}

# Full hardware-scale L3/SLC cache-residency microbenchmarks (release build, serial execution).
[positional-arguments]
cache-residency-bench *args:
    @cargo test --release --locked -p skippy-scheduler --no-default-features --test cache_residency_regression -- --ignored --nocapture --test-threads=1 "$@"

# Full hardware-scale cache-residency microbenchmarks wrapped in OS PMU counters (xctrace on macOS, perf stat on Linux).
[unix]
[positional-arguments]
cache-residency-bench-counters *args:
    #!/usr/bin/env bash
    set -euo pipefail
    bin="$(cargo test --release --locked -p skippy-scheduler --no-default-features --test cache_residency_regression --no-run --message-format=json \
      | "{{ automation_python }}" -c 'import json, sys; exes = [m.get("executable") for line in sys.stdin for m in [json.loads(line)] if m.get("reason") == "compiler-artifact" and m.get("target", {}).get("name") == "cache_residency_regression" and m.get("executable")]; print(exes[-1] if exes else "")')"
    if [[ -z "$bin" || ! -x "$bin" ]]; then
      printf '%s\n' 'failed to locate cache_residency_regression test binary' >&2
      exit 1
    fi
    if [[ "$(uname -s)" == Darwin ]] && command -v xctrace >/dev/null 2>&1; then
      trace_out="${SKIPPY_BENCH_TRACE_OUT:-${CARGO_TARGET_DIR:-target}/cache-residency-counters.trace}"
      rm -rf "$trace_out"
      xctrace record --template 'CPU Counters' --output "$trace_out" --launch -- "$bin" --ignored --nocapture --test-threads=1 "$@"
      printf 'xctrace saved to %s\n' "$trace_out"
    elif command -v perf >/dev/null 2>&1; then
      perf stat -e LLC-loads,LLC-load-misses,instructions,cycles -- "$bin" --ignored --nocapture --test-threads=1 "$@"
    else
      printf '%s\n' 'no OS PMU wrapper (xctrace/perf) available; running directly' >&2
      "$bin" --ignored --nocapture --test-threads=1 "$@"
    fi

# Linux diagnostic: retain all MiMo2 graph assertions and report peak memory.
native-contract-build: llama-prepare
    @LLAMA_STAGE_BACKEND=cpu LLAMA_STAGE_LINK_MODE=static LLAMA_STAGE_BUILD_TESTS=ON scripts/build-llama.sh --build-only

native-mimo2-contract:
    #!/usr/bin/env bash
    set -euo pipefail
    export LLAMA_STAGE_BACKEND=cpu LLAMA_STAGE_LINK_MODE=static LLAMA_STAGE_BUILD_TESTS=ON
    build_dir="$(scripts/build-llama.sh --print-build-dir)"
    ctest --test-dir "$build_dir" -R '^skippy_generate_contract_mimo2$' --output-on-failure --no-tests=error
    /usr/bin/time -v ctest --test-dir "$build_dir" -R '^skippy_graph_contract_mimo2$' --output-on-failure --no-tests=error

ci-image-build:
    @docker buildx build --load --platform linux/amd64 --file ci/Dockerfile --tag skippy-ci-cpu:build --build-arg SKIPPY_CI_IMAGE_ID --build-arg SOURCE_REVISION .

ci-image-smoke:
    @docker run --rm --platform linux/amd64 --network none --read-only --tmpfs /github/home:uid=1001,gid=1001 --env HOME=/github/home skippy-ci-cpu:build bash -euc 'test -z "${CARGO_HOME:-}"; python3 --version; jq --version; rustc --version; cargo clippy --version; rustfmt --version; just --version; sccache --version; gcc --version; g++ --version; make --version; mold --version; clang++ --version; cmake --version; ninja --version; ssh -V; command -v ssh-keygen; test -r /usr/lib/llvm-22/lib/cmake/llvm/LLVMConfig.cmake; test -r /usr/lib/llvm-22/lib/cmake/clang/ClangConfig.cmake; test -s /etc/skippy-ci-image-id; test "$(id -u)" = 1001'

ci-image-export:
    @mkdir -p target/ci-image
    @docker image save --output target/ci-image/skippy-ci-cpu.tar skippy-ci-cpu:build

ci-gpu-image-build backend toolkit_base toolkit_version arch="amd64":
    @docker buildx build --load --platform "linux/{{ arch }}" --file ci/Dockerfile.gpu --tag skippy-ci-{{ backend }}:build --build-arg TOOLKIT_BASE="{{ toolkit_base }}" --build-arg BACKEND="{{ backend }}" --build-arg TOOLKIT_VERSION="{{ toolkit_version }}" --build-arg SKIPPY_CI_IMAGE_ID --build-arg SOURCE_REVISION .

ci-gpu-image-smoke backend arch="amd64":
    #!/usr/bin/env bash
    set -euo pipefail
    docker run --rm --platform "linux/{{ arch }}" --network none --read-only "skippy-ci-{{ backend }}:build" bash -euc '
      test "$(dpkg --print-architecture)" = "{{ arch }}"
      python3 --version
      jq --version
      rustc --version
      cargo clippy --version
      rustfmt --version
      just --version
      sccache --version
      /usr/bin/clang --version
      /usr/bin/clang++ --version
      cmake --version
      ninja --version
      llvm-config --version
      test -r /usr/lib/llvm-18/lib/cmake/llvm/LLVMConfig.cmake
      test -r /usr/lib/llvm-18/lib/cmake/clang/ClangConfig.cmake
      test -s /etc/skippy-ci-image-id
      test "$(id -u)" = 1001
      test "$SKIPPY_CI_BACKEND" = "{{ backend }}"
      case "$SKIPPY_CI_BACKEND" in
        cuda13)
          test -s /usr/local/cuda/EULA.txt
          /usr/local/cuda-13.1/bin/nvcc --version | grep -F "release 13.1,"
          test -e /usr/local/cuda-13.1/lib64/libcudart.so
          ;;
        cuda12)
          test -s /usr/local/cuda/EULA.txt
          /usr/local/cuda-12.9/bin/nvcc --version | grep -F "release 12.9,"
          test -e /usr/local/cuda-12.9/lib64/libcudart.so
          ;;
        rocm) hipcc --version ;;
        *) exit 2 ;;
      esac
    '

ci-gpu-image-export backend:
    #!/usr/bin/env bash
    set -euo pipefail
    mkdir -p target/ci-image
    archive="target/ci-image/skippy-ci-{{ backend }}.tar.gz"
    temporary_archive="$archive.tmp"
    trap 'rm -f "$temporary_archive"' EXIT
    docker image save skippy-ci-{{ backend }}:build | gzip -1 > "$temporary_archive"
    mv "$temporary_archive" "$archive"
    docker image inspect --format '{{"{{.Id}}"}}' skippy-ci-{{ backend }}:build > target/ci-image/skippy-ci-{{ backend }}.id

[positional-arguments]
ci-host host:
    @"{{ automation_python }}" scripts/ci-product.py host "$@"

[positional-arguments]
ci-runtime runtime:
    @"{{ automation_python }}" scripts/ci-product.py runtime "$@"

[positional-arguments]
ci-package runtime host_dir runtime_dir:
    @"{{ automation_python }}" scripts/ci-product.py package "$@"

[positional-arguments]
ci-smoke runtime product_dir:
    @"{{ automation_python }}" scripts/ci-product.py smoke "$@"

ci-model-fetch:
    @bash scripts/ci-model-fetch.sh

[positional-arguments]
ci-artifact-smoke runtime product_dir:
    @"{{ automation_python }}" scripts/ci-product.py artifact-smoke "$@"

ci: lint test llama-check

[positional-arguments]
release version canary="false":
    @bash scripts/release-dispatch.sh "$@"

[positional-arguments]
release-version tag:
    @"{{ automation_python }}" scripts/ci-release.py bump "$@"

[positional-arguments]
release-crates *args:
    @"{{ automation_python }}" scripts/ci-crates.py "$@"

[positional-arguments]
release-candidate *args:
    @"{{ automation_python }}" scripts/ci-release-candidate.py "$@"

[positional-arguments]
check-release tag:
    @"{{ automation_python }}" scripts/ci-release.py validate "$@"

[positional-arguments]
release-prepare tag input_dir:
    @"{{ automation_python }}" scripts/ci-release.py prepare "$@"

[positional-arguments]
release-prepare-candidate tag input_dir:
    @"{{ automation_python }}" scripts/ci-release.py prepare-candidate "$@"

[positional-arguments]
release-verify directory="dist/release":
    @"{{ automation_python }}" scripts/ci-release.py verify "$@"

[positional-arguments]
release-select tag index:
    @"{{ automation_python }}" scripts/ci-release.py select "$@"

[positional-arguments]
release-upload-plan directory remote:
    @"{{ automation_python }}" scripts/ci-release.py upload-plan "$@"

# The stable tag GitHub-generated release notes (and the regrouping job's
# commit range) compare against.
release-notes-base tag:
    #!/usr/bin/env bash
    set -euo pipefail
    git tag --list 'v*' | {{ automation_python }} scripts/release-notes-base.py "{{ tag }}"

inference-admit:
    @"{{ automation_python }}" scripts/inference-plan.py admit

[positional-arguments]
inference-matrix profile source *options:
    @"{{ automation_python }}" scripts/inference-plan.py matrix "$@"

[positional-arguments]
inference-publish-nightly evidence:
    @"{{ automation_python }}" scripts/inference-publish-nightly.py "$@"
