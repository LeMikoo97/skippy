#!/usr/bin/env bash
# Per-kernel timing of Inkling 2 Mini's dense matmul shapes at 1-16 rows on this Mac:
# test-backend-ops perf with the shapes injected by instr/mmperf.py. Shows whether a 2-16 row
# verify batch picks a kernel that reads the weights at the same bandwidth as one row.
# Written for bash 3.2.
set +e
set -uo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
OUT="${JIANYANG_ARTIFACT_DIR:-$REPO/target/inkling-hillclimb}"; mkdir -p "$OUT"
log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
L="$REPO/.deps/llama.cpp"; W="$REPO/target/inkling-mmperf"; mkdir -p "$REPO/target"; rm -rf "$W"; cp -R "$L" "$W"; rm -rf "$W"/build*
python3 "$HERE/../instr/mmperf.py" "$W" || exit 1
cmake -S "$W" -B "$W/build" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TESTS=ON >"$OUT/cmake-mmperf.log" 2>&1 || exit 1
cmake --build "$W/build" --target test-backend-ops -j 8 >"$OUT/build-mmperf.log" 2>&1 || { grep error "$OUT/build-mmperf.log" | head; exit 1; }
# MMPERF_ARMS: environments separated by '|', each a space-separated NAME=value list; the arms
# alternate per round.
ARMS="${MMPERF_ARMS:-MMPERF_ARM=base}"
for r in $(seq 1 "${MMPERF_ROUNDS:-2}"); do
  i=0
  while IFS= read -r e; do
    [[ -z "$e" ]] && continue
    env $e "$W/build/bin/test-backend-ops" perf -o MUL_MAT -b MTL0 -p 'k=(2304|3072|64|4608),' 2>&1 \
      | grep -E 'MUL_MAT\(type_a=(q8_0|f32|bf16),type_b=f32,m=(3072|2304|1024|201024|64|4608|128|24),n=(1|2|3|4|8|12|16),k=(2304|3072|64|4608),bs=\[1,1\],nr=\[1,1\]' \
      | sed -E 's/\x1b\[[0-9;]*m//g; s/ +/ /g' | sed "s/^/INKLING_MMPERF round=$r arm=$i env=[$e] /"
    i=$((i + 1))
  done <<< "$(printf '%s' "$ARMS" | tr '|' '\n')"
done
log done
