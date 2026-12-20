#!/usr/bin/env bash
# Verify-batch cost by row count. Per-op GPU profile of one k-row batch (k in ROWPROF_ROWS) at
# each depth in ROWPROF_DEPTHS, per arm, then the wall-time verify curve, arms alternating,
# ROWPROF_ROUNDS times. ROWPROF_ENV_A / ROWPROF_ENV_B are space-separated NAME=value lists;
# with no B only arm A runs. Written for bash 3.2.
set +e
set -uo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
OUT="${JIANYANG_ARTIFACT_DIR:-$REPO/target/inkling-rowprof}"; mkdir -p "$OUT"
MODELS="${INKLING_MODEL_DIR:-/Users/Shared/inkling-hillclimb/models}"
M="$MODELS/Inkling-2-Mini-${INKLING_QUANT:-UD-Q4_K_M}.gguf"
A="${ROWPROF_ENV_A:-ROWPROF_ARM=A}"; B="${ROWPROF_ENV_B:-}"
ROWS="${ROWPROF_ROWS:-1 2 3 4 6 8}"; DEPTHS="${ROWPROF_DEPTHS:-1024 4096}"
ARMS="A"; [[ -n "$B" ]] && ARMS="A B"
INKLING_MODEL_DIR="$MODELS" bash "$HERE/stage_model.sh" || exit 1
L="$REPO/.deps/llama.cpp"; W="$REPO/target/inkling-rowprof-src"; mkdir -p "$REPO/target"; rm -rf "$W"; cp -R "$L" "$W"; rm -rf "$W"/build*
python3 "$HERE/../instr/instr.py" "$W" "$HERE/../instr/gi_hdr.m" "$HERE/../instr/gi_prof.m" >/dev/null || exit 1
cmake -S "$W" -B "$W/build" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF >"$OUT/cmake.log" 2>&1 || exit 1
cmake --build "$W/build" --target llama-bench -j 8 >"$OUT/build.log" 2>&1 || { grep error "$OUT/build.log" | head; exit 1; }
LB="$W/build/bin/llama-bench"
if [[ "${ROWPROF_PROFILE:-1}" == 1 ]]; then
  for arm in $ARMS; do
    e="$A"; [[ $arm == B ]] && e="$B"
    for d in $DEPTHS; do for k in $ROWS; do
      env $e GI_OP_PROFILE=1 GI_PROF_ROWS="$k" GI_PROF_SKIP=1 GI_PROF_TOP=400 "$LB" -m "$M" -ngl 999 -fa 1 -p "$k" -n 0 -d "$d" -r "${ROWPROF_PROF_REPS:-4}" 2>&1 | grep -E '^GI_PROF' > "$OUT/opprof_${arm}_d${d}_r${k}.txt"
    done; done
  done
  python3 "$HERE/rowprof_table.py" "$OUT" "$ARMS" "$DEPTHS" "$ROWS"
fi
for r in $(seq 1 "${ROWPROF_ROUNDS:-3}"); do
  for arm in $ARMS; do
    e="$A"; [[ $arm == B ]] && e="$B"
    for d in $DEPTHS; do
      env $e "$LB" -m "$M" -ngl 999 -fa 1 -p "$(echo $ROWS | tr ' ' ',')" -n 0 -d "$d" -r 3 -o csv 2>>"$OUT/llama-bench-verify.err" | python3 -c '
import csv, sys
for r in csv.DictReader(sys.stdin):
    k = int(r["n_prompt"]); ts = float(r["avg_ts"])
    print(f"INKLING_VERIFY round={sys.argv[1]} arm={sys.argv[2]} depth={sys.argv[3]} rows={k} ms={1000.0 * k / ts:.2f}")
' "$r" "$arm" "$d"
    done
  done
done
