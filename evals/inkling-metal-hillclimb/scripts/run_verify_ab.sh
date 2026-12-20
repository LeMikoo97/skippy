#!/usr/bin/env bash
# Dense mat-mul cost of an N-row verify batch under two environments. Per arm, the per-op GPU
# profile of MUL_MAT (keyed by weight type and shape) for 1/2/4/8/16-row batches at depth 1024,
# then tg128 and the 2/4/8/16-row verify rates, alternating arms VERIFY_ROUNDS times.
# VERIFY_ENV_A / VERIFY_ENV_B are space-separated NAME=value lists. Written for bash 3.2.
set +e
set -uo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
OUT="${JIANYANG_ARTIFACT_DIR:-$REPO/target/inkling-verify-ab}"; mkdir -p "$OUT"
MODELS="${INKLING_MODEL_DIR:-/Users/Shared/inkling-hillclimb/models}"
M="$MODELS/Inkling-2-Mini-${INKLING_QUANT:-UD-Q4_K_M}.gguf"
A="${VERIFY_ENV_A:-VERIFY_ARM=A}"; B="${VERIFY_ENV_B:-}"
ROWS="${VERIFY_ROWS:-2 4 8 16}"
INKLING_MODEL_DIR="$MODELS" bash "$HERE/stage_model.sh" || exit 1
L="$REPO/.deps/llama.cpp"; W="$REPO/target/inkling-verify-ab"; mkdir -p "$REPO/target"; rm -rf "$W"; cp -R "$L" "$W"; rm -rf "$W"/build*
python3 "$HERE/../instr/instr.py" "$W" "$HERE/../instr/gi_hdr.m" "$HERE/../instr/gi_prof.m" >/dev/null || exit 1
cmake -S "$W" -B "$W/build" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF >"$OUT/cmake.log" 2>&1 || exit 1
cmake --build "$W/build" --target llama-bench -j 8 >"$OUT/build.log" 2>&1 || { grep error "$OUT/build.log" | head; exit 1; }
LB="$W/build/bin/llama-bench"
for arm in A B; do
  e="$A"; [[ $arm == B ]] && e="$B"
  [[ -z "$e" ]] && continue
  for n in 1 $ROWS; do
    env $e GI_OP_PROFILE=1 "$LB" -m "$M" -ngl 999 -fa 1 -p "$n" -n 0 -d 1024 -r 2 2>&1 | grep -E '^GI_PROF' > "$OUT/opprof_v${n}_$arm.txt"
    grep -E 'total_gpu_ms' "$OUT/opprof_v${n}_$arm.txt" | sed "s/^/INKLING_VERIFY_PROF arm=$arm rows=$n /"
    grep -E ' MUL_MAT ' "$OUT/opprof_v${n}_$arm.txt" | sed -E 's/ +/ /g' | sed "s/^/INKLING_VERIFY_PROF arm=$arm rows=$n /"
  done
done
ts() { env $1 "$LB" -m "$M" -ngl 999 -fa 1 $2 -r 3 -o csv 2>/dev/null | tail -n 1 | awk -F, '{gsub(/"/,""); print $(NF-1)}'; }
for r in $(seq 1 "${VERIFY_ROUNDS:-4}"); do
  for arm in A B; do
    e="$A"; [[ $arm == B ]] && e="$B"
    [[ -z "$e" ]] && continue
    line="INKLING_VERIFY_TIME round=$r arm=$arm env=[$e] tg128_tok_s=$(ts "$e" "-p 0 -n 128")"
    for n in $ROWS; do line="$line verify${n}_tok_s=$(ts "$e" "-p $n -n 0 -d 1024")"; done
    echo "$line"
  done
done
