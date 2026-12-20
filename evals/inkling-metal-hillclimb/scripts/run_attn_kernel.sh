#!/usr/bin/env bash
# Few-row flash attention at depth under several kernel configurations of one build, on a
# full-size sliding-window cache. ATTN_ARMS is a ';'-separated list of NAME:ENV=VAL[ ENV=VAL...]
# (the instrumented build reads GI_FA_VEC_Q, GI_FA_VEC_NE and GI_FA_VEC_MAX_ROWS; the few-row
# kernel has GGML_METAL_FA_MROW_DISABLE and GGML_METAL_FA_MROW). Per arm: the per-op GPU time of
# FLASH_ATTN_EXT for ATTN_ROWS-row batches at ATTN_DEPTHS, keyed by the cells the kernel walks
# and the layer kind (swa=1: sliding-window) (INKLING_ATTN_KPROF), then the wall time of those
# batches, arms alternating for ATTN_ROUNDS rounds (INKLING_ATTN_KTIME). Written for bash 3.2.
set +e
set -uo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
OUT="${JIANYANG_ARTIFACT_DIR:-$REPO/target/inkling-attn-kernel}"; mkdir -p "$OUT"
MODELS="${INKLING_MODEL_DIR:-/Users/Shared/inkling-hillclimb/models}"
M="$MODELS/Inkling-2-Mini-${INKLING_QUANT:-UD-Q4_K_M}.gguf"
ARMS="${ATTN_ARMS:-base:GI_ARM=base;q4:GI_FA_VEC_Q=4;q1:GI_FA_VEC_Q=1;batched:GI_FA_VEC_MAX_ROWS=2}"
KV="${ATTN_KV:-q8_0}"; ROWS="${ATTN_ROWS:-2 4 8}"; DEPTHS="${ATTN_DEPTHS:-4096 16384}"; TDEPTHS="${ATTN_TIME_DEPTHS:-1024 4096 16384}"
ROUNDS="${ATTN_ROUNDS:-2}"
INKLING_MODEL_DIR="$MODELS" bash "$HERE/stage_model.sh" || exit 1
L="$REPO/.deps/llama.cpp"; W="$REPO/target/inkling-attn-kernel"; mkdir -p "$REPO/target"; rm -rf "$W"; cp -R "$L" "$W"; rm -rf "$W"/build*
python3 "$HERE/../instr/instr.py" "$W" "$HERE/../instr/gi_hdr.m" "$HERE/../instr/gi_prof.m" >/dev/null || exit 1
cmake -S "$W" -B "$W/build" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF >"$OUT/cmake.log" 2>&1 || exit 1
cmake --build "$W/build" --target llama-bench -j 8 >"$OUT/build.log" 2>&1 || { grep error "$OUT/build.log" | head; exit 1; }
LB="$W/build/bin/llama-bench"
commas() { echo "$1" | tr ' ' ','; }
names=(); envs=()
while IFS= read -r arm; do [[ -n "$arm" ]] && { names+=("${arm%%:*}"); envs+=("${arm#*:}"); }; done < <(printf '%s\n' "$ARMS" | tr ';' '\n')

if [[ "${ATTN_PROFILE:-1}" == 1 ]]; then
  for i in "${!names[@]}"; do
    for d in $DEPTHS; do
      for rows in $ROWS; do
        env ${envs[$i]} GI_SWA_FULL=1 GI_OP_PROFILE=1 GI_OP_PROFILE_RAW=FLASH_ATTN_EXT "$LB" -m "$M" -ngl 999 -fa 1 -ctk "$KV" -ctv "$KV" -p "$rows" -n 0 -d "$d" -r 3 2>&1 \
          | grep -E '^GI_PROF_RAW ' | grep -E "src0=\[[0-9]+,$rows," \
          | sed -E "s/^GI_PROF_RAW calls=([0-9]+) total_ms=[0-9.]+ us_per_call=([0-9.]+).* kv=([0-9]+) [^ ]+ bins=([0-9]+) swa=([0-9]+).*/INKLING_ATTN_KPROF arm=${names[$i]} kv=$KV depth=$d rows=$rows cells=\3 bins=\4 swa=\5 calls=\1 us_per_call=\2/"
      done
    done
  done
fi

if [[ "${ATTN_TIME:-1}" == 1 ]]; then
  for r in $(seq 1 "$ROUNDS"); do
    for i in "${!names[@]}"; do
      env ${envs[$i]} GI_SWA_FULL=1 "$LB" -m "$M" -ngl 999 -fa 1 -ctk "$KV" -ctv "$KV" -p "$(commas "$ROWS")" -n 0 -d "$(commas "$TDEPTHS")" -r 5 -o csv 2>>"$OUT/time.err" | python3 -c '
import csv, sys
rnd, arm = sys.argv[1:3]
for r in csv.DictReader(sys.stdin):
    k = int(r["n_prompt"]); ts = float(r["avg_ts"]); d = r["n_depth"]
    print(f"INKLING_ATTN_KTIME round={rnd} arm={arm} rows={k} depth={d} ms_per_step={1000.0 * k / ts:.2f}")
' "$r" "${names[$i]}"
    done
  done
fi
echo "INKLING_ATTN_KERNEL done"
