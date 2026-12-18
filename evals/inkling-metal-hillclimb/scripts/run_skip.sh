#!/usr/bin/env bash
# Upper bounds for removing classes of Inkling 2 Mini decode work: llama-bench with Metal skipping
# the named ops at encode time (GI_SKIP_OP=op1,op2, matched on ggml_op_name, so unary ops are
# UNARY). Outputs are garbage; only the timing means anything, as the most that fusing or removing
# those ops could ever save in wall-clock time. The per-op profiler times each op alone and
# overstates small ops, so rank fusion targets by this instead. Written for bash 3.2.
set +e
set -uo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
OUT="${JIANYANG_ARTIFACT_DIR:-$REPO/target/inkling-hillclimb}"; mkdir -p "$OUT"
MODELS="${INKLING_MODEL_DIR:-/Users/Shared/inkling-hillclimb/models}"
M="$MODELS/Inkling-2-Mini-${INKLING_QUANT:-UD-Q4_K_M}.gguf"
log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
INKLING_MODEL_DIR="$MODELS" bash "$HERE/stage_model.sh" || exit 1
L="$REPO/.deps/llama.cpp"; W="$REPO/target/inkling-skip"; mkdir -p "$REPO/target"; rm -rf "$W"; cp -R "$L" "$W"; rm -rf "$W"/build*
python3 "$HERE/../instr/skip.py" "$W" || exit 1
cmake -S "$W" -B "$W/build" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF >"$OUT/cmake-skip.log" 2>&1 || exit 1
cmake --build "$W/build" --target llama-bench -j 8 >"$OUT/build-skip.log" 2>&1 || { grep error "$OUT/build-skip.log" | head; exit 1; }
# avg_ts: tokens/s for tg; for "-p 2 -n 0" the prompt tokens/s of a 2-row batch, i.e. a 2-row verify;
# "-p 2048 -n 0" is a raw prefill (four 512-token ubatches)
lb() { env GI_SKIP_OP="$2" "$W/build/bin/llama-bench" -m "$M" -ngl 999 -fa 1 $1 -r 3 -o csv 2>>"$OUT/skip.err" | tail -n 1 | awk -F, '{gsub(/"/,""); print $(NF-1)}'; }
UNARY="UNARY,SCALE,SOFT_MAX"
STATE="GET_ROWS,CPY,CONCAT,SET_ROWS,CONT"
ELEM="MUL,ADD,SUB,RMS_NORM,L2_NORM,SQR,SUM_ROWS,CLAMP"
CONV="SSM_CONV,SSM_CONV_UPDATE"
ATTN="FLASH_ATTN_EXT,ROPE"
SMALL="$UNARY,$STATE,$ELEM,$CONV"
for cfg in "-p 0 -n 128" "-p 2 -n 0 -d 1024" "-p 2048 -n 0"; do
  for arm in "" "$UNARY" "$STATE" "$ELEM" "$CONV" "$ATTN" "$SMALL" "MUL_MAT_ID" "MUL_MAT" "$SMALL,$ATTN" "$SMALL,$ATTN,MUL_MAT" "$SMALL,$ATTN,MUL_MAT,MUL_MAT_ID"; do
    echo "INKLING_SKIP cfg=[$cfg] skip=[${arm:-none}] ts=$(lb "$cfg" "$arm")"
  done
done
log done
