#!/usr/bin/env bash
# Per-op GPU profile of the same build under two environments, for decode (tg32) and a 2-row
# verify: shows which kernels and fusions an off switch changes. OPDIFF_ENV_A / OPDIFF_ENV_B are
# space-separated NAME=value lists (default: none vs GGML_METAL_SITU_BATCH_OFF=1). Also times
# tg128 and the 2-row verify per arm, alternating, OPDIFF_ROUNDS times. Written for bash 3.2.
set +e
set -uo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
OUT="${JIANYANG_ARTIFACT_DIR:-$REPO/target/inkling-opdiff}"; mkdir -p "$OUT"
MODELS="${INKLING_MODEL_DIR:-/Users/Shared/inkling-hillclimb/models}"
M="$MODELS/Inkling-2-Mini-${INKLING_QUANT:-UD-Q4_K_M}.gguf"
A="${OPDIFF_ENV_A:-OPDIFF_ARM=A}"; B="${OPDIFF_ENV_B:-GGML_METAL_SITU_BATCH_OFF=1}"
INKLING_MODEL_DIR="$MODELS" bash "$HERE/stage_model.sh" || exit 1
L="$REPO/.deps/llama.cpp"; W="$REPO/target/inkling-opdiff"; mkdir -p "$REPO/target"; rm -rf "$W"; cp -R "$L" "$W"; rm -rf "$W"/build*
python3 "$HERE/../instr/instr.py" "$W" "$HERE/../instr/gi_hdr.m" "$HERE/../instr/gi_prof.m" >/dev/null || exit 1
cmake -S "$W" -B "$W/build" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF >"$OUT/cmake.log" 2>&1 || exit 1
cmake --build "$W/build" --target llama-bench -j 8 >"$OUT/build.log" 2>&1 || { grep error "$OUT/build.log" | head; exit 1; }
LB="$W/build/bin/llama-bench"
for arm in A B; do
  e="$A"; [[ $arm == B ]] && e="$B"
  env $e GI_OP_PROFILE=1 "$LB" -m "$M" -ngl 999 -fa 1 -p 0 -n 32 -r 1 2>&1 | grep -E '^GI_PROF' > "$OUT/opprof_tg_$arm.txt"
  env $e GI_OP_PROFILE=1 "$LB" -m "$M" -ngl 999 -fa 1 -p 2 -n 0 -d 1024 -r 2 2>&1 | grep -E '^GI_PROF' > "$OUT/opprof_v2_$arm.txt"
done
python3 - "$OUT" <<'PY'
import re, sys, os
d = sys.argv[1]
def load(p):
    rows = {}
    for l in open(p):
        m = re.match(r"GI_PROF\s+([\d.]+)us/graph\s+[\d.]+% n/graph=\s*([\d.]+)\s+(.*)", l)
        if m: rows[m.group(3)] = (float(m.group(1)), float(m.group(2)))
    return rows
for kind in ("tg", "v2"):
    a, b = load(f"{d}/opprof_{kind}_A.txt"), load(f"{d}/opprof_{kind}_B.txt")
    keys = set(a) | set(b)
    diff = sorted(keys, key=lambda k: -abs(a.get(k, (0, 0))[0] - b.get(k, (0, 0))[0]))
    for k in diff[:25]:
        ua, na = a.get(k, (0, 0)); ub, nb = b.get(k, (0, 0))
        if na != nb or abs(ua - ub) > 20:
            print(f"INKLING_OPDIFF {kind} A_us={ua:.1f} A_n={na:g} B_us={ub:.1f} B_n={nb:g} {k}")
PY
for r in $(seq 1 "${OPDIFF_ROUNDS:-3}"); do
  for arm in A B; do
    e="$A"; [[ $arm == B ]] && e="$B"
    tg=$(env $e "$LB" -m "$M" -ngl 999 -fa 1 -p 0 -n 128 -r 3 -o csv 2>/dev/null | tail -n 1 | awk -F, '{gsub(/"/,""); print $(NF-1)}')
    v2=$(env $e "$LB" -m "$M" -ngl 999 -fa 1 -p 2 -n 0 -d 1024 -r 3 -o csv 2>/dev/null | tail -n 1 | awk -F, '{gsub(/"/,""); print $(NF-1)}')
    echo "INKLING_OPDIFF_TIME round=$r arm=$arm env=[$e] tg128_tok_s=$tg verify2_tok_s=$v2"
  done
done
