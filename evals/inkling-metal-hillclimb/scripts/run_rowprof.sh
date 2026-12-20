#!/usr/bin/env bash
# Verify-batch cost by row count. Per-op GPU profile of one k-row batch (k in ROWPROF_ROWS) at
# each depth in ROWPROF_DEPTHS, per arm, then the wall-time verify curve, arms alternating,
# ROWPROF_ROUNDS times, then greedy text per arm on five prompts fed in ROWPROF_GREEDY_UBATCH-row
# batches (default 9 and 4), compared against arm A. Arms are ROWPROF_ENV_A .. ROWPROF_ENV_L, each a space-separated
# NAME=value list; unset arms are skipped. GI_BENCH_RS_SEQ=n in an arm gives the context n rollback
# slots, as a speculative verify has. Written for bash 3.2.
set +e
set -uo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
OUT="${JIANYANG_ARTIFACT_DIR:-$REPO/target/inkling-rowprof}"; mkdir -p "$OUT"
MODELS="${INKLING_MODEL_DIR:-/Users/Shared/inkling-hillclimb/models}"
M="$MODELS/Inkling-2-Mini-${INKLING_QUANT:-UD-Q4_K_M}.gguf"
ROWS="${ROWPROF_ROWS:-1 2 3 4 6 8}"; DEPTHS="${ROWPROF_DEPTHS:-1024 4096}"
ARMS=""
for a in A B C D E F G H I J K L; do v="ROWPROF_ENV_$a"; [[ -n "${!v:-}" || $a == A ]] && ARMS="$ARMS $a"; done
arm_env() { local v="ROWPROF_ENV_$1"; echo "${!v:-ROWPROF_ARM=$1}"; }
INKLING_MODEL_DIR="$MODELS" bash "$HERE/stage_model.sh" || exit 1
L="$REPO/.deps/llama.cpp"; W="$REPO/target/inkling-rowprof-src"; mkdir -p "$REPO/target"; rm -rf "$W"; cp -R "$L" "$W"; rm -rf "$W"/build "$W"/build-*
# an experiment on top of the prepared tree: GI_LLAMA_DIFF_B64 is a gzip'd, base64'd git diff of llama.cpp
if [[ -n "${GI_LLAMA_DIFF_B64:-}" ]]; then
  printf '%s' "$GI_LLAMA_DIFF_B64" | base64 -d | gunzip > "$OUT/experiment.diff" && git -C "$W" apply "$OUT/experiment.diff" || { echo "experiment diff does not apply"; exit 1; }
fi
python3 "$HERE/../instr/instr.py" "$W" "$HERE/../instr/gi_hdr.m" "$HERE/../instr/gi_prof.m" >/dev/null || exit 1
cmake -S "$W" -B "$W/build" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF >"$OUT/cmake.log" 2>&1 || exit 1
cmake --build "$W/build" --target llama-bench llama-completion -j 8 >"$OUT/build.log" 2>&1 || { grep error "$OUT/build.log" | head; exit 1; }
LB="$W/build/bin/llama-bench"; LC="$W/build/bin/llama-completion"
for arm in $ARMS; do echo "ROWPROF_ARM $arm env=[$(arm_env $arm)]"; done
# ROWPROF_MOE=1: the MoE expert matmuls alone (moe/moe_bench.cpp) on recorded routes, arms alternating, ROWPROF_MOE_ROUNDS rounds
if [[ "${ROWPROF_MOE:-0}" == 1 ]]; then
  MB="$W/build/bin/moe-bench"
  c++ -std=c++17 -O2 -I"$W/ggml/include" "$HERE/../moe/moe_bench.cpp" -L"$W/build/bin" -lggml -lggml-base -Wl,-rpath,"$W/build/bin" -o "$MB" > "$OUT/moe-bench-build.log" 2>&1 || { cat "$OUT/moe-bench-build.log"; exit 1; }
  r=0
  while [[ $r -lt "${ROWPROF_MOE_ROUNDS:-3}" ]]; do
    r=$((r + 1))
    # ROWPROF_MOE_ARMS (the MOE_BENCH_ARMS of moe_bench.cpp, no spaces): arms interleaved graph by graph in one process
    MARMS="$ARMS"; [[ -n "${ROWPROF_MOE_ARMS:-}" ]] && MARMS=X
    for arm in $MARMS; do
      if [[ $arm == X ]]; then e="MOE_BENCH_ARMS=$ROWPROF_MOE_ARMS"; else e="$(arm_env $arm)"; fi
      for rt in ${ROWPROF_MOE_ROUTES:-real-k3 real-k4 real-k6 real-k8 bench-k8}; do
        env $e "$MB" "$HERE/../data/moe-routes-$rt.txt.gz" ${ROWPROF_MOE_ARGS:-} 2>>"$OUT/moe-bench.err" | sed "s/^MOE_BENCH /MOE_BENCH round=$r parm=$arm routes=$rt /"
      done
    done
  done
  [[ "${ROWPROF_MOE_ONLY:-0}" == 1 ]] && exit 0
fi
PARMS="${ROWPROF_PROFILE_ARMS:-$ARMS}" # the arms that get a profile
if [[ "${ROWPROF_PROFILE:-1}" == 1 ]]; then
  for arm in $PARMS; do
    e="$(arm_env $arm)"
    for d in $DEPTHS; do for k in $ROWS; do
      env $e GI_OP_PROFILE=1 GI_PROF_ROWS="$k" GI_PROF_SKIP=1 GI_PROF_TOP=400 "$LB" -m "$M" -ngl 999 -fa 1 -p "$k" -n 0 -d "$d" -r "${ROWPROF_PROF_REPS:-4}" 2>&1 | grep -E '^GI_PROF' > "$OUT/opprof_${arm}_d${d}_r${k}.txt"
    done; done
  done
  python3 "$HERE/rowprof_table.py" "$OUT" "$PARMS" "$DEPTHS" "$ROWS"
fi
r=0
while [[ $r -lt "${ROWPROF_ROUNDS:-3}" ]]; do
  r=$((r + 1))
  for arm in $ARMS; do
    e="$(arm_env $arm)"
    for d in $DEPTHS; do
      env $e "$LB" -m "$M" -ngl 999 -fa 1 -p "$(echo $ROWS | tr ' ' ',')" -n 0 -d "$d" -r 3 -o csv 2>>"$OUT/llama-bench-verify.err" | python3 -c '
import csv, sys
for r in csv.DictReader(sys.stdin):
    k = int(r["n_prompt"]); ts = float(r["avg_ts"])
    print(f"INKLING_VERIFY round={sys.argv[1]} arm={sys.argv[2]} depth={sys.argv[3]} rows={k} ms={1000.0 * k / ts:.2f}")
' "$r" "$arm" "$d"
    done
    if [[ "${ROWPROF_TG:-0}" == 1 ]]; then
      tg=$(env $e "$LB" -m "$M" -ngl 999 -fa 1 -p 0 -n 128 -r 3 -o csv 2>/dev/null | tail -n 1 | awk -F, '{gsub(/"/,""); print $(NF-1)}')
      echo "INKLING_TG round=$r arm=$arm tg128_tok_s=$tg"
    fi
  done
done
# greedy text per arm: a difference from arm A that starts early is a bug, a late one is rounding
if [[ "${ROWPROF_GREEDY:-1}" == 1 && "$ARMS" != " A" ]]; then
  G="$OUT/greedy"; mkdir -p "$G"
  printf '%s' 'Write a Python function that merges overlapping intervals in a list of [start, end] pairs, with a docstring and two usage examples.' > "$G/p0.txt"
  printf '%s' 'Explain in three short paragraphs how a refrigerator moves heat from its inside to the room.' > "$G/p1.txt"
  printf '%s' 'Write a Rust function that returns the n-th Fibonacci number without recursion, then a test module for it.' > "$G/p2.txt"
  printf '%s' 'List the main causes of the fall of the Western Roman Empire and say which one historians weigh most.' > "$G/p3.txt"
  printf '%s' 'Write a SQL query that returns the three customers with the highest total order value in 2024, given tables customers(id, name) and orders(id, customer_id, total, created_at). Explain each clause.' > "$G/p4.txt"
  for ub in ${ROWPROF_GREEDY_UBATCH:-9 4}; do
    for arm in $ARMS; do
      e="$(arm_env $arm)"
      # a ubatch holds the rows a rollback can undo and one more: cap the arm's slots for this ubatch
      rs=$(printf '%s\n' $e | sed -n 's/^GI_BENCH_RS_SEQ=//p' | tail -n 1)
      [[ -n "$rs" && "$rs" -gt $((ub - 2)) ]] && e="$e GI_BENCH_RS_SEQ=$((ub - 2))"
      for i in 0 1 2 3 4; do
        env $e "$LC" -m "$M" -ngl 999 -fa on -c 4096 -f "$G/p$i.txt" -n 128 --temp 0 --seed 1 -no-cnv --no-display-prompt -b "$ub" -ub "$ub" > "$G/ub$ub-$arm-p$i.out" 2> "$G/ub$ub-$arm-p$i.err"
      done
    done
  done
  python3 - "$G" "$ARMS" "${ROWPROF_GREEDY_UBATCH:-9 4}" <<'PY'
import sys, os
g, arms, ubs = sys.argv[1], sys.argv[2].split(), sys.argv[3].split()
for arm in arms[1:]:
    same = 0; diffs = []
    for ub in ubs:
        for i in range(5):
            a = open(f"{g}/ub{ub}-A-p{i}.out", errors="replace").read(); b = open(f"{g}/ub{ub}-{arm}-p{i}.out", errors="replace").read()
            if not a or not b:
                print(f"INKLING_ROWS_GREEDY arm={arm} ubatch={ub} prompt=p{i} EMPTY len_a={len(a)} len_b={len(b)}"); diffs.append(0); continue
            if a == b: same += 1; continue
            n = min(len(a), len(b)); k = next((j for j in range(n) if a[j] != b[j]), n)
            diffs.append(k)
            print(f"INKLING_ROWS_GREEDY arm={arm} ubatch={ub} prompt=p{i} first_char={k} len_a={len(a)} len_b={len(b)} a={a[max(0, k-40):k+40]!r} b={b[max(0, k-40):k+40]!r}")
    print(f"INKLING_ROWS_GREEDY_GATE arm={arm} identical={same} differ={len(diffs)} first_char_min={min(diffs) if diffs else '-'}")
PY
  tar -czf "$OUT/greedy.tgz" -C "$OUT" greedy 2>/dev/null
fi
