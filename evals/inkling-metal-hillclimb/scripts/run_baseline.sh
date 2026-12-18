#!/usr/bin/env bash
# Inkling 2 Mini decode baseline on an M5 Pro lab Mac. The job's build step ran `just build
# backend="metal"`. Phases: stage, llama-bench tg128 at depth 0/4K/16K from the prepared llama.cpp
# (instrumented, env-gated), per-op GPU profile of a short decode, then Skippy serve with speculation
# off vs DFlash2 (maternion Q8_0 draft) on 8 greedy coding prompts, interleaved. Written for bash 3.2.
set +e
set -uo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
OUT="${JIANYANG_ARTIFACT_DIR:-$REPO/target/inkling-hillclimb}"; mkdir -p "$OUT"
MODELS="${INKLING_MODEL_DIR:-/Users/Shared/inkling-hillclimb/models}"
M="$MODELS/Inkling-2-Mini-${INKLING_QUANT:-UD-Q4_K_M}.gguf"; D="$MODELS/Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf"
SKIPPY="$REPO/target/debug/skippy"; BUNDLE="$REPO/target/debug/native-runtimes"
PORT=19417; BASE="http://127.0.0.1:$PORT"; MODEL_ID=inkling-2-mini
EXTRA='{"chat_template_kwargs":{"reasoning_effort":"low"}}'
[[ -z "${INKLING_EXTRA_BODY:-}" ]] || EXTRA="$INKLING_EXTRA_BODY"
DMAX="${INKLING_DFLASH_MAX:-7}"; ROUNDS="${INKLING_ROUNDS:-2}"
log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
INKLING_MODEL_DIR="$MODELS" bash "$HERE/stage_model.sh" || exit 1

# llama.cpp layer: instrumented copy of the prepared tree (env-gated; default path unchanged)
L="$REPO/.deps/llama.cpp"; W="$REPO/target/inkling-bench"; mkdir -p "$REPO/target"; rm -rf "$W"; cp -R "$L" "$W"; rm -rf "$W"/build*
python3 "$HERE/../instr/instr.py" "$W" "$HERE/../instr/gi_hdr.m" "$HERE/../instr/gi_prof.m" >/dev/null || exit 1
cmake -S "$W" -B "$W/build" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF >"$OUT/cmake.log" 2>&1 || exit 1
cmake --build "$W/build" --target llama-bench -j 8 >"$OUT/build.log" 2>&1 || { grep error "$OUT/build.log" | head; exit 1; }
LB="$W/build/bin/llama-bench"
for d in 0 4096 16384; do
  "$LB" -m "$M" -ngl 999 -fa 1 -p 0 -n 128 -d "$d" -r 3 -o csv 2>>"$OUT/llama-bench-tg.err" | tail -n 1 | awk -F, -v d="$d" '{gsub(/"/,""); print "INKLING_TG depth=" d " tok_s=" $(NF-1)}'
done
# Raw prefill: one uncached prompt of N tokens at llama-bench's default batch 2048 / ubatch 512
# (INKLING_UBATCH overrides the ubatch).
# (INKLING_UBATCHES overrides the ubatches; batch is 2048, so a 2048 ubatch is one pass per 2048).
UB="${INKLING_UBATCH:-512}"
for ub in ${INKLING_UBATCHES:-512 2048}; do
  for p in 512 2048 8192; do
    [[ $p -lt $ub ]] && continue
    "$LB" -m "$M" -ngl 999 -fa 1 -p "$p" -n 0 -b 2048 -ub "$ub" -r 3 -o csv 2>>"$OUT/llama-bench-pp.err" | tail -n 1 | awk -F, -v p="$p" -v ub="$ub" '{gsub(/"/,""); print "INKLING_PP n=" p " ubatch=" ub " tok_s=" $(NF-1) " sd=" $NF}'
  done
done
# Same-binary A/B: INKLING_AB_ENV="NAME=value ...;NAME=value ..." reruns tg128, a 2-row verify and pp2048
# once per ';'-separated arm with those variables set, alternating with the default build twice.
if [[ -n "${INKLING_AB_ENV:-}" ]]; then
  ab_arms=()
  while IFS= read -r arm; do [[ -n "$arm" ]] && ab_arms+=("$arm"); done < <(printf '%s\n' "$INKLING_AB_ENV" | tr ';' '\n')
  for r in 1 2; do
    for arm in "DEFAULT=1" "${ab_arms[@]}"; do
      tg=$(env $arm "$LB" -m "$M" -ngl 999 -fa 1 -p 0 -n 128 -r 3 -o csv 2>>"$OUT/llama-bench-tg.err" | tail -n 1 | awk -F, '{gsub(/"/,""); print $(NF-1)}')
      v2=$(env $arm "$LB" -m "$M" -ngl 999 -fa 1 -p 2 -n 0 -d 1024 -r 3 -o csv 2>>"$OUT/llama-bench-tg.err" | tail -n 1 | awk -F, '{gsub(/"/,""); print $(NF-1)}')
      pp=$(env $arm "$LB" -m "$M" -ngl 999 -fa 1 -p 2048 -n 0 -ub "$UB" -r 3 -o csv 2>>"$OUT/llama-bench-pp.err" | tail -n 1 | awk -F, '{gsub(/"/,""); print $(NF-1)}')
      pq=$(env $arm "$LB" -m "$M" -ngl 999 -fa 1 -p 2048 -n 0 -ub 2048 -r 3 -o csv 2>>"$OUT/llama-bench-pp.err" | tail -n 1 | awk -F, '{gsub(/"/,""); print $(NF-1)}')
      echo "INKLING_TG_AB round=$r env=[$arm] tg128_tok_s=$tg verify2_tok_s=$v2 pp2048_tok_s=$pp pp2048_ub2048_tok_s=$pq"
    done
  done
fi
# Verify-cost curve: one batch of k rows at 1K depth is what a k-row speculation verify costs.
"$LB" -m "$M" -ngl 999 -fa 1 -p 1,2,3,4,6,8 -n 0 -d 1024 -r 3 -o csv 2>"$OUT/llama-bench-verify.err" | python3 -c '
import csv, sys
for r in csv.DictReader(sys.stdin):
    k = int(r["n_prompt"]); ts = float(r["avg_ts"])
    print(f"INKLING_VERIFY rows={k} ms={1000.0 * k / ts:.2f} tok_s={ts:.2f}")
    if k == 8: print(f"INKLING_PP8 depth=1024 tok_s={ts:.6f}")
' || { echo "INKLING_VERIFY failed"; tail -n 5 "$OUT/llama-bench-verify.err"; }
GI_GPU_IDLE=1 "$LB" -m "$M" -ngl 999 -fa 1 -p 0 -n 128 -r 2 2>&1 | grep -o 'GI_GPU_IDLE total.*' | sed 's/^/INKLING_IDLE tg128 /'
GI_OP_PROFILE=1 "$LB" -m "$M" -ngl 999 -fa 1 -p 0 -n 32 -r 1 2>&1 | grep -E "^GI_PROF" > "$OUT/opprof.txt"
sed 's/^/INKLING_OPPROF /' "$OUT/opprof.txt" | head -n 45

# Skippy serve: off vs DFlash2
SP=""
start() { local tag="$1"; shift; local i ready=0
  "$SKIPPY" --runtime-bundle "$BUNDLE" serve --model-path "$M" --model-id "$MODEL_ID" --ctx-size 16384 --n-gpu-layers 999 \
    --bind-addr "127.0.0.1:$PORT" --generation-concurrency 1 --startup-timeout-secs 1500 "$@" >"$OUT/srv_$tag.out" 2>"$OUT/srv_$tag.err" &
  SP=$!; for i in $(seq 1 1800); do curl -sf -m 5 "$BASE/v1/models" >/dev/null 2>&1 && { ready=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1; done
  [[ "$ready" == 1 ]] || { log "server $tag not ready"; tail -n 20 "$OUT/srv_$tag.out" "$OUT/srv_$tag.err" | cut -c1-250; SP=""; return 1; }
}
stop() { [[ -n "$SP" ]] || return 0; kill -INT $SP 2>/dev/null; local i; for i in $(seq 1 90); do kill -0 $SP 2>/dev/null || break; sleep 1; done; kill -KILL $SP 2>/dev/null; wait $SP 2>/dev/null; SP=""; }
trap stop EXIT
arm() { local tag="$1"; shift; start "$tag" "$@" && { python3 "$HERE/code_bench.py" "$BASE" "$MODEL_ID" "$tag" "$OUT/texts" "$EXTRA" | grep SUMMARY; stop; }; }
for r in $(seq 1 "$ROUNDS"); do
  arm "off_r$r" --speculative-strategy disabled
  arm "dflash_r$r" --speculative-strategy dflash --draft-model-path "$D" --dflash-max-tokens "$DMAX"
done
# Where greedy outputs first differ: late drift is batch-shape rounding, an early split is a bug.
# off_r1 vs off_r2 checks that plain decoding is itself deterministic.
python3 - "$OUT/texts" <<'PY'
import glob, os, sys
d = sys.argv[1]
def first_diff(a, b):
    n = min(len(a), len(b))
    return next((i for i in range(n) if a[i] != b[i]), None if len(a) == len(b) else n)
for other, label in (("off_r2", "OFF_REPEAT"), ("dflash_r1", "SPEC")):
    same = 0; diffs = []
    for f in sorted(glob.glob(os.path.join(d, "off_r1-*.txt"))):
        g = f.replace("off_r1-", other + "-")
        if not os.path.exists(g):
            continue
        a, b = open(f, errors="replace").read(), open(g, errors="replace").read()
        i = first_diff(a, b)
        if i is None:
            same += 1
            continue
        diffs.append(i)
        name = os.path.basename(f)[len("off_r1-"):-4]
        print(f"INKLING_{label}_DIFF prompt={name} first_char={i} len_off={len(a)} len_other={len(b)} off={a[max(0, i-30):i+30]!r} other={b[max(0, i-30):i+30]!r}")
    print(f"INKLING_{label}_GATE identical={same} differ={len(diffs)} first_char_min={min(diffs) if diffs else '-'}")
PY
tar -czf "$OUT/texts.tgz" -C "$OUT" texts 2>/dev/null
log done
