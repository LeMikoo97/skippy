#!/usr/bin/env bash
# Skippy serve decode over named arms on four configs: short prompts and a ~4.7K-token system+tools
# prompt, each at default sampling (no temperature sent) and greedy. INKLING_ARMS is ';'-separated
# "name|strategy|ENV=value ENV=value" (strategy off or dflash, DFlash2 Q8_0 draft, up to 7 drafts);
# the variables are set for that arm's server. Arms are interleaved by round on one machine and
# even rounds run them in reverse. Each DFlash server writes its step trace (SKIPPY_DFLASH_TRACE),
# which spec_trace.py turns into the step mix. Serve settings follow a desktop app: 64K context,
# two lanes, q8_0 KV, batch 2048. Uses target/release/skippy when the job built it. Bash 3.2.
set +e
set -uo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SR="${SKIPPY_REPO:-$(cd "$HERE/../../.." && pwd)}"
OUT="${JIANYANG_ARTIFACT_DIR:-$SR/target/inkling-spec-arms}"; mkdir -p "$OUT"
MODELS="${INKLING_MODEL_DIR:-/Users/Shared/inkling-hillclimb/models}"
M="$MODELS/Inkling-2-Mini-${INKLING_QUANT:-UD-Q4_K_M}.gguf"; D="$MODELS/Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf"
SKIPPY="${SKIPPY_BIN:-$SR/target/release/skippy}"; [[ -x "$SKIPPY" ]] || SKIPPY="$SR/target/debug/skippy"
BUNDLE="${SKIPPY_BUNDLE:-$SR/target/debug/native-runtimes}"
PORT="${INKLING_PORT:-19417}"; BASE="http://127.0.0.1:$PORT"; MODEL_ID=inkling-2-mini
ROUNDS="${INKLING_ROUNDS:-2}"; MAXTOK="${INKLING_MAXTOK:-400}"
CONFIGS="${INKLING_CONFIGS:-short:default short:greedy long:default long:greedy}"
ARMS="${INKLING_ARMS:-plain|off|;policy|dflash|SKIPPY_DFLASH_CHOOSER=0;chooser|dflash|}"
log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
log "skippy $(git -C "$SR" rev-parse --short HEAD 2>/dev/null) binary $SKIPPY"
[[ -n "${INKLING_SKIP_STAGE:-}" ]] || INKLING_MODEL_DIR="$MODELS" bash "$HERE/stage_model.sh" || exit 1
[[ -x "$SKIPPY" ]] || { log "no skippy binary at $SKIPPY"; exit 1; }
SP=""
start() { local tag="$1" envs="$2"; shift 2; local i ready=0
  # shellcheck disable=SC2086
  env SKIPPY_DFLASH_TRACE="$OUT/$tag.trace" $envs "$SKIPPY" --runtime-bundle "$BUNDLE" serve --model-path "$M" --model-id "$MODEL_ID" \
    --ctx-size 65536 --n-gpu-layers 999 --bind-addr "127.0.0.1:$PORT" --generation-concurrency 2 \
    --kv-cache-type-k q8_0 --kv-cache-type-v q8_0 --batch-size 2048 --microbatch-size 2048 --startup-timeout-secs 1500 "$@" \
    >"$OUT/srv_$tag.out" 2>"$OUT/srv_$tag.err" &
  SP=$!; for i in $(seq 1 1800); do curl -sf -m 5 "$BASE/v1/models" >/dev/null 2>&1 && { ready=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1; done
  [[ "$ready" == 1 ]] || { log "server $tag not ready"; tail -n 20 "$OUT/srv_$tag.out" "$OUT/srv_$tag.err" | cut -c1-250; SP=""; return 1; }
}
stop() { [[ -n "$SP" ]] || return 0; kill -INT $SP 2>/dev/null; local i; for i in $(seq 1 90); do kill -0 $SP 2>/dev/null || break; sleep 1; done; kill -KILL $SP 2>/dev/null; wait $SP 2>/dev/null; SP=""; }
trap stop EXIT
arm() { local name="$1" strategy="$2" envs="$3" r="$4" tag="${1}_r$4" cfg
  if [[ "$strategy" == dflash ]]; then start "$tag" "$envs" --speculative-strategy dflash --draft-model-path "$D" --dflash-max-tokens 7 || return 1
  else start "$tag" "$envs" --speculative-strategy disabled || return 1; fi
  grep -h "parked decode graphs\|compute buffer size" "$OUT/srv_$tag.out" "$OUT/srv_$tag.err" 2>/dev/null | sed "s/^/INKLING_SPEC_MEM $tag /" | cut -c1-240
  python3 "$HERE/spec_bench.py" "$BASE" "$MODEL_ID" /dev/null short greedy 24 warm >/dev/null
  # the long prompt's first request pays its prefill; the others reuse the prefix
  for cfg in $CONFIGS; do
    python3 "$HERE/spec_bench.py" "$BASE" "$MODEL_ID" "$OUT/$tag.jsonl" "${cfg%%:*}" "${cfg##*:}" "$MAXTOK" "$tag" | tee -a "$OUT/spec_arms.txt"
  done
  stop
  [[ -s "$OUT/$tag.trace" ]] && python3 "$HERE/spec_trace.py" "$OUT/$tag.trace" "$OUT/$tag.jsonl" "$tag" | tee -a "$OUT/spec_arms.txt"
  gzip -f "$OUT/$tag.trace" 2>/dev/null
}
for r in $(seq 1 "$ROUNDS"); do
  while IFS='|' read -r name strategy envs; do
    [[ -n "$name" ]] && arm "$name" "$strategy" "$envs" "$r" </dev/null
  done < <(printf '%s\n' "$ARMS" | tr ';' '\n' | if (( r % 2 )); then cat; else tail -r; fi)
done
python3 - "$OUT/spec_arms.txt" "$OUT" <<'PY'
import glob, json, os, sys
rows = [json.loads(l.split(" ", 1)[1]) for l in open(sys.argv[1]) if l.startswith("SPEC_BENCH_SUMMARY ")]
texts = {}
for path in glob.glob(os.path.join(sys.argv[2], "*.jsonl")):
    for l in open(path):
        r = json.loads(l)
        texts[(r["tag"], r["case"], r["mode"], r["i"])] = r.get("text")
keys = []
for r in rows:
    k = (r["tag"].rsplit("_r", 1)[0], r["case"], r["mode"])
    if k not in keys: keys.append(k)
first = keys[0][0] if keys else None
for arm, case, mode in keys:
    rs = [r for r in rows if r["tag"].rsplit("_r", 1)[0] == arm and r["case"] == case and r["mode"] == mode]
    out = {"arm": arm, "case": case, "mode": mode, "rounds": [r["decode_tps"] for r in rs],
           "tokens": sum(r["tokens"] for r in rs), "requests": sum(r["requests"] for r in rs), "failed": sum(r["failed"] for r in rs),
           "prompt_tokens": rs[0]["prompt_tokens"][:1]}
    if mode == "greedy" and case == "long":
        # the long prompt is the same text for every arm: greedy completions can be compared with the first arm's
        same = total = 0
        for (tag, c, m, i), text in texts.items():
            if tag.rsplit("_r", 1)[0] == arm and c == case and m == mode:
                ref = texts.get((first + "_r" + tag.rsplit("_r", 1)[1], c, m, i))
                if ref is not None: total += 1; same += ref == text
        out["greedy_texts_matching_first_arm"] = f"{same}/{total}"
    print("INKLING_SPEC_ARM " + json.dumps(out))
PY
log done
