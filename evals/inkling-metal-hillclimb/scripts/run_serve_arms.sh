#!/usr/bin/env bash
# Skippy serve decode over named arms, each on the coding and the prose prompts, interleaved by
# round on one machine. INKLING_ARMS is ';'-separated "name|strategy|ENV=value ENV=value", where
# strategy is off or dflash (maternion Q8_0 draft) and the variables are set for that arm's server.
# Even rounds run the arms in reverse, so a machine that slows as it warms does not favour an arm.
# Default arms: off, DFlash with block lengths chosen before drafting and rollback slots stored on
# one-row decodes, and DFlash as built. INKLING_ROUNDS rounds (default 2). Prints
# INKLING_ARM_SUMMARY per arm and prompt set with decode tok/s, acceptance and drafted/accepted
# tokens per generated token, and how many completions match the off arm's text. Bash 3.2.
set +e
set -uo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SR="${SKIPPY_REPO:-$(cd "$HERE/../../.." && pwd)}"
OUT="${JIANYANG_ARTIFACT_DIR:-$SR/target/inkling-serve-arms}"; mkdir -p "$OUT"
MODELS="${INKLING_MODEL_DIR:-/Users/Shared/inkling-hillclimb/models}"
M="$MODELS/Inkling-2-Mini-${INKLING_QUANT:-UD-Q4_K_M}.gguf"; D="$MODELS/Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf"
SKIPPY="$SR/target/debug/skippy"; BUNDLE="$SR/target/debug/native-runtimes"
PORT=19417; BASE="http://127.0.0.1:$PORT"; MODEL_ID=inkling-2-mini
EXTRA='{"chat_template_kwargs":{"reasoning_effort":"low"}}'
ROUNDS="${INKLING_ROUNDS:-2}"
ARMS="${INKLING_ARMS:-off|off|;block|dflash|SKIPPY_DFLASH_ADAPTIVE=block LLAMA_RS_SINGLE_ROW_STORE=0;rows|dflash|}"
log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
log "skippy $(git -C "$SR" rev-parse --short HEAD) $(git -C "$SR" log -1 --format=%s | cut -c1-70)"
INKLING_MODEL_DIR="$MODELS" bash "$HERE/stage_model.sh" || exit 1
[[ -x "$SKIPPY" ]] || { log "no skippy binary at $SKIPPY"; exit 1; }
SP=""
start() { local tag="$1" envs="$2"; shift 2; local i ready=0
  # shellcheck disable=SC2086
  env $envs "$SKIPPY" --runtime-bundle "$BUNDLE" serve --model-path "$M" --model-id "$MODEL_ID" --ctx-size 16384 --n-gpu-layers 999 \
    --bind-addr "127.0.0.1:$PORT" --generation-concurrency 1 --startup-timeout-secs 1500 "$@" >"$OUT/srv_$tag.out" 2>"$OUT/srv_$tag.err" &
  SP=$!; for i in $(seq 1 1800); do curl -sf -m 5 "$BASE/v1/models" >/dev/null 2>&1 && { ready=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1; done
  [[ "$ready" == 1 ]] || { log "server $tag not ready"; tail -n 20 "$OUT/srv_$tag.out" "$OUT/srv_$tag.err" | cut -c1-250; SP=""; return 1; }
}
stop() { [[ -n "$SP" ]] || return 0; kill -INT $SP 2>/dev/null; local i; for i in $(seq 1 90); do kill -0 $SP 2>/dev/null || break; sleep 1; done; kill -KILL $SP 2>/dev/null; wait $SP 2>/dev/null; SP=""; }
trap stop EXIT
arm() { local name="$1" strategy="$2" envs="$3" r="$4" set
  if [[ "$strategy" == dflash ]]; then start "${name}_r$r" "$envs" --speculative-strategy dflash --draft-model-path "$D" || return 1
  else start "${name}_r$r" "$envs" --speculative-strategy disabled || return 1; fi
  for set in code prose; do
    CODE_BENCH_SET="$set" python3 "$HERE/code_bench.py" "$BASE" "$MODEL_ID" "${name}.${set}.r$r" "$OUT/texts" "$EXTRA" \
      | tee -a "$OUT/serve_arms.txt" | grep SUMMARY | sed "s/^/INKLING_SERVE_ARM /"
  done
  stop
}
for r in $(seq 1 "$ROUNDS"); do
  while IFS='|' read -r name strategy envs; do
    [[ -n "$name" ]] && arm "$name" "$strategy" "$envs" "$r" </dev/null
  done < <(printf '%s\n' "$ARMS" | tr ';' '\n' | if (( r % 2 )); then cat; else tail -r; fi)
done
python3 - "$OUT/serve_arms.txt" "$OUT/texts" <<'PY'
import json, pathlib, statistics, sys
rows = [json.loads(l.split(" ", 1)[1]) for l in open(sys.argv[1]) if l.startswith("INKLING_CODE_SUMMARY ")]
texts = pathlib.Path(sys.argv[2])
keys = []
for r in rows:
    arm, prompts, _ = r["tag"].split(".")
    if (arm, prompts) not in keys: keys.append((arm, prompts))
for arm, prompts in keys:
    rs = [r for r in rows if r["tag"].startswith(f"{arm}.{prompts}.")]
    tps = [r["decode_tps"] for r in rs if r["decode_tps"]]
    tok = sum(r["tokens"] for r in rs); dn = sum(r["draft_n"] or 0 for r in rs); da = sum(r["draft_accepted"] or 0 for r in rs)
    same = total = 0
    # where a text leaves the off arm's: a late split is batch-shape rounding, an early one is a bug
    first = []
    for f in texts.glob(f"{arm}.{prompts}.r*-*.txt"):
        ref = texts / f.name.replace(f"{arm}.", "off.", 1)
        if not ref.exists(): continue
        a, b = f.read_text(), ref.read_text()
        total += 1; same += a == b
        if a != b:
            n = min(len(a), len(b))
            first.append(next((i for i in range(n) if a[i] != b[i]), n))
    print("INKLING_ARM_SUMMARY " + json.dumps({"arm": arm, "prompts": prompts, "rounds": len(rs), "decode_tps": tps,
          "decode_tps_median": round(statistics.median(tps), 2) if tps else None,
          "acceptance": round(da / dn, 3) if dn else None,
          "drafted_per_token": round(dn / tok, 3) if tok else None, "accepted_per_token": round(da / tok, 3) if tok else None,
          "texts_matching_off": f"{same}/{total}",
          "first_diff_char_min": min(first) if first else None,
          "first_diff_char_median": int(statistics.median(first)) if first else None}))
PY
tar -czf "$OUT/texts.tgz" -C "$OUT" texts 2>/dev/null
log done
