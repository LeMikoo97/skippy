#!/usr/bin/env bash
# Skippy serve decode, speculation off vs DFlash2 (maternion Q8_0 draft), on any Skippy checkout:
# SKIPPY_REPO points at a tree where `just build backend="metal"` has run (default: this repo).
# INKLING_ROUNDS interleaved rounds (default 3); INKLING_DFLASH_MAX sets --dflash-max-tokens
# (default: the server's own choice). INKLING_SERVE_EXTRA adds serve arguments to both arms, e.g.
# "--kv-cache-disk 16GiB" (a --kv-cache-disk-dir under the job's work area is added and emptied).
# Prints INKLING_SERVE_AB per arm and round and a summary
# with decode tok/s, acceptance, and drafted/accepted tokens per generated token. Bash 3.2.
set +e
set -uo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SR="${SKIPPY_REPO:-$(cd "$HERE/../../.." && pwd)}"
OUT="${JIANYANG_ARTIFACT_DIR:-$SR/target/inkling-serve-ab}"; mkdir -p "$OUT"
MODELS="${INKLING_MODEL_DIR:-/Users/Shared/inkling-hillclimb/models}"
M="$MODELS/Inkling-2-Mini-${INKLING_QUANT:-UD-Q4_K_M}.gguf"; D="$MODELS/Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf"
SKIPPY="$SR/target/debug/skippy"; BUNDLE="$SR/target/debug/native-runtimes"
PORT=19417; BASE="http://127.0.0.1:$PORT"; MODEL_ID=inkling-2-mini
EXTRA='{"chat_template_kwargs":{"reasoning_effort":"low"}}'
ROUNDS="${INKLING_ROUNDS:-3}"
DFLAGS=""; [[ -n "${INKLING_DFLASH_MAX:-}" ]] && DFLAGS="--dflash-max-tokens $INKLING_DFLASH_MAX"
log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
log "skippy $(git -C "$SR" rev-parse --short HEAD) $(git -C "$SR" log -1 --format=%s | cut -c1-70)"
INKLING_MODEL_DIR="$MODELS" bash "$HERE/stage_model.sh" || exit 1
[[ -x "$SKIPPY" ]] || { log "no skippy binary at $SKIPPY"; exit 1; }
SERVE_EXTRA="${INKLING_SERVE_EXTRA:-}"
if [[ "$SERVE_EXTRA" == *--kv-cache-disk* && "$SERVE_EXTRA" != *--kv-cache-disk-dir* ]]; then
  KVD="${TMPDIR:-/tmp}/inkling-kv-disk-$$"; rm -rf "$KVD"; mkdir -p "$KVD"; SERVE_EXTRA="$SERVE_EXTRA --kv-cache-disk-dir $KVD"
fi
log "serve extra: ${SERVE_EXTRA:-none}"
SP=""
start() { local tag="$1"; shift; local i ready=0
  "$SKIPPY" --runtime-bundle "$BUNDLE" serve --model-path "$M" --model-id "$MODEL_ID" --ctx-size 16384 --n-gpu-layers 999 \
    --bind-addr "127.0.0.1:$PORT" --generation-concurrency 1 --startup-timeout-secs 1500 $SERVE_EXTRA "$@" >"$OUT/srv_$tag.out" 2>"$OUT/srv_$tag.err" &
  SP=$!; for i in $(seq 1 1800); do curl -sf -m 5 "$BASE/v1/models" >/dev/null 2>&1 && { ready=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1; done
  [[ "$ready" == 1 ]] || { log "server $tag not ready"; tail -n 20 "$OUT/srv_$tag.out" "$OUT/srv_$tag.err" | cut -c1-250; SP=""; return 1; }
}
stop() { [[ -n "$SP" ]] || return 0; kill -INT $SP 2>/dev/null; local i; for i in $(seq 1 90); do kill -0 $SP 2>/dev/null || break; sleep 1; done; kill -KILL $SP 2>/dev/null; wait $SP 2>/dev/null; SP=""; }
trap stop EXIT
arm() { local tag="$1"; shift; start "$tag" "$@" && { python3 "$HERE/code_bench.py" "$BASE" "$MODEL_ID" "$tag" "$OUT/texts" "$EXTRA" | tee -a "$OUT/serve_ab.txt" | grep SUMMARY | sed "s/^/INKLING_SERVE_AB /"; stop; }; }
for r in $(seq 1 "$ROUNDS"); do
  arm "off_r$r" --speculative-strategy disabled
  # shellcheck disable=SC2086
  arm "dflash_r$r" --speculative-strategy dflash --draft-model-path "$D" $DFLAGS
done
python3 - "$OUT/serve_ab.txt" <<'PY'
import json, statistics, sys
rows = [json.loads(l.split(" ", 1)[1]) for l in open(sys.argv[1]) if l.startswith("INKLING_CODE_SUMMARY ")]
for arm in ("off", "dflash"):
    rs = [r for r in rows if r["tag"].startswith(arm + "_")]
    if not rs: continue
    tps = [r["decode_tps"] for r in rs if r["decode_tps"]]
    tok = sum(r["tokens"] for r in rs); dn = sum(r["draft_n"] or 0 for r in rs); da = sum(r["draft_accepted"] or 0 for r in rs)
    print("INKLING_SERVE_SUMMARY " + json.dumps({"arm": arm, "rounds": len(rs), "decode_tps": tps,
          "decode_tps_median": round(statistics.median(tps), 2) if tps else None,
          "acceptance": round(da / dn, 3) if dn else None,
          "drafted_per_token": round(dn / tok, 3) if tok else None, "accepted_per_token": round(da / tok, 3) if tok else None}))
PY
grep -hiE 'dflash|draft|verify|block' "$OUT"/srv_dflash_r1.err "$OUT"/srv_dflash_r1.out 2>/dev/null | head -n 40 > "$OUT/dflash_log_excerpt.txt"
tar -czf "$OUT/texts.tgz" -C "$OUT" texts 2>/dev/null
log done
