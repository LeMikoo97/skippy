#!/usr/bin/env bash
# Attention cost against context depth, with a full-size sliding-window cache (what a server
# keeps so that it can roll back), for the same build under two environments: ATTN_ENV_A
# (default: none) and ATTN_ENV_B (default: GGML_METAL_FA_MROW_DISABLE=1, the few-row flash
# attention kernel off). Phases:
#   1. per-op GPU profile of FLASH_ATTN_EXT for a 1-row decode and an 8-row verify at each
#      depth, keyed by the K/V cells the kernel walks and the layer kind (INKLING_ATTN_PROF)
#   2. tg128 and the verify batches at each depth per arm, alternating (INKLING_ATTN_TIME)
#   3. greedy text of five prompts per arm, three of them 1.5K-6K tokens (INKLING_ATTN_GREEDY);
#      ATTN_GREEDY_UBATCH feeds the prompts in ubatches of that many rows
# ATTN_VERIFY_ROWS (default 8) and ATTN_PROFILE_ROWS (default "1 8") set the batch sizes.
# ATTN_KV sets the KV cache types (default "q8_0 f16"); the first one is timed. Written for bash 3.2.
set +e
set -uo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
OUT="${JIANYANG_ARTIFACT_DIR:-$REPO/target/inkling-attn-depth}"; mkdir -p "$OUT"
MODELS="${INKLING_MODEL_DIR:-/Users/Shared/inkling-hillclimb/models}"
M="$MODELS/Inkling-2-Mini-${INKLING_QUANT:-UD-Q4_K_M}.gguf"
A="${ATTN_ENV_A:-ATTN_ARM=A}"; B="${ATTN_ENV_B:-GGML_METAL_FA_MROW_DISABLE=1}"
KVS="${ATTN_KV:-q8_0 f16}"; KV1="${KVS%% *}"
DEPTHS="${ATTN_DEPTHS:-0 4096 16384}"; VDEPTHS="${ATTN_VERIFY_DEPTHS:-1024 4096 16384}"
VROWS="${ATTN_VERIFY_ROWS:-8}"; PROWS="${ATTN_PROFILE_ROWS:-1 8}"; GUB="${ATTN_GREEDY_UBATCH:-}"
ROUNDS="${ATTN_ROUNDS:-3}"
INKLING_MODEL_DIR="$MODELS" bash "$HERE/stage_model.sh" || exit 1
L="$REPO/.deps/llama.cpp"; W="$REPO/target/inkling-attn-depth"; mkdir -p "$REPO/target"; rm -rf "$W"; cp -R "$L" "$W"; rm -rf "$W"/build*
python3 "$HERE/../instr/instr.py" "$W" "$HERE/../instr/gi_hdr.m" "$HERE/../instr/gi_prof.m" >/dev/null || exit 1
cmake -S "$W" -B "$W/build" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF >"$OUT/cmake.log" 2>&1 || exit 1
cmake --build "$W/build" --target llama-bench llama-completion -j 8 >"$OUT/build.log" 2>&1 || { grep error "$OUT/build.log" | head; exit 1; }
LB="$W/build/bin/llama-bench"; LC="$W/build/bin/llama-completion"
commas() { echo "$1" | tr ' ' ','; }

# 1. profile: every op in its own command buffer, FLASH_ATTN_EXT totals per (rows, cells, type, bins)
if [[ "${ATTN_PROFILE:-1}" == 1 ]]; then
  for kv in $KVS; do
    for arm in A B; do
      e="$A"; [[ $arm == B ]] && e="$B"
      ds="$DEPTHS"; [[ $kv == "$KV1" ]] || ds="${DEPTHS##* }"  # the other cache types at the deepest point only
      for d in $ds; do
        for rows in $PROWS; do
          if [[ $rows == 1 ]]; then shape="-p 0 -n 24"; else shape="-p $rows -n 0"; fi
          env $e GI_SWA_FULL=1 GI_OP_PROFILE=1 GI_OP_PROFILE_RAW=FLASH_ATTN_EXT "$LB" -m "$M" -ngl 999 -fa 1 -ctk "$kv" -ctv "$kv" $shape -d "$d" -r 3 2>&1 \
            | grep -E '^GI_PROF_RAW' | grep -E "src0=\[[0-9]+,$rows,|GI_PROF_RAW_ALL" \
            | sed "s/^/INKLING_ATTN_PROF arm=$arm kv=$kv depth=$d rows=$rows /"
        done
      done
    done
  done > "$OUT/attn_prof.txt"
  python3 - "$OUT/attn_prof.txt" <<'PY'
import re, sys, collections
steps = collections.OrderedDict()
for l in open(sys.argv[1]):
    m = re.match(r"INKLING_ATTN_PROF arm=(\S+) kv=(\S+) depth=(\d+) rows=(\d+) GI_PROF_RAW calls=(\d+) total_ms=([\d.]+) us_per_call=([\d.]+)\s+(.*)", l)
    if not m:
        continue
    arm, kv, depth, rows, calls, total, us, key = m.groups()
    k = re.search(r"kv=(\d+) (\S+) bins=(\d+) swa=(\d+)", key)
    cells, bins, swa = (k.group(1), k.group(3), k.group(4)) if k else ("?", "?", "?")
    print(f"INKLING_ATTN_PROF arm={arm} kv={kv} depth={depth} rows={rows} cells={cells} bins={bins} swa={swa} calls={calls} us_per_call={us}")
    steps.setdefault((arm, kv, depth, rows), []).append((int(calls), float(total)))
# per graph: each attention layer visit is one call; the layer kinds differ in bins, and the kind with
# the fewest calls sets the number of graphs only if every graph has it, so report totals per call set
for (arm, kv, depth, rows), v in steps.items():
    calls = sum(c for c, _ in v); total = sum(t for _, t in v)
    print(f"INKLING_ATTN_PROF_SUM arm={arm} kv={kv} depth={depth} rows={rows} attn_calls={calls} attn_ms_per_48_calls={48.0 * total / calls:.3f}")
PY
fi

# 2. wall time per arm, alternating: llama-bench keeps the prefilled depth across repetitions
if [[ "${ATTN_TIME:-1}" == 1 ]]; then
  parse() { python3 -c '
import csv, sys
label, rnd, arm, env, swa = sys.argv[1:6]
for r in csv.DictReader(sys.stdin):
    k = int(r["n_prompt"]); ts = float(r["avg_ts"]); d = r["n_depth"]
    extra = f" ms_per_step={1000.0 * k / ts:.2f}" if k else f" ms_per_token={1000.0 / ts:.2f}"
    name = f"{label}{k}" if k else label
    print(f"INKLING_ATTN_TIME {name} round={rnd} arm={arm} swa_full={swa} depth={d} tok_s={ts:.2f}{extra} env=[{env}]")
' "$@"; }
  for r in $(seq 1 "$ROUNDS"); do
    for arm in A B; do
      e="$A"; [[ $arm == B ]] && e="$B"
      env $e GI_SWA_FULL=1 "$LB" -m "$M" -ngl 999 -fa 1 -ctk "$KV1" -ctv "$KV1" -p 0 -n 128 -d "$(commas "$DEPTHS")" -r 3 -o csv 2>>"$OUT/time.err" | parse tg128 "$r" "$arm" "$e" 1
      env $e GI_SWA_FULL=1 "$LB" -m "$M" -ngl 999 -fa 1 -ctk "$KV1" -ctv "$KV1" -p "$(commas "$VROWS")" -n 0 -d "$(commas "$VDEPTHS")" -r 5 -o csv 2>>"$OUT/time.err" | parse verify "$r" "$arm" "$e" 1
    done
  done
  # the windowed cache llama-bench uses by default, for reference: the run of cells is the whole cache
  for arm in A B; do
    e="$A"; [[ $arm == B ]] && e="$B"
    env $e GI_SWA_FULL=0 "$LB" -m "$M" -ngl 999 -fa 1 -ctk "$KV1" -ctv "$KV1" -p 0 -n 128 -d "$(commas "$DEPTHS")" -r 3 -o csv 2>>"$OUT/time.err" | parse tg128 1 "$arm" "$e" 0
  done
fi

# 3. greedy text per arm on a full-size cache; the long prompts put the window in the middle of the cache
if [[ "${ATTN_GREEDY:-1}" == 1 ]]; then
  G="$OUT/greedy"; mkdir -p "$G"
  python3 - "$G" <<'PY'
import sys
d = sys.argv[1]
short = ["Explain how a refrigerator works.",
         "Write a Python function that merges overlapping intervals in a list of [start, end] pairs. Include type hints and a docstring."]
def code(n_funcs, ask):
    names = ["alpha", "bravo", "cedar", "delta", "ember", "fjord", "grove", "haven", "ivory", "jetty", "kelp", "lumen"]
    out = ["Here is a Python module.\n\n```python\nimport math\n"]
    for i in range(n_funcs):
        a, b = names[i % len(names)], names[(i * 5 + 3) % len(names)]
        out.append(f"\ndef {a}_{b}_{i}(values, scale={i % 7 + 1}):\n"
                   f"    \"\"\"Step {i}: combine the {a} and {b} readings.\"\"\"\n"
                   f"    total = 0.0\n"
                   f"    for index, value in enumerate(values):\n"
                   f"        if index % {i % 5 + 2} == 0:\n"
                   f"            total += math.sqrt(abs(value)) * scale\n"
                   f"        else:\n"
                   f"            total -= value / (scale + {i % 3 + 1})\n"
                   f"    return round(total, {i % 4 + 1})\n")
    out.append("```\n\n" + ask)
    return "".join(out)
long = [code(14, "Which function divides by scale + 3 and skips every fourth index? Name it and explain what it returns."),
        code(30, "List the functions that round to 1 decimal place, then write a short unit test for the first of them."),
        code(60, "Describe in two paragraphs what the last three functions of this module do and how they differ.")]
for i, p in enumerate(short + long):
    open(f"{d}/p{i}.txt", "w").write("<|user|>\n" + p + "\n<|assistant|>\n")
PY
  for kv in $KVS; do
    for f in "$G"/p?.txt; do
      b="$(basename "$f" .txt)"
      for arm in A B; do
        e="$A"; [[ $arm == B ]] && e="$B"
        env $e "$LC" -m "$M" -ngl 999 -fa on --swa-full -c 16384 -ctk "$kv" -ctv "$kv" -f "$f" -n 128 --temp 0 --seed 1 -no-cnv --no-display-prompt ${GUB:+-b $GUB -ub $GUB} \
          > "$G/$b.$kv.$arm.out" 2> "$G/$b.$kv.$arm.err"
      done
    done
  done
  python3 - "$G" $KVS <<'PY'
import glob, os, re, sys
d = sys.argv[1]
for kv in sys.argv[2:]:
    same = 0; diffs = []
    for f in sorted(glob.glob(f"{d}/p?.{kv}.A.out")):
        g = f.replace(".A.out", ".B.out")
        a, b = open(f, errors="replace").read(), open(g, errors="replace").read()
        name = os.path.basename(f).split(".")[0]
        err = open(f.replace(".out", ".err"), errors="replace").read()
        m = re.search(r"prompt eval time =.*?/\s*(\d+) tokens", err)
        n_prompt = m.group(1) if m else "?"
        if not a or not b:
            print(f"INKLING_ATTN_GREEDY kv={kv} prompt={name} EMPTY len_a={len(a)} len_b={len(b)}")
            diffs.append(0)
            continue
        n = min(len(a), len(b))
        i = next((k for k in range(n) if a[k] != b[k]), None if len(a) == len(b) else n)
        if i is None:
            same += 1
            print(f"INKLING_ATTN_GREEDY kv={kv} prompt={name} prompt_tokens={n_prompt} identical chars={len(a)}")
        else:
            diffs.append(i)
            print(f"INKLING_ATTN_GREEDY kv={kv} prompt={name} prompt_tokens={n_prompt} first_char={i} len_a={len(a)} len_b={len(b)} a={a[max(0, i-40):i+40]!r} b={b[max(0, i-40):i+40]!r}")
    print(f"INKLING_ATTN_GREEDY_GATE kv={kv} identical={same} differ={len(diffs)} first_char_min={min(diffs) if diffs else '-'}")
PY
  tar -czf "$OUT/greedy.tgz" -C "$OUT" greedy 2>/dev/null
fi
echo "INKLING_ATTN done"
