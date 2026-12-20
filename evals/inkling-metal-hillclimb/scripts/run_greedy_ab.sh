#!/usr/bin/env bash
# Greedy outputs under two environments for changes that only touch small batches: five prompts,
# each fed in ubatches of GREEDY_UB rows (default 2, 5 and 16) so its prompt runs through the 2-16 row
# kernels, then 128 tokens at temperature 0. Prints one line per prompt and ubatch size: identical,
# or the first differing character and both continuations. GREEDY_ENV_A / GREEDY_ENV_B are
# space-separated NAME=value lists. Written for bash 3.2.
set +e
set -uo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
OUT="${JIANYANG_ARTIFACT_DIR:-$REPO/target/inkling-greedy-ab}"; mkdir -p "$OUT"
MODELS="${INKLING_MODEL_DIR:-/Users/Shared/inkling-hillclimb/models}"
M="$MODELS/Inkling-2-Mini-${INKLING_QUANT:-UD-Q4_K_M}.gguf"
A="${GREEDY_ENV_A:-GREEDY_ARM=A}"; B="${GREEDY_ENV_B:-GREEDY_ARM=B}"
INKLING_MODEL_DIR="$MODELS" bash "$HERE/stage_model.sh" || exit 1
L="$REPO/.deps/llama.cpp"; W="$REPO/target/inkling-greedy-ab"; mkdir -p "$REPO/target"; rm -rf "$W"; cp -R "$L" "$W" 2>/dev/null; rm -rf "$W"/build*
cmake -S "$W" -B "$W/build" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF >"$OUT/cmake.log" 2>&1 || exit 1
cmake --build "$W/build" --target llama-completion -j 8 >"$OUT/build.log" 2>&1 || { grep error "$OUT/build.log" | head; exit 1; }
LC="$W/build/bin/llama-completion"
i=0
while IFS= read -r p; do
  i=$((i + 1))
  for ub in ${GREEDY_UB:-2 5 16}; do
    for arm in A B; do
      e="$A"; [[ $arm == B ]] && e="$B"
      env $e "$LC" -m "$M" -ngl 999 -fa 1 -c 4096 --temp 0 -n 128 -b "$ub" -ub "$ub" -no-cnv --no-display-prompt -p "$p" \
        > "$OUT/greedy_${i}_ub${ub}_$arm.txt" 2>"$OUT/greedy_${i}_ub${ub}_$arm.err" </dev/null
    done
    python3 - "$OUT/greedy_${i}_ub${ub}_A.txt" "$OUT/greedy_${i}_ub${ub}_B.txt" "$i" "$ub" <<'PY'
import sys
a = open(sys.argv[1], errors="replace").read(); b = open(sys.argv[2], errors="replace").read()
tag = f"INKLING_GREEDY prompt={sys.argv[3]} ub={sys.argv[4]} chars={len(a)}"
if a == b:
    print(tag, "identical" if a else "EMPTY")
else:
    k = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), min(len(a), len(b)))
    print(tag, f"differ_at={k} A={a[max(0, k - 40):k + 60]!r} B={b[max(0, k - 40):k + 60]!r}")
PY
  done
done <<'PROMPTS'
The three laws of thermodynamics state, in plain language, that
def merge_sorted(a, b):\n    """Merge two sorted lists into one sorted list."""\n
A short history of the printing press: Johannes Gutenberg, a goldsmith from Mainz, began
Here is a recipe for a simple tomato soup. Ingredients: six ripe tomatoes, one onion, two cloves of garlic,
Q: A train leaves at 9:40 and arrives at 13:05. How long is the journey? Let's work it out step by step. A:
PROMPTS
