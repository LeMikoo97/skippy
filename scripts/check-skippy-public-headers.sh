#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_WORKDIR="${LLAMA_WORKDIR:-$ROOT/.deps/llama.cpp}"

if [[ -e "$LLAMA_WORKDIR/include/skippy.h" || -e "$LLAMA_WORKDIR/include/skippy" ]]; then
  echo "retired skippy headers must not exist under $LLAMA_WORKDIR/include/skippy*" >&2
  exit 1
fi

CC_BIN="${CC:-cc}"
CXX_BIN="${CXX:-c++}"
FAILED=0

for header in \
    "$LLAMA_WORKDIR/include/llama.h" \
    "$LLAMA_WORKDIR/include/llama-stage.h" \
    "$LLAMA_WORKDIR/include/llama-state.h" \
    "$LLAMA_WORKDIR/include/llama-stage-plan.h" \
    "$LLAMA_WORKDIR/include/llama-receipt.h" \
    "$LLAMA_WORKDIR/common/stage-chat.h"; do
  if [[ ! -f "$header" ]]; then
    echo "missing required public header: $header" >&2
    exit 1
  fi
  rel="${header#"$LLAMA_WORKDIR"/}"

  if ! "$CC_BIN" -std=c11 -Wall -Wextra -Werror \
      -I "$LLAMA_WORKDIR/include" -I "$LLAMA_WORKDIR/ggml/include" -I "$LLAMA_WORKDIR/common" \
      -x c -fsyntax-only "$header"; then
    echo "C11 compile failed: $rel" >&2
    FAILED=1
  fi

  if ! "$CXX_BIN" -std=c++17 -Wall -Wextra -Werror \
      -I "$LLAMA_WORKDIR/include" -I "$LLAMA_WORKDIR/ggml/include" -I "$LLAMA_WORKDIR/common" \
      -x c++ -fsyntax-only "$header"; then
    echo "C++17 compile failed: $rel" >&2
    FAILED=1
  fi
done

if [[ "$FAILED" -ne 0 ]]; then
  echo "one or more installed public headers failed independent compilation" >&2
  exit 1
fi

echo "all installed public headers compile independently as C11 and C++17"
