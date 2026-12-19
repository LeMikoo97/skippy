#!/usr/bin/env bash
# Stage the pinned Inkling 2 Mini target (unsloth UD-Q4_K_M; IQ4_NL with
# INKLING_QUANT=IQ4_NL) and the maternion DFlash2 Q8_0 draft as real files
# (Skippy refuses symlinked GGUFs), idempotently, into $INKLING_MODEL_DIR. Written for bash 3.2.
set -uo pipefail
MODELS="${INKLING_MODEL_DIR:-/Users/Shared/inkling-hillclimb/models}"
mkdir -p "$MODELS"
stage() { # stage URL FILE SHA
  local url="$1" f="$2" sha="$3"
  [[ -L "$MODELS/$f" ]] && rm -f "$MODELS/$f" "$MODELS/$f.ok"
  [[ -f "$MODELS/$f.ok" ]] && return 0
  local pass
  for pass in 1 2; do
    if [[ ! -e "$MODELS/$f" ]]; then
      # resume the partial from its current size on every attempt: curl's own --retry restarts
      # from the offset the command began at and loses what a dropped transfer had fetched.
      # A transfer under 100 KB/s for 60 s is abandoned and resumed.
      local n=0
      until curl -fsSL --http1.1 --speed-limit 102400 --speed-time 60 -C - "$url" -o "$MODELS/$f.partial"; do
        n=$((n + 1)); [[ $n -ge 200 ]] && return 1
        echo "stage: $f attempt $n stopped at $(stat -f %z "$MODELS/$f.partial" 2>/dev/null || echo 0) bytes; resuming in 5s" >&2; sleep 5
      done
      mv "$MODELS/$f.partial" "$MODELS/$f" || return 1
    fi
    if echo "$sha  $MODELS/$f" | shasum -a 256 -c -; then
      touch "$MODELS/$f.ok"; return 0
    fi
    # a corrupt copy (e.g. from an older script's overlapping retries): fetch it again once
    echo "stage: $f sha256 mismatch, downloading again" >&2
    rm -f "$MODELS/$f" "$MODELS/$f.partial"
  done
  return 1
}
if [[ "${INKLING_QUANT:-UD-Q4_K_M}" == IQ4_NL ]]; then
  stage "https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/resolve/0bdc580634ceac4c4d921f452777bf44228de9af/Inkling-2-Mini-IQ4_NL.gguf" \
    Inkling-2-Mini-IQ4_NL.gguf cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4 || exit 1
else
  stage "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/8078d149286eec7193795413b9e0643da6d11fa1/Inkling-2-Mini-UD-Q4_K_M.gguf" \
    Inkling-2-Mini-UD-Q4_K_M.gguf 78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae || exit 1
fi
stage "https://huggingface.co/maternion/Inkling-2-Mini-DFlash2-GGUF/resolve/376876d5c1a89df5d7987fa0c2bcbf125e920f3d/Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf" \
  Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf fb1401ea63549d7f669d2b7a676ef364b09b6866464478d9303e333631a7b168 || exit 1
