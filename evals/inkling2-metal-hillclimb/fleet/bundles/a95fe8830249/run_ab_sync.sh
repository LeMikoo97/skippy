#!/usr/bin/env bash
# Round 30, the sync bench (2026-12-10). OLD = main as it stands at the pinned revision (main's llama.cpp pin
# + main's own patch queue; no bundle patches in the base). NEW = the same tree + INKLING2_PATCHES in order: the
# fourteen campaign queue entries that main lacks (the eight metal fusions of the Inkling 2 chains, the metallib
# stamp, the MUL_MV_ID tuning knobs, the SoA read path, the three batched inkling2 projections), then the fourteen
# kept fleet bundle patches that apply after them (instrumentation, fusions, the IQ2 expert kernel and its M1/M2
# defaults). The resulting tree equals the merged queue + the bundle patches (tree 07e94090b239eec7285cff5b3bf5d3b8e97a3e1e).
# Derived from run_ab_m5pro15.sh: the 17 base apply_patch lines are removed and the drafter-source build check
# matches the repository's own drafter (dspark*.cpp). Protocol, settle, validity and collection are unchanged.
# In-job driver: one A/B on a Mac mini M5 Pro 48 GB (lab nodes macmini-g2hg9f / macmini-hk732f:
# Mac17,16, Apple M5 Pro, 48 GB, 18 CPUs, 20 GPU cores). Hillclimb "150 tps on the M5 Pro 48 GB".
#   OLD = the kept stack (series + instrumentation + classrun + fusion3d, widebin, slotorder, ctltanh,
#         relbias, mixtail, convstore + the cg_oh kernel kept in round 8) = 104.16 tps on macmini-hk732f /
#         103.77 on macmini-g2hg9f (job_he1vdceqy58ks6y). Derived from run_ab_m5pro.sh (rounds 1-11): the
#         only change is the cg_oh patch in the base; the harness and the collector are byte-identical.
#   NEW = the same tree + the candidate patch(es) INKLING2_PATCHES (applied in order after the kept
#         stack) and/or the environment INKLING2_NEW_ENV (space-separated K=V pairs, exported for the
#         candidate's server process only; INKLING2_OLD_ENV does the same for OLD).
#         INKLING2_NEW_ENV variants "label:K=V K=V;label2:K=V" give one arm per variant
#         (new-<label>-d7) on the same candidate binary.
#   INKLING2_AB_ENV_ONLY=1 : no patches, one binary, the arms differ by environment only.
#   INKLING2_AB_D0=1       : also interleave the target-only arms old-d0 / new[-label]-d0.
#   INKLING2_DEPTH_SWEEP=d,d,.. : no A/B arms; the candidate binary runs at each listed draft depth
#                            (0 = target only), interleaved INKLING2_ARM_REPS times (round 17: the cost of a verified token).
#                            INKLING2_SWEEP_EXTRA "label:K=V K=V;label2:K=V" adds instrumented depth-7 arms (2 runs each,
#                            tags sweep-x-<label>-d7[-r2]). Their records (OPPROFILE, OPFUSION, OPPIPE, HOSTMARK, OPCMD) are
#                            dumped as tails into the job log (the fallback) and summarised in-job by timeline_collect.py
#                            (OPPIPE + HOSTMARK), class_collect.py (OPPROFILE) and cmd_collect.py (OPCMD) between
#                            BEGIN/END markers. Round 18: the Apple Silicon generation matrix, one job per device.
#   INKLING2_SWEEP_EXTRA_DEPTH=<d> : the depth of the INKLING2_SWEEP_EXTRA arms (default 7 = round 17's behaviour;
#                            round 34 c2 sets 0 for a depth-0 profile; tags sweep-x-<label>-d<d>[-r2]).
#   INKLING2_PRESTAGE_DIR=<dir> : after the sha256 check the harness clones both GGUFs into this node-local cache
#                            (plain copy when a clone is not possible; the copy is sha256-verified), so the next job
#                            on the device pre-stages by clone instead of downloading.
#   settle                 : before the timed phase the driver waits until the node is idle again (round 16:
#                            INKLING2_SETTLE_MIN 1500 s, 1-min load below INKLING2_SETTLE_LOAD 1.5, at most
#                            INKLING2_SETTLE_MAX 2400 s) and logs the load + thermal record at both ends.
#                            Default raised 600 -> 1500 s after round 16 (trail row 17): both nodes measured higher
#                            with the longer settle (old arm -1.68% -> -1.40% node B, -0.96% -> -0.59% node A).
#   INKLING2_SWEEP=1       : after the candidate build, mmbench_sweep (one-node graphs of the exact
#         verify shapes) under each environment of INKLING2_SWEEP_ENVS ("label:K=V K=V;..."; default:
#         the GGML_METAL_DENSE8_PATH paths with GGML_METAL_DENSE8_MIN_NODES=0), shapes
#         INKLING2_SWEEP_SHAPES, argument sets INKLING2_SWEEP_ARGS ("tok iters n_dist;..."),
#         INKLING2_SWEEP_ROUNDS (default 3) rounds; the collect takes the min over rounds.
# Archive fixture, ctx 4096, NPRED 64, REPS 3 (median per run), KV cache q4_0, -np 1 -fa on; the
# arms run interleaved INKLING2_ARM_REPS times (default 5) to cancel node drift. Validity: every
# arm must reproduce ids_sha 280359ac9279c7e0 (55 tokens, 55/55 accepted at depth 7; lossless);
# unless ENV_ONLY, bin-new must differ from bin-old in at least one binary.
set -uo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"
export PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_PROGRESS_BARS=1

if [[ ! -f scripts/prepare-llama.sh && -n "${JIANYANG_REPO_DIR:-}" ]]; then
  cd "$JIANYANG_REPO_DIR" || exit 90
fi
[[ -f scripts/prepare-llama.sh ]] || { echo "not in the skippy checkout: $PWD"; exit 90; }
WORK="${JIANYANG_WORK_DIR:-$PWD/work}"
OUT="${JIANYANG_ARTIFACT_DIR:-$PWD/target/inkling2-ab}"
mkdir -p "$OUT"
CTX="${INKLING2_CTX:-4096}"
NPRED="${INKLING2_NPRED:-64}"
PORT="${INKLING2_PORT:-19581}"
REPS="${INKLING2_REPS:-3}"
REPS_ARMS="${INKLING2_ARM_REPS:-5}"   # interleaved repetitions of the arms
PATCHES="${INKLING2_PATCHES:-}"       # candidate patch file names in $WORK, applied in order
NEW_ENV="${INKLING2_NEW_ENV:-}"       # K=V pairs (or label:K=V variants) for the candidate's server only
OLD_ENV="${INKLING2_OLD_ENV:-}"       # K=V pairs for the fixed-stack server only
ENV_ONLY="${INKLING2_AB_ENV_ONLY:-0}"
WITH_D0="${INKLING2_AB_D0:-0}"
SWEEP="${INKLING2_SWEEP:-0}"          # mmbench_sweep of the dense q8_0 shapes per path
SWEEP_ROUNDS="${INKLING2_SWEEP_ROUNDS:-3}"
SWEEP_EXTRA="${INKLING2_SWEEP_EXTRA:-}"   # instrumented depth-7 arms of a depth sweep ("label:K=V K=V;...")
PRESTAGE_DIR="${INKLING2_PRESTAGE_DIR:-}" # node-local model cache to populate after the sha256 check
CAND="${INKLING2_CANDIDATE:-candidate}"

MODEL_REPO="AtomicChat/Inkling-2-Mini-GGUF"
# 2026-12-08: the HF repository history was rewritten and revision 309509848b31 no longer exists
# (tree 404; found before the round-18 fleet jobs). Re-pinned to the live revision: both files carry the same
# LFS sha256 and byte size there (HF tree API), and the sha256 checks below still gate every run.
MODEL_REV="412917a4dbf42232b5366e00e5913926e63f2973"
MODEL_FILE="Inkling-2-Mini-AD-IQ2_M.gguf"
DRAFT_FILE="dspark-Inkling-2-Mini-Q8_0.gguf"
MODEL_SHA="7321d77bd62fb1b4ee620ec12e677a4b4b99668d083c1e6e350fd1c3376e29bf"
DRAFT_SHA="f51f32d3fb4dca9ca2f094e447b80741caac0a3445ec02af02a8cc3c86e45992"

log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }

apply_patch() { # file description
  if ! git -C .deps/llama.cpp apply --check "$WORK/$1"; then
    log "FATAL: $1 ($2) does not apply"; exit 1
  fi
  git -C .deps/llama.cpp apply "$WORK/$1" || exit 1
}

build_server() { # dest-dir mode(clean|incremental)
  if [[ "$2" == "clean" ]]; then
    rm -rf "$OUT/llama-build"
  fi
  cmake -S .deps/llama.cpp -B "$OUT/llama-build" \
    -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_UI=OFF -DLLAMA_UI_GZIP=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DGGML_METAL=ON \
    -DCMAKE_C_COMPILER=/usr/bin/cc -DCMAKE_CXX_COMPILER=/usr/bin/c++ \
    > "$OUT/cmake.log" 2>&1 || { log "FATAL: cmake configure failed"; tail -n 30 "$OUT/cmake.log"; exit 1; }
  grep -q 'dspark' "$OUT/llama-build/src/CMakeFiles/llama.dir/build.make" || {
    log "FATAL: the drafter source is not in the build"; exit 1; }
  cmake --build "$OUT/llama-build" --target llama-server -j 8 \
    > "$OUT/build.log" 2>&1 || { log "FATAL: build failed"; tail -n 30 "$OUT/build.log"; exit 1; }
  mkdir -p "$1"
  cp "$OUT/llama-build/bin/llama-server" "$1/" || exit 1
  cp "$OUT/llama-build/bin/"*.dylib "$1/" 2>/dev/null || true
  # make the copy self-contained: its dylibs must load from its own directory,
  # never from the build tree that the next build overwrites
  local f rp
  for f in "$1"/*; do
    # drop every rpath the linker wrote (the build tree; the path may contain
    # spaces, so the list is read line by line), then add the copy's own directory
    while IFS= read -r rp; do
      [[ -n "$rp" ]] && install_name_tool -delete_rpath "$rp" "$f" 2>/dev/null
    done < <(otool -l "$f" | grep -A2 LC_RPATH | grep ' path ' | sed 's/.* path //; s/ (offset.*//')
    install_name_tool -add_rpath @loader_path "$f" || { log "FATAL: rpath rewrite failed for $f"; exit 1; }
  done
  local resolved phys
  resolved="$(cd "$1" && DYLD_PRINT_LIBRARIES=1 ./llama-server --version 2>&1 | grep -m1 'libggml-metal' || true)"
  phys="$(cd "$1" && pwd -P)"
  log "rpath check $(basename "$1"): ${resolved:-NO METAL DYLIB IN THE LOAD LOG}"
  case "$resolved" in
    *"$1"*|*"$phys"*) ;;
    *) log "FATAL: $1/llama-server does not load its own libggml-metal (rpaths: $(otool -l "$1/llama-server" | grep -A2 LC_RPATH | grep ' path ' | tr '\n' ';'))"; exit 1 ;;
  esac
}

# ---- build: the fixed stack and the candidate - from the same tree ----------------------
log "preparing the pinned llama.cpp tree"
if ! bash scripts/prepare-llama.sh pinned > "$OUT/prepare.log" 2>&1; then
  log "FATAL: prepare-llama failed"; tail -n 30 "$OUT/prepare.log"; exit 1
fi
log "OLD = the repository's own queue at the pinned revision (no bundle patches in the base)"
log "building the kept-stack server"
build_server "$OUT/bin-old" clean
cp "$OUT/build.log" "$OUT/build-old.log"
for p in $PATCHES; do
  log "applying the candidate patch $p"
  apply_patch "$p" "candidate"
done
if [[ -n "$PATCHES" ]]; then
  log "building the candidate server (incremental: same build tree)"
  build_server "$OUT/bin-new" incremental
  cp "$OUT/build.log" "$OUT/build-new.log"
fi
SERVER_OLD="$OUT/bin-old/llama-server"
SERVER_NEW="$OUT/bin-new/llama-server"
[[ -x "$SERVER_OLD" ]] || { log "FATAL: fixed-stack binary missing"; exit 1; }
if [[ "$ENV_ONLY" == "1" ]]; then
  [[ -z "$PATCHES" ]] || { log "FATAL: INKLING2_AB_ENV_ONLY=1 but candidate patches are listed"; exit 1; }
  SERVER_NEW="$SERVER_OLD"
else
  [[ -n "$PATCHES" ]] || { log "FATAL: no candidate patch (INKLING2_PATCHES) and ENV_ONLY is not set"; exit 1; }
  [[ -x "$SERVER_NEW" ]] || { log "FATAL: candidate binary missing"; exit 1; }
  CHANGED=0
  for f in "$OUT/bin-old"/*; do
    b="$(basename "$f")"
    cmp -s "$f" "$OUT/bin-new/$b" || CHANGED=1
  done
  [[ "$CHANGED" == "1" ]] || { log "FATAL: the candidate patches changed no binary (bin-new == bin-old)"; exit 1; }
  log "candidate binaries differ from the fixed stack"
fi
log "old server: $SERVER_OLD"
log "new server: $SERVER_NEW (env: ${NEW_ENV:-none})"
if [[ "${INKLING2_BUILD_ONLY:-0}" == "1" ]]; then
  log "INKLING2_BUILD_ONLY=1: stopping before the runs"
  exit 0
fi

# ---- models ------------------------------------------------------------------
fetch() { # repo file revision dest
  if command -v hf >/dev/null 2>&1; then
    env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HOME="$OUT/hf-home" \
      hf download "$1" "$2" --revision "$3" --local-dir "$4" >/dev/null 2>&1
  else
    env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HOME="$OUT/hf-home" python3 - "$1" "$2" "$3" "$4" <<'PY'
import sys
from huggingface_hub import hf_hub_download
print(hf_hub_download(sys.argv[1], sys.argv[2], revision=sys.argv[3], local_dir=sys.argv[4]))
PY
  fi
}

MODEL="$OUT/models/$MODEL_FILE"
DRAFT="$OUT/models/$DRAFT_FILE"
if [[ ! -f "$MODEL" ]]; then
  log "downloading $MODEL_FILE"
  fetch "$MODEL_REPO" "$MODEL_FILE" "$MODEL_REV" "$OUT/models" || { log "FATAL: model download failed"; exit 1; }
fi
if [[ ! -f "$DRAFT" ]]; then
  log "downloading $DRAFT_FILE"
  fetch "$MODEL_REPO" "$DRAFT_FILE" "$MODEL_REV" "$OUT/models" || { log "FATAL: draft download failed"; exit 1; }
fi
for pair in "$MODEL:$MODEL_SHA" "$DRAFT:$DRAFT_SHA"; do
  f="${pair%%:*}"; want="${pair##*:}"
  got="$(shasum -a 256 "$f" | awk '{print $1}')"
  if [[ "$got" != "$want" ]]; then
    log "FATAL: sha256 mismatch for $(basename "$f"): $got"; exit 1
  fi
done
log "models verified"
# populate the node-local model cache after a download. Later jobs trust that cache, so a populated file is
# sha256-verified exactly like the staged one above; every failure only means "not cached" (never fatal).
if [[ -n "$PRESTAGE_DIR" ]]; then
  for pair in "$MODEL:$MODEL_SHA" "$DRAFT:$DRAFT_SHA"; do
    f="${pair%%:*}"; want="${pair##*:}"; t="$PRESTAGE_DIR/$(basename "$f")"
    [[ -f "$t" ]] && continue
    if mkdir -p "$PRESTAGE_DIR" 2>/dev/null && { cp -c "$f" "$t.prestage" 2>/dev/null || cp "$f" "$t.prestage" 2>/dev/null; }; then
      got="$(shasum -a 256 "$t.prestage" | awk '{print $1}')"
      if [[ "$got" == "$want" ]] && mv -f "$t.prestage" "$t"; then
        echo "PRESTAGE: populated $t"
      else
        rm -f "$t.prestage"; echo "PRESTAGE: verification failed for $t - not cached"
      fi
    else
      rm -f "$t.prestage"; echo "PRESTAGE: could not copy into $PRESTAGE_DIR - not cached"
    fi
  done
fi

# ---- optional kernel sweep: one-node graphs (mmbench_sweep) per environment ------------------
# Built against the candidate tree and the candidate build's libraries (the server under
# measurement). Pure measurement on this node; the in-situ answer is the A/B below. It runs after the
# model download: a busy CPU next to the GPU lowers the GPU clock and the per-dispatch numbers.
#   INKLING2_SWEEP_ENVS   "label:K=V K=V;label2:K=V"  the environments compared (default: the dense8 paths)
#   INKLING2_SWEEP_SHAPES comma-separated shape names (default: the dense q8_0 shapes + the q6_K vocab control)
#   INKLING2_SWEEP_ARGS   "tok iters n_dist;tok iters n_dist" mmbench_sweep argument sets (default "8 500 64")
if [[ "$SWEEP" == "1" ]]; then
  [[ -n "$PATCHES" ]] || { log "FATAL: INKLING2_SWEEP=1 needs the candidate patch"; exit 1; }
  SWEEP_BIN="$OUT/llama-build/bin"
  c++ -O2 -std=c++17 -I .deps/llama.cpp/ggml/include -I .deps/llama.cpp/ggml/src/ggml-metal \
    "$WORK/mmbench_sweep.cpp" -L "$SWEEP_BIN" -lggml -lggml-base -lggml-metal -Wl,-rpath,"$SWEEP_BIN" \
    -framework Metal -framework Foundation -o "$OUT/mmbench-sweep" 2> "$OUT/mmbench-build.log" \
    || { log "FATAL: mmbench-sweep compile failed"; tail -n 20 "$OUT/mmbench-build.log"; exit 1; }
  RPATH_LINE="$(DYLD_PRINT_LIBRARIES=1 "$OUT/mmbench-sweep" 1 1 8 2>&1 | grep -m1 'libggml-metal' || true)"
  case "$RPATH_LINE" in
    *"$SWEEP_BIN"*) ;;
    *) log "FATAL: mmbench-sweep does not load the candidate libggml-metal ($SWEEP_BIN): $RPATH_LINE"; exit 1 ;;
  esac
  SWEEP_ENVS="${INKLING2_SWEEP_ENVS:-unset:GGML_METAL_DENSE8_MIN_NODES=0;ext:GGML_METAL_DENSE8_MIN_NODES=0 GGML_METAL_DENSE8_PATH=ext;mm:GGML_METAL_DENSE8_MIN_NODES=0 GGML_METAL_DENSE8_PATH=mm;mix:GGML_METAL_DENSE8_MIN_NODES=0 GGML_METAL_DENSE8_PATH=mix}"
  SWEEP_SHAPES="${INKLING2_SWEEP_SHAPES:-mm_q8_0_2304x1024,mm_q8_0_2304x3480,mm_q8_0_3072x2304,mm_q8_0_2304x3072,mm_q8_0_4608x64,mm_q8_0_64x4608,mm_q8_0_2304x128,mm_q6_K_vocab}"
  SWEEP_ARGS="${INKLING2_SWEEP_ARGS:-8 500 64}"
  SLABELS=()
  SENVS=()
  OIFS="$IFS"; IFS=';'; read -r -a SVARS <<< "$SWEEP_ENVS"; IFS="$OIFS"
  for v in "${SVARS[@]}"; do
    v="${v# }"; v="${v% }"
    [[ -z "$v" ]] && continue
    if [[ "$v" == *:* ]]; then SLABELS+=("${v%%:*}"); SENVS+=("${v#*:}"); else SLABELS+=("s${#SLABELS[@]}"); SENVS+=("$v"); fi
  done
  SARGS=()
  OIFS="$IFS"; IFS=';'; read -r -a SVARS <<< "$SWEEP_ARGS"; IFS="$OIFS"
  for v in "${SVARS[@]}"; do
    v="${v# }"; v="${v% }"
    [[ -z "$v" ]] && continue
    SARGS+=("$v")
  done
  log "sweep: ${#SLABELS[@]} environments x ${#SARGS[@]} argument sets x $SWEEP_ROUNDS rounds over $SWEEP_SHAPES"
  for r in $(seq 1 "$SWEEP_ROUNDS"); do
    k=0
    while [[ "$k" -lt "${#SLABELS[@]}" ]]; do
      a=0
      while [[ "$a" -lt "${#SARGS[@]}" ]]; do
        sl="${SLABELS[$k]}"; sa="${SARGS[$a]}"; af="${sa// /_}"
        # the environment lives in the subshell only: nothing reaches the arms below
        ( [[ -n "${SENVS[$k]}" ]] && export ${SENVS[$k]}; "$OUT/mmbench-sweep" $sa "$SWEEP_SHAPES" ) > "$OUT/sweep-r$r-$sl-$af.log" 2>&1 \
          || { log "sweep round $r $sl $sa FAILED"; tail -n 5 "$OUT/sweep-r$r-$sl-$af.log"; }
        grep -E '^MMBENCH' "$OUT/sweep-r$r-$sl-$af.log" | sed "s/^/MMSWEEP round=$r path=$sl args=$sa /"
        a=$((a + 1))
      done
      k=$((k + 1))
    done
  done
fi

# ---- runs --------------------------------------------------------------------
KV="-ctk q4_0 -ctv q4_0 -ctkd q4_0 -ctvd q4_0"
BASE="-np 1 -fa on $KV"

run_bench() { # server tag depth env
  local server="$1" tag="$2" depth="$3" xenv="${4:-}"
  log "bench $tag ($(basename "$(dirname "$server")") depth $depth${xenv:+ env $xenv}) load: $(uptime | sed 's/.*load averages*: //')"
  (
    [[ -n "$xenv" ]] && export $xenv
    BENCH_SERVER="$server" BENCH_MODEL="$MODEL" BENCH_DRAFT="$DRAFT" \
    BENCH_PORT="$PORT" BENCH_TAG="$tag" \
    BENCH_CTX="$CTX" BENCH_NPRED="$NPRED" BENCH_REPS="$REPS" BENCH_DEPTH="$depth" \
    BENCH_LOG="$OUT/server-$tag.log" BENCH_EXTRA="$BASE" \
    BENCH_PROMPT="$WORK/archive.txt" \
      python3 "$WORK/bench_dspark.py" > "$OUT/result-$tag.json" 2>&1
  ) || {
      log "$tag FAILED"; tail -n 5 "$OUT/result-$tag.json"; return 1; }
  return 0
}

# the candidate variants: "label:K=V K=V;label2:K=V" -> parallel lists (arm new-<label>-d7)
VLABELS=()
VENVS=()
if [[ -n "$NEW_ENV" ]]; then
  OIFS="$IFS"; IFS=';'; read -r -a VARS <<< "$NEW_ENV"; IFS="$OIFS"
  for v in "${VARS[@]}"; do
    v="${v# }"; v="${v% }"
    [[ -z "$v" ]] && continue
    if [[ "$v" == *:* ]]; then VLABELS+=("${v%%:*}"); VENVS+=("${v#*:}"); else VLABELS+=(""); VENVS+=("$v"); fi
  done
fi
NV=${#VENVS[@]}
FAIL=0
log "gpu: $(system_profiler SPDisplaysDataType 2>/dev/null | grep -i -m1 'Total Number of Cores' | sed 's/^ *//')"
# ---- settle: the state of the node when the timed phase starts is part of the measurement -----------
# Round 15 (2026-12-08): with pre-staged models the runs began 16 s after the build (1-min load average
# 5.5) instead of after a 20-30 min download (load 1.2), and every arm - the unchanged OLD binary included
# - ran about 2% below its round-14 job level with two to three times the arm spread. Wait until the node
# is idle again: at least INKLING2_SETTLE_MIN seconds (default 1500) and until the 1-min load average is
# below INKLING2_SETTLE_LOAD (default 1.5; idle is about 1.0 on these minis), at most INKLING2_SETTLE_MAX
# seconds (default 2400). The timed arms themselves are unchanged.
SETTLE_MIN="${INKLING2_SETTLE_MIN:-1500}"
SETTLE_MAX="${INKLING2_SETTLE_MAX:-2400}"
SETTLE_LOAD="${INKLING2_SETTLE_LOAD:-1.5}"
thermal_record() { pmset -g therm 2>/dev/null | tr '\n' ';' | sed 's/Note: //g'; }
settle_t0=$SECONDS
settle_l1=""
while :; do
  settle_el=$(( SECONDS - settle_t0 ))
  settle_l1="$(uptime | sed 's/.*load averages*: //' | awk '{ print $1 }')"
  settle_idle="$(awk -v a="${settle_l1:-99}" -v b="$SETTLE_LOAD" 'BEGIN { print (a + 0 < b + 0) ? 1 : 0 }' 2>/dev/null)"
  if [[ "$settle_el" -ge "$SETTLE_MIN" && "$settle_idle" == "1" ]]; then
    log "settle: ${settle_el}s after the build (>= ${SETTLE_MIN}s, 1-min load ${settle_l1} < ${SETTLE_LOAD}); thermal record: $(thermal_record)"
    break
  fi
  if [[ "$settle_el" -ge "$SETTLE_MAX" ]]; then
    log "settle: stopped waiting after ${settle_el}s (1-min load ${settle_l1}, limit ${SETTLE_LOAD}); thermal record: $(thermal_record)"
    break
  fi
  sleep 15
done
# ---- settle end -----
log "node: $(sysctl -n hw.model 2>/dev/null) $(sysctl -n machdep.cpu.brand_string 2>/dev/null) $(( $(sysctl -n hw.memsize) / 1073741824 )) GB  load: $(uptime | sed 's/.*load averages*: //')"
# ---- optional depth sweep (round 17): one binary, the arms differ by --spec-draft-n-max only --------------
# INKLING2_DEPTH_SWEEP="0,1,3,5,7": the candidate binary (= the kept stack when the candidate patches are the
# kept ones) runs at every listed depth (0 = target only), interleaved INKLING2_ARM_REPS times after the same
# settle; tags sweep-d<depth>[-r<k>]. Pure measurement of the step cost and the acceptance per draft depth (the
# cost of a verified token); nothing is kept or reverted, and the A/B arms do not run.
DEPTH_SWEEP="${INKLING2_DEPTH_SWEEP:-}"
if [[ -n "$DEPTH_SWEEP" ]]; then
  DDEPTHS=()
  OIFS="$IFS"; IFS=','; read -r -a DDEPTHS <<< "$DEPTH_SWEEP"; IFS="$OIFS"
  SENV="${OLD_ENV:-}"
  [[ "$NV" -gt 0 ]] && SENV="${VENVS[0]}"
  run_bench "$SERVER_NEW" "warmup-sweep" 7 "$SENV" || log "warmup failed (ignored)"
  for i in $(seq 1 "$REPS_ARMS"); do
    r=""; [[ "$i" -gt 1 ]] && r="-r$i"
    for d in "${DDEPTHS[@]}"; do
      d="${d# }"; d="${d% }"
      [[ "$d" =~ ^[0-9]+$ ]] || { log "FATAL: bad depth '$d' in INKLING2_DEPTH_SWEEP"; exit 1; }
      run_bench "$SERVER_NEW" "sweep-d$d$r" "$d" "$SENV" || FAIL=1
    done
  done
  # optional instrumented arms at depth INKLING2_SWEEP_EXTRA_DEPTH (default 7; INKLING2_SWEEP_EXTRA "label:K=V K=V;label2:K=V"),
  # 2 runs each, interleaved over
  # the labels: print-only records (per-class profile, per-command aggregates, step timeline, fusion counters)
  XLABELS=()
  XENVS=()
  if [[ -n "$SWEEP_EXTRA" ]]; then
    OIFS="$IFS"; IFS=';'; read -r -a XVARS <<< "$SWEEP_EXTRA"; IFS="$OIFS"
    for v in "${XVARS[@]}"; do
      v="${v# }"; v="${v% }"
      [[ -z "$v" ]] && continue
      if [[ "$v" == *:* ]]; then XLABELS+=("${v%%:*}"); XENVS+=("${v#*:}"); else XLABELS+=("x${#XLABELS[@]}"); XENVS+=("$v"); fi
    done
  fi
  XDEPTH="${INKLING2_SWEEP_EXTRA_DEPTH:-7}"
  if [[ -n "$SWEEP_EXTRA" ]]; then
    [[ "$XDEPTH" =~ ^[0-9]+$ ]] || { log "FATAL: bad depth '$XDEPTH' in INKLING2_SWEEP_EXTRA_DEPTH"; exit 1; }
  fi
  for i in 1 2; do
    r=""; [[ "$i" -gt 1 ]] && r="-r$i"
    k=0
    while [[ "$k" -lt "${#XLABELS[@]}" ]]; do
      run_bench "$SERVER_NEW" "sweep-x-${XLABELS[$k]}-d$XDEPTH$r" "$XDEPTH" "${XENVS[$k]}" || FAIL=1
      k=$((k + 1))
    done
  done
  # the instrumented arms' records: line counts and tails into the job log (the fallback), then the in-job summaries.
  # The tails are the server log lines unchanged, between RECORDS_BEGIN/END markers.
  dump_tail() { # prefix lines
    echo "RECORDS_BEGIN $b $1"
    grep "^$1" "$f" | tail -n "$2"
    echo "RECORDS_END $b $1"
  }
  for f in "$OUT"/server-sweep-x-*.log; do
    [[ -f "$f" ]] || continue
    b="$(basename "$f" .log)"
    for p in 'OPPROFILE ctx=' 'OPFUSION ' OPPIPE HOSTMARK 'OPCMD ' OPUNFUSED; do
      echo "RECORDS $b $p count=$(grep -c "^$p" "$f" || true)"
    done
    dump_tail 'OPPROFILE ctx=' 400
    dump_tail 'OPFUSION ' 30
    dump_tail 'OPPIPE ' 300
    dump_tail 'OPUNFUSED' 80   # Skippy round 48 (M6B-NS c16): the unfused-dispatch structure dump (OPUNFUSEDCTX and OPUNFUSED lines)
    dump_tail 'HOSTMARK ' 400
    dump_tail 'OPCMD ' 1500
    if grep -q '^OPPIPE ' "$f"; then python3 "$WORK/timeline_collect.py" "$f" || log "timeline_collect failed on $b"; fi
    if grep -q '^OPPROFILE ctx=' "$f"; then python3 "$WORK/class_collect.py" "$f" || log "class_collect failed on $b"; fi
    if grep -q '^OPCMD ' "$f"; then python3 "$WORK/cmd_collect.py" "$f" || log "cmd_collect failed on $b"; fi
  done
else
# warm-up per variant: cold model/page caches after the download and shader warm-up land here
k=0
while [[ "$k" -lt "$NV" ]]; do
  lab="${VLABELS[$k]}"; wt="warmup"; [[ -n "$lab" ]] && wt="warmup-$lab"
  run_bench "$SERVER_NEW" "$wt" 7 "${VENVS[$k]}" || log "warmup arm failed (ignored)"
  k=$((k + 1))
done

# the arms, interleaved (old, then every candidate variant), to cancel node drift
for i in $(seq 1 "$REPS_ARMS"); do
  r=""; [[ "$i" -gt 1 ]] && r="-r$i"
  run_bench "$SERVER_OLD" "old-d7$r" 7 "$OLD_ENV" || FAIL=1
  k=0
  while [[ "$k" -lt "$NV" ]]; do
    lab="${VLABELS[$k]}"; t="new-d7$r"; [[ -n "$lab" ]] && t="new-$lab-d7$r"
    run_bench "$SERVER_NEW" "$t" 7 "${VENVS[$k]}" || FAIL=1
    if [[ "$WITH_D0" == "1" ]]; then
      t="new-d0$r"; [[ -n "$lab" ]] && t="new-$lab-d0$r"
      run_bench "$SERVER_NEW" "$t" 0 "${VENVS[$k]}" || FAIL=1
    fi
    k=$((k + 1))
  done
  if [[ "$WITH_D0" == "1" ]]; then
    run_bench "$SERVER_OLD" "old-d0$r" 0 "$OLD_ENV" || FAIL=1
  fi
done
fi  # INKLING2_DEPTH_SWEEP set -> the sweep arms ran instead of the A/B arms

log "end of the timed phase: load: $(uptime | sed 's/.*load averages*: //'); thermal record: $(thermal_record)"
# ---- raw dump -------------------------------------------------------------------
log "dumping raw results into the job log"
for f in "$OUT"/result-*.json; do
  [[ -f "$f" ]] || continue
  if grep -q '^INKLING2_RESULT ' "$f"; then
    printf 'RAWRESULT %s ' "$(basename "$f" .json)"
    grep -h '^INKLING2_RESULT ' "$f" | tail -1
  else
    printf 'FAILRESULT %s\n' "$(basename "$f" .json)"
    sed -n '/server log tail/,/end server log/p' "$f" | head -50
    printf 'FAILTRACE %s\n' "$(basename "$f" .json)"
    tail -n 5 "$f"
  fi
done

# ---- collect ------------------------------------------------------------------
log "collecting results"
python3 - "$OUT" "$CAND" <<'PY' || FAIL=1
import glob, json, os, re, sys
out, cand = sys.argv[1], sys.argv[2]
res = {}
for path in sorted(glob.glob(os.path.join(out, "result-*.json"))):
    tag = os.path.basename(path)[len("result-"):-len(".json")]
    for line in open(path, errors="replace"):
        if line.startswith("INKLING2_RESULT "):
            res[tag] = json.loads(line.split(" ", 1)[1])
ARM = re.compile(r"^(old|new)(?:-([A-Za-z0-9]+))?-(d[07])(?:-r(\d+))?$")
arms, order = {}, []
for t in sorted(res, key=lambda x: ("-d0" in x, x)):   # depth-7 arms first
    m = ARM.match(t)
    if not m:
        continue
    key = m.group(1) + ("_" + m.group(2) if m.group(2) else "") + "_" + m.group(3)
    if key not in arms:
        arms[key] = {}
        order.append(key)
    arms[key][t] = res[t]["median_tps"]
def stat(v):
    if not v:
        return {"n": 0, "mean": None, "best": None, "worst": None, "spread_rel": None}
    xs = list(v.values())
    mean = sum(xs) / len(xs)
    return {"n": len(xs), "mean": round(mean, 3), "best": round(max(xs), 3), "worst": round(min(xs), 3),
            "spread_rel": round((max(xs) - min(xs)) / mean, 4)}
stats = {k: stat(arms[k]) for k in order}
ids = {t: (r.get("ids_sha") or [None]) for t, r in res.items()}   # distinct ids over the reps of one run
ids_ok = bool(res) and all(v == ["280359ac9279c7e0"] for v in ids.values())
def ms_per_step(tps):
    return round(8000.0 / tps, 3) if tps else None
def compare(a, b):   # b minus a, depth 7 and depth 0
    o = {}
    for d in ("d7", "d0"):
        sa, sb = stats.get(a + "_" + d), stats.get(b + "_" + d)
        if not sa or not sb or sa["mean"] is None or sb["mean"] is None:
            continue
        noise = max(sa["spread_rel"] or 0, sb["spread_rel"] or 0)
        o[d] = {
            "old_mean_tps": sa["mean"], "new_mean_tps": sb["mean"], "delta_mean_tps": round(sb["mean"] - sa["mean"], 3),
            "delta_mean_rel": round(sb["mean"] / sa["mean"] - 1, 4),
            "old_best_tps": sa["best"], "new_best_tps": sb["best"], "delta_best_tps": round(sb["best"] - sa["best"], 3),
            "old_ms_per_step": ms_per_step(sa["mean"]), "new_ms_per_step": ms_per_step(sb["mean"]),
            "delta_ms_per_step": round(ms_per_step(sa["mean"]) - ms_per_step(sb["mean"]), 3),
            "largest_within_arm_spread_rel": noise,
            "resolves_above_arm_spread": bool(abs(sb["mean"] / sa["mean"] - 1) > noise),
        }
    return o
new_arms = [k[:-3] for k in order if k.startswith("new") and k.endswith("_d7")]   # base names: the depth is appended by compare
summary = {
    "candidate": cand,
    "node": {"model": os.popen("sysctl -n hw.model").read().strip(), "brand": os.popen("sysctl -n machdep.cpu.brand_string").read().strip(),
             "mem_gb": int(os.popen("sysctl -n hw.memsize").read().strip()) // (1024 ** 3), "host": os.uname().nodename},
    "samples": {k: arms[k] for k in order}, "stats": stats,
    "min_max": {t: [r.get("min_tps"), r.get("max_tps")] for t, r in res.items()},
    "compare_new_minus_old": {k: compare("old", k) for k in new_arms},
    "ids_sha": {t: v for t, v in ids.items()}, "ids_identical": ids_ok,
    "reps_per_run": {t: r.get("reps") for t, r in res.items()},
    "accepted": {t: [r.get("draft_n_accepted"), r.get("draft_n")] for t, r in res.items() if "d7" in t},
    "ttft": {t: r.get("median_ttft") for t, r in res.items()},
    "warmup_tps": {t: r.get("median_tps") for t, r in res.items() if t.startswith("warmup")},
}
# one-time server lines that prove which draft graph a run built (the ids are identical with and without logits, so the
# tps cannot): counts per run, printed also as plain NLMARK lines for the distillers
MARK = {"no_logits_graph": "inkling2-dspark: draft block exports no logits", "no_logits_default": "no-logits default active",
        "logits_restored": "logits exported (SKIPPY_DSPARK_NO_LOGITS=0)", "no_logits_ignored": "SKIPPY_DSPARK_NO_LOGITS=1 needs"}
markers = {}
for t in res:
    try:
        with open(os.path.join(out, f"server-{t}.log"), errors="replace") as f:
            txt = f.read()
        markers[t] = {k: txt.count(v) for k, v in MARK.items()}
    except OSError:
        markers[t] = None
summary["markers"] = markers
for t in sorted(markers):
    print("NLMARK " + t + " " + json.dumps(markers[t]))
print(json.dumps(summary, indent=1))

# the kernel sweep: min over rounds per (args, shape, environment) of the gpu and wall us per compute
LINE = re.compile(r"^MMBENCH (\S+)\s+type=(\S+)\s+w=\[([^\]]+)\]\s+rows=(\d+)\s+wall\s+([\d.]+) us\s+gpu\s+([\d.]+) us\s+enc\s+([\d.]+) us\s+rec/iter ([\d.]+)\s+read\s+([\d.]+) MB\s+([\d.]+) GB/s")
sw = {}
for path in sorted(glob.glob(os.path.join(out, "sweep-r*-*-*.log"))):
    m = re.match(r"sweep-r(\d+)-([A-Za-z0-9]+)-([\d_]+)\.log$", os.path.basename(path))
    if not m:
        continue
    rnd, p, af = m.group(1), m.group(2), m.group(3).replace("_", " ")
    for line in open(path, errors="replace"):
        g = LINE.match(line)
        if not g:
            continue
        shape = g.group(1)
        e = sw.setdefault(af, {}).setdefault(shape, {}).setdefault(p, {"rounds": [], "gpu_us": [], "wall_us": [], "enc_us": [], "gbs": [], "w": g.group(3), "type": g.group(2), "read_mb": float(g.group(9))})
        e["rounds"].append(int(rnd)); e["gpu_us"].append(float(g.group(6))); e["wall_us"].append(float(g.group(5)))
        e["enc_us"].append(float(g.group(7))); e["gbs"].append(float(g.group(10)))
sweep = {}
for af, shapes in sw.items():
    sweep[af] = {}
    for shape, d in shapes.items():
        sweep[af][shape] = {}
        for p, e in d.items():
            gmin = min(e["gpu_us"]); wmin = min(e["wall_us"])
            sweep[af][shape][p] = {"rounds": len(e["rounds"]), "gpu_us_min": gmin, "wall_us_min": wmin,
                                   "gbs_at_gpu_min": round(e["read_mb"] * 1e6 / (gmin * 1e-6) / 1e9, 1) if gmin else None,
                                   "gpu_us_all": e["gpu_us"], "wall_us_all": e["wall_us"]}
if sweep:
    print("MMSWEEP_SUMMARY " + json.dumps(sweep))
PY

log "done (failed arms: $FAIL)"
[[ "$FAIL" == "0" ]] || exit 1
exit 0
