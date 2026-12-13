#!/usr/bin/env bash
# Round-34 c5 local gate: the c1 bundle's harness (run_ab_sync.sh, unmodified - c5 carries no harness change) in the JOB's configuration on this
# machine - the depth-sweep mode at depth 0 with the two new FA_VEC arms and the ne4 positive control, one repetition and no settle
# (INKLING2_ARM_REPS=1, INKLING2_REPS=1, INKLING2_SETTLE_MIN=0, INKLING2_SETTLE_MAX=0) - in the review branch's checkout (sync-main), with the
# c5 candidate patch dspark-favec-knob.patch applied LAST after the fourteen patches of the c1 bundle (Part A 'Round 34, climb round c5',
# 2026-12-13T16:07Z, registered before this gate and before the spec).
# What it must show: rc=0, `done (failed arms: 0)`, no FATAL; the plain arm sweep-d0 and the three arms sweep-x-ne1-d0 / -ne2-d0 / -ne4-d0 each with
# the run's ids line; the plain arm's `FA_VEC_PICK ... src=table` line, and each knob arm's own `FA_VEC_PICK ... src=knob` line with its own cfg.
# Build and correctness only - the local tokens/s never count (the campaign's standing rule).
# Modelled on r34-local/gate-c4sw/run.sh. Run from anywhere. Log: r34-local/gate-c5/correctness.log
set -uo pipefail
S=/Users/jdumay/skippy-fleet-hillclimb
L="$S/r34-local/gate-c5"
SK="$S/sync-main"
B="$S/recovery-src/bundles/e56817b4c437"   # the c1/c2 bundle: the round-30 harness, the fourteen patches, the bench and the collectors
K="$S/recovery-src/dspark-favec-knob.patch" # the c5 candidate patch (the FA_VEC_CFG switch + the FA_VEC_PICK proof line)
[[ -f "$B/run_ab_sync.sh" && -f "$B/bench_dspark.py" ]] || { echo "missing the c1 bundle"; exit 90; }
[[ -f "$K" ]] || { echo "missing the c5 candidate patch"; exit 90; }
rm -rf "$L/work" "$L/out"
mkdir -p "$L/work" "$L/out"
ln -s "$S/worktree/target/inkling2-ab/models" "$L/out/models"
cp "$B"/*.py "$B"/archive.txt "$L/work/"
cp "$B"/dspark-*.patch "$L/work/"       # the fourteen patches of the kept set
cp "$K" "$L/work/dspark-favec-knob.patch"
cp "$B/run_ab_sync.sh" "$L/work/run_ab_sync.sh"
cd "$SK" || exit 90
[[ -z "$(git status --porcelain)" ]] || { echo "sync-main is not clean:"; git status --porcelain | head -5; exit 93; }
export JIANYANG_WORK_DIR="$L/work" JIANYANG_ARTIFACT_DIR="$L/out"
export INKLING2_ARM_REPS=1 INKLING2_REPS=1 INKLING2_SETTLE_MIN=0 INKLING2_SETTLE_MAX=0
export INKLING2_CANDIDATE="m3uns-c5-local-gate" INKLING2_NEW_ENV="" INKLING2_OLD_ENV=""
export INKLING2_PATCHES="dspark-opprofile.patch dspark-fusionstats.patch dspark-chunking.patch dspark-unfused.patch dspark-classrun.patch dspark-fusion3d.patch dspark-widebin.patch dspark-ctltanh.patch dspark-relbias.patch dspark-mixtail.patch dspark-convstore.patch dspark-iq2kernel-cgoh.patch dspark-iq2xxs-m1-default.patch dspark-iq2xxs-m2-default.patch dspark-favec-knob.patch"
export INKLING2_AB_D0=1 INKLING2_AB_ENV_ONLY=0 INKLING2_SWEEP=0 INKLING2_CTX=4096 INKLING2_PORT=19584
export INKLING2_DEPTH_SWEEP="0"
export INKLING2_SWEEP_EXTRA="ne1:GGML_METAL_FA_VEC_CFG=1,1;ne2:GGML_METAL_FA_VEC_CFG=1,2;ne4:GGML_METAL_FA_VEC_CFG=1,4"
export INKLING2_SWEEP_EXTRA_DEPTH="0"
echo "r34-c5-local-gate: start $(date -u +%FT%TZ) checkout $(git rev-parse HEAD), harness $(shasum -a 256 "$L/work/run_ab_sync.sh" | cut -c1-64) patch $(shasum -a 256 "$K" | cut -c1-64), depth sweep 0 + three FA_VEC arms at depth 0, one repetition"
bash "$L/work/run_ab_sync.sh" 2>&1 | tee "$L/run.out"
rc=${PIPESTATUS[0]}
for f in "$L"/out/server-sweep-d0.log "$L"/out/server-sweep-x-*.log; do
  [[ -f "$f" ]] || continue
  b="$(basename "$f" .log)"
  echo "GATE_RECORDS $b FA_VEC_PICK count=$(grep -c '^FA_VEC_PICK' "$f" || true)"
  grep -h '^FA_VEC_PICK' "$f" | sort -u | head -6 | sed "s/^/GATE_LINE $b /"
done
echo "GATE_RECORDS results ids_identical=true count=$(grep -c '"ids_identical": true' "$L/run.out" || true) ids_identical=false count=$(grep -c '"ids_identical": false' "$L/run.out" || true)"
grep -o '"tag": "[^"]*"' "$L/run.out" | sort -u | sed 's/^/GATE_TAG /'
echo "r34-c5-local-gate: harness rc=$rc end $(date -u +%FT%TZ)"
exit $rc
