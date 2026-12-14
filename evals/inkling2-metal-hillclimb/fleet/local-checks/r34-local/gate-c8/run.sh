#!/usr/bin/env bash
# Round-34 c8 local gate (written 2026-12-14T14:34Z, modelled on r34-local/gate-c7/run.sh): the c1 bundle's harness (run_ab_sync.sh, unmodified)
# in the JOB's configuration on this machine - the A/B mode with THREE variants of the ONE candidate binary (kept: the kept tree + the c6 patch,
# no c6 switch; c6: GGML_METAL_C6_DISPATCH=1 = the climb's kept state; c8: the c6 switch AND INKLING2_C8_LAYOUT=1 = the candidate), with the
# depth-0 arms, one repetition. The c8 candidate patch dspark-c8-layout.patch (the builder only: the mix slices served by layout, no copy
# where the view is contiguous, a channel-major mix result for more than one query) is applied LAST, after the fourteen patches of the c1
# bundle and the c6 patch (Part A 'Round 34, climb round c8' in record/FLEET.md, registered at 14:18:11Z before this gate and before the spec).
# What it must show (the script exits non-zero otherwise): rc=0, `done (failed arms: 0)`, no FATAL; the runs each with the run's ids line
# 280359ac9279c7e0; the C6PROOF line - exactly ONE in the new-c6-d0 and in the new-c8-d0 arm's server logs with the SAME c6 step numbers,
# and NONE in the kept and old arms; the C8PROOF line - at least one in new-c8-d0 and in new-c8-d7, identical inside a run, counts not 0 and 0
# and equal to the registered 79 and 120, and NONE in every other run.
# Build and correctness only - the local tokens/s never count (the campaign's standing rule). Run from anywhere. Log: r34-local/gate-c8/correctness.log
set -uo pipefail
S=/Users/jdumay/skippy-fleet-hillclimb
L="$S/r34-local/gate-c8"
SK="$S/sync-main"
B="$S/recovery-src/bundles/e56817b4c437"     # the c1 bundle: the round-30 harness + the c2 derivation, the fourteen patches, the bench and the collectors
K6="$S/recovery-src/climb-c6/dspark-c6-dispatch.patch"   # the c6 patch (kept: the climb state the c8 patch applies on)
K="$S/recovery-src/climb-c8/dspark-c8-layout.patch"     # the c8 candidate patch (the builder only: the layout class, its switch INKLING2_C8_LAYOUT and the C8PROOF line)
[[ -f "$B/run_ab_sync.sh" && -f "$B/bench_dspark.py" ]] || { echo "missing the c1 bundle"; exit 90; }
[[ -f "$K6" ]] || { echo "missing the c6 patch"; exit 90; }
[[ -f "$K" ]] || { echo "missing the c8 candidate patch"; exit 90; }
rm -rf "$L/work" "$L/out"
mkdir -p "$L/work" "$L/out"
ln -s "$S/worktree/target/inkling2-ab/models" "$L/out/models"
cp "$B"/*.py "$B"/archive.txt "$L/work/"
cp "$B"/dspark-*.patch "$L/work/"       # the fourteen patches of the kept set
cp "$K6" "$L/work/dspark-c6-dispatch.patch"
cp "$K" "$L/work/dspark-c8-layout.patch"
cp "$B/run_ab_sync.sh" "$L/work/run_ab_sync.sh"
cd "$SK" || exit 90
[[ -z "$(git status --porcelain)" ]] || { echo "sync-main is not clean:"; git status --porcelain | head -5; exit 93; }
export JIANYANG_WORK_DIR="$L/work" JIANYANG_ARTIFACT_DIR="$L/out"
export INKLING2_ARM_REPS=1 INKLING2_REPS=1 INKLING2_SETTLE_MIN=0 INKLING2_SETTLE_MAX=0
export INKLING2_CANDIDATE="m3uns-c8-local-gate" INKLING2_NEW_ENV="kept:;c6:GGML_METAL_C6_DISPATCH=1;c8:GGML_METAL_C6_DISPATCH=1 INKLING2_C8_LAYOUT=1" INKLING2_OLD_ENV=""
export INKLING2_PATCHES="dspark-opprofile.patch dspark-fusionstats.patch dspark-chunking.patch dspark-unfused.patch dspark-classrun.patch dspark-fusion3d.patch dspark-widebin.patch dspark-ctltanh.patch dspark-relbias.patch dspark-mixtail.patch dspark-convstore.patch dspark-iq2kernel-cgoh.patch dspark-iq2xxs-m1-default.patch dspark-iq2xxs-m2-default.patch dspark-c6-dispatch.patch dspark-c8-layout.patch"
export INKLING2_AB_D0=1 INKLING2_AB_ENV_ONLY=0 INKLING2_SWEEP=0 INKLING2_CTX=4096 INKLING2_PORT=19588
export INKLING2_DEPTH_SWEEP="" INKLING2_SWEEP_EXTRA="" INKLING2_SWEEP_EXTRA_DEPTH="0"
echo "r34-c8-local-gate: start $(date -u +%FT%TZ) checkout $(git rev-parse HEAD), harness $(shasum -a 256 "$L/work/run_ab_sync.sh" | cut -c1-64) patches c6 $(shasum -a 256 "$K6" | cut -c1-64) c8 $(shasum -a 256 "$K" | cut -c1-64), A/B mode: three variants (kept, c6, c8) with the depth-0 arms, one repetition"
bash "$L/work/run_ab_sync.sh" 2>&1 | tee "$L/run.out"
rc=${PIPESTATUS[0]}
for f in "$L"/out/server-*.log; do
  [[ -f "$f" ]] || continue
  b="$(basename "$f" .log)"
  echo "GATE_RECORDS $b C6PROOF count=$(grep -c '^C6PROOF' "$f" || true) C8PROOF count=$(grep -c '^C8PROOF' "$f" || true)"
  grep -h '^C6PROOF' "$f" | head -2 | sed "s/^/GATE_LINE $b /"
  grep -h '^C8PROOF' "$f" | head -2 | sed "s/^/GATE_LINE $b /"
done
echo "GATE_RECORDS results ids_identical=true count=$(grep -c '"ids_identical": true' "$L/run.out" || true) ids_identical=false count=$(grep -c '"ids_identical": false' "$L/run.out" || true)"
grep -o '"tag": "[^"]*"' "$L/run.out" | sort -u | sed 's/^/GATE_TAG /'
echo "r34-c8-local-gate: harness rc=$rc end $(date -u +%FT%TZ)"
# ---- the verdict, from the gate's own files ------------------------------------------------------------------------
/usr/bin/python3 - "$L" "$rc" <<'PYEOF'
import glob, json, os, re, sys
L, rc = sys.argv[1], int(sys.argv[2])
REF = '280359ac9279c7e0'
ARMS = ['old-d7', 'new-kept-d7', 'new-kept-d0', 'new-c6-d7', 'new-c6-d0', 'new-c8-d7', 'new-c8-d0', 'old-d0']
WARM = ['warmup-kept', 'warmup-c6', 'warmup-c8']
problems = []
out = open(os.path.join(L, 'run.out'), errors='replace').read()
if rc != 0:
    problems.append('harness rc=%d' % rc)
if 'FATAL' in out:
    problems.append('FATAL in the harness output')
if sum(1 for s in out.split('\n') if s.endswith('] done (failed arms: 0)')) != 1:
    problems.append('no single `done (failed arms: 0)` line')
recs = {}
for s in out.split('\n'):
    m = re.match(r'^RAWRESULT result-(\S+) INKLING2_RESULT (\{.*\})$', s)
    if m:
        recs[m.group(1)] = json.loads(m.group(2))
if sorted(recs) != sorted(ARMS + WARM):
    problems.append('runs %s, expected %s' % (sorted(recs), sorted(ARMS + WARM)))
for t, r in recs.items():
    if r.get('ids_sha') != [REF]:
        problems.append('ids of %s: %s' % (t, r.get('ids_sha')))
    want = '0' if t.endswith('-d0') else '7'
    if str(r.get('depth')) != want or r.get('reps') != 1:
        problems.append('%s: depth %s reps %s' % (t, r.get('depth'), r.get('reps')))
proof, proof8, c6step = {}, {}, {}
for f in sorted(glob.glob(os.path.join(L, 'out', 'server-*.log'))):
    tag = os.path.basename(f)[len('server-'):-len('.log')]
    txt = open(f, errors='replace').read().split('\n')
    proof[tag] = [s for s in txt if s.startswith('C6PROOF')]
    proof8[tag] = [s for s in txt if s.startswith('C8PROOF')]
    n, n8 = len(proof[tag]), len(proof8[tag])
    if tag in ('new-c6-d0', 'new-c8-d0'):
        if n != 1:
            problems.append('%s carries %d C6PROOF lines (exactly one expected)' % (tag, n))
        else:
            m = re.search(r'step_dispatches=(\d+) step_elided=(\d+) step_c6_groups=(\d+) step_c6_elided=(\d+)', proof[tag][0])
            if not m:
                problems.append('the C6PROOF line of %s has no step counters' % tag)
            else:
                d, e, g, ge = map(int, m.groups())
                c6step[tag] = (g, ge)
                if not (g > 0 and ge > 0):
                    problems.append('the C6PROOF reduction of %s is not positive: %s' % (tag, proof[tag][0][-160:]))
    elif n != 0:
        problems.append('%s carries %d C6PROOF lines (the switch is off there)' % (tag, n))
    if tag in ('new-c8-d0', 'new-c8-d7'):
        lines8 = set(proof8[tag])
        if n8 < 1:
            problems.append('%s carries %d C8PROOF lines (at least one expected)' % (tag, n8))
        elif len(lines8) != 1:
            problems.append('%s carries differing C8PROOF lines: %s' % (tag, sorted(lines8)[:3]))
        else:
            m = re.search(r'a1=(\d+) a2=(\d+) n_tokens=1$', proof8[tag][0])
            if not m:
                problems.append('the C8PROOF line has no a1/a2 counters: %s' % proof8[tag][0][-160:])
            else:
                a1, a2 = map(int, m.groups())
                print('GATE_PROOF %s: a1 %d a2 %d (lines %d)' % (tag, a1, a2, n8))
                if a1 == 0 and a2 == 0:
                    problems.append('%s: the C8PROOF counts are 0 and 0' % tag)
                if (a1, a2) != (79, 120):
                    problems.append('%s: the C8PROOF counts %d and %d differ from the registered 79 and 120' % (tag, a1, a2))
    elif n8 != 0:
        problems.append('%s carries %d C8PROOF lines (the c8 switch is off there)' % (tag, n8))
if len(c6step) == 2 and c6step['new-c6-d0'] != c6step['new-c8-d0']:
    problems.append('the c6 step numbers differ between the c6 and the c8 arm: %s against %s' % (c6step['new-c6-d0'], c6step['new-c8-d0']))
elif len(c6step) == 2:
    print('GATE_PROOF c6 step numbers identical in the c6 and the c8 arm: groups %d elided %d' % c6step['new-c6-d0'])
print('GATE_PROOF C6PROOF lines per run: %s' % ', '.join('%s=%d' % (k, len(v)) for k, v in sorted(proof.items())))
print('GATE_PROOF C8PROOF lines per run: %s' % ', '.join('%s=%d' % (k, len(v)) for k, v in sorted(proof8.items())))
print('GATE_IDS %s %s' % (t, recs.get(t, {}).get('ids_sha')))
if problems:
    print('GATE VERDICT FAIL: ' + ' | '.join(problems))
    sys.exit(1)
print('GATE VERDICT PASS')
PYEOF
v=$?
echo "r34-c8-local-gate: verdict rc=$v"
exit $v
