#!/usr/bin/env bash
# Round-45 (M6B-NS c11) local gate (written 2026-12-15T22:48Z; modelled on the round-41 gate script): the harness in the JOB's configuration
# on this machine - the A/B mode at depth 0 (INKLING2_AB_D0=1) with ONE binary (the standing bundle 41ad949f4e90: its seventeen patches, no new
# patch) and NINE environment cells of INKLING2_NEW_ENV (kept with the selector unset; cg; f16t; f16c; mk; mkc; f4t; f4c; g64 - the
# GGML_METAL_IQ2XXS_MV selector modes of dspark-iq2kernel-cgoh.patch never measured on an M6 node), one repetition, no settle. Every cell carries
# the round-42 kept environment (GGML_METAL_MUL_MV_SMALL_K=128 GGML_METAL_MUL_MV_NSG=1) and GGML_METAL_C6_DISPATCH=1.
# What it must show (the script exits non-zero otherwise): rc=0, one `done (failed arms: 0)` line, no FATAL; every run with the ids line
# 280359ac9279c7e0; the depth-0 runs old-d0 and new-<label>-d0 for the nine labels present; the C6PROOF line in every new-<label>-d0 server
# log (the kept state carries the c6 switch and the round-42 shape); the kernel's own proof line IQ2XXS_MV_TUNING variant=<v> ... selected=1 in
# every new-<label>-d0 server log naming the cell's knob value as given (kept -> cg_oh, the M6 default of the kept binary; old -> no such line).
# sync-main must be clean except its README (evals/inkling2-metal-hillclimb/fleet/README.md is a record file, never a build input).
# Build and correctness only - the local tokens/s never count (the campaign's standing rule). Run from anywhere.
# Log: r34-local/gate-m6c11/correctness.log (the script is started in the background and read at a later pass).
set -uo pipefail
S=/Users/jdumay/skippy-fleet-hillclimb
L="$S/r34-local/gate-m6c11"
SK="$S/sync-main"
B="$S/recovery-src/bundles/41ad949f4e90"      # the standing bundle: the seventeen patches (the kept set, the c6 patch, the dormant c8 patch, the round-42 shape patch), the bench and the collectors
[[ -f "$B/run_ab_sync.sh" && -f "$B/bench_dspark.py" && -f "$B/dspark-c6-dispatch.patch" && -f "$B/dspark-iq2kernel-cgoh.patch" && -f "$B/dspark-mulmv-shape.patch" ]] || { echo "missing the standing bundle"; exit 90; }
grep -q 'IQ2XXS_MV_TUNING' "$B/dspark-iq2kernel-cgoh.patch" || { echo "the iq2 kernel patch has no proof line"; exit 90; }
grep -q 'MUL_MV_TUNING' "$B/dspark-mulmv-shape.patch" || { echo "the mul_mv shape patch has no proof line"; exit 90; }
[[ "$(ls "$B"/dspark-*.patch | wc -l | tr -d ' ')" == "17" ]] || { echo "the bundle has not 17 patches"; exit 90; }
rm -rf "$L/work" "$L/out"
mkdir -p "$L/work" "$L/out"
ln -s "$S/worktree/target/inkling2-ab/models" "$L/out/models"
cp "$B"/*.py "$B"/archive.txt "$L/work/"
cp "$B"/dspark-*.patch "$L/work/"       # the seventeen patches of the standing bundle (incl. the dormant c8 patch: applied, switched off)
cp "$B/run_ab_sync.sh" "$L/work/run_ab_sync.sh"
cd "$SK" || exit 90
dirty="$(git status --porcelain | grep -v '^ M evals/inkling2-metal-hillclimb/fleet/README.md$')"
[[ -z "$dirty" ]] || { echo "sync-main is not clean:"; echo "$dirty" | head -5; exit 93; }
export JIANYANG_WORK_DIR="$L/work" JIANYANG_ARTIFACT_DIR="$L/out"
export INKLING2_ARM_REPS=1 INKLING2_REPS=1 INKLING2_SETTLE_MIN=0 INKLING2_SETTLE_MAX=0
export INKLING2_CANDIDATE="m6bns-c11-local-gate" INKLING2_OLD_ENV=""
export INKLING2_NEW_ENV="kept:GGML_METAL_C6_DISPATCH=1 GGML_METAL_MUL_MV_SMALL_K=128 GGML_METAL_MUL_MV_NSG=1;cg:GGML_METAL_C6_DISPATCH=1 GGML_METAL_MUL_MV_SMALL_K=128 GGML_METAL_MUL_MV_NSG=1 GGML_METAL_IQ2XXS_MV=cg;f16t:GGML_METAL_C6_DISPATCH=1 GGML_METAL_MUL_MV_SMALL_K=128 GGML_METAL_MUL_MV_NSG=1 GGML_METAL_IQ2XXS_MV=f16t_oh;f16c:GGML_METAL_C6_DISPATCH=1 GGML_METAL_MUL_MV_SMALL_K=128 GGML_METAL_MUL_MV_NSG=1 GGML_METAL_IQ2XXS_MV=f16c_oh;mk:GGML_METAL_C6_DISPATCH=1 GGML_METAL_MUL_MV_SMALL_K=128 GGML_METAL_MUL_MV_NSG=1 GGML_METAL_IQ2XXS_MV=mk_oh;mkc:GGML_METAL_C6_DISPATCH=1 GGML_METAL_MUL_MV_SMALL_K=128 GGML_METAL_MUL_MV_NSG=1 GGML_METAL_IQ2XXS_MV=mkc_oh;f4t:GGML_METAL_C6_DISPATCH=1 GGML_METAL_MUL_MV_SMALL_K=128 GGML_METAL_MUL_MV_NSG=1 GGML_METAL_IQ2XXS_MV=f4t_oh;f4c:GGML_METAL_C6_DISPATCH=1 GGML_METAL_MUL_MV_SMALL_K=128 GGML_METAL_MUL_MV_NSG=1 GGML_METAL_IQ2XXS_MV=f4c_oh;g64:GGML_METAL_C6_DISPATCH=1 GGML_METAL_MUL_MV_SMALL_K=128 GGML_METAL_MUL_MV_NSG=1 GGML_METAL_IQ2XXS_MV=g64_oh"
export INKLING2_PATCHES="dspark-opprofile.patch dspark-fusionstats.patch dspark-chunking.patch dspark-unfused.patch dspark-classrun.patch dspark-fusion3d.patch dspark-widebin.patch dspark-ctltanh.patch dspark-relbias.patch dspark-mixtail.patch dspark-convstore.patch dspark-iq2kernel-cgoh.patch dspark-iq2xxs-m1-default.patch dspark-iq2xxs-m2-default.patch dspark-c6-dispatch.patch dspark-c8-layout.patch dspark-mulmv-shape.patch"
export INKLING2_AB_D0=1 INKLING2_AB_ENV_ONLY=0 INKLING2_SWEEP=0 INKLING2_CTX=4096 INKLING2_PORT=19593
export INKLING2_DEPTH_SWEEP="" INKLING2_SWEEP_EXTRA="" INKLING2_SWEEP_EXTRA_DEPTH=0 INKLING2_SWEEP_ROUNDS=1
echo "r45-c11-local-gate: start $(date -u +%FT%TZ) checkout $(git rev-parse HEAD), harness $(shasum -a 256 "$L/work/run_ab_sync.sh" | cut -c1-64), patches: $(ls "$L/work"/dspark-*.patch | wc -l | tr -d ' ')"
bash "$L/work/run_ab_sync.sh" 2>&1 | tee "$L/run.out"
rc=${PIPESTATUS[0]}
for f in "$L"/out/server-*.log; do
  [[ -f "$f" ]] || continue
  b="$(basename "$f" .log)"
  echo "GATE_RECORDS $b C6PROOF count=$(grep -c '^C6PROOF' "$f" || true) IQ2XXS_MV_TUNING count=$(grep -c 'IQ2XXS_MV_TUNING' "$f" || true)"
  grep -h 'IQ2XXS_MV_TUNING' "$f" | head -2 | sed "s/^/GATE_LINE $b /"
done
echo "GATE_RECORDS results ids_identical=true count=$(grep -c '"ids_identical": true' "$L/run.out" || true) ids_identical=false count=$(grep -c '"ids_identical": false' "$L/run.out" || true)"
grep -o '"tag": "[^"]*"' "$L/run.out" | sort -u | sed 's/^/GATE_TAG /'
echo "r45-c11-local-gate: harness rc=$rc end $(date -u +%FT%TZ)"
# ---- the verdict, from the gate's own files ------------------------------------------------------------------------
/usr/bin/python3 - "$L" "$rc" <<'PYEOF'
import glob, json, os, re, sys
L, rc = sys.argv[1], int(sys.argv[2])
REF = '280359ac9279c7e0'
WANT = {'kept': 'cg_oh', 'cg': 'cg', 'f16t': 'f16t_oh', 'f16c': 'f16c_oh', 'mk': 'mk_oh', 'mkc': 'mkc_oh', 'f4t': 'f4t_oh', 'f4c': 'f4c_oh', 'g64': 'g64_oh'}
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
if not recs:
    problems.append('no RAWRESULT record')
for t, r in recs.items():
    if r.get('ids_sha') != [REF]:
        problems.append('ids of %s: %s' % (t, r.get('ids_sha')))
    if not t.startswith('warmup') and str(r.get('depth')) != '0' and not t.endswith('-d7'):
        problems.append('%s: depth %s (0 expected)' % (t, r.get('depth')))
want_tags = ['old-d0'] + ['new-%s-d0' % k for k in WANT]
for t in want_tags:
    if t not in recs:
        problems.append('no %s run among %s' % (t, sorted(recs)))
proof = {}
for f in sorted(glob.glob(os.path.join(L, 'out', 'server-*.log'))):
    tag = os.path.basename(f)[len('server-'):-len('.log')]
    txt = open(f, errors='replace').read().split('\n')
    proof[tag] = (sum(1 for s in txt if s.startswith('C6PROOF')), [s for s in txt if 'IQ2XXS_MV_TUNING' in s])
for lab, var in WANT.items():
    t = 'new-%s-d0' % lab
    n6, lines = proof.get(t, (0, []))
    print('GATE_PROOF %s: C6PROOF %d, IQ2XXS_MV_TUNING %d: %s' % (t, n6, len(lines), ' | '.join(x.strip()[:120] for x in lines[:2])))
    if n6 < 1:
        problems.append('%s: no C6PROOF line in its server log (the kept state carries the c6 switch)' % t)
    if len(lines) < 1:
        problems.append('%s: no IQ2XXS_MV_TUNING proof line in its server log' % t)
    elif not any((('variant=%s ' % var) in x and x.rstrip().endswith('selected=1')) for x in lines):
        problems.append('%s: no proof line names the variant %s with selected=1 among %s' % (t, var, [x.strip()[:90] for x in lines[:2]]))
n6, lo = proof.get('old-d0', (0, []))
if n6 != 0:
    problems.append('old-d0 carries a C6PROOF line (the fixed stack has no c6 switch)')
if lo:
    problems.append('old-d0 carries an IQ2XXS_MV_TUNING line (the fixed stack prints none)')
for t in sorted(recs):
    print('GATE_IDS %s %s' % (t, recs.get(t, {}).get('ids_sha')))
if problems:
    print('GATE VERDICT FAIL: ' + ' | '.join(problems))
    sys.exit(1)
print('GATE VERDICT PASS')
PYEOF
v=$?
echo "r45-c11-local-gate: verdict rc=$v"
exit $v
