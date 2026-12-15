#!/usr/bin/env bash
# Round-40 (M6B-NS c3) local gate (written 2026-12-15T08:38Z, modelled on r34-local/gate-c8/run.sh): the harness in the JOB's configuration
# on this machine - the sweep mode at depth 0 with ONE instrumented arm (node: GGML_METAL_C6_DISPATCH=1 GGML_METAL_NODE_PROFILE=8) on the
# candidate binary = the kept set plus the c6 patch with GGML_METAL_C6_DISPATCH=1, one repetition. The op-level node-profile instrumentation
# patch dspark-nodeprof.patch (3 hunks in ggml/src/ggml-metal/ggml-metal-context.m, the patch of the M3 c3 round, bundle e00741379c76) is
# applied LAST, after the sixteen patches of the bundle a09550286976 - the c6 patch (28 hunks) touches the same file, which is what this gate
# must show first. The harness file run_ab_sync.sh is the one of the e00741379c76 bundle: byte-identical to the a09550286976 one plus the two
# lines that dump the NODEPROF records into the job log (diff read at 08:36Z: lines 407-408); the bench, the collectors and archive.txt are
# byte-identical between the two bundles (cmp at 08:36Z).
# What it must show (the script exits non-zero otherwise): rc=0, one `done (failed arms: 0)` line, no FATAL; every run with the ids line
# 280359ac9279c7e0 at depth 0; the C6PROOF line in the server logs of the depth-0 runs (the kept state; the depth-7 warm-up is not held to it); for both node runs a NODEPROF count
# above zero and a dumped block with a NODEPROF_DUMP header and at least 200 NODEPROF lines.
# sync-main must be clean except its README (evals/inkling2-metal-hillclimb/fleet/README.md is a record file, never a build input).
# Build and correctness only - the local tokens/s never count (the campaign's standing rule). Run from anywhere.
# Log: r34-local/gate-m6c3/correctness.log (the script is started in the background and read at a later pass).
set -uo pipefail
S=/Users/jdumay/skippy-fleet-hillclimb
L="$S/r34-local/gate-m6c3"
SK="$S/sync-main"
B="$S/recovery-src/bundles/a09550286976"      # the standing bundle: the sixteen patches (the kept set, the c6 patch, the dormant c8 patch), the bench and the collectors
E="$S/recovery-src/bundles/e00741379c76"      # the M3 c3 bundle: the node-profile patch and the harness that dumps its records
NP="$E/dspark-nodeprof.patch"
[[ -f "$B/run_ab_sync.sh" && -f "$B/bench_dspark.py" && -f "$B/dspark-c6-dispatch.patch" ]] || { echo "missing the standing bundle"; exit 90; }
[[ -f "$NP" && -f "$E/run_ab_sync.sh" ]] || { echo "missing the node-profile patch or its harness"; exit 90; }
grep -q "^    dump_tail 'NODEPROF' 700" "$E/run_ab_sync.sh" || { echo "the e00741379c76 harness has no NODEPROF dump"; exit 90; }
rm -rf "$L/work" "$L/out"
mkdir -p "$L/work" "$L/out"
ln -s "$S/worktree/target/inkling2-ab/models" "$L/out/models"
cp "$B"/*.py "$B"/archive.txt "$L/work/"
cp "$B"/dspark-*.patch "$L/work/"       # the sixteen patches of the standing bundle
cp "$NP" "$L/work/dspark-nodeprof.patch"
cp "$E/run_ab_sync.sh" "$L/work/run_ab_sync.sh"
cd "$SK" || exit 90
dirty="$(git status --porcelain | grep -v '^ M evals/inkling2-metal-hillclimb/fleet/README.md$')"
[[ -z "$dirty" ]] || { echo "sync-main is not clean:"; echo "$dirty" | head -5; exit 93; }
export JIANYANG_WORK_DIR="$L/work" JIANYANG_ARTIFACT_DIR="$L/out"
export INKLING2_ARM_REPS=1 INKLING2_REPS=1 INKLING2_SETTLE_MIN=0 INKLING2_SETTLE_MAX=0
export INKLING2_CANDIDATE="m6bns-c3-local-gate" INKLING2_NEW_ENV="kept:GGML_METAL_C6_DISPATCH=1" INKLING2_OLD_ENV=""
export INKLING2_PATCHES="dspark-opprofile.patch dspark-fusionstats.patch dspark-chunking.patch dspark-unfused.patch dspark-classrun.patch dspark-fusion3d.patch dspark-widebin.patch dspark-ctltanh.patch dspark-relbias.patch dspark-mixtail.patch dspark-convstore.patch dspark-iq2kernel-cgoh.patch dspark-iq2xxs-m1-default.patch dspark-iq2xxs-m2-default.patch dspark-c6-dispatch.patch dspark-c8-layout.patch dspark-nodeprof.patch"
export INKLING2_AB_D0=1 INKLING2_AB_ENV_ONLY=0 INKLING2_SWEEP=0 INKLING2_CTX=4096 INKLING2_PORT=19589
export INKLING2_DEPTH_SWEEP=0 INKLING2_SWEEP_EXTRA="node:GGML_METAL_C6_DISPATCH=1 GGML_METAL_NODE_PROFILE=8" INKLING2_SWEEP_EXTRA_DEPTH=0 INKLING2_SWEEP_ROUNDS=1
echo "r40-c3-local-gate: start $(date -u +%FT%TZ) checkout $(git rev-parse HEAD), harness $(shasum -a 256 "$L/work/run_ab_sync.sh" | cut -c1-64), patches: $(ls "$L/work"/dspark-*.patch | wc -l | tr -d ' '), nodeprof $(shasum -a 256 "$NP" | cut -c1-64); sweep mode at depth 0 with ONE instrumented arm (node), one repetition"
bash "$L/work/run_ab_sync.sh" 2>&1 | tee "$L/run.out"
rc=${PIPESTATUS[0]}
for f in "$L"/out/server-*.log; do
  [[ -f "$f" ]] || continue
  b="$(basename "$f" .log)"
  echo "GATE_RECORDS $b C6PROOF count=$(grep -c '^C6PROOF' "$f" || true) NODEPROF count=$(grep -c '^NODEPROF' "$f" || true) DUMP count=$(grep -c '^NODEPROF_DUMP' "$f" || true)"
  grep -h '^C6PROOF' "$f" | head -2 | sed "s/^/GATE_LINE $b /"
  grep -h '^NODEPROF_DUMP' "$f" | tail -1 | sed "s/^/GATE_LINE $b /"
done
echo "GATE_RECORDS results ids_identical=true count=$(grep -c '"ids_identical": true' "$L/run.out" || true) ids_identical=false count=$(grep -c '"ids_identical": false' "$L/run.out" || true)"
grep -o '"tag": "[^"]*"' "$L/run.out" | sort -u | sed 's/^/GATE_TAG /'
grep '^RECORDS ' "$L/run.out" | sed 's/^/GATE_DUMP /'
echo "r40-c3-local-gate: harness rc=$rc end $(date -u +%FT%TZ)"
# ---- the verdict, from the gate's own files ------------------------------------------------------------------------
/usr/bin/python3 - "$L" "$rc" <<'PYEOF'
import glob, json, os, re, sys
L, rc = sys.argv[1], int(sys.argv[2])
REF = '280359ac9279c7e0'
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
    if not t.startswith('warmup') and str(r.get('depth')) != '0':   # the warm-up run is the harness's own depth-7 run
        problems.append('%s: depth %s (0 expected)' % (t, r.get('depth')))
node_runs = sorted(t for t in recs if t.startswith('sweep-x-node-d0'))
if len(node_runs) < 1:
    problems.append('no node run among %s' % sorted(recs))
# the dumped NODEPROF blocks of the job log: RECORDS_BEGIN <run> NODEPROF ... RECORDS_END
blocks, cur = {}, None
for s in out.split('\n'):
    if s.startswith('RECORDS_BEGIN '):
        p = s.split(' ')
        if p[2] == 'NODEPROF':
            cur = p[1][len('server-'):] if p[1].startswith('server-') else p[1]   # the server log's name carries the server- prefix
            blocks[cur] = []
        else:
            cur = None
    elif s.startswith('RECORDS_END '):
        cur = None
    elif cur is not None:
        blocks[cur].append(s)
counts = {}
for s in out.split('\n'):
    m = re.match(r'^RECORDS (\S+) NODEPROF count=(\d+)$', s)
    if m:
        k = m.group(1)
        counts[k[len('server-'):]] = int(m.group(2))
for t in node_runs:
    if counts.get(t, 0) <= 0:
        problems.append('%s: NODEPROF count %s in the job log' % (t, counts.get(t)))
    blk = blocks.get(t, [])
    heads = [x for x in blk if x.startswith('NODEPROF_DUMP ')]
    n_lines = sum(1 for x in blk if x.startswith('NODEPROF op='))
    print('GATE_PROOF %s: dumped block %d lines, NODEPROF op lines %d, NODEPROF_DUMP headers %d, tail header %s' % (t, len(blk), n_lines, len(heads), heads[-1][:150] if heads else None))
    if not heads:
        problems.append('%s: no NODEPROF_DUMP header in the dumped block' % t)
    if n_lines < 200:
        problems.append('%s: %d NODEPROF op lines in the dumped block (want at least 200)' % (t, n_lines))
c6 = {}
for f in sorted(glob.glob(os.path.join(L, 'out', 'server-*.log'))):
    tag = os.path.basename(f)[len('server-'):-len('.log')]
    txt = open(f, errors='replace').read().split('\n')
    c6[tag] = [s for s in txt if s.startswith('C6PROOF')]
print('GATE_PROOF C6PROOF lines per server log: %s' % ', '.join('%s=%d' % (k, len(v)) for k, v in sorted(c6.items())))
for t in sorted(recs):
    if t.startswith('sweep-') and '-d0' in t and len(c6.get(t, [])) < 1:
        problems.append('%s: no C6PROOF line in its server log (the kept state carries the c6 switch)' % t)
for t in sorted(recs):
    print('GATE_IDS %s %s' % (t, recs.get(t, {}).get('ids_sha')))
if problems:
    print('GATE VERDICT FAIL: ' + ' | '.join(problems))
    sys.exit(1)
print('GATE VERDICT PASS')
PYEOF
v=$?
echo "r40-c3-local-gate: verdict rc=$v"
exit $v
