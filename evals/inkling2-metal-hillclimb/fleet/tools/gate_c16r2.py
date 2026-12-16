#!/usr/bin/python3
"""gate_c16r2.py - the local gate of the round-48 REVISED spec r2 (M6B-NS c16 r2): proves BEHAVIOURALLY that the harness of the bundle
58f0be0e2673 schedules the instrumented INKLING2_SWEEP_EXTRA arm under the r2 env (INKLING2_DEPTH_SWEEP 0) and does NOT under the first
spec's env (INKLING2_DEPTH_SWEEP empty) - the fault of the first job job_cq8ejt68qhkq13k (RECORDS 0), which the first gate never proved.
Checks: (1) the bundle's run_ab_sync.sh is byte-identical to the member of BUNDLE.tar.xz and the first gate's log still ends GATE_RUN_EXIT 0;
(2) the depth-sweep guard occurs once and the extracted if-part (the guard line up to the records comment, closed with fi) passes bash -n;
(3) the if-part run (from the harness's own DEPTH_SWEEP assignment) with a stub run_bench under the FIRST spec's env schedules no sweep-x arm (the proof that the check discriminates);
(4) the same under the r2 env schedules sweep-x-unf-d0 and sweep-x-unf-d0-r2 once each at depth 0 with the two switches as whole env items,
plus the warm-up and the three plain sweep-d0 runs (6 runs in all) - under /bin/bash and under the homebrew bash when present; (5) the reader tools/m6bns_unfused.py self-tests.
Writes r34-local/gate-m6c16r2/correctness.log and the sidecar scheduling.json (the tested INKLING2_DEPTH_SWEEP, the sha256 of the tested
INKLING2_SWEEP_EXTRA, the tested INKLING2_SWEEP_EXTRA_DEPTH); prints GATE VERDICT PASS or FAIL. No env value is printed."""
import hashlib, json, os, re, subprocess, sys, tarfile, time
ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
NEW = ROOT + '/recovery-src/bundles/58f0be0e2673'
OUT = ROOT + '/r34-local/gate-m6c16r2'
FIRST = ROOT + '/recovery-src/specs/m6bns-c16-m6b.json'
lines, failed = [], 0


def check(name, ok, detail=''):
    global failed
    failed += 0 if ok else 1
    lines.append('%s - %s%s' % ('ok' if ok else 'FAIL', name, (': ' + detail) if detail else ''))
    print(lines[-1])


src = open(NEW + '/run_ab_sync.sh').read()
sha = hashlib.sha256(src.encode()).hexdigest()
with tarfile.open(NEW + '/BUNDLE.tar.xz', 'r:xz') as t:
    m = t.getmember('run_ab_sync.sh') if 'run_ab_sync.sh' in t.getnames() else [x for x in t.getnames() if x.endswith('run_ab_sync.sh')][0]
    member = t.extractfile(m).read()
g0 = open(ROOT + '/r34-local/gate-m6c16/correctness.log').read().rstrip('\n').split('\n')
check('1 the bundle run_ab_sync.sh equals its BUNDLE.tar.xz member (sha256 %s) and the first gate still ends GATE_RUN_EXIT 0' % sha[:16],
      member == src.encode() and g0[-1].startswith('GATE_RUN_EXIT 0 ') and g0[-2].startswith('GATE VERDICT PASS'), g0[-1][:60])

ASSIGN = 'DEPTH_SWEEP="${INKLING2_DEPTH_SWEEP:-}"\n'
GUARD = 'if [[ -n "$DEPTH_SWEEP" ]]; then\n'
RECS = "  # the instrumented arms' records:"
check('2a the depth-sweep assignment and guard occur exactly once each, in that order, before the records comment',
      src.count(ASSIGN) == 1 and src.count(GUARD) == 1 and src.count(RECS) == 1 and src.index(ASSIGN) < src.index(GUARD) < src.index(RECS))
part = src[src.index(ASSIGN):src.index(RECS)] + 'fi\n'
check('2b the extracted if-part (the harness assignment and guard up to the records comment, closed with fi) passes bash -n',
      subprocess.run(['/bin/bash', '-n'], input=part, text=True, capture_output=True).returncode == 0)

spec = json.load(open(FIRST))
env0 = spec['runtime']['env']
XTRA, XDEP = env0['INKLING2_SWEEP_EXTRA'], env0['INKLING2_SWEEP_EXTRA_DEPTH']
assert env0['INKLING2_DEPTH_SWEEP'] == '' and XDEP == '0'
STUB = ('set -uo pipefail\nlog() { echo "LOG $*"; }\nrun_bench() { echo "RUN_BENCH tag=$2 depth=$3 env=$4"; }\n'
        'SERVER_NEW=x\nREPS_ARMS=3\nOLD_ENV=old\nNV=0\nVENVS=()\nFAIL=0\nSWEEP_EXTRA="${INKLING2_SWEEP_EXTRA:-}"\n')


def schedule(bash, depth_sweep):
    e = dict(os.environ, INKLING2_SWEEP_EXTRA=XTRA, INKLING2_DEPTH_SWEEP=depth_sweep, INKLING2_SWEEP_EXTRA_DEPTH=XDEP)
    r = subprocess.run([bash], input=STUB + part + 'echo "END FAIL=$FAIL"\n', text=True, capture_output=True, env=e)
    return r.returncode, [l for l in r.stdout.split('\n') if l.startswith('RUN_BENCH ')], r.stderr[-200:]


BASHES = ['/bin/bash'] + (['/opt/homebrew/bin/bash'] if os.path.exists('/opt/homebrew/bin/bash') else [])
for b in BASHES:
    rc, rb, err = schedule(b, '')
    check('3 %s: under the FIRST spec env (INKLING2_DEPTH_SWEEP empty) the if-part schedules NO run at all' % b, rc == 0 and rb == [], '%d runs %s' % (len(rb), err))
for b in BASHES:
    rc, rb, err = schedule(b, '0')
    tags = [x.split(' env=')[0] for x in rb]
    x = [x for x in rb if ' tag=sweep-x-unf-d0 ' in x or ' tag=sweep-x-unf-d0-r2 ' in x]
    envs = [x.split(' env=', 1)[1].split(' ') for x in x]
    check('4a %s: under the r2 env (INKLING2_DEPTH_SWEEP 0) the if-part schedules sweep-x-unf-d0 and sweep-x-unf-d0-r2 ONCE each at depth 0' % b,
          rc == 0 and tags.count('RUN_BENCH tag=sweep-x-unf-d0 depth=0') == 1 and tags.count('RUN_BENCH tag=sweep-x-unf-d0-r2 depth=0') == 1
          and tags.count('RUN_BENCH tag=warmup-sweep depth=7') == 1 and all(tags.count('RUN_BENCH tag=sweep-d0%s depth=0' % r) == 1 for r in ('', '-r2', '-r3'))
          and len(rb) == 6,
          ' '.join(t.replace('RUN_BENCH tag=', '') for t in tags))
    check('4b %s: both instrumented runs carry SKIPPY_PIPELAT=1 and SKIPPY_OPUNFUSED=1 and GGML_METAL_C6_DISPATCH=1 as whole env items' % b,
          len(envs) == 2 and all({'SKIPPY_PIPELAT=1', 'SKIPPY_OPUNFUSED=1', 'GGML_METAL_C6_DISPATCH=1'} <= set(e) for e in envs))

st = subprocess.run(['/usr/bin/python3', ROOT + '/tools/m6bns_unfused.py', '--selftest'], capture_output=True, text=True)
check('5 the reader tools/m6bns_unfused.py self-tests (rc 0, SELFTEST OK)', st.returncode == 0 and st.stdout.startswith('SELFTEST OK'), st.stdout[:60])

os.makedirs(OUT, mode=0o700, exist_ok=True)
side = {'INKLING2_DEPTH_SWEEP': '0', 'sweep_extra_sha256': hashlib.sha256(XTRA.encode()).hexdigest(), 'INKLING2_SWEEP_EXTRA_DEPTH': XDEP,
        'switches': ['SKIPPY_PIPELAT=1', 'SKIPPY_OPUNFUSED=1'], 'spec_env_source': 'recovery-src/specs/m6bns-c16-m6b.json (INKLING2_SWEEP_EXTRA unchanged by r2)'}
with open(os.open(OUT + '/scheduling.json', os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'w') as f:
    f.write(json.dumps(side, indent=1, sort_keys=True) + '\n')
verdict = 'GATE VERDICT %s %s (%d checks, %d failed): the harness of 58f0be0e2673 schedules the unf arm under the r2 env and not under the first env; no binary built, no speed measured' % (
    'PASS' if failed == 0 else 'FAIL', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), len(lines), failed)
with open(OUT + '/correctness.log', 'w') as f:
    f.write('\n'.join(lines + ['r48-c16r2-local-gate: verdict rc=%d' % failed, verdict, 'GATE_RUN_EXIT %d ' % failed + time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())]) + '\n')
print(verdict)
sys.exit(0 if failed == 0 else 1)
