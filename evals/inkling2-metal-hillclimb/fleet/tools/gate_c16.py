#!/usr/bin/python3
"""gate_c16.py - the local gate of round 48 (M6B-NS c16, the unfused-dispatch structure profile): the bundle 58f0be0e2673 against its base
b4545b536a96 and the new harness record-dump block end to end with the reader. No binary is built and no speed is measured here.
Checks: (1) every member but run_ab_sync.sh is byte-identical to the base; (2) the new harness passes bash -n; (3) the record-dump block of
the new harness, run on two synthetic server logs, copies the last 80 lines at most starting OPUNFUSED per log (exactly 80 when the log holds more) between RECORDS_BEGIN and
RECORDS_END after a RECORDS count line, and copies nothing of the other record kinds; (4) the block of the BASE harness copies no
OPUNFUSED line (the fact that forces this round); (5) the reader tools/m6bns_unfused.py reads the composed job log VALID with the
expected per-step table (3 single ops of the synthetic step, 39 steps at the decode node count in 2 segments). Writes
r34-local/gate-m6c16/correctness.log and prints GATE VERDICT PASS or FAIL."""
import hashlib, io, json, os, re, subprocess, sys, tarfile, tempfile, time
ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
NEW, BASE = ROOT + '/recovery-src/bundles/58f0be0e2673', ROOT + '/recovery-src/bundles/b4545b536a96'
OUT = ROOT + '/r34-local/gate-m6c16'
lines, failed = [], 0


def check(name, ok, detail=''):
    global failed
    failed += 0 if ok else 1
    lines.append('%s - %s%s' % ('ok' if ok else 'FAIL', name, (': ' + detail) if detail else ''))
    print(lines[-1])


tnew, tbase = tarfile.open(NEW + '/BUNDLE.tar.xz', 'r:xz'), tarfile.open(BASE + '/BUNDLE.tar.xz', 'r:xz')
nn, bn = [m.name for m in tnew.getmembers()], [m.name for m in tbase.getmembers()]
check('1a member order and count equal the base (38)', nn == bn and len(nn) == 38, str(len(nn)))
changed = [n for n in nn if tnew.extractfile(n).read() != tbase.extractfile(n).read()]
check('1b only run_ab_sync.sh differs from the base', changed == ['run_ab_sync.sh'], str(changed))
man = json.load(open(NEW + '/MANIFEST.json'))
pq = [n for n in nn if n.startswith('dspark-') and n.endswith('.patch')]
check('1c the eighteen dspark patches equal the manifest queue', len(pq) == 18 and all(man['queue_sha256'][n] == hashlib.sha256(tnew.extractfile(n).read()).hexdigest() for n in pq))
check('1d the manifest names the base and the bundle id', man['derived_from'] == 'b4545b536a96' and man['bundle'] == '58f0be0e2673' and man['harness_sha256'] == hashlib.sha256(tnew.extractfile('run_ab_sync.sh').read()).hexdigest())
new, old = tnew.extractfile('run_ab_sync.sh').read().decode(), tbase.extractfile('run_ab_sync.sh').read().decode()
check('2 the new harness passes bash -n', subprocess.run(['bash', '-n', NEW + '/run_ab_sync.sh'], capture_output=True).returncode == 0)


def block(src):
    a = src.index("  # the instrumented arms' records:")
    b = src.index("    if grep -q '^OPCMD ' \"$f\"; then python3 \"$WORK/cmd_collect.py\" \"$f\" || log \"cmd_collect failed on $b\"; fi\n", a)
    b = src.index('\n', b) + 1
    b = src.index('  done\n', b) + len('  done\n')
    return src[a:b]


def run_block(src, outdir):
    d = tempfile.mkdtemp()
    os.makedirs(d + '/out', exist_ok=True)
    bdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'recovery-src', 'bundles', '58f0be0e2673')
    for c in ('timeline_collect.py', 'class_collect.py', 'cmd_collect.py'):  # the bundle's collectors, as in a real job's WORK dir
        with open(os.path.join(bdir, c)) as fi, open(os.path.join(d, c), 'w') as fo:
            fo.write(fi.read())
    for tag, n in (('server-sweep-x-unf-d0', 100), ('server-sweep-x-unf-d0-r2', 30), ('server-sweep-d0', 500)):
        with open('%s/out/%s.log' % (d, tag), 'w') as f:
            for i in range(n):
                f.write('OPUNFUSEDCTX ctx=1 compute=%d nodes=11473\n' % (i + 1))
                f.write('OPUNFUSED | ADD=%d [4096x1x1x1]=%d | MUL_MAT=%d [2304x1x1x1]=%d | MUL=%d [4096x1x48x1]=%d\n'
                        % (96 * (i + 1), 96 * (i + 1), 48 * (i + 1), 48 * (i + 1), 900 * (i + 1), 900 * (i + 1)))
            for i in range(5):
                f.write('OPPIPE ctx=1 compute=%d n_cb=1 nodes=11473 since_wake=-1.000 | wake=37.294\n' % (i + 1))
    assert '\nset -uo pipefail\n' in src  # the harness's own shell options (line 49): no -e, pipefail set
    script = 'set -uo pipefail\nlog() { echo "LOG $*"; }\nOUT=%s/out\nWORK=%s\n' % (d, d) + block(src)
    r = subprocess.run(['bash', '-c', script], capture_output=True, text=True)
    return r.returncode, r.stdout, r.stderr


def dump_lines(out, run):
    a = out.index('RECORDS_BEGIN %s OPUNFUSED\n' % run) + len('RECORDS_BEGIN %s OPUNFUSED\n' % run)
    b = out.index('RECORDS_END %s OPUNFUSED\n' % run)
    return out[a:b].split('\n')[:-1]


rc, out, err = run_block(new, OUT)
check('3a the new record block runs clean', rc == 0 and 'LOG ' not in out, err[-200:])
for run, n in (('server-sweep-x-unf-d0', 100), ('server-sweep-x-unf-d0-r2', 30)):
    ls = dump_lines(out, run)
    total, keep, first = 2 * n, min(80, 2 * n), n - min(80, 2 * n) // 2 + 1   # lines in the log, lines the tail keeps, its first compute
    check('3b %s: count line, then exactly min(80, count) OPUNFUSED lines (the LAST ones, in order) between the markers' % run,
          ('RECORDS %s OPUNFUSED count=%d\n' % (run, total)) in out and len(ls) == keep and all(l.startswith('OPUNFUSED') for l in ls)
          and ls[0].startswith('OPUNFUSEDCTX') and ls[1].startswith('OPUNFUSED |') and ls[-1].startswith('OPUNFUSED |')
          and ('compute=%d ' % first) in ls[0] and ('ADD=%d ' % (96 * n)) in ls[-1], '%d lines' % len(ls))
check('3c the plain run is not dumped and the other kinds are dumped as before', 'server-sweep-d0' not in out and out.count('RECORDS_BEGIN server-sweep-x-unf-d0 OPPIPE ') == 1 and out.count('RECORDS_END ') == 12)
rc0, out0, err0 = run_block(old, OUT)
check('4 the BASE harness copies no OPUNFUSED line', rc0 == 0 and 'OPUNFUSED' not in out0, '%d' % out0.count('OPUNFUSED'))
fd, joblog = tempfile.mkstemp(suffix='.log'); os.close(fd)
with open(joblog, 'w') as f:
    f.write('[out] KNOBPROOF tag=sweep-d0 C6PROOF compute=23 nodes=11473 streak=15 | step_nodes=11473 step_dispatches=3579 step_elided=2760 step_c6_groups=336 step_c6_elided=608 step_chunks=45\n')
    for run in ('server-sweep-x-unf-d0', 'server-sweep-x-unf-d0-r2'):
        f.write('[out] [08:00:59] bench %s (bin-new depth 0 env GGML_METAL_C6_DISPATCH=1 SKIPPY_PIPELAT=1 SKIPPY_OPUNFUSED=1) load: 0.86 0.93 1.17\n' % run)
        f.write('[out] RECORDS %s OPUNFUSED count=%d\n' % (run, 200 if run.endswith('-d0') else 60))
        a = out.index('RECORDS_BEGIN %s OPUNFUSED\n' % run); b = out.index('RECORDS_END %s OPUNFUSED\n' % run) + len('RECORDS_END %s OPUNFUSED\n' % run)
        f.write(''.join('[out] ' + l + '\n' for l in out[a:b].split('\n')[:-1]))
sys.path.insert(0, ROOT + '/tools')
import m6bns_unfused as U   # noqa: E402
res = U.read(joblog)
t = {(r['op'], tuple(r['ne'])): r['count_per_step'] for r in res['table']}
check('5 the reader reads the composed job log VALID', res['valid'], json.dumps({k: res[k] for k in ('v1', 'v2', 'v3')}, sort_keys=True)[:400])
check('5b the per-step table is the synthetic step (ADD 96, MUL_MAT 48, MUL 900 = 1044 singles, at or above the registered V3 floor of 1000)', t == {('ADD', (4096, 1, 1, 1)): 96, ('MUL_MAT', (2304, 1, 1, 1)): 48, ('MUL', (4096, 1, 48, 1)): 900} and res['v3']['single_ops_per_step'] == 1044, json.dumps(sorted(t.items())))
check('5c two segments, 68 stable steps at 11473 nodes (39 pairs in the 40-compute tail, 29 in the 30-compute one)', len(res['v2']['modal_segments']) == 2 and res['v2']['modal_count'] == 68 and res['v2']['steps'] == 68, json.dumps(res['v2'], sort_keys=True))
os.remove(joblog)
os.makedirs(OUT, mode=0o700, exist_ok=True)
verdict = 'GATE VERDICT %s %s (%d checks, %d failed): bundle 58f0be0e2673 against b4545b536a96, the harness record block end to end with tools/m6bns_unfused.py; no binary built, no speed measured' % ('PASS' if failed == 0 else 'FAIL', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), len(lines), failed)
with open(OUT + '/correctness.log', 'w') as f:
    f.write('\n'.join(lines + ['r48-c16-local-gate: verdict rc=%d' % failed, verdict, 'GATE_RUN_EXIT %d ' % failed + time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())]) + '\n')
print(verdict)
sys.exit(0 if failed == 0 else 1)
