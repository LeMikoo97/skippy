#!/usr/bin/python3
"""Round 50 (M6B-NS c18) LOCAL GATE (never a measurement). Exercises the REAL code path of the candidate on the local standing
tree build (r49-local/build: base + the 18 standing dspark patches + the candidate edit = the content of
dspark-nop-dispatch.patch, whose applied result the patch builder verified byte for byte; the round-49 candidate is reverted):
  1. the patch file is the built one (sha256 against patch-facts.json) and its four applied files equal the edited tree (sha256);
     the built Metal backend carries kernel_skippy_nop and no trace of the closed round 49 (no MUL_MV_RPT string);
  2. STATIC INERTNESS of the added dispatches (asserted on the patch text): the only buffer ever bound is buf_nop, a new private
     64-byte buffer of the device; the only setBytes passes the int flag, a literal 0; the kernel's single store is guarded by
     flag < 0 (never true) and writes the value it read; no texture, barrier, event or graph buffer is touched;
  3. REAL SERVER PATH: llama-server of the build with the kept env runs the IQ2_M model at depth 0 (2 reps of 64 tokens,
     greedy) six times: kept, kept2, nop250, nop500, nop1000, kept3; each run prints exactly one proof line 'NOPDISPATCH n=<n>'
     with the n of its arm (kept runs: 0) and no error, assert or 'not available' line;
  4. NUMERICAL on the real path: the standing path itself is NOT bit-reproducible here (the kept runs differ in their greedy
     token ids after a near-tie), so the check is by common prefix: L_KEPT = the common prefix of all six kept generations (at
     least 8 tokens, else the gate is INCONCLUSIVE) and every generation of nop250, nop500 and nop1000 starts with that prefix;
     the full prefix matrix is recorded;
  5. the LOCAL tok/s of the runs are recorded for arm sizing only (LOCAL numbers are never a measurement; this machine
     carries a heavy background load).
Writes r50-local/gate-m6c18/server-<tag>.log and correctness.log; correctness.log ends with 'GATE VERDICT PASS' or
'GATE VERDICT FAIL' and the last line 'r50-c18-local-gate: verdict rc=<0|1> ...'."""
import hashlib
import json
import os
import re
import subprocess
import sys
import time

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
G = ROOT + '/r50-local/gate-m6c18'
BUILD = ROOT + '/r49-local/build/bin'
TREE = ROOT + '/r49-local/llama.cpp'
MODEL = ROOT + '/worktree/target/inkling2-ab/models/Inkling-2-Mini-AD-IQ2_M.gguf'
PATCH = ROOT + '/recovery-src/bundles/c18-work/dspark-nop-dispatch.patch'
KEPT = ['GGML_METAL_C6_DISPATCH=1', 'GGML_METAL_MUL_MV_SMALL_K=128', 'GGML_METAL_MUL_MV_NSG=1']
ARMS = [('kept', 0), ('kept2', 0), ('nop250', 250), ('nop500', 500), ('nop1000', 1000), ('kept3', 0)]
KEPT_TAGS = [t for t, n in ARMS if n == 0]
PATH = '/opt/homebrew/bin:/usr/local/bin:' + os.path.expanduser('~') + '/.local/bin:' + os.path.expanduser('~') + '/.cargo/bin:' + os.environ.get('PATH', '/usr/bin:/bin')
ENV = dict(os.environ, PATH=PATH)
ENV.pop('GGML_METAL_NOP_DISPATCHES', None)
T0 = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
os.makedirs(G, exist_ok=True)
checks = []


def ck(name, cond, detail=''):
    checks.append((name, bool(cond)))
    print('%s %s%s' % ('ok  ' if cond else 'FAIL', name, (' - ' + detail) if detail else ''), flush=True)


def pref(a, b):
    i = 0
    while i < len(a) and i < len(b) and a[i] == b[i]:
        i += 1
    return i


facts = json.load(open(ROOT + '/recovery-src/bundles/c18-work/patch-facts.json'))
ck('the patch file is the built one', hashlib.sha256(open(PATCH, 'rb').read()).hexdigest() == facts['patch_sha256'])
ok_files = True
for rel in ('ggml/src/ggml-metal/ggml-metal-context.m', 'ggml/src/ggml-metal/ggml-metal-device.h', 'ggml/src/ggml-metal/ggml-metal-device.m', 'ggml/src/ggml-metal/kernels/misc.metal'):
    ok_files = ok_files and hashlib.sha256(open(TREE + '/' + rel, 'rb').read()).hexdigest() == facts['edited_sha256'][os.path.basename(rel)]
ck('the edited standing tree equals the patched files (sha256, 4 files)', ok_files)
dy = open(BUILD + '/libggml-metal.1.1.1.dylib', 'rb').read()
ck('the built Metal backend carries kernel_skippy_nop and NOPDISPATCH n=%d, and no MUL_MV_RPT string of the closed round 49',
   dy.count(b'kernel_skippy_nop') >= 2 and b'NOPDISPATCH n=%d' in dy and b'MUL_MV_RPT' not in dy)

# static inertness of the added dispatches (the patch text)
added = [l[1:] for l in open(PATCH).read().split('\n') if l.startswith('+') and not l.startswith('+++')]
code = '\n'.join(added)
n_buf = code.count('setBuffer:')
n_bytes = code.count('setBytes:')
ok_static = (n_buf == 1 and '[encoder setBuffer:buf_nop offset:0 atIndex:0];' in code
             and n_bytes == 1 and '[encoder setBytes:&flag length:sizeof(flag) atIndex:1];' in code
             and 'int flag = 0;' in code and len(re.findall(r'flag\s*=[^=]', code)) == 1
             and 'newBufferWithLength:64 options:MTLResourceStorageModePrivate' in code
             and 'if (tpig == 0 && flag < 0) {' in code and 'dst[0] = dst[0];' in code
             and not any(k in code for k in ('setTexture', 'memoryBarrier', 'setEvent', 'waitEvent', 'signalEvent', 'useResource', 'setThreadgroupMemory', 'setSamplerState', 'setStageIn')))
ck('static inertness of the added code: the only bound buffer is the new private 64-byte buf_nop, the only setBytes passes the literal int flag = 0, the kernel store is guarded by flag < 0 and writes the value it read, no texture, barrier or event', ok_static,
   'setBuffer %d setBytes %d' % (n_buf, n_bytes))

# the real server path, six runs
srv = {}
LOCAL = re.compile(r'^LOCAL (\S+) rep (\d): n (\d+) tps (\S+) prompt_ms (\S+) ids ([0-9a-f]+)')
for tag, n in ARMS:
    extra = [] if n == 0 else ['GGML_METAL_NOP_DISPATCHES=%d' % n]
    log = G + '/server-%s.log' % tag
    open(log, 'w').write('r50-c18 gate (server %s) started %s\n' % (tag, time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
    r = subprocess.run(['/usr/bin/python3', ROOT + '/r49-local/bench_local.py', BUILD + '/llama-server', MODEL, 'gate-m6c18-' + tag] + KEPT + extra,
                       env=ENV, capture_output=True, text=True, cwd=ROOT + '/r49-local')
    sl = ROOT + '/r49-local/gate-m6c18-%s.server.log' % tag
    lines = open(sl, errors='replace').read().split('\n') if os.path.exists(sl) else []
    proof = [l for l in lines if l.startswith('NOPDISPATCH')]
    tk = ROOT + '/r49-local/gate-m6c18-%s.tokens.txt' % tag
    rec = {'proof': len(proof), 'proof_line': proof[0] if proof else '', 'bad': sum(1 for l in lines if 'rror' in l or 'Assert' in l or 'not available' in l),
           'reps': r.stdout.count('LOCAL gate-m6c18-' + tag + ' rep'), 'rc': r.returncode, 'ids': [], 'tps': [], 'toks': []}
    if os.path.exists(tk):
        rec['toks'] = [[int(x) for x in l.split()] for l in open(tk).read().split('\n') if l.strip()]
    for l in r.stdout.split('\n'):
        m = LOCAL.match(l)
        if m:
            rec['ids'].append(m.group(6))
            rec['tps'].append(float(m.group(4)))
    srv[tag] = rec
    with open(log, 'a') as lf:
        lf.write(r.stdout[-2000:] + r.stderr[-2000:])
        lf.write('server-%s: rc=%d proof=%d (%s) bad=%d reps=%d ids=%s token_lines=%d (LOCAL numbers are never a measurement)\n' % (
            tag, r.returncode, rec['proof'], rec['proof_line'], rec['bad'], rec['reps'], ','.join(rec['ids']), len(rec['toks'])))
        lf.write('r50-c18 gate (server %s) ended %s\n' % (tag, time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
    print('server-%s: %s' % (tag, {k: v for k, v in rec.items() if k != 'toks'}), flush=True)
for tag, n in ARMS:
    s = srv[tag]
    ck('real server path %s: the kept env%s runs the IQ2_M model at depth 0 (2 reps of 64 tokens), exactly one proof line NOPDISPATCH n=%d, no error, assert or not-available line' % (
        tag, '' if n == 0 else ' plus GGML_METAL_NOP_DISPATCHES=%d' % n, n),
       s['rc'] == 0 and s['reps'] == 2 and len(s['ids']) == 2 and s['proof'] == 1 and s['proof_line'] == 'NOPDISPATCH n=%d' % n and s['bad'] == 0, s['proof_line'])
gens = {tag: srv[tag]['toks'] for tag, _ in ARMS}
ok_len = all(len(gens[t]) == 2 and all(len(g) == 64 for g in gens[t]) for t in gens)
ck('every run recorded the greedy token ids of 2 reps of 64 tokens', ok_len)
kept_gens = [g for t in KEPT_TAGS for g in gens[t]]
L_KEPT = min(pref(a, b) for i, a in enumerate(kept_gens) for b in kept_gens[i + 1:]) if ok_len else 0
ck('the common prefix of the six kept generations is at least 8 tokens (else the prefix check would be inconclusive)', L_KEPT >= 8, 'L_KEPT=%d' % L_KEPT)
for tag, n in ARMS[2:5]:
    worst = min(pref(g, k) for g in gens[tag] for k in kept_gens) if ok_len else 0
    ck('numerical on the real path: both generations of %s start with the %d-token prefix common to all six kept generations (shortest agreement %d)' % (tag, L_KEPT, worst), ok_len and L_KEPT >= 8 and worst >= L_KEPT)
matrix = '\n'.join('%s rep %d: ids %s | prefix vs kept rep 0: %d' % (t, i, srv[t]['ids'][i] if i < len(srv[t]['ids']) else '-', pref(gens[t][i], gens['kept'][0]) if ok_len else -1)
                   for t, _ in ARMS for i in range(2))
tps = ' '.join('%s=%.2f' % (tag, sum(srv[tag]['tps']) / max(1, len(srv[tag]['tps']))) for tag, _ in ARMS)
print('L_KEPT %d' % L_KEPT)
print(matrix)
print('LOCAL mean tok/s (never a measurement, arm sizing only): ' + tps)
bad = [k for k, ok in checks if not ok]
cor = G + '/correctness.log'
with open(cor, 'w') as lf:
    lf.write('r50-c18 local gate: %d checks, %d failed; started %s\n' % (len(checks), len(bad), T0))
    for k, ok in checks:
        lf.write('%s %s\n' % ('ok  ' if ok else 'FAIL', k))
    lf.write('L_KEPT %d\n%s\n' % (L_KEPT, matrix))
    lf.write('LOCAL mean tok/s (never a measurement, arm sizing only; heavy background load on this machine): %s\n' % tps)
    lf.write('GATE VERDICT %s\n' % ('PASS' if not bad else 'FAIL'))
    lf.write('r50-c18-local-gate: verdict rc=%d %s%s\n' % (1 if bad else 0, time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), (' failed: ' + '; '.join(bad)) if bad else ''))
print('GATE VERDICT %s (%d checks)' % ('PASS' if not bad else 'FAIL', len(checks)))
sys.exit(1 if bad else 0)
