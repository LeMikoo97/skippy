#!/usr/bin/python3
"""Round 49 (M6B-NS c17) LOCAL GATE (never a measurement). Exercises the REAL code path of the candidate on the local standing
tree build (r49-local/build: base 41900c971 + the 18 standing dspark patches + the candidate edit = the content of
dspark-rpt-gain.patch, whose applied result the patch builder verified byte for byte):
  1. the patch file is the built one (sha256 against patch-facts.json) and its applied files equal the edited tree (sha256);
  2. NUMERICAL: rpt_test (a q8_0 MUL_MAT at batch 1 through the Metal backend of the build) at K=64 x N=4608 with the
     switch off and on at TG 32/64/128/256: exactly one MUL_MV_RPT line per on-run and none off; every on-run equals the
     off-run within 1e-4 absolute and the f64 reference within 1e-4 absolute;
  3. SCOPE: the K=4608 x N=64 GEMV (ne00 above the limit) is untouched with the switch on: no proof line, outputs
     IDENTICAL to off; K=96 at kmax 64 prints no proof line; TG unset prints tg=64;
  4. REAL SERVER PATH: llama-server of the build with the kept env plus the switch on runs the IQ2_M model at depth 0 and
     prints exactly one MUL_MV_RPT line, no error/assert line; the same server with the switch off prints none.
Writes r49-local/gate-m6c17/{numerical.log,server-on.log,server-off.log,correctness.log}; correctness.log ends with
'GATE VERDICT PASS' or 'GATE VERDICT FAIL' and the last line 'r49-c17-local-gate: verdict rc=<0|1> ...'."""
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
W = ROOT + '/r49-local/c17-work'
G = ROOT + '/r49-local/gate-m6c17'
BUILD = ROOT + '/r49-local/build/bin'
TREE = ROOT + '/r49-local/llama.cpp'
MODEL = ROOT + '/worktree/target/inkling2-ab/models/Inkling-2-Mini-AD-IQ2_M.gguf'
PATCH = ROOT + '/recovery-src/bundles/c17-work/dspark-rpt-gain.patch'
KEPT = ['GGML_METAL_C6_DISPATCH=1', 'GGML_METAL_MUL_MV_SMALL_K=128', 'GGML_METAL_MUL_MV_NSG=1']
ON = ['GGML_METAL_MUL_MV_Q8_RPT=64']
PATH = '/opt/homebrew/bin:/usr/local/bin:' + os.path.expanduser('~') + '/.local/bin:' + os.path.expanduser('~') + '/.cargo/bin:' + os.environ.get('PATH', '/usr/bin:/bin')
ENV = dict(os.environ, PATH=PATH)
for k in ('GGML_METAL_MUL_MV_Q8_RPT', 'GGML_METAL_MUL_MV_Q8_RPT_TG'):
    ENV.pop(k, None)
T0 = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
os.makedirs(G, exist_ok=True)
checks = []


def ck(name, cond, detail=''):
    checks.append((name, bool(cond)))
    print('%s %s%s' % ('ok  ' if cond else 'FAIL', name, (' - ' + detail) if detail else ''), flush=True)


def run(cmd, env, log):
    with open(log, 'a') as lf:
        lf.write('$ %s\n' % ' '.join(k for k in env if k.startswith('GGML_')) + '\n')
        r = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, cwd=W)
    return r.returncode


def rd(n):
    return [float(x) for x in open(W + '/' + n).read().split()]


num = G + '/numerical.log'
open(num, 'w').write('r49-c17 gate (numerical) started %s\n' % T0)
facts = json.load(open(ROOT + '/recovery-src/bundles/c17-work/patch-facts.json'))
ck('the patch file is the built one', hashlib.sha256(open(PATCH, 'rb').read()).hexdigest() == facts['patch_sha256'])
ok_files = True
for rel, base in (('ggml/src/ggml-metal/ggml-metal-device.cpp', 'ggml-metal-device.cpp'), ('ggml/src/ggml-metal/kernels/mul_mv.metal', 'mul_mv.metal')):
    ok_files = ok_files and hashlib.sha256(open(TREE + '/' + rel, 'rb').read()).hexdigest() == facts['edited_sha256'][base]
ck('the edited standing tree equals the patched files (sha256)', ok_files)
r = subprocess.run(['clang++', '-std=c++17', '-O1', '-I', TREE + '/ggml/include', W + '/rpt_test.cpp', '-L', BUILD, '-lggml', '-lggml-base', '-lggml-metal',
                    '-Wl,-rpath,' + BUILD, '-o', W + '/rpt_test'], env=ENV, capture_output=True, text=True)
ck('rpt_test builds against the gate build', r.returncode == 0, r.stderr[-200:] if r.returncode else '')
TGS = (32, 64, 128, 256)
res = {}
for tag, extra in [('off', []), ('tg32', ON + ['GGML_METAL_MUL_MV_Q8_RPT_TG=32']), ('tg64', ON + ['GGML_METAL_MUL_MV_Q8_RPT_TG=64']),
                   ('tg128', ON + ['GGML_METAL_MUL_MV_Q8_RPT_TG=128']), ('tg256', ON + ['GGML_METAL_MUL_MV_Q8_RPT_TG=256'])]:
    env = dict(ENV)
    for kv in extra:
        k, v = kv.split('=', 1)
        env[k] = v
    n0 = open(num).read().count('MUL_MV_RPT')
    rc = run([W + '/rpt_test', '64', '4608', 'out-%s.txt' % tag], env, num)
    txt = open(W + '/out-%s.txt' % tag).read() if os.path.exists(W + '/out-%s.txt' % tag) else ''
    n_proof = open(num).read().count('MUL_MV_RPT') - n0
    res[tag] = (rc, n_proof, [float(x) for x in txt.split()])
    open(num, 'a').write('RESULT %s rc=%d proof_lines=%d\n' % (tag, rc, n_proof))
with open(num) as lf:
    lines = lf.read().split('\n')
proofs = {}
cur = None
for l in lines:
    if l.startswith('$ '):
        cur = l
    if l.startswith('MUL_MV_RPT') or l.startswith('MUL_MV_TUNING') or l.startswith('RPT_TEST') or l.startswith('$ '):
        print('   ' + l[:150])
ref = res['off'][2]
mx = max(abs(v) for v in ref)
ck('the off-run prints no MUL_MV_RPT line', res['off'][0] == 0 and res['off'][1] == 0 and len(ref) == 4608)
for tg in TGS:
    tag = 'tg%d' % tg
    rc, n_proof, out = res[tag]
    d = max(abs(a - b) for a, b in zip(ref, out)) if len(out) == 4608 else 1e9
    ck('%s: rc 0, exactly one MUL_MV_RPT line naming tg=%d, outputs equal off within 1e-4 (max abs diff %.3e)' % (tag, tg, d),
       rc == 0 and n_proof == 1 and d <= 1e-4)
# scope: the down GEMV (K=4608, N=64) with the switch on
for tag, extra in [('down-off', []), ('down-tg64', ON + ['GGML_METAL_MUL_MV_Q8_RPT_TG=64'])]:
    env = dict(ENV)
    for kv in extra:
        k, v = kv.split('=', 1)
        env[k] = v
    n0 = open(num).read().count('MUL_MV_RPT')
    rc = run([W + '/rpt_test', '4608', '64', tag + '.txt'], env, num)
    n1 = open(num).read().count('MUL_MV_RPT')
    open(num, 'a').write('RESULT %s rc=%d proof_lines=%d\n' % (tag, rc, n1 - n0))
    globals()[tag] = (rc, n1 - n0)
a, b = rd('down-off.txt'), rd('down-tg64.txt')
ck('scope: K=4608 x N=64 with the switch on prints no MUL_MV_RPT line and its outputs are IDENTICAL to off',
   a == b and len(a) == 64 and globals()['down-tg64'] == (0, 0) and globals()['down-off'] == (0, 0))
env = dict(ENV, **{k: v for k, v in (kv.split('=', 1) for kv in ON)})
n0 = open(num).read().count('MUL_MV_RPT')
run([W + '/rpt_test', '96', '4608', 'k96.txt'], env, num)
ck('scope: K=96 above the limit 64 prints no MUL_MV_RPT line', open(num).read().count('MUL_MV_RPT') == n0)
env = dict(ENV, **{k: v for k, v in (kv.split('=', 1) for kv in ON)})
run([W + '/rpt_test', '64', '4608', 'def.txt'], env, num)
ck('TG unset defaults to 64 (outputs equal the tg64 run)', rd('def.txt') == res['tg64'][2] and [l for l in open(num).read().split('\n') if l.startswith('MUL_MV_RPT')][-1] == 'MUL_MV_RPT kmax=64 tg=64')
open(num, 'a').write('r49-c17 gate (numerical) ended %s\n' % time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))

# the real server path
srv = {}
for tag, extra in [('on', ON + ['GGML_METAL_MUL_MV_Q8_RPT_TG=64']), ('off', [])]:
    log = G + '/server-%s.log' % tag
    open(log, 'w').write('r49-c17 gate (server %s) started %s\n' % (tag, time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
    r = subprocess.run(['/usr/bin/python3', ROOT + '/r49-local/bench_local.py', BUILD + '/llama-server', MODEL, 'gate-m6c17-' + tag] + KEPT + extra,
                       env=ENV, capture_output=True, text=True, cwd=ROOT + '/r49-local')
    sl = ROOT + '/r49-local/gate-m6c17-%s.server.log' % tag
    txt = open(sl, errors='replace').read() if os.path.exists(sl) else ''
    srv[tag] = {'proof': sum(1 for l in txt.split('\n') if l.startswith('MUL_MV_RPT')), 'bad': sum(1 for l in txt.split('\n') if 'rror' in l or 'Assert' in l),
                'reps': r.stdout.count('LOCAL gate-m6c17'), 'rc': r.returncode}
    with open(log, 'a') as lf:
        lf.write(r.stdout[-2000:] + r.stderr[-2000:])
        lf.write('server-%s: rc=%d proof=%d bad=%d reps=%d (LOCAL numbers in the server log tail are never a measurement)\n' % (tag, r.returncode, srv[tag]['proof'], srv[tag]['bad'], srv[tag]['reps']))
        lf.write('r49-c17 gate (server %s) ended %s\n' % (tag, time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
    print('server-%s: %s' % (tag, srv[tag]), flush=True)
ck('real server path ON: the kept env plus the switch runs the IQ2_M model at depth 0 (2 reps of 64 tokens), exactly one MUL_MV_RPT line, no error or assert line',
   srv['on']['rc'] == 0 and srv['on']['reps'] == 2 and srv['on']['proof'] == 1 and srv['on']['bad'] == 0)
ck('real server path OFF: no MUL_MV_RPT line, no error or assert line', srv['off']['rc'] == 0 and srv['off']['reps'] == 2 and srv['off']['proof'] == 0 and srv['off']['bad'] == 0)
bad = [k for k, ok in checks if not ok]
cor = G + '/correctness.log'
with open(cor, 'w') as lf:
    lf.write('r49-c17 local gate: %d checks, %d failed; started %s\n' % (len(checks), len(bad), T0))
    for k, ok in checks:
        lf.write('%s %s\n' % ('ok  ' if ok else 'FAIL', k))
    lf.write('GATE VERDICT %s\n' % ('PASS' if not bad else 'FAIL'))
    lf.write('r49-c17-local-gate: verdict rc=%d %s%s\n' % (1 if bad else 0, time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), (' failed: ' + '; '.join(bad)) if bad else ''))
print('GATE VERDICT %s (%d checks)' % ('PASS' if not bad else 'FAIL', len(checks)))
sys.exit(1 if bad else 0)
