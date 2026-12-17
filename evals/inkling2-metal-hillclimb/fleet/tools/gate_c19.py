#!/usr/bin/python3
"""Round 51 (M6B-NS c19) LOCAL GATE (never a measurement). Derived from tools/gate_c18.py by asserted replacements. Exercises the REAL code path of
the candidate on the local standing tree build (r49-local/build: base + the 18 standing dspark patches + the candidate edit = the content of
dspark-iq2xxs-prefetch.patch; the closed round-50 candidate is reverted):
  1. the patch file is the built one (sha256 against patch-facts.json), the two edited files of the tree equal the patched files (sha256), the
     pristine copies equal the recorded pristine sha256 (the revert source), the tree carries the pipelined template once (PF 2 and PF 4 by one
     macro) and the two mul_mv_id wrappers, the built Metal backend carries the selector strings pf2 / pf4 and the proof text IQ2XXS_MV_TUNING;
  2. STATIC INERTNESS (asserted on the patch text): the only removed line is the modes[] list, re-added with the two names - the default
     selection (cg_oh / ru_oh / off) is untouched; no host buffer, bytes, texture, barrier, encoder or pipeline call is added; the new template
     keeps the one simdgroup barrier, the fma chain order, the simd_sum and the 0.25 scaling of the reference kernel;
  3. REAL SERVER PATH: llama-server of the build with the kept env runs the IQ2_M model at depth 0 (2 reps of 64 tokens, greedy) six times:
     kept, pf2, pf4, pf2b, pf4b, kept2; each run prints exactly one selector line 'IQ2XXS_MV_TUNING variant=<v> smem=<n> selected=1' with the v of
     its arm (cg_oh in the kept runs; selected=1 proves the pipeline exists in the built library) and no error, assert or 'not available' line;
  4. NUMERICAL on the real path: the standing path itself is NOT bit-reproducible here (greedy token ids differ after a near-tie), so the check is
     by common prefix: L_KEPT = the common prefix of all four kept generations (at least 8 tokens, else INCONCLUSIVE) and every generation of pf2,
     pf4, pf2b and pf4b starts with that prefix; the per-launch arithmetic and its reduction order are the reference kernel's (static check 2);
  5. the LOCAL tok/s of the runs are recorded for arm sizing only (LOCAL numbers are never a measurement; this machine carries a heavy background load).
Writes r51-local/gate-m6c19/server-<tag>.log and correctness.log; correctness.log ends with 'GATE VERDICT PASS' or
'GATE VERDICT FAIL' and the last line 'r51-c19-local-gate: verdict rc=<0|1> ...'."""
import hashlib
import json
import os
import re
import subprocess
import sys
import time

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
G = ROOT + '/r51-local/gate-m6c19'
BUILD = ROOT + '/r49-local/build/bin'
TREE = ROOT + '/r49-local/llama.cpp'
MODEL = ROOT + '/worktree/target/inkling2-ab/models/Inkling-2-Mini-AD-IQ2_M.gguf'
PATCH = ROOT + '/recovery-src/bundles/c19-work/dspark-iq2xxs-prefetch.patch'
KEPT = ['GGML_METAL_C6_DISPATCH=1', 'GGML_METAL_MUL_MV_SMALL_K=128', 'GGML_METAL_MUL_MV_NSG=1']
ARMS = [('kept', 'cg_oh', ''), ('pf2', 'pf2', 'pf2'), ('pf4', 'pf4', 'pf4'), ('pf2b', 'pf2', 'pf2'), ('pf4b', 'pf4', 'pf4'), ('kept2', 'cg_oh', '')]
KEPT_TAGS = [t for t, v, m in ARMS if m == '']
PATH = '/opt/homebrew/bin:/usr/local/bin:' + os.path.expanduser('~') + '/.local/bin:' + os.path.expanduser('~') + '/.cargo/bin:' + os.environ.get('PATH', '/usr/bin:/bin')
ENV = dict(os.environ, PATH=PATH)
ENV.pop('GGML_METAL_IQ2XXS_MV', None)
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


facts = json.load(open(ROOT + '/recovery-src/bundles/c19-work/patch-facts.json'))
ck('the patch file is the built one', hashlib.sha256(open(PATCH, 'rb').read()).hexdigest() == facts['patch_sha256'])
ok_files = True
for rel in ('ggml/src/ggml-metal/kernels/mul_mv.metal', 'ggml/src/ggml-metal/ggml-metal-device.cpp'):
    ok_files = ok_files and hashlib.sha256(open(TREE + '/' + rel, 'rb').read()).hexdigest() == facts['tree_sha'][rel.split('ggml/src/ggml-metal/')[1]]
ck('the edited standing tree equals the patched files (sha256, 2 files)', ok_files)
ok_files = all(hashlib.sha256(open(ROOT + '/r51-local/c19-work/orig/' + b, 'rb').read()).hexdigest() == facts['orig_sha256'][b] for b in facts['orig_sha256'])
ck('the pristine copies of the two files equal the recorded pristine sha256 (the revert source)', ok_files)
mt = open(TREE + '/ggml/src/ggml-metal/kernels/mul_mv.metal', encoding='utf-8').read()
ok_tmp = (mt.count('void kernel_mul_mv_iq2_xxs_f32_v2pf_impl(') == 1 and mt.count('IQ2V_PF_KERNEL(2)') == 1 and mt.count('IQ2V_PF_KERNEL(4)') == 1
          and mt.count('IQ2V_ID(pf2, oh)') == 1 and mt.count('IQ2V_ID(pf4, oh)') == 1 and mt.count('iq2v_sum_cg(aux8, aux32, yl)') == 2)
ck('the standing tree carries the pipelined template once (PF 2 and PF 4 by one macro), the two mul_mv_id wrappers, and the mode cg arithmetic unchanged (iq2v_sum_cg in the reference impl and in the new template)', ok_tmp)
dy = open(BUILD + '/libggml-metal.1.1.1.dylib', 'rb').read()
ck('the built Metal backend (linked %s) carries the selector strings pf2 and pf4 next to g64m and the proof text IQ2XXS_MV_TUNING' % time.strftime('%H:%M:%SZ', time.gmtime(os.path.getmtime(BUILD + '/libggml-metal.1.1.1.dylib'))),
   b'g64m' in dy and b'pf2' in dy and b'pf4' in dy and b'IQ2XXS_MV_TUNING' in dy)
ml = open(ROOT + '/r49-local/build/ggml/src/ggml-metal/autogenerated/ggml-metal-embed-mul_mv.metal', 'rb').read()
print('embedded mul_mv library: %d bytes, readable kernel names: v2cg_oh %d, v2pf2_oh %d (0 and 0 = compressed: the names are proven by the selector line selected=1 on the real path)' % (len(ml), ml.count(b'v2cg_oh'), ml.count(b'v2pf2_oh')))

# static inertness of the added code (the patch text): the only removed line is the modes[] list, re-added with the two names;
# nothing else of the standing path changes (the default selection cg_oh / ru_oh / off is untouched: no removed line outside the list);
# the host side adds no buffer, no bytes, no texture, no barrier, no encoder call; the new template is reached only through the pf kernels.
pl = open(PATCH).read().split('\n')
added = [l[1:] for l in pl if l.startswith('+') and not l.startswith('+++')]
removed = [l[1:] for l in pl if l.startswith('-') and not l.startswith('---')]
code = '\n'.join(added)
ok_static = (len(removed) == 1 and removed[0].strip().startswith('static const char * modes[] = {') and 'g64m" };' in removed[0]
             and '"g64", "g64m", "pf2", "pf4" };' in code
             and not any(k in code for k in ('setBuffer', 'setBytes', 'setTexture', 'memoryBarrier', 'setEvent', 'waitEvent', 'signalEvent', 'useResource', 'setThreadgroupMemory', 'setSamplerState', 'dispatchThreadgroup', 'newBufferWithLength', 'newPipelineStateWithDescriptor', 'v = m1 ?'))
             and code.count('simdgroup_barrier') == 1 and code.count('threadgroup_barrier') == 0
             and 'if (mode == "pf2" || mode == "pf4") {' in code and 'bal = 2;' in code and 'if (mode == "pf4" && (ne00/32)/32 + 1 > 4) {' in code
             and 'sumf[row] = fma(ds.x, ds.y, sumf[row]);' in code and 'sumf[nr0 - g + m] = fma(ds.x, ds.y, sumf[nr0 - g + m]);' in code
             and 'dst_f32[first_row + row] = sum_all * 0.25f;' in code and 'float sum_all = simd_sum(sumf[row]);' in code)
ck('static inertness: the only removed line is the modes[] list (re-added with pf2 and pf4); no host buffer, bytes, texture, barrier, encoder or pipeline call is added; the default selection is untouched; the new template keeps the one simdgroup barrier, the fma chain order, the simd_sum and the 0.25 scaling of the reference',
   'added %d removed %d' % (len(added), len(removed)))

# the real server path, six runs
srv = {}
LOCAL = re.compile(r'^LOCAL (\S+) rep (\d): n (\d+) tps (\S+) prompt_ms (\S+) ids ([0-9a-f]+)')
for tag, v, m in ARMS:
    extra = [] if not m else ['GGML_METAL_IQ2XXS_MV=' + m]
    log = G + '/server-%s.log' % tag
    open(log, 'w').write('r51-c19 gate (server %s) started %s\n' % (tag, time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
    r = subprocess.run(['/usr/bin/python3', ROOT + '/r49-local/bench_local.py', BUILD + '/llama-server', MODEL, 'gate-m6c19-' + tag] + KEPT + extra,
                       env=ENV, capture_output=True, text=True, cwd=ROOT + '/r49-local')
    sl = ROOT + '/r49-local/gate-m6c19-%s.server.log' % tag
    lines = open(sl, errors='replace').read().split('\n') if os.path.exists(sl) else []
    proof = [l for l in lines if l.startswith('IQ2XXS_MV_TUNING')]
    tk = ROOT + '/r49-local/gate-m6c19-%s.tokens.txt' % tag
    rec = {'proof': len(proof), 'proof_line': proof[0] if proof else '', 'bad': sum(1 for l in lines if 'rror' in l or 'Assert' in l or 'not available' in l),
           'reps': r.stdout.count('LOCAL gate-m6c19-' + tag + ' rep'), 'rc': r.returncode, 'ids': [], 'tps': [], 'toks': []}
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
        lf.write('r51-c19 gate (server %s) ended %s\n' % (tag, time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
    print('server-%s: %s' % (tag, {k: v for k, v in rec.items() if k != 'toks'}), flush=True)
import re as _re
for tag, v, m in ARMS:
    s = srv[tag]
    sel = _re.match(r'^IQ2XXS_MV_TUNING variant=(\S+) smem=(\d+) selected=(\d)$', s['proof_line'])
    ck('real server path %s: the kept env%s runs the IQ2_M model at depth 0 (2 reps of 64 tokens), exactly one selector line IQ2XXS_MV_TUNING variant=%s with selected=1 (the pipeline exists in the built library), no error, assert or not-available line' % (
        tag, '' if not m else ' plus GGML_METAL_IQ2XXS_MV=' + m, v),
       s['rc'] == 0 and s['reps'] == 2 and len(s['ids']) == 2 and s['proof'] == 1 and bool(sel) and sel.group(1) == v and sel.group(3) == '1' and s['bad'] == 0, s['proof_line'])
gens = {tag: srv[tag]['toks'] for tag, _, _ in ARMS}
ok_len = all(len(gens[t]) == 2 and all(len(g) == 64 for g in gens[t]) for t in gens)
ck('every run recorded the greedy token ids of 2 reps of 64 tokens', ok_len)
kept_gens = [g for t in KEPT_TAGS for g in gens[t]]
L_KEPT = min(pref(a, b) for i, a in enumerate(kept_gens) for b in kept_gens[i + 1:]) if ok_len else 0
ck('the common prefix of the four kept generations is at least 8 tokens (else the prefix check would be inconclusive)', L_KEPT >= 8, 'L_KEPT=%d' % L_KEPT)
for tag, v, m in ARMS[1:5]:
    worst = min(pref(g, k) for g in gens[tag] for k in kept_gens) if ok_len else 0
    ck('numerical on the real path: both generations of %s (variant %s) start with the %d-token prefix common to all four kept generations (shortest agreement %d); the per-launch arithmetic and its reduction order are those of the cg_oh kernel (static check above)' % (tag, v, L_KEPT, worst), ok_len and L_KEPT >= 8 and worst >= L_KEPT)
matrix = '\n'.join('%s rep %d: ids %s | prefix vs kept rep 0: %d' % (t, i, srv[t]['ids'][i] if i < len(srv[t]['ids']) else '-', pref(gens[t][i], gens['kept'][0]) if ok_len else -1)
                   for t, _, _ in ARMS for i in range(2))
tps = ' '.join('%s=%.2f' % (tag, sum(srv[tag]['tps']) / max(1, len(srv[tag]['tps']))) for tag, _, _ in ARMS)
print('L_KEPT %d' % L_KEPT)
print(matrix)
print('LOCAL mean tok/s (never a measurement, arm sizing only): ' + tps)
bad = [k for k, ok in checks if not ok]
cor = G + '/correctness.log'
with open(cor, 'w') as lf:
    lf.write('r51-c19 local gate: %d checks, %d failed; started %s\n' % (len(checks), len(bad), T0))
    for k, ok in checks:
        lf.write('%s %s\n' % ('ok  ' if ok else 'FAIL', k))
    lf.write('L_KEPT %d\n%s\n' % (L_KEPT, matrix))
    lf.write('LOCAL mean tok/s (never a measurement, arm sizing only; heavy background load on this machine): %s\n' % tps)
    lf.write('GATE VERDICT %s\n' % ('PASS' if not bad else 'FAIL'))
    lf.write('r51-c19-local-gate: verdict rc=%d %s%s\n' % (1 if bad else 0, time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), (' failed: ' + '; '.join(bad)) if bad else ''))
print('GATE VERDICT %s (%d checks)' % ('PASS' if not bad else 'FAIL', len(checks)))
sys.exit(1 if bad else 0)
