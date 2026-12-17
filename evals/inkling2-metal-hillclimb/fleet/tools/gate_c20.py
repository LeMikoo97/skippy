#!/usr/bin/python3
"""Round 52 (M6B-NS c20) LOCAL GATE (never a measurement). Derived from tools/gate_c19.py by asserted replacements. Exercises the REAL code path of
the candidate on the local standing tree build (r49-local/build: base + the standing dspark patches + the candidate edit = the content of
dspark-favec-inner.patch; the closed round-51 candidate is reverted):
  1. the patch file is the built one (sha256 against patch-facts.json), the two edited files of the tree equal the patched files (sha256), the
     pristine copies equal the recorded pristine sha256 (the revert source), the tree carries the function constant once and the two macros
     once each at 4 + 4 sites, the built Metal backend carries the selector name GGML_METAL_FA_VEC_INNER and the proof text FA_VEC_INNER;
  2. STATIC INERTNESS (asserted on the patch text): the removed lines are exactly the 8 f32 inner-product lines and the 2 host lines (the
     pipeline name and its argument list); no host buffer, bytes, texture, barrier, encoder or pipeline call is added; the kernel adds no
     barrier and no load (expression-level macros); the default (selector unset = mode 0) takes the f32 branch of both macros;
  3. REAL SERVER PATH: llama-server of the build with the kept env runs the IQ2_M model at depth 0 (2 reps of 64 tokens, greedy) six times:
     kept, qk, hv, qk2, hv2, kept2; each run prints exactly one selector line 'FA_VEC_INNER variant=<v> selected=1' with the v of its arm
     (f32 in the kept runs; selected=1 proves the pipeline exists in the built library) and no error, assert or 'not available' line;
  4. NUMERICAL on the real path (the criterion registered in Part A before the measurement): the standing path itself is NOT bit-reproducible
     here (greedy token ids differ after a near-tie), and a half inner product changes the rounding; the check is by common prefix: L_KEPT =
     the common prefix of all four kept generations (at least 8 tokens, else INCONCLUSIVE) and every generation of qk, hv, qk2 and hv2 shares
     at least its first 16 tokens with every kept generation;
  5. the LOCAL tok/s of the runs are recorded for arm sizing only (LOCAL numbers are never a measurement; this machine carries a heavy background load).
Writes r52-local/gate-m6c20/server-<tag>.log and correctness.log; correctness.log ends with 'GATE VERDICT PASS' or
'GATE VERDICT FAIL' and the last line 'r52-c20-local-gate: verdict rc=<0|1> ...'."""
import hashlib
import json
import os
import re
import subprocess
import sys
import time

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
G = ROOT + '/r52-local/gate-m6c20'
BUILD = ROOT + '/r49-local/build/bin'
TREE = ROOT + '/r49-local/llama.cpp'
MODEL = ROOT + '/worktree/target/inkling2-ab/models/Inkling-2-Mini-AD-IQ2_M.gguf'
PATCH = ROOT + '/recovery-src/bundles/c20-work/dspark-favec-inner.patch'
KEPT = ['GGML_METAL_C6_DISPATCH=1', 'GGML_METAL_MUL_MV_SMALL_K=128', 'GGML_METAL_MUL_MV_NSG=1']
ARMS = [('kept', 'f32', ''), ('qk', 'qk', 'qk'), ('hv', 'hv', 'hv'), ('qk2', 'qk', 'qk'), ('hv2', 'hv', 'hv'), ('kept2', 'f32', '')]
KEPT_TAGS = [t for t, v, m in ARMS if m == '']
PATH = '/opt/homebrew/bin:/usr/local/bin:' + os.path.expanduser('~') + '/.local/bin:' + os.path.expanduser('~') + '/.cargo/bin:' + os.environ.get('PATH', '/usr/bin:/bin')
ENV = dict(os.environ, PATH=PATH)
ENV.pop('GGML_METAL_FA_VEC_INNER', None)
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


facts = json.load(open(ROOT + '/recovery-src/bundles/c20-work/patch-facts.json'))
ck('the patch file is the built one', hashlib.sha256(open(PATCH, 'rb').read()).hexdigest() == facts['patch_sha256'])
ok_files = True
for rel in ('ggml/src/ggml-metal/kernels/fa_vec_common.metal', 'ggml/src/ggml-metal/ggml-metal-device.cpp'):
    ok_files = ok_files and hashlib.sha256(open(TREE + '/' + rel, 'rb').read()).hexdigest() == facts['tree_sha'][rel.split('ggml/src/ggml-metal/')[1]]
ck('the edited standing tree equals the patched files (sha256, 2 files)', ok_files)
ok_files = all(hashlib.sha256(open(ROOT + '/r52-local/c20-work/orig/' + os.path.basename(b), 'rb').read()).hexdigest() == facts['orig_sha256'][b] for b in facts['orig_sha256'])
ck('the pristine copies of the two files equal the recorded pristine sha256 (the revert source)', ok_files)
mt = open(TREE + '/ggml/src/ggml-metal/kernels/fa_vec_common.metal', encoding='utf-8').read()
ok_tmp = (mt.count('FC_flash_attn_ext_vec_inner [[function_constant(FC_FLASH_ATTN_EXT_VEC + 24)]]') == 1 and mt.count('#define FA_INNER_DOT(') == 1 and mt.count('#define FA_INNER_MUL(') == 1
          and mt.count('FA_INNER_DOT(') == 5 and mt.count('FA_INNER_MUL(') == 5 and 'dot((float4) k_elem' not in mt and 'dot((float4) mk' not in mt and 'float4(mv)*float4' not in mt and 'float4(v_elem)*float4' not in mt
          and mt.count('simd_sum(mqk[qq][cc])') == 1 and mt.count('deq_k_t4(') == 2 and mt.count('deq_v_t4(') == 2)
ck('the standing tree carries the function constant once and the two macros once each, used at 4 QK dot sites and 4 V product sites (no f32 inner product left); the loads, the dequantize calls, the simd_sum, the barriers and the softmax are unchanged', ok_tmp)
dy = open(BUILD + '/libggml-metal.1.1.1.dylib', 'rb').read()
ck('the built Metal backend (linked %s) carries the selector name GGML_METAL_FA_VEC_INNER, the variants qk / hv and the proof text FA_VEC_INNER' % time.strftime('%H:%M:%SZ', time.gmtime(os.path.getmtime(BUILD + '/libggml-metal.1.1.1.dylib'))),
   b'GGML_METAL_FA_VEC_INNER' in dy and b'FA_VEC_INNER' in dy and b'qk' in dy and b'hv' in dy and b'_inner=%d' in dy)
ml = open(ROOT + '/r49-local/build/ggml/src/ggml-metal/autogenerated/ggml-metal-embed-fa_vec_q4_0.metal', 'rb').read()
print('embedded fa_vec_q4_0 library: %d bytes, readable macro names: FA_INNER_DOT %d (0 = compressed: the names are proven by the selector line selected=1 on the real path)' % (len(ml), ml.count(b'FA_INNER_DOT')))

# static inertness of the patch text: the removed lines are exactly the 8 inner-product lines and the 2 host lines (the pipeline name and its
# argument list); nothing else of the standing path changes; the host side adds no buffer, bytes, texture, barrier, encoder or pipeline call;
# the kernel adds no barrier and no load: the macros replace expressions only.
pl = open(PATCH).read().split('\n')
added = [l[1:] for l in pl if l.startswith('+') and not l.startswith('+++')]
removed = [l[1:] for l in pl if l.startswith('-') and not l.startswith('---')]
code = '\n'.join(added)
EXP_REMOVED = sorted(['mqk[qq][cc] += dot((float4) k_elem, (float4) sq4[qq*PK4 + ii*NL + tx]);', 'mqk[qq][cc] += dot((float4) mk, (float4) sq4[qq*PK4 + i]);',
                      'mqk[qq][cc] += dot((float4) k_elem, (float4) sq4[qq*PK4 + ii*NL + tx]);', 'mqk[qq][cc] += dot((float4) mk, (float4) sq4[qq*PK4 + i]);',
                      'lo[qq][ii] += o4_t(float4(v_elem)*float4(ss[qq*C + cc*NE + ty]));', 'lo[qq][ii] += o4_t(float4(v_elem)*float4(ss[qq*C + cc*NE + ty]));',
                      'lo[qq][ii] += o4_t(float4(mv)*float4(ss[qq*C + cc*NE + ty]));', 'lo[qq][ii] += o4_t(float4(mv)*float4(ss[qq*C + NE*cc + ty]));',
                      'snprintf(name, 256, "%s_mask=%d_sink=%d_bias=%d_scap=%d_kvpad=%d_sparse=%d_rows=%d_rowsd=%d_ns10=%d_ns20=%d_nsg=%d_nwg=%d",', 'nsg, nwg);'])
ok_static = (sorted(l.strip() for l in removed) == EXP_REMOVED and len(removed) == 10
             and not any(k in code for k in ('setBuffer', 'setBytes', 'setTexture', 'memoryBarrier', 'setEvent', 'waitEvent', 'signalEvent', 'useResource', 'setThreadgroupMemory', 'setSamplerState', 'dispatchThreadgroup', 'newBufferWithLength', 'newPipelineState', 'newComputePipelineState', 'newFunction'))
             and code.count('simdgroup_barrier') == 0 and code.count('threadgroup_barrier') == 0)
ok_static = ok_static and 'ggml_metal_cv_set_int32(cv, inner, FC_FLASH_ATTN_EXT_VEC + 24);' in code and 'const int32_t inner = ggml_metal_fa_vec_inner_mode();' in code and code.count('FC_FLASH_ATTN_EXT_VEC + 24') == 2
ok_static = ok_static and '(float) dot((half4) (k4_), (half4) (q4_))' in code and '(float4) ((half4) (v4_) * (half4) (p_))' in code and 'dot((float4) (k4_), (float4) (q4_))' in code and '(float4) (v4_) * (float4) (p_)' in code
ck('static inertness: the removed lines are exactly the 8 f32 inner-product lines and the 2 host lines (the pipeline name and its argument list); no host buffer, bytes, texture, barrier, encoder or pipeline call is added; the kernel adds no barrier and no load (expression-level macros); the default (selector unset = mode 0) takes the f32 branch of both macros',
   ok_static, 'added %d removed %d' % (len(added), len(removed)))

# the real server path, six runs
srv = {}
LOCAL = re.compile(r'^LOCAL (\S+) rep (\d): n (\d+) tps (\S+) prompt_ms (\S+) ids ([0-9a-f]+)')
for tag, v, m in ARMS:
    extra = [] if not m else ['GGML_METAL_FA_VEC_INNER=' + m]
    log = G + '/server-%s.log' % tag
    open(log, 'w').write('r52-c20 gate (server %s) started %s\n' % (tag, time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
    r = subprocess.run(['/usr/bin/python3', ROOT + '/r49-local/bench_local.py', BUILD + '/llama-server', MODEL, 'gate-m6c20-' + tag] + KEPT + extra,
                       env=ENV, capture_output=True, text=True, cwd=ROOT + '/r49-local')
    sl = ROOT + '/r49-local/gate-m6c20-%s.server.log' % tag
    lines = open(sl, errors='replace').read().split('\n') if os.path.exists(sl) else []
    proof = [l for l in lines if l.startswith('FA_VEC_INNER')]
    tk = ROOT + '/r49-local/gate-m6c20-%s.tokens.txt' % tag
    rec = {'proof': len(proof), 'proof_line': proof[0] if proof else '', 'bad': sum(1 for l in lines if 'rror' in l or 'Assert' in l or 'not available' in l),
           'reps': r.stdout.count('LOCAL gate-m6c20-' + tag + ' rep'), 'rc': r.returncode, 'ids': [], 'tps': [], 'toks': []}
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
        lf.write('r52-c20 gate (server %s) ended %s\n' % (tag, time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
    print('server-%s: %s' % (tag, {k: v for k, v in rec.items() if k != 'toks'}), flush=True)
import re as _re
for tag, v, m in ARMS:
    s = srv[tag]
    sel = _re.match(r'^FA_VEC_INNER variant=(\S+) selected=(\d)$', s['proof_line'])
    ck('real server path %s: the kept env%s runs the IQ2_M model at depth 0 (2 reps of 64 tokens), exactly one selector line FA_VEC_INNER variant=%s with selected=1 (the pipeline exists in the built library), no error, assert or not-available line' % (
        tag, '' if not m else ' plus GGML_METAL_FA_VEC_INNER=' + m, v),
       s['rc'] == 0 and s['reps'] == 2 and len(s['ids']) == 2 and s['proof'] == 1 and bool(sel) and sel.group(1) == v and sel.group(2) == '1' and s['bad'] == 0, s['proof_line'])
gens = {tag: srv[tag]['toks'] for tag, _, _ in ARMS}
ok_len = all(len(gens[t]) == 2 and all(len(g) == 64 for g in gens[t]) for t in gens)
ck('every run recorded the greedy token ids of 2 reps of 64 tokens', ok_len)
kept_gens = [g for t in KEPT_TAGS for g in gens[t]]
L_KEPT = min(pref(a, b) for i, a in enumerate(kept_gens) for b in kept_gens[i + 1:]) if ok_len else 0
ck('the common prefix of the four kept generations is at least 8 tokens (else the prefix check would be inconclusive)', L_KEPT >= 8, 'L_KEPT=%d' % L_KEPT)
for tag, v, m in ARMS[1:5]:
    worst = min(pref(g, k) for g in gens[tag] for k in kept_gens) if ok_len else 0
    ck(('numerical on the real path (the criterion registered in Part A before the measurement): both generations of %s (variant %s) share at least the first 16 tokens with every kept generation (shortest agreement %d); the accumulators, the reductions and the softmax are float in both macros (static check)' % (tag, v, worst)),
       ok_len and L_KEPT >= 8 and worst >= 16, 'shortest=%d' % worst)
matrix = '\n'.join('%s rep %d: ids %s | prefix vs kept rep 0: %d' % (t, i, srv[t]['ids'][i] if i < len(srv[t]['ids']) else '-', pref(gens[t][i], gens['kept'][0]) if ok_len else -1)
                   for t, _, _ in ARMS for i in range(2))
tps = ' '.join('%s=%.2f' % (tag, sum(srv[tag]['tps']) / max(1, len(srv[tag]['tps']))) for tag, _, _ in ARMS)
print('L_KEPT %d' % L_KEPT)
print(matrix)
print('LOCAL mean tok/s (never a measurement, arm sizing only): ' + tps)
bad = [k for k, ok in checks if not ok]
cor = G + '/correctness.log'
with open(cor, 'w') as lf:
    lf.write('r52-c20 local gate: %d checks, %d failed; started %s\n' % (len(checks), len(bad), T0))
    for k, ok in checks:
        lf.write('%s %s\n' % ('ok  ' if ok else 'FAIL', k))
    lf.write('L_KEPT %d\n%s\n' % (L_KEPT, matrix))
    lf.write('LOCAL mean tok/s (never a measurement, arm sizing only; heavy background load on this machine): %s\n' % tps)
    lf.write('GATE VERDICT %s\n' % ('PASS' if not bad else 'FAIL'))
    lf.write('r52-c20-local-gate: verdict rc=%d %s%s\n' % (1 if bad else 0, time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), (' failed: ' + '; '.join(bad)) if bad else ''))
print('GATE VERDICT %s (%d checks)' % ('PASS' if not bad else 'FAIL', len(checks)))
sys.exit(1 if bad else 0)
