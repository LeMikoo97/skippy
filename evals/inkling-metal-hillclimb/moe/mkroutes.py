#!/usr/bin/env python3
"""Expert routes for moe_bench.cpp from MUL_MAT_ID id dumps (one 'IDS ... name=blk.N.ffn_gate_up_exps.weight type=T
... tok=n used=8 : e e e ... | e e ... |' line per call, the format of the eval-callback id dump).
  MAX=n keeps n batches, evenly spaced (default all)
  mkroutes.py OUT.txt K real FILE...   windows of K consecutive tokens of each dump, past the first 40 (prompt) tokens
  mkroutes.py OUT.txt K bench FILE    the K-token batches of a llama-bench dump (the random tokens llama-bench feeds)
Writes 'ROUTES k=K kind=KIND visits=V used=U types=TTT..' and then one line per batch: V*K*U expert ids, visit-major."""
import re, sys
out, k, kind, files = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4:]
SKIP = 40
pat = re.compile(r'IDS (?:call=\d+ )?name=(\S+) type=(\S+) in=\d+ tok=(\d+) used=(\d+) :(.*)')
def calls(path):
    for l in open(path):
        m = pat.match(l)
        if m and 'gate_up' in m.group(1):
            toks = [[int(x) for x in t.split()] for t in m.group(5).split('|') if t.strip()]
            assert len(toks) == int(m.group(3))
            yield m.group(2), toks
batches = []; types = None
if kind == 'real':
    for f in files:
        cs = list(calls(f)); types = ''.join('n' if t == 'nvfp4' else 'q' for t, _ in cs)
        n = len(cs[0][1])
        for s in range(SKIP, n - k + 1, k):
            batches.append([e for _, toks in cs for t in range(s, s + k) for e in toks[t]])
else:
    cs = [c for c in calls(files[0]) if len(c[1]) == k]
    v = 48; types = ''.join('n' if t == 'nvfp4' else 'q' for t, _ in cs[:v])
    for b in range(len(cs) // v):
        batches.append([e for _, toks in cs[b*v:(b+1)*v] for t in toks for e in t])
import os
mx = int(os.environ.get('MAX', '0'))
if mx and len(batches) > mx:
    batches = [batches[(i*len(batches))//mx] for i in range(mx)]
used = 8; v = len(types)
with open(out, 'w') as fo:
    fo.write(f'ROUTES k={k} kind={kind} visits={v} used={used} types={types}\n')
    for b in batches:
        assert len(b) == v*k*used
        fo.write(' '.join(map(str, b)) + '\n')
u = [len({e for t in range(k) for e in b[(vi*k + t)*used:(vi*k + t + 1)*used]}) for b in batches for vi in range(v)]
print(f'{out}: {len(batches)} batches, k={k}, mean distinct experts per visit {sum(u)/len(u):.2f}')
