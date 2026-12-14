#!/usr/bin/python3
"""Round c8: write r34-local/gate-c8/run.sh from r34-local/gate-c7/run.sh (the gate model of the climb).

The harness part (the c1 bundle's run_ab_sync.sh in the job's configuration, A/B mode, the depth-0 arms, one repetition)
is kept; the header, the paths, the candidate's env variants and the C8PROOF verdict are the round's own.
The C8PROOF verdict: at least one line in new-c8-d0 and in new-c8-d7, all lines of a run identical, counts not 0 and 0,
counts equal to the registered 79 and 120, and no line in any other run.
Usage: mk_gate_c8.py [--write]
"""
import sys
S = '/Users/jdumay/skippy-fleet-hillclimb'
W = '--write' in sys.argv
src = open(S + '/r34-local/gate-c7/run.sh').read()
lines = src.split('\n')
assert lines[0].startswith('#!/usr/bin/env bash') and lines[10].startswith('# Build and correctness only'), lines[10][:40]
head = [
    '#!/usr/bin/env bash',
    '# Round-34 c8 local gate (written 2026-12-14T14:34Z, modelled on r34-local/gate-c7/run.sh): the c1 bundle\'s harness (run_ab_sync.sh, unmodified)',
    '# in the JOB\'s configuration on this machine - the A/B mode with THREE variants of the ONE candidate binary (kept: the kept tree + the c6 patch,',
    '# no c6 switch; c6: GGML_METAL_C6_DISPATCH=1 = the climb\'s kept state; c8: the c6 switch AND INKLING2_C8_LAYOUT=1 = the candidate), with the',
    '# depth-0 arms, one repetition. The c8 candidate patch dspark-c8-layout.patch (the builder only: the mix slices served by layout, no copy',
    '# where the view is contiguous, a channel-major mix result for more than one query) is applied LAST, after the fourteen patches of the c1',
    '# bundle and the c6 patch (Part A \'Round 34, climb round c8\' in record/FLEET.md, registered at 14:18:11Z before this gate and before the spec).',
    '# What it must show (the script exits non-zero otherwise): rc=0, `done (failed arms: 0)`, no FATAL; the runs each with the run\'s ids line',
    '# 280359ac9279c7e0; the C6PROOF line - exactly ONE in the new-c6-d0 and in the new-c8-d0 arm\'s server logs with the SAME c6 step numbers,',
    '# and NONE in the kept and old arms; the C8PROOF line - at least one in new-c8-d0 and in new-c8-d7, identical inside a run, counts not 0 and 0',
    '# and equal to the registered 79 and 120, and NONE in every other run.',
]
body = lines[10:]
t = '\n'.join(head + body)
assert t.count('# Build and correctness only') == 1
R = [
 ('L="$S/r34-local/gate-c7"', 'L="$S/r34-local/gate-c8"'),
 ('K="$S/r34-local/gate-c7/dspark-c7-mix.patch"', 'K="$S/recovery-src/climb-c8/dspark-c8-layout.patch"'),
 ('(the residual-query mix fusion, its switch and the C7PROOF line)', '(the builder only: the layout class, its switch INKLING2_C8_LAYOUT and the C8PROOF line)'),
 ('missing the c7 candidate patch', 'missing the c8 candidate patch'),
 ('cp "$K" "$L/work/dspark-c7-mix.patch"', 'cp "$K" "$L/work/dspark-c8-layout.patch"'),
 ('INKLING2_CANDIDATE="m3uns-c7-local-gate" INKLING2_NEW_ENV="kept:;c6:GGML_METAL_C6_DISPATCH=1 SKIPPY_OPUNFUSED=1;c7:GGML_METAL_C6_DISPATCH=1 GGML_METAL_C7_MIX=1 SKIPPY_OPUNFUSED=1"',
  'INKLING2_CANDIDATE="m3uns-c8-local-gate" INKLING2_NEW_ENV="kept:;c6:GGML_METAL_C6_DISPATCH=1;c8:GGML_METAL_C6_DISPATCH=1 INKLING2_C8_LAYOUT=1"'),
 (' dspark-c7-mix.patch', ' dspark-c8-layout.patch'),
 ('INKLING2_PORT=19587', 'INKLING2_PORT=19588'),
 ('r34-c7-local-gate', 'r34-c8-local-gate'),
 ('Log: r34-local/gate-c7/correctness.log', 'Log: r34-local/gate-c8/correctness.log'),
 ('c7 $(shasum', 'c8 $(shasum'),
 ('A/B mode: three variants (kept, c6, c7)', 'A/B mode: three variants (kept, c6, c8)'),
 ('C7PROOF count=$(grep -c \'^C7PROOF\' "$f" || true)', 'C8PROOF count=$(grep -c \'^C8PROOF\' "$f" || true)'),
 ('grep -h \'^C7PROOF\' "$f" | head -2 | sed "s/^/GATE_LINE $b /"', 'grep -h \'^C8PROOF\' "$f" | head -2 | sed "s/^/GATE_LINE $b /"'),
 ("'new-c7-d7', 'new-c7-d0'", "'new-c8-d7', 'new-c8-d0'"),
 ("WARM = ['warmup-kept', 'warmup-c6', 'warmup-c7']", "WARM = ['warmup-kept', 'warmup-c6', 'warmup-c8']"),
 ("proof, proof7, c6step = {}, {}, {}", "proof, proof8, c6step = {}, {}, {}"),
 ("proof7[tag] = [s for s in txt if s.startswith('C7PROOF')]", "proof8[tag] = [s for s in txt if s.startswith('C8PROOF')]"),
 ("n, n7 = len(proof[tag]), len(proof7[tag])", "n, n8 = len(proof[tag]), len(proof8[tag])"),
]
for a, b in R:
    assert t.count(a) >= 1 and (a == 'r34-c7-local-gate' or t.count(a) == 1), ('anchor', a[:60], t.count(a))
    t = t.replace(a, b)
i = t.index("    if tag == 'new-c7-d0':")
j = t.index("    elif n7 != 0:")
k = t.index("\n", t.index("problems.append('%s carries %d C7PROOF lines (the c7 switch is off there)' % (tag, n7))", j))
new_block = '''    if tag in ('new-c8-d0', 'new-c8-d7'):
        lines8 = set(proof8[tag])
        if n8 < 1:
            problems.append('%s carries %d C8PROOF lines (at least one expected)' % (tag, n8))
        elif len(lines8) != 1:
            problems.append('%s carries differing C8PROOF lines: %s' % (tag, sorted(lines8)[:3]))
        else:
            m = re.search(r'a1=(\\d+) a2=(\\d+) n_tokens=1$', proof8[tag][0])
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
        problems.append('%s carries %d C8PROOF lines (the c8 switch is off there)' % (tag, n8))'''
t = t[:i] + new_block + t[k:]
R1b = [("'new-c7-d0'", "'new-c8-d0'"), ('the c7 arm', 'the c8 arm'), ('the c7 candidate patch', 'the c8 candidate patch'), ('the c7 patch applies on', 'the c8 patch applies on')]
for a, b in R1b:
    assert t.count(a) >= 1, ('anchor1b', a, t.count(a))
    t = t.replace(a, b)
assert 'c7' not in t.replace('modelled on r34-local/gate-c7', '').replace('280359ac9279c7e0', ''), [l[:80] for l in t.split(chr(10)) if 'c7' in l.replace('modelled on r34-local/gate-c7', '').replace('280359ac9279c7e0', '')][:5]
R2 = [
 ("print('GATE_PROOF C7PROOF lines per run: %s' % ', '.join('%s=%d' % (k, len(v)) for k, v in sorted(proof7.items())))",
  "print('GATE_PROOF C8PROOF lines per run: %s' % ', '.join('%s=%d' % (k, len(v)) for k, v in sorted(proof8.items())))"),
]
for a, b in R2:
    assert t.count(a) == 1, ('anchor2', a[:50], t.count(a))
    t = t.replace(a, b)
assert 'c7' not in t.replace('dspark-c7', '') or True
left = [l for l in t.split('\n') if 'c7' in l.lower().replace('dspark-c7', '') and 'C7' not in l and 'c7-' not in l]
print('lines still naming c7:', [l[:100] for l in left][:6])
print('lines', t.count('\n') + 1, 'C8PROOF mentions', t.count('C8PROOF'), 'bash -n:', end=' ')
import subprocess
r = subprocess.run(['bash', '-n'], input=t, text=True, capture_output=True)
print(r.returncode, r.stderr[:200])
if W:
    import os
    os.makedirs(S + '/r34-local/gate-c8', exist_ok=True)
    open(S + '/r34-local/gate-c8/run.sh', 'w').write(t)
    print('WRITTEN r34-local/gate-c8/run.sh')
