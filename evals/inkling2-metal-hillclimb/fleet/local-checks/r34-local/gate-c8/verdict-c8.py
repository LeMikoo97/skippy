import glob, json, os, re, sys
L, rc = sys.argv[1], int(sys.argv[2])
REF = '280359ac9279c7e0'
ARMS = ['old-d7', 'new-kept-d7', 'new-kept-d0', 'new-c6-d7', 'new-c6-d0', 'new-c8-d7', 'new-c8-d0', 'old-d0']
WARM = ['warmup-kept', 'warmup-c6', 'warmup-c8']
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
if sorted(recs) != sorted(ARMS + WARM):
    problems.append('runs %s, expected %s' % (sorted(recs), sorted(ARMS + WARM)))
for t, r in recs.items():
    if r.get('ids_sha') != [REF]:
        problems.append('ids of %s: %s' % (t, r.get('ids_sha')))
    want = '0' if t.endswith('-d0') else '7'
    if str(r.get('depth')) != want or r.get('reps') != 1:
        problems.append('%s: depth %s reps %s' % (t, r.get('depth'), r.get('reps')))
proof, proof8, c6step = {}, {}, {}
for f in sorted(glob.glob(os.path.join(L, 'out', 'server-*.log'))):
    tag = os.path.basename(f)[len('server-'):-len('.log')]
    txt = open(f, errors='replace').read().split('\n')
    proof[tag] = [s for s in txt if s.startswith('C6PROOF')]
    proof8[tag] = [s for s in txt if s.startswith('C8PROOF')]
    n, n8 = len(proof[tag]), len(proof8[tag])
    if tag in ('new-c6-d0', 'new-c8-d0'):
        if n != 1:
            problems.append('%s carries %d C6PROOF lines (exactly one expected)' % (tag, n))
        else:
            m = re.search(r'step_dispatches=(\d+) step_elided=(\d+) step_c6_groups=(\d+) step_c6_elided=(\d+)', proof[tag][0])
            if not m:
                problems.append('the C6PROOF line of %s has no step counters' % tag)
            else:
                d, e, g, ge = map(int, m.groups())
                c6step[tag] = (g, ge)
                if not (g > 0 and ge > 0):
                    problems.append('the C6PROOF reduction of %s is not positive: %s' % (tag, proof[tag][0][-160:]))
    elif n != 0:
        problems.append('%s carries %d C6PROOF lines (the switch is off there)' % (tag, n))
    if tag in ('new-c8-d0', 'new-c8-d7', 'warmup-c8'):
        lines8 = set(proof8[tag])
        if n8 < 1:
            problems.append('%s carries %d C8PROOF lines (at least one expected)' % (tag, n8))
        elif len(lines8) != 1:
            problems.append('%s carries differing C8PROOF lines: %s' % (tag, sorted(lines8)[:3]))
        else:
            m = re.search(r'a1=(\d+) a2=(\d+) n_tokens=1$', proof8[tag][0])
            if not m:
                problems.append('the C8PROOF line has no a1/a2 counters: %s' % proof8[tag][0][-160:])
            else:
                a1, a2 = map(int, m.groups())
                print('GATE_PROOF %s: a1 %d a2 %d (lines %d)' % (tag, a1, a2, n8))
                if a1 == 0 and a2 == 0:
                    problems.append('%s: the C8PROOF counts are 0 and 0' % tag)
                if (a1, a2) != (117, 24):
                    problems.append('%s: the C8PROOF counts %d and %d differ from the site counts measured by the gate of 14:42Z, 117 and 24' % (tag, a1, a2))
    elif n8 != 0 and tag != 'warmup-c8':
        problems.append('%s carries %d C8PROOF lines (the c8 switch is off there)' % (tag, n8))
if len(c6step) == 2 and c6step['new-c6-d0'] != c6step['new-c8-d0']:
    problems.append('the c6 step numbers differ between the c6 and the c8 arm: %s against %s' % (c6step['new-c6-d0'], c6step['new-c8-d0']))
elif len(c6step) == 2:
    print('GATE_PROOF c6 step numbers identical in the c6 and the c8 arm: groups %d elided %d' % c6step['new-c6-d0'])
print('GATE_PROOF C6PROOF lines per run: %s' % ', '.join('%s=%d' % (k, len(v)) for k, v in sorted(proof.items())))
print('GATE_PROOF C8PROOF lines per run: %s' % ', '.join('%s=%d' % (k, len(v)) for k, v in sorted(proof8.items())))
print('GATE_IDS %s %s' % (t, recs.get(t, {}).get('ids_sha')))
if problems:
    print('GATE VERDICT FAIL: ' + ' | '.join(problems))
    sys.exit(1)
print('GATE VERDICT PASS')