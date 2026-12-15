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
