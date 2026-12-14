#!/usr/bin/python3
"""mk_hb_next.py <N> <labview.json> [--preview] [--write] - build the fleet-watch-<N> prompt from the VERIFIED fleet-watch-<N-1> file.

Asserted replacements only; N is 45 or more. The general form of tools/mk_hb44.py (written for 43 -> 44; it stays as the record of that step).
<labview.json> is the COMPLETE active lab view (`jy jobs --status running,queued --limit 100`): the c6 job must be in it (queued or running).
--preview  exercises every replacement on the current files WITHOUT the run-count assertion and writes /tmp/hb<N>.preview.txt (nothing durable).
--write    creates recovery-src/heartbeat-fleet-watch-<N>-prompt.txt ONCE (O_EXCL, mode 600); requires the <N-1> schedule to be ACTIVE with
           8 runs or more (the registered succession threshold: at 8 of its 14 runs at the latest by the tenth - a WARNING is printed past the 10th).
What changes against the <N-1> file - nothing else, because c6 is still the round in flight: (1) the summary's "as written" time; (2) the summary's
status fact of the c6 job, read from the lab view (queued: minutes, the node's holder, the higher-priority queue and the same-priority queue split
into newer and older jobs with the nodes their families run on now; running: start, queue minutes, co-tenants); (3) step (5): this schedule, its
predecessor and its successor (names and ids).
If c6 has ENDED this tool refuses: the successor's summary is then written from the close-out (tools/mk_hb43.py is the pattern for a new summary).
The predecessor is the ONE active schedule named "fleet-watch-<N-1> (...)"; its stored prompt must equal the <N-1> file minus the trailing newline.
The state file stays authoritative.
"""
import calendar
import hashlib
import json
import os
import re
import sys
import time

D = '/Users/jdumay/skippy-fleet-hillclimb'
C6 = 'job_bqqv0nm5gjvdptf'
NODE = 'macstudio-4f19n3'
NOT_MINE = ('CI', 'hwprobe')   # name prefixes that are not single-node lab jobs of a workstream (CI rows, the idle hardware probes)
args = sys.argv[1:]
pos = [a for a in args if not a.startswith('--')]
assert len(pos) == 2 and pos[0].isdigit() and int(pos[0]) >= 45, __doc__
N = int(pos[0])
write, preview = '--write' in args, '--preview' in args
assert not (write and preview), '--preview and --write exclude each other'
SRC = D + '/recovery-src/heartbeat-fleet-watch-%d-prompt.txt' % (N - 1)
OUT = D + '/recovery-src/heartbeat-fleet-watch-%d-prompt.txt' % N
t = lambda x: calendar.timegm(time.strptime(x[:19], '%Y-%m-%dT%H:%M:%S'))   # noqa: E731  (UTC epoch)


def fam(name):
    """The job family: the name without a trailing hex token (a commit id)."""
    head, sep, tail = (name or '').rpartition('-')
    return head if sep and 8 <= len(tail) <= 14 and all(c in '0123456789abcdef' for c in tail) else (name or '')


def families(rows):
    """'family (count), ...' ordered by count."""
    c = {}
    for j in rows:
        c[fam(j.get('name'))] = c.get(fam(j.get('name')), 0) + 1
    return ', '.join('{0} ({1})'.format(k[:48], v) for k, v in sorted(c.items(), key=lambda kv: (-kv[1], kv[0])))


def running_of(rows, pool):
    """For every family in rows, the nodes its running jobs (pool) are on now."""
    out = []
    for f in sorted({fam(j.get('name')) for j in rows}):
        r = [j for j in pool if fam(j.get('name')) == f]
        if r:
            out.append('{0} on {1}'.format(f[:48], ', '.join(sorted({str(j.get('machine_node')) for j in r}))[:90]))
    return '; '.join(out) or 'none of them'


def ordinal(k):
    return '%d%s' % (k, 'th' if 10 <= k % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(k % 10, 'th'))


src = open(SRC, encoding='utf-8').read()
assert src.endswith('\n') and '\t' not in src and '\\' not in src

# the predecessor: the ONE active schedule named fleet-watch-<N-1> (...)
cands = []
for p in os.listdir(os.path.expanduser('~/.paseo/schedules')):
    if not p.endswith('.json'):
        continue
    try:
        s = json.load(open(os.path.expanduser('~/.paseo/schedules/' + p)))
    except Exception:
        continue
    if (s.get('name') or '').startswith('fleet-watch-%d (' % (N - 1)) and s.get('status') == 'active':
        cands.append(s)
assert len(cands) == 1, ('expected ONE active fleet-watch-%d schedule' % (N - 1), len(cands))
sch = cands[0]
PREVID = sch['id']
assert (sch.get('prompt') or '') == src[:-1], 'the stored prompt of the predecessor differs from the %d file' % (N - 1)
nruns = len(sch.get('runs') or [])
if not preview:
    assert sch.get('status') == 'active' and nruns >= 8, ('the %d schedule is not active with 8 runs or more' % (N - 1), sch.get('status'), nruns)
    if nruns > 10:
        print('WARNING: the succession is past the tenth run (%d) - the rule says at the latest by the tenth' % nruns)
assert not os.path.exists(OUT), 'refusing to overwrite ' + OUT

# the lab picture every number of the status fact is taken from
lv = json.load(open(pos[1]))
js = lv['jobs']
assert not lv.get('next_cursor') and len(js) == (lv.get('total') or len(js)), 'the lab view is not complete (read it with --limit 100)'
mine = [j for j in js if j.get('id') == C6]
assert len(mine) == 1 and mine[0].get('status') in ('queued', 'running'), \
    'c6 is not queued or running in this view: its close-out comes first and the successor summary is written from it, not by this tool'
mine = mine[0]
lv_time = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(os.stat(pos[1]).st_mtime))
created = mine['created_at'][:19] + 'Z'
assert created == '2026-12-13T23:21:02Z', created
prio = mine.get('priority')
if mine['status'] == 'queued':
    q = int((t(lv_time) - t(created)) // 60)
    on_node = [j for j in js if j.get('machine_node') == NODE and j.get('status') == 'running']
    others = [j for j in js if j.get('status') == 'queued' and j.get('id') != C6 and not (j.get('name') or '').startswith(NOT_MINE)
              and isinstance(j.get('priority'), int)]
    if isinstance(prio, int):
        ahead = [j for j in others if j['priority'] > prio]
        same_new = [j for j in others if j['priority'] == prio and (j.get('created_at') or '') > created]
        same_old = [j for j in others if j['priority'] == prio and (j.get('created_at') or '') <= created]
    else:
        ahead, same_new, same_old = others, [], []
    fact = ('QUEUED at the {lv} read ({q} minutes in the queue; attempts {att}). The lab serves older and higher-priority jobs first (INFERRED from '
            'two jobs that went ahead of this one): this job\'s priority is {prio}; running on `{node}` now: {on}; other queued jobs that are not '
            'CI rows (the listing does not show which node a queued job waits for) - with a higher priority: {hi}; with the same priority and '
            'newer than this job: {sn}, of which running now: {sr}; with the same priority and older than it: {so} - jobs of other workstreams, '
            'read-only observations, NEVER touched; no end time is known, so no ETA is claimed'.format(
                lv=lv_time, q=q, att=mine.get('attempts'), prio=prio, node=NODE,
                on=', '.join('"{0}" since {1}'.format((j.get('name') or '')[:44], (j.get('started_at') or '')[:19] + 'Z') for j in on_node) or 'none',
                hi=', '.join('{0} (priority {1})'.format((j.get('name') or '')[:44], j['priority']) for j in ahead) or 'none',
                sn=families(same_new) or 'none', sr=running_of(same_new, [j for j in js if j.get('status') == 'running']),
                so=families(same_old) or 'none'))
    assert fact.count('%') == 0
    short = 'QUEUED'
else:
    started = mine['started_at'][:19] + 'Z'
    co = [j for j in js if j.get('machine_node') == NODE and j.get('id') != C6 and j.get('status') == 'running']
    fact = ('RUNNING on `{node}` since {start} after {q} minutes in the queue (read {lv}); about 35-50 minutes of arms plus a settle of up to '
            '2400 s once started, INFERRED from c1, c4 and c5; {n} other job(s) run on the same node ({co}) - not this campaign\'s, never touched; '
            'whether they disturb the arms is for the reading tool\'s validity lines to say'.format(
                node=NODE, start=started, q=int((t(started) - t(created)) // 60), lv=lv_time, n=len(co),
                co=', '.join('"{0}"'.format((j.get('name') or '')[:44]) for j in co) or 'none'))
    short = 'RUNNING since ' + started[11:16] + 'Z'

out = src
n = 0


def rep(a, b):
    """Replace an anchor that occurs once (asserted on the original and on the evolving text)."""
    global out, n
    assert src.count(a) == 1, ('anchor count in the source', src.count(a), a[:80])
    assert out.count(a) == 1, ('anchor count in the evolving text', out.count(a), a[:80])
    out = out.replace(a, b)
    n += 1


def between(a, b, new):
    """Replace the text from a start marker (inclusive) to an end marker (exclusive); both must occur once, a before b."""
    global out, n
    assert src.count(a) == 1 and src.count(b) == 1, ('marker count in the source', src.count(a), src.count(b), a[:60], b[:60])
    assert out.count(a) == 1 and out.count(b) == 1, ('marker count in the evolving text', out.count(a), out.count(b), a[:60], b[:60])
    i, j = out.index(a), out.index(b)
    assert i < j, 'the start marker must precede the end marker'
    out = out[:i] + new + out[j:]
    n += 1


# [1] the summary's title and "as written" time
between('Pass of the Skippy Inkling 2 Mini (Q4) fleet hill climb (fleet-watch-%d; ONE lab job of this campaign in flight at the ' % (N - 1),
        ' read: round c6',
        'Pass of the Skippy Inkling 2 Mini (Q4) fleet hill climb (fleet-watch-%d; ONE lab job of this campaign in flight at the ' % N + lv_time)
# [2] the summary's status fact of the c6 job
between('submitted ONCE 2026-12-13T23:21:02Z - ', '. NEVER submit this round again:', 'submitted ONCE 2026-12-13T23:21:02Z - ' + fact)
# [3] the heartbeat step: the names and ids, read from the source so that the chain is exact
pat = (r'THIS schedule is fleet-watch-%d \(created at the (\d+(?:st|nd|rd|th)) run of its predecessor fleet-watch-%d `([0-9a-f]{8})`, '
       r'which is deleted once this one is verified; the state file is authoritative\); its successor is fleet-watch-%d \(a NEW name;')
m = re.findall(pat % (N - 1, N - 2, N), src)
assert len(m) == 1, ('the heartbeat step of the %d file does not have the expected shape' % (N - 1), len(m))
PREV2 = m[0][1]
old3 = ('THIS schedule is fleet-watch-%d (created at the %s run of its predecessor fleet-watch-%d `%s`, which is deleted once this one is '
        'verified; the state file is authoritative); its successor is fleet-watch-%d (a NEW name;' % (N - 1, m[0][0], N - 2, PREV2, N))
new3 = ('THIS schedule is fleet-watch-%d (created at the %s run of its predecessor fleet-watch-%d `%s`, which is deleted once this one is '
        'verified; the state file is authoritative); its successor is fleet-watch-%d (a NEW name;' % (N, ordinal(nruns), N - 1, PREVID, N + 1))
rep(old3, new3)

# checks
assert '\t' not in out and '\\' not in out and out.endswith('\n')
assert out.count('fleet-watch-%d' % (N - 1)) == 1 and out.count('fleet-watch-%d' % N) == 2 and out.count('fleet-watch-%d' % (N + 1)) == 1, (
    out.count('fleet-watch-%d' % (N - 1)), out.count('fleet-watch-%d' % N), out.count('fleet-watch-%d' % (N + 1)))
assert out.count(PREV2) == 0 and out.count(PREVID) == 1 and out.count(C6) == 2 and out.count(fact[:40]) == 1, (
    out.count(PREV2), out.count(PREVID), out.count(C6), out.count(fact[:40]))
print('replacements', n, '| chars', len(src), '->', len(out), '| lines', src.count('\n'), '->', out.count('\n'),
      '| sha256', hashlib.sha256(out.encode()).hexdigest())
print('c6', mine['status'], '| priority', prio, '| view', lv_time, len(js), 'active | %d runs' % (N - 1), nruns, 'of', sch.get('maxRuns'),
      '| predecessor id', PREVID, '| its predecessor', PREV2)
print('schedule name for the CLI: fleet-watch-%d (Round 34 c6 IN FLIGHT - {0} {1}; standing 40.432; +50 pct = 55.044 tok/s at depth 0; kept '
      'while the climb is active on the operator\'s word)'.format(C6, short) % N)
if write:
    fd = os.open(OUT, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write(out)
    print('WRITTEN', OUT, 'at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
else:
    p = '/tmp/hb%d.preview.txt' % N
    open(p, 'w', encoding='utf-8').write(out)
    os.chmod(p, 0o600)
    print('dry run - nothing durable written; preview', p)
