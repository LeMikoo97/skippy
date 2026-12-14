#!/usr/bin/python3
"""mk_hb48.py [--preview|--write] - build recovery-src/heartbeat-fleet-watch-48-prompt.txt from the VERIFIED 47 file.

The 47 prompt still names the CANCELLED first submission of round c7 as the job in flight. The 48 prompt names the LIVE job
(recovery-src/m3uns-c7-m3ultra-reprio.json) AND the second job of the campaign (Round 37, M6B-NS: the same c7 job on the M6 b,
recovery-src/m6bns-c7-m6b-submit.json). Changed (content-anchored, every other line asserted unchanged): the head of the summary
(schedule name, read time, both jobs with their status and re-run ids), step (2) (two jobs in flight), step (3)'s reading-tool clause,
step (5)'s schedule sentence and the M6 sentence. Refuses unless BOTH jobs are queued/running and the 47 schedule is active (once a job
has ended the summary is rebuilt from its result file after the close-out).
"""
import glob
import hashlib
import json
import os
import subprocess
import sys
import time

D = '/Users/jdumay/skippy-fleet-hillclimb'
SRC = D + '/recovery-src/heartbeat-fleet-watch-47-prompt.txt'
OUT = D + '/recovery-src/heartbeat-fleet-watch-48-prompt.txt'
SRC_SHA = 'cb83cbaf0701c5fc66445838d69e75e27d90da05fc776de1355d729f6ab93120'
PREV, PREVN, N, NX = '1c776122', 47, 48, 49
OLD, NEW = 'job_tg9yhm7n38v4nr2', 'job_m82zfz49dvmrh3v'
mode = [a for a in sys.argv[1:] if a in ('--preview', '--write')]
assert len(mode) + len([a for a in sys.argv[1:] if a not in ('--preview', '--write')]) == 1, __doc__
WRITE = mode == ['--write']

rec = json.load(open(D + '/recovery-src/m3uns-c7-m3ultra-reprio.json'))
assert rec['old_job'] == OLD and rec['job'] == NEW and rec['priority'] == 55
sch = json.load(open(os.path.expanduser('~/.paseo/schedules/%s.json' % PREV)))
runs = sch.get('runs') or []
assert sch.get('status') == 'active' and sch.get('id') == PREV and sch['name'].startswith('fleet-watch-%d (' % PREVN)
q = subprocess.run(['jy', 'job', NEW], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
assert q.returncode == 0, 'jy job failed'
st = json.loads(q.stdout.decode()).get('status')
assert st in ('queued', 'running'), ('the live c7 job is no longer in flight', st)
NOW = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())

raw = open(SRC, 'rb').read()
assert hashlib.sha256(raw).hexdigest() == SRC_SHA, 'the 47 file is not the verified one'
text = raw.decode('utf-8')
assert text.endswith('\n') and '\t' not in text
L0 = text[:-1].split('\n')
assert text.count(OLD) == 3, text.count(OLD)

M3, M6 = NEW, 'job_zfy3pf72mpxth77'
q6 = subprocess.run(['jy', 'job', M6], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
assert q6.returncode == 0, 'jy job failed (M6 b job)'
st6 = json.loads(q6.stdout.decode()).get('status')
assert st6 in ('queued', 'running'), ('the M6 b job is no longer in flight', st6)      # once a job has ended the summary is rebuilt from its result file
R = [  # (old, new) - each old must occur exactly once, in this order
    ('NEVER submit c7 again (a re-run is `jy rerun %s`, at most ONE).' % OLD,
     'NEVER submit c7 again (a re-run is `jy rerun %s`, at most ONE).' % M3),
    ('ONE job of this campaign is IN FLIGHT: round c7, `%s` - NEVER submit it again and build no other round while it runs: status only, pass note, reply briefly.' % OLD,
     'TWO jobs of this campaign are IN FLIGHT: round c7 on the M3 Ultra, `%s`, and round 37 (the same c7 job on the M6 b `macmini-2x4jx1`), `%s` (submitted ONCE '
     '2026-12-14T11:29:08Z on the operator\'s word of 11:21Z) - NEVER submit either again and build no other round while they run: status only for BOTH, pass note, '
     'reply briefly.' % (M3, M6)),
    ('round c7 - `%s`, name' % OLD, 'round c7 - `%s`, name' % M3),
    ('submitted ONCE 2026-12-14T08:20:25Z - QUEUED at this read; its close-out is NOT done)',
     'the LIVE job: submitted ONCE 2026-12-14T11:01:54Z at priority 55 on the operator\'s word of 2026-12-14T10:54Z (Bump priority here a bit) - the unrun first '
     'submission `%s` (priority 50) was CANCELLED at 11:01:54Z with 0 runs and is HISTORY: never close the round out on its cancelled status, never read its log as a '
     'measurement; %s at this read; its close-out is NOT done). A SECOND job of this campaign is IN FLIGHT since 2026-12-14T11:29:08Z on the operator\'s word of 11:21Z '
     '(Round 37, M6B-NS, Part A registered 11:28:22Z): the SAME c7 job on the M6 b `macmini-2x4jx1` - `%s`, name `skippy-inkling2-m6bns-c7-m6b-5e0f86e6a4a8`, priority 50 - '
     '%s at this read (NEVER submit it again; a re-run is `jy rerun %s`, at most ONE; its verdict is RECORDED ONLY under Part A Round 37 and never alters the M3 Ultra '
     'verdict; its old-d0 arm is the M6 b baseline).' % (OLD, st.upper(), M6, st6.upper(), M6)),
    ('(fleet-watch-%d; ONE job of this campaign IN FLIGHT at the 2026-12-14T10:45:25Z read:' % PREVN,
     '(fleet-watch-%d; TWO jobs of this campaign IN FLIGHT at the %s read:' % (N, NOW)),
    ('THIS schedule is fleet-watch-%d (created at the 8th run of its predecessor fleet-watch-46 `d340fb41`, which is deleted once this one is '
     'verified; the state file is authoritative); its successor is fleet-watch-%d (a NEW name;' % (PREVN, N),
     'THIS schedule is fleet-watch-%d (created at the 2nd run of its predecessor fleet-watch-%d `%s`, which is deleted once this one is '
     'verified; the state file is authoritative); its successor is fleet-watch-%d (a NEW name;' % (N, PREVN, PREV, NX)),
    ("the operator's M6 question is OPEN (the M6 b only, depth-0 standing 30.803 tok/s; the target needs their word) - nothing registered, nothing submitted.",
     "the operator's M6 question of 10:54Z is answered NOT instead, and their word of 2026-12-14T11:21Z (\"Even if you need to baseline again in m6 do that\") is Round 37, "
     "M6B-NS: the same c7 job on the M6 b, its baseline the old-d0 arm of that job (the PR #404 row's depth-0 standing there: 30.803 tok/s); its verdict is recorded only "
     "and never decided on for the M3 Ultra climb; the M6 a stays off-limits."),
    ('(`tools/m3uns_dispatch.py 7 --write` for c7; it writes `record/results/m3uns-c7-m3ultra-5e0f86e6a4a8.json`)',
     '(`tools/m3uns_dispatch.py 7 --write` for c7 on the M3 Ultra; it writes `record/results/m3uns-c7-m3ultra-5e0f86e6a4a8.json`; `tools/m6bns_dispatch.py 7 --write` for '
     'the M6 b job; it writes `record/results/m6bns-c7-m6b-5e0f86e6a4a8.json` - the M3 Ultra close-out FIRST and complete, then the M6 b\'s, whose verdict is RECORDED ONLY '
     'under Part A Round 37: no commit, it never alters the M3 Ultra verdict)'),
]
new = text
for a, b in R:
    assert new.count(a) == 1, ('anchor count', new.count(a), a[:60])
    new = new.replace(a, b, 1)
L1 = new[:-1].split('\n')
assert len(L1) == len(L0)
changed = [i for i, (a, b) in enumerate(zip(L0, L1)) if a != b]
assert sorted(changed) == [0, 10, 11, 13], changed
assert new.count(OLD) == 1 and new.count(M3) == 3 and new.count(M6) == 3, (new.count(OLD), new.count(M3), new.count(M6))
assert new.count('fleet-watch-%d' % N) == 2 and new.count('fleet-watch-%d' % PREVN) == 1 and new.count('fleet-watch-%d' % NX) == 1
assert new.count(PREV) == 1 and 'd340fb41' not in new and 'fleet-watch-46' not in new and new.endswith('\n')
sha = hashlib.sha256(new.encode()).hexdigest()
print('47 file %d chars | 48 prompt %d chars (%+d) | sha256 %s | runs of 47 at this write: %d | M3 Ultra job %s | M6 b job %s' % (
    len(text), len(new), len(new) - len(text), sha, len(runs), st, st6))
for i in changed:
    print('line %d (%d -> %d chars)' % (i, len(L0[i]), len(L1[i])))
if WRITE:
    assert not os.path.exists(OUT), 'the 48 prompt file exists already'
    fd = os.open(OUT, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write(new)
    assert open(OUT, encoding='utf-8').read() == new and oct(os.stat(OUT).st_mode & 0o777) == '0o600'
    print('WRITTEN at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), OUT)
else:
    print('PREVIEW ONLY - pass --write to write')
