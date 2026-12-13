#!/usr/bin/python3
"""edit_state_c3sub.py <now> <job id> [--write]

Section 5 (the in-flight paragraph, the job counts line) and item 8 (the heartbeat) after the c3 submit of 2026-12-13T07:45:44Z.
The operator's word "Stop heart beat" (2026-12-12T01:23Z) stands: NO schedule is created for the c3 job - the result is read
when the operator says continue. Unique anchors, dry run by default; the file must keep a pass line last.
"""
import os
import shutil
import sys
import time

P = '/Users/jdumay/skippy-fleet-hillclimb/RECOVERY-STATE.md'
args = sys.argv[1:]
write = '--write' in args
pos = [a for a in args if not a.startswith('--')]
assert len(pos) == 2 and pos[0].startswith('2026-12-13T') and pos[1].startswith('job_'), __doc__
now, jid = pos
src = open(P, encoding='utf-8').read()
out = src
n = 0


def rep(a, b):
    global out, n
    assert src.count(a) == 1, ('anchor count in the source', src.count(a), a[:90])
    assert out.count(a) == 1, ('anchor count in the evolving text', out.count(a), a[:90])
    out = out.replace(a, b)
    n += 1


# [1] section 5: the in-flight paragraph
A1 = 'In flight (read 2026-12-12T00:30:13Z; status only, never a wait): NO lab job - ROUND 34 climb round c2'
B1 = ('In flight (read ' + now + '; status only, never a wait): ONE lab job - ROUND 34 climb round c3, the op-level depth-0 PROFILE job\n'
      '`' + jid + '` (skippy-inkling2-m3uns-c3-m3ultra-e00741379c76; bundle e00741379c76; submitted 2026-12-13T07:45:44Z on macstudio-4f19n3,\n'
      'QUEUED at the submit) - a profile, no verdict; the standing number stays 40.432. Read it when it ends with\n'
      '`bash tools/save_logs.sh fleet-jobs-all.json` then, in ONE step, `/usr/bin/python3 tools/m3uns_nodeprof.py 3 --write &&\n'
      '.venv-mlflow/bin/python tools/mlflow_export.py --write <the result file it names>`; INVALID -> the ONE `jy rerun ' + jid + '`. The c2 job\n'
      '`job_yay05byk7p911yc` is the history below.')
rep(A1, B1)

# [2] the job counts line
A2 = '- 81 jobs, 81 succeeded, 0 running, 0 queued, 0 UNKNOWN (read 2026-12-12T00:30Z).'
B2 = ('- 82 jobs, 81 succeeded, 0 running, 1 queued (c3, ' + jid + '), 0 UNKNOWN (read ' + now + ').')
rep(A2, B2)

# [3] item 8: no schedule exists and the c3 job is NOT polled (the operator's word stands)
A3 = '8. Heartbeat: NONE - NO schedule exists'
B3 = ('8. Heartbeat: NONE - NO schedule exists, and NO schedule was created for the c3 job (`' + jid + '`, queued 2026-12-13T07:45:44Z): '
      'the operator\'s word "Stop heart beat" (2026-12-12T01:23Z) stands, so nothing polls the job and its reading waits for the next\n'
      '   "continue". A schedule is created only if the operator asks for one (or the climb is resumed as a standing loop).\n'
      '   History: NO schedule exists')
rep(A3, B3)

last = [l for l in out.split('\n') if l.strip()][-1]
assert last.startswith('- 2026-'), last[:120]
print('edits:', n, 'lines', len(src.split('\n')), '->', len(out.split('\n')))
if not write:
    print('dry run only (pass --write)')
    sys.exit(0)
os.makedirs('/tmp/dir1', exist_ok=True)
shutil.copy2(P, '/tmp/dir1/STATE.before-c3sub.md')
open(P, 'w', encoding='utf-8').write(out)
print('WRITTEN at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
