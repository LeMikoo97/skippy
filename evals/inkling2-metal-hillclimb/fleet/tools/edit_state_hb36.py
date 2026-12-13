#!/usr/bin/python3
"""edit_state_hb36.py <created time> <verified time> [--write]

Item 8 and the section 5 line after REINSTATING the heartbeat (the operator's word "Reinstate heartbeat", 2026-12-13T08:29Z):
`f445df58` fleet-watch-36, created 2026-12-13T08:30:15Z through the paseo CLI with the prompt read from a NEW, shorter file
(recovery-src/heartbeat-fleet-watch-36-prompt.txt; flag (8) answered), verified 08:30:18Z. Unique anchors, dry run by default.
"""
import os
import shutil
import sys
import time

P = '/Users/jdumay/skippy-fleet-hillclimb/RECOVERY-STATE.md'
args = sys.argv[1:]
write = '--write' in args
pos = [a for a in args if not a.startswith('--')]
assert len(pos) == 2, __doc__
created, verified = pos
src = open(P, encoding='utf-8').read()
out = src
n = 0


def rep(a, b):
    global out, n
    assert src.count(a) == 1, ('anchor count in the source', src.count(a), a[:90])
    assert out.count(a) == 1, ('anchor count in the evolving text', out.count(a), a[:90])
    out = out.replace(a, b)
    n += 1


A1 = ('NO HEARTBEAT EXISTS: `fb7ca0dd` fleet-watch-35 (created 2026-12-12T00:03:43Z, 3 of 14 runs used) was DELETED at 2026-12-12T01:23:10Z on the '
      'operator\'s word "Stop heart beat" (2026-12-12T01:23Z); its file was confirmed gone at 2026-12-12T01:23:17Z; no successor was created - nothing was due '
      '(no lab job in flight, round c3 not submitted) and a new schedule is created only when the next job is submitted (item 8 holds the history).')
B1 = ('ONE HEARTBEAT EXISTS: `f445df58` fleet-watch-36 (created ' + created + ' on the operator\'s word "Reinstate heartbeat", 2026-12-13T08:29Z; '
      'cron */15 UTC, maxRuns 14, first fire 08:45Z, expiring 2026-12-13T14:30:15Z; verified ' + verified + '); it is kept while a lab job is in flight or an '
      'ordered item is due - ONE job is in flight: the climb round c3 `job_2pn2ypxcs1wge4x` (queued 2026-12-13T07:45:44Z); its prompt is a NEW, shorter file '
      'that defers to this state file (item 8 holds the details).')
rep(A1, B1)

A2 = ('8. Heartbeat: NONE - NO schedule exists, and NO schedule was created for the c3 job (`job_2pn2ypxcs1wge4x`, queued 2026-12-13T07:45:44Z): '
      'the operator\'s word "Stop heart beat" (2026-12-12T01:23Z) stands, so nothing polls the job and its reading waits for the next\n'
      '   "continue". A schedule is created only if the operator asks for one (or the climb is resumed as a standing loop).\n'
      '   History: NO schedule exists')
B2 = ('8. Heartbeat: ONE - `f445df58` fleet-watch-36, created ' + created + ' through the paseo CLI (`paseo heartbeat create --cron "*/15 * * * *"\n'
      '   --timezone UTC --name "<name>" --max-runs 14 --expires-in 6h --json "$(cat <file>)"`, the prompt READ from the file, nothing typed), on the\n'
      '   operator\'s word "Reinstate heartbeat" (2026-12-13T08:29Z). cron */15 UTC, maxRuns 14, first fire 08:45Z, expiring 2026-12-13T14:30:15Z (6.000 h\n'
      '   after creation); target agent 7e5e6443-9613-475f-9c82-2a5b40706a9f (the environment\'s PASEO_AGENT_ID, checked before the call). Its prompt is a\n'
      '   NEW, SHORTER file - `recovery-src/heartbeat-fleet-watch-36-prompt.txt`, 7465 chars, sha256\n'
      '   c839ae3bc96740bcbf57bb9175dc8cd5244a1a3b16ed171d943491fee38a6a99 - written from scratch and DEFERRING TO THIS STATE FILE for the detail (that is\n'
      '   flag (8), now answered in the affirmative by the reinstatement itself); verified ' + verified + ' by tools/verify_hb.py against the file (the stored\n'
      '   prompt equals the file minus its trailing newline; every other check holds - id, active, cadence, maxRuns 14, runs 0, target agent, the 6.000 h\n'
      '   expiry, next fire 08:45Z). It is kept while a lab job is in flight or an ordered item is due - ONE job is in flight: the climb round c3\n'
      '   `job_2pn2ypxcs1wge4x`. Its successor is fleet-watch-37 (a NEW name; its prompt written to recovery-src/ first with the in-flight paragraph up to\n'
      '   date), created at 8 of its 14 runs at the latest by the tenth (count `runs` in ~/.paseo/schedules/f445df58.json, never fires), verified with\n'
      '   tools/verify_hb.py, and then this one is deleted - only once the successor is verified, as the last step of a pass. When no lab job is in flight\n'
      '   and nothing is due: create no successor and delete it (operator directive 20:05Z, "Stop checking if there\'s nothing going on.").\n'
      '   History: the schedule deleted on 2026-12-12 ("Stop heart beat") and its predecessor')
rep(A2, B2)

last = [l for l in out.split('\n') if l.strip()][-1]
assert last.startswith('- 2026-'), last[:120]
print('edits:', n, 'lines', len(src.split('\n')), '->', len(out.split('\n')))
if not write:
    print('dry run only (pass --write)')
    sys.exit(0)
os.makedirs('/tmp/dir1', exist_ok=True)
shutil.copy2(P, '/tmp/dir1/STATE.before-hb36.md')
open(P, 'w', encoding='utf-8').write(out)
print('WRITTEN at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
