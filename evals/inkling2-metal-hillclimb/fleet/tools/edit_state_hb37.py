#!/usr/bin/python3
"""edit_state_hb37.py <created time> <verified time> <deleted time> [--write]

Item 8 and the section 5 heartbeat line after the SUCCESSION of 2026-12-13T10:30Z: the successor `c795cb1f` fleet-watch-37
(prompt file recovery-src/heartbeat-fleet-watch-37-prompt.txt, 7798 chars) was created at 10:30:54Z, verified at 10:31:04Z, and
the predecessor `f445df58` fleet-watch-36 was deleted (file confirmed gone). Unique anchors, dry run by default.
"""
import os
import shutil
import sys
import time

P = '/Users/jdumay/skippy-fleet-hillclimb/RECOVERY-STATE.md'
args = sys.argv[1:]
write = '--write' in args
pos = [a for a in args if not a.startswith('--')]
assert len(pos) == 3, __doc__
created, verified, deleted = pos
src = open(P, encoding='utf-8').read()
out = src
n = 0


def rep(a, b):
    global out, n
    assert src.count(a) == 1, ('anchor count in the source', src.count(a), a[:100])
    assert out.count(a) == 1, ('anchor count in the evolving text', out.count(a), a[:100])
    out = out.replace(a, b)
    n += 1


# --- section 5 line ---------------------------------------------------------------------------------------------------
A1 = ('ONE HEARTBEAT EXISTS: `f445df58` fleet-watch-36 (created 2026-12-13T08:30:15Z on the operator\'s word "Reinstate heartbeat", '
      '2026-12-13T08:29Z; cron */15 UTC, maxRuns 14, first fire 08:45Z, expiring 2026-12-13T14:30:15Z; verified 2026-12-13T08:30:18Z); '
      'it is kept while a lab job is in flight or an ordered item is due - ONE job is in flight: the climb round c3 '
      '`job_2pn2ypxcs1wge4x` (queued 2026-12-13T07:45:44Z); its prompt is a NEW, shorter file that defers to this state file '
      '(item 8 holds the details).')
B1 = ('ONE HEARTBEAT EXISTS: `c795cb1f` fleet-watch-37 (created ' + created + ', verified ' + verified + '; cron */15 UTC, maxRuns 14, '
      'first fire 10:45Z, expiring 2026-12-13T16:30:54Z; the SUCCESSOR of `f445df58` fleet-watch-36, which was DELETED at ' + deleted + ' '
      'once the successor was verified - `f445df58` had 8 of its 14 runs used); it is kept while a lab job is in flight or an ordered item '
      'is due - ONE job is in flight: the climb round c3 `job_2pn2ypxcs1wge4x` (queued 2026-12-13T07:45:44Z, unplaced); its prompt is a file '
      'that defers to this state file (item 8 holds the details).')
rep(A1, B1)

# --- item 8 -----------------------------------------------------------------------------------------------------------
A2 = '8. Heartbeat: ONE - `f445df58` fleet-watch-36, created 2026-12-13T08:30:15Z through the paseo CLI'
B2 = '8. Heartbeat: ONE - `c795cb1f` fleet-watch-37, created ' + created + ' through the paseo CLI'
rep(A2, B2)

A3 = ('   NEW, SHORTER file - `recovery-src/heartbeat-fleet-watch-36-prompt.txt`, 7465 chars, sha256\n'
      '   c839ae3bc96740bcbf57bb9175dc8cd5244a1a3b16ed171d943491fee38a6a99 - written from scratch and DEFERRING TO THIS STATE FILE for the detail (that is\n'
      '   flag (8), now answered in the affirmative by the reinstatement itself); verified 2026-12-13T08:30:18Z by tools/verify_hb.py against the file (the stored\n'
      '   prompt equals the file minus its trailing newline; every other check holds - id, active, cadence, maxRuns 14, runs 0, target agent, the 6.000 h\n'
      '   expiry, next fire 08:45Z). It is kept while a lab job is in flight or an ordered item is due - ONE job is in flight: the climb round c3\n'
      '   `job_2pn2ypxcs1wge4x`. Its successor is fleet-watch-37 (a NEW name; its prompt written to recovery-src/ first with the in-flight paragraph up to\n'
      '   date), created at 8 of its 14 runs at the latest by the tenth (count `runs` in ~/.paseo/schedules/f445df58.json, never fires), verified with\n'
      '   tools/verify_hb.py, and then this one is deleted - only once the successor is verified, as the last step of a pass. When no lab job is in flight\n'
      '   and nothing is due: create no successor and delete it (operator directive 20:05Z, "Stop checking if there\'s nothing going on.").')
B3 = ('   NEW file - `recovery-src/heartbeat-fleet-watch-37-prompt.txt`, 7798 chars, sha256\n'
      '   f3cd8cf134a4ea4455a048c6ca325131fc0f70db5f35ade0725dac8d3a6579fb - the fleet-watch-36 prompt with the in-flight paragraph brought up to\n'
      '   date (c3 still queued unplaced at 10:30Z after 165 min of queue wait; flag (9) answered - the kept set is committed on the climb branch) and\n'
      '   its own successor renamed to fleet-watch-38; it DEFERS TO THIS STATE FILE for the detail. Verified ' + verified + ' by tools/verify_hb.py against\n'
      '   the file (the stored prompt equals the file minus its trailing newline; every other check holds - id, active, cadence */15 UTC, maxRuns 14,\n'
      '   runs 0, target agent 7e5e6443-9613-475f-9c82-2a5b40706a9f, the 6.000 h expiry, next fire 10:45Z). It is kept while a lab job is in flight or an\n'
      '   ordered item is due - ONE job is in flight: the climb round c3 `job_2pn2ypxcs1wge4x`. Its successor is fleet-watch-38 (a NEW name; its prompt\n'
      '   written to recovery-src/ first with the in-flight paragraph up to date), created at 8 of its 14 runs at the latest by the tenth (count `runs` in\n'
      '   ~/.paseo/schedules/c795cb1f.json, never fires), verified with tools/verify_hb.py, and then `c795cb1f` is deleted - only once the successor is\n'
      '   verified, as the last step of a pass. When no lab job is in flight and nothing is due: create no successor and delete it (operator directive\n'
      '   20:05Z, "Stop checking if there\'s nothing going on.").\n'
      '   SUCCESSION of 2026-12-13T10:30Z: `f445df58` fleet-watch-36 (created 08:30:15Z, 8 of its 14 runs used: 08:45, 09:00, 09:15, 09:30, 09:45, 10:00,\n'
      '   10:15, 10:30Z) was DELETED at ' + deleted + ' (paseo delete_heartbeat returned success; ~/.paseo/schedules/f445df58.json confirmed GONE at\n'
      '   2026-12-13T10:31:14Z), after `c795cb1f` had been created and verified - every one of its passes was status-only, the c3 job never ended.')
rep(A3, B3)

last = [l for l in out.split('\n') if l.strip()][-1]
assert last.startswith('- 2026-'), last[:120]
print('edits:', n, 'lines', len(src.split('\n')), '->', len(out.split('\n')))
if not write:
    print('dry run only (pass --write)')
    sys.exit(0)
os.makedirs('/tmp/dir1', exist_ok=True)
shutil.copy2(P, '/tmp/dir1/STATE.before-hb37.md')
open(P, 'w', encoding='utf-8').write(out)
print('WRITTEN at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
