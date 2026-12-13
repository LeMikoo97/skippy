#!/usr/bin/python3
"""edit_state_c4reg.py - record the fleet-watch-38 -> fleet-watch-39 succession and round c4's Part A registration.

usage: edit_state_c4reg.py [--write]   dry run by default; backup to /tmp/dir1.
Anchors are unique strings of RECOVERY-STATE.md; the last non-empty line must remain a '- 2026-' pass line.
"""
import os
import shutil
import sys
import time

P = '/Users/jdumay/skippy-fleet-hillclimb/RECOVERY-STATE.md'
src = open(P).read()
out = src


def rep(a, b):
    global out
    assert src.count(a) == 1, ('anchor not unique or absent', a[:80], src.count(a))
    assert out.count(a) == 1, ('anchor lost', a[:80])
    out = out.replace(a, b)


# (1) item 8: a new leading paragraph for fleet-watch-39; the fw38 entry is kept verbatim as history
A1 = '8. Heartbeat: ONE - `1dede5c3` fleet-watch-38, created 2026-12-13T12:30:43Z'
B1 = (
"8. Heartbeat: ONE - `966725af` fleet-watch-39, created 2026-12-13T14:31:25Z through the paseo CLI (`paseo heartbeat create --cron \"*/15 * * * *\"\n"
"   --timezone UTC --name \"<name>\" --max-runs 14 --expires-in 6h --json \"$(cat <file>)\"`, the prompt READ from the file, nothing typed) - the\n"
"   FOURTH schedule of the reinstated series (after `f445df58`, `c795cb1f` and `1dede5c3`), created at the 14:30Z fire of its predecessor, its 8th\n"
"   of 14 runs, on the standing instruction that a schedule is kept while a lab job is in flight or an ordered item is due. cron */15 UTC, maxRuns\n"
"   14, first fire 14:45Z, expiring 2026-12-13T20:31:25Z (6.000 h after creation); target agent 7e5e6443-9613-475f-9c82-2a5b40706a9f (checked before\n"
"   the call). Its prompt is a NEW file - `recovery-src/heartbeat-fleet-watch-39-prompt.txt`, 8352 chars, sha256\n"
"   7cd2f2cad29913a491f99352402e9e8ed7b9e3523083c50e51033c7bce3dd8a9 - the fleet-watch-38 prompt with the in-flight paragraph replaced (nothing\n"
"   in flight; c3 MEASURED and its hypothesis FALSIFIED at 28.5 pct; round c4 registered in Part A and its candidate being prepared) and steps (2) to\n"
"   (4) rewritten for a campaign with no job in flight, its own successor named fleet-watch-40; it DEFERS TO THIS STATE FILE. Verified at\n"
"   2026-12-13T14:31:28Z by tools/verify_hb.py against the file (id, active, cadence */15 UTC, maxRuns 14, runs 0, target agent, the 6.000 h expiry,\n"
"   next fire 14:45Z; ONE non-equal opcode = the stored prompt equals the file minus its trailing newline): VERIFIED. SUCCESSION: `1dede5c3`\n"
"   fleet-watch-38 (created 2026-12-13T12:30:43Z, 8 of its 14 runs used: 12:45, 13:00, 13:15, 13:30, 13:45, 14:00, 14:15 and 14:30Z, all\n"
"   status-only until the last two) was DELETED at 2026-12-13T14:34:41Z once its successor was verified, and its schedule file was gone at that\n"
"   check. PREDECESSOR ENTRY, kept verbatim: `1dede5c3` fleet-watch-38, created 2026-12-13T12:30:43Z")
rep(A1, B1)

# (2) item 8: the fw38 keep sentence in the past tense, with the real deletion time
A2 = ('It is kept while a lab job is in flight or an ordered item is due. At this write NOTHING is in flight (c3 ended MEASURED\n'
      "   2026-12-13T14:04:46Z) but the campaign's next round (c4) is being prepared and the operator's climb is standing work, so this schedule stays\n"
      '   for now (INFERRED reading of "an ordered item is due": the climb is the order); it is deleted, with no successor, as soon as no job of this\n'
      '   campaign is in flight and no round is being prepared - and a NEW schedule is created only when the c4 job is submitted.')
B2 = ('It was kept while a lab job was in flight or an ordered item was due: at that write NOTHING was in flight (c3 ended MEASURED\n'
      "   2026-12-13T14:04:46Z) but the campaign's next round (c4) was being prepared and the operator's climb is standing work (INFERRED reading of \"an\n"
      '   ordered item is due\": the climb is the order). It was DELETED at 2026-12-13T14:34:41Z, once `966725af` fleet-watch-39 was verified, with its\n'
      '   schedule file gone at that check; a NEW schedule is created only when the c4 job is submitted.')
rep(A2, B2)

# (3) item 8: the succession-rule sentence, now the record of what happened
A3 = ('Its successor is fleet-watch-39 (a NEW name; its prompt written to recovery-src/ first with the in-flight paragraph up\n'
      '   to date), created at 8 of its 14 runs at the latest by the tenth (count `runs` in ~/.paseo/schedules/1dede5c3.json, never fires), verified\n'
      '   with tools/verify_hb.py, and then `1dede5c3` is deleted - only once the successor is verified, as the last step of a pass.')
B3 = ('Its successor was fleet-watch-39 (a NEW name; its prompt written to recovery-src/ first with the in-flight paragraph up\n'
      '   to date), created at 8 of its 14 runs (its 14:30Z fire; `runs` counted in ~/.paseo/schedules/1dede5c3.json, never fires), verified with\n'
      '   tools/verify_hb.py at 2026-12-13T14:31:28Z, and then `1dede5c3` was deleted at 2026-12-13T14:34:41Z - only once the successor was verified,\n'
      '   as the last step of a pass.')
rep(A3, B3)

# (4) section 5 jobs line: the heartbeat sentence
A4 = ('ONE HEARTBEAT EXISTS: `1dede5c3` fleet-watch-38 (created 2026-12-13T12:30:43Z, verified 2026-12-13T12:31:06Z; cron */15 UTC, maxRuns 14, first fire 12:45Z, expiring 2026-12-13T18:30:43Z; the SUCCESSOR of `c795cb1f` fleet-watch-37, which was DELETED at 2026-12-13T12:30:50Z once the successor was verified - `c795cb1f` had 8 of its 14 runs used, all status-only); it is kept while a lab job is in flight or an ordered item is due - ONE job is in flight: the climb round c3 `job_2pn2ypxcs1wge4x` (queued 2026-12-13T07:45:44Z, unplaced); its prompt is a file that defers to this state file, and it carries the OPEN M6 question (item 8 holds the details).')
B4 = ('ONE HEARTBEAT EXISTS: `966725af` fleet-watch-39 (created 2026-12-13T14:31:25Z, verified 2026-12-13T14:31:28Z; cron */15 UTC, maxRuns 14, first fire 14:45Z, expiring 2026-12-13T20:31:25Z; the SUCCESSOR of `1dede5c3` fleet-watch-38, which was DELETED at 2026-12-13T14:34:41Z once the successor was verified - `1dede5c3` had 8 of its 14 runs used, all status-only); it is kept while a lab job is in flight or an ordered item is due - NO job of this campaign is in flight now (round c4 is registered in Part A and its candidate is being prepared); its prompt is a file that defers to this state file, and it carries the OPEN M6 question (item 8 holds the details).')
rep(A4, B4)

# (5) section 5 in-flight paragraph: fix the stale join and record the c4 registration
A5 = 'until that submit., the depth-0 PROFILE job'
B5 = ('until that submit. ROUND C4 IS REGISTERED in Part A of record/FLEET.md (2026-12-13T14:34Z, the entry above Round 36): the iq2_xxs MoE\n'
      'gate/up GEMV variant sweep at depth 0 - nine variants of the existing GGML_METAL_IQ2XXS_MV family in the c1 binary, no new patch and no harness\n'
      'change, the job reads the arms itself; the maker, the spec and the EXPECT row are next, then ONE submit. Before it, the depth-0 PROFILE job')
rep(A5, B5)

lines = [l for l in out.split('\n') if l.strip()]
assert lines[-1].startswith('- 2026-'), lines[-1][:60]
now = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
if '--write' in sys.argv:
    os.makedirs('/tmp/dir1', exist_ok=True)
    shutil.copy(P, '/tmp/dir1/RECOVERY-STATE.md.%d' % int(time.time()))
    open(P, 'w').write(out)
    print('written at', now, 'lines', out.count('\n'), 'bytes', len(out.encode()))
else:
    print('dry run', now, 'lines', out.count('\n'), 'bytes', len(out.encode()))
