#!/usr/bin/env python3
"""State-file edit: the c5 job ended INVALID as registered (the 17:15Z pass).

Dry run by default; --write rewrites RECOVERY-STATE.md after asserting every anchor.
Replaces the section-5 IN FLIGHT paragraph with the ended-and-INVALID paragraph, updates the jobs
line, and gives item 10's c5 bullet its measured result. The heartbeat (item 8) is edited in the
same pass by tools/edit_state_hbdelete.py once the schedule is really gone.
"""
import re
import shutil
import sys

PATH = 'RECOVERY-STATE.md'

NEW_S5 = """NOTHING IN FLIGHT (read 2026-12-13T17:15Z): climb round c5 - the `FLASH_ATTN_EXT` vec-kernel decode-configuration sweep at depth 0 on
`macstudio-4f19n3` - `job_0f2wvzv9bzhr3e6` (name `skippy-inkling2-m3uns-c5-m3ultra-8e12995bd9f6`, bundle `8e12995bd9f6`, rev `c1d8ffcd`,
candidate tree `dbabaffccd08`) SUBMITTED ONCE 2026-12-13T16:32:29Z and ENDED 2026-12-13T17:04:00Z succeeded (31.5 min, no queue wait), and the
round is INVALID AS REGISTERED: V1 holds (`ab rc=0`, `done (failed arms: 0)`, no FATAL) but V2 fails on its two proof clauses - the spec's inline
proof dump greps only `IQ2XXS_MV_TUNING|MUL_MV_ID_TUNING`, so the 29,968-byte log carries 0 `FA_VEC_PICK` lines (disclosed 16:40Z, before the
read; item 10). MEASURED, EVIDENCE ONLY: plain arm 6 runs [40.16, 40.41, 39.94, 40.00, 40.05, 40.34] mean 40.151 tok/s, spread 1.159 pct, T
24.906 ms (+0.699 pct vs c1 24.733, +0.472 vs c4 24.789); ne1 (Q=1,NE=1) 39.38/39.69 mean 39.536 = -1.532 pct; ne2 (1,2) 39.44/39.56 mean
39.499 = -1.623 pct; ne4 control (1,4) 40.46/40.16 mean 40.310 = +0.396 pct (inside the +-1.0 pct band and inside the plain arm's spread);
warm-up at depth 7 = 132.76 tok/s; V3 settle 1503 s, load at the end 1.06/1.32/1.65, every thermal clause "No ...". The hypothesis is NOT READ;
the ONE `jy rerun` was NOT spent (a rerun re-uses the immutable spec and would fail V2 identically); the OPERATOR DECISION is open: (a) NOT
MEASURED under the registration with the table as evidence only and a c5b registered afresh with the dump widened to `FA_VEC_PICK`, or (b) the
arm table with the gate's proof standing in, which the registration does not allow. Record: Part B 2026-12-13T17:16:32Z, trail row 18, ledger 208,
gbrain #1548 (a stray duplicate went to a mistyped entity as #1547 - disclosed). Standing 40.432 tok/s at depth 0, target 55.044 not reached.

"""

JOBS_ANCHOR = ('- 84 jobs, 83 succeeded, 0 failed, 1 running, 0 queued (c5 `job_0f2wvzv9bzhr3e6` RUNNING on `macstudio-4f19n3` since '
               '2026-12-13T16:32:29Z; c4 ended MEASURED 2026-12-13T15:39:30Z; c3 ended MEASURED 2026-12-13T14:04:46Z), 0 UNKNOWN (read '
               '2026-12-13T16:34Z).')
JOBS_NEW = ('- 84 jobs, 84 succeeded, 0 failed, 0 running, 0 queued (c5 `job_0f2wvzv9bzhr3e6` ended 2026-12-13T17:04:00Z, INVALID as '
            'registered; c4 ended MEASURED 2026-12-13T15:39:30Z; c3 ended MEASURED 2026-12-13T14:04:46Z), 0 UNKNOWN (read '
            '2026-12-13T17:15Z).')

OPEN_OLD = """OPEN in the climb: c5 SUBMITTED ONCE 2026-12-13T16:32:29Z as `job_0f2wvzv9bzhr3e6` (the flash-attention vec kernel's decode
     configuration on this node; RUNNING at the 16:34Z read; bundle 8e12995bd9f6, its reading tool next), c4 measured and its family closed,"""
OPEN_NEW = """OPEN in the climb: c5 READ 2026-12-13T17:16Z - `job_0f2wvzv9bzhr3e6` ended 17:04:00Z and the round is INVALID AS REGISTERED (V2's
     two proof clauses, the spec's proof dump carries no `FA_VEC_PICK`), its four-arm table carried as EVIDENCE ONLY and the operator's decision on
     (a) NOT MEASURED + a c5b, or (b) the table with the gate's proof standing in; c4 measured and its family closed,"""

HEAD_OLD = '- c5 - REGISTERED 2026-12-13T16:07Z, SUBMITTED ONCE 2026-12-13T16:32:29Z (record/FLEET.md, the entry immediately above Round 36; source'
HEAD_NEW = '- c5 - REGISTERED 2026-12-13T16:07Z, SUBMITTED ONCE 2026-12-13T16:32:29Z, ENDED 2026-12-13T17:04:00Z AND INVALID AS REGISTERED (record/FLEET.md, the entry immediately above Round 36; source'

TAIL_ANCHOR = """      and 10, the README's Round 34 section."""
TAIL_NEW = """      and 10, the README's Round 34 section.
      RESULT (read 2026-12-13T17:16Z, Part B written 17:16:32Z): the job ended 17:04:00Z succeeded (31.5 min) and the round is INVALID AS REGISTERED -
      V1 holds, V2's two proof clauses cannot be satisfied (0 `FA_VEC_PICK` lines in the 29,968-byte log; the cause was disclosed at 16:40Z before the
      read, see the DEFECT paragraph above). MEASURED, EVIDENCE ONLY, never a decision: the plain arm's six runs [40.16, 40.41, 39.94, 40.00, 40.05,
      40.34] mean 40.151 tok/s (spread 1.159 pct, T 24.906 ms, +0.699 pct vs c1 and +0.472 vs c4); `ne1` (Q=1, NE=1) 39.38 / 39.69 mean 39.536 =
      -1.532 pct; `ne2` (1,2) 39.44 / 39.56 mean 39.499 = -1.623 pct; the control `ne4` (1,4) 40.46 / 40.16 mean 40.310 = +0.396 pct, inside the
      registered +-1.0 pct band and inside the plain arm's own spread; warm-up at depth 7 = 132.76 tok/s; V3 settle 1503 s, load at the end
      1.06/1.32/1.65, every thermal clause "No ...". The hypothesis is NOT READ. That ordering (both untested configurations 1.5-1.6 pct slower, the
      control equal, the same shape the local gate showed on the M5 Max) is what a FALSIFIED hypothesis would look like (INFERRED) - and it does not
      settle the round, because without the job's own line an arm that fell back to the table looks exactly like a slow configuration. THE ONE
      `jy rerun` WAS NOT SPENT: `jy rerun` builds a new job from the SAME immutable spec, so its log would carry the same two-tag dump and fail V2
      identically - spending it would be a known-identical outcome, and this is recorded as the deliberate reading of the rule, not an omission.
      OPERATOR DECISION (unchanged from the 16:40Z disclosure, now with the table in hand): (a) NOT MEASURED under the registration with the arm table
      as evidence only, and round c5b registered afresh in Part A (a NEW registration with its hypothesis restated before its spec and its proof dump
      widened to `FA_VEC_PICK`; the maker check owed by every later round: assert WHICH proof lines the command dumps, not only that runtime.command
      changed), or (b) take the arm table as this round's measurement with the local gate's proof standing in, which the registration does not allow
      and this record does not do on its own authority. Nothing re-submitted, nothing committed, nothing merged; standing 40.432 at depth 0, target
      55.044 not reached. Records: Part B 2026-12-13T17:16:32Z, trail row 18, ledger 208, gbrain #1548 (and a stray duplicate #1547 written to a
      mistyped entity - disclosed, projects/skippy-inkling2-apple-performance, not the campaign's)."""


def main():
    write = '--write' in sys.argv
    with open(PATH, encoding='utf-8') as fh:
        text = fh.read()
    before = text.count('\n')
    i = text.index('IN FLIGHT (read 2026-12-13T16:34:29Z)')
    j = text.index('NOTHING IN FLIGHT (read 2026-12-13T15:47Z)')
    text = text[:i] + NEW_S5 + text[j:]
    assert text.count(JOBS_ANCHOR) == 1, 'jobs anchor'
    text = text.replace(JOBS_ANCHOR, JOBS_NEW)
    assert text.count(OPEN_OLD) == 1, 'open anchor'
    text = text.replace(OPEN_OLD, OPEN_NEW)
    assert text.count(HEAD_OLD) == 1, 'head anchor'
    text = text.replace(HEAD_OLD, HEAD_NEW)
    assert text.count(TAIL_ANCHOR) == 1, 'tail anchor'
    text = text.replace(TAIL_ANCHOR, TAIL_NEW)
    after = text.count('\n')
    print('lines %d -> %d' % (before, after))
    if not write:
        print('dry run: no write')
        return
    shutil.copyfile(PATH, '/tmp/dir1/RECOVERY-STATE.md.before-c5invalid')
    with open(PATH, 'w', encoding='utf-8') as fh:
        fh.write(text)
    print('written', PATH)


if __name__ == '__main__':
    main()
