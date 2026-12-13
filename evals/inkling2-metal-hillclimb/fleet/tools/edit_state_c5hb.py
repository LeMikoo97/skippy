#!/usr/bin/env python3
"""State-file item 8 edit: fleet-watch-40 active, fleet-watch-39 deleted (16:30Z pass)."""
import shutil
import sys

PATH = 'RECOVERY-STATE.md'

ANCHOR = ('8. Heartbeat: ONE - `966725af` fleet-watch-39, created 2026-12-13T14:31:25Z through the paseo CLI (')

NEW = """8. Heartbeat: ONE - `926bfe48` fleet-watch-40, created 2026-12-13T16:30:38Z through the paseo CLI (`paseo heartbeat create --cron
   "*/15 * * * *" --timezone UTC --name "<name>" --max-runs 14 --expires-in 6h --json "$(cat <file>)"`, the prompt READ from the file, nothing
   typed) - the FIFTH schedule of the reinstated series (after `f445df58`, `c795cb1f`, `1dede5c3` and `966725af`), created at the 16:30Z fire of
   its predecessor, its 8th of 14 runs, on the standing instruction that a schedule is kept while a lab job is in flight or an ordered item is
   due. cron */15 UTC, maxRuns 14, first fire 16:45Z, expiring 2026-12-13T22:30:38Z (6.000 h after creation); target agent
   7e5e6443-9613-475f-9c82-2a5b40706a9f. Its prompt is a NEW file - `recovery-src/heartbeat-fleet-watch-40-prompt.txt`, 8972 chars, sha256
   724c2832f9dfab5e8789c1db25a1078ad9c9faa45ace0e961792b4df251ac7eb - the fleet-watch-39 prompt with the in-flight paragraph rewritten (c4
   MEASURED, no candidate; c5 registered, gated and about to be submitted), step (2) rewritten to carry the c5 bundle, maker, EXPECT row and ONE
   submit, and step (3) naming `tools/m3uns_fasweep.py 5 --write`; its own successor named fleet-watch-41; it DEFERS TO THIS STATE FILE.
   Verified at 2026-12-13T16:30:53Z by `tools/verify_hb.py` against the file (id, active, cadence */15 UTC, maxRuns 14, runs 0, target agent, the
   6.000 h expiry, next fire 16:45Z; ONE non-equal opcode = the stored prompt equals the file minus its trailing newline): VERIFIED. It is kept
   because a lab job is in flight: round 34 c5 `job_0f2wvzv9bzhr3e6` submitted 2026-12-13T16:32:29Z. SUCCESSION: `966725af` fleet-watch-39 (eight
   of its fourteen runs used: 14:45, 15:00, 15:15, 15:30, 15:45, 16:00, 16:15 and 16:30Z - status only until the 15:45Z close-out of c4 and the
   16:30Z succession pass) was DELETED at 2026-12-13T16:34:33Z once its successor was verified, and its schedule file was gone at that check. A
   stray probe schedule was created by mistake in the same pass (`paseo heartbeat create ... --name "probe-none" --max-runs 1`, returned
   `313a7906`) and DELETED immediately (16:30Z, file confirmed gone); it never carried this campaign's prompt. PREDECESSOR ENTRY, kept verbatim:
   `966725af` fleet-watch-39, created 2026-12-13T14:31:25Z through the paseo CLI ("""


def main():
    write = '--write' in sys.argv
    with open(PATH, encoding='utf-8') as fh:
        text = fh.read()
    before = text.count('\n')
    assert text.count(ANCHOR) == 1, 'item 8 anchor'
    text = text.replace(ANCHOR, NEW)
    assert '`926bfe48` fleet-watch-40' in text and text.count('8. Heartbeat: ONE') == 1, 'edit sanity'
    after = text.count('\n')
    print(f'lines {before} -> {after}')
    if not write:
        print('dry run: no write')
        return
    shutil.copyfile(PATH, '/tmp/dir1/RECOVERY-STATE.md.before-c5hb')
    with open(PATH, 'w', encoding='utf-8') as fh:
        fh.write(text)
    print('written', PATH)


if __name__ == '__main__':
    main()
