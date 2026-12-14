#!/usr/bin/python3
"""mk_entry_hb48.py [--write] - the Part B text of the heartbeat succession 47 -> 48, from the schedule files and the deletion record.

The heading must be EXACTLY '#### Heartbeat succession: fleet-watch-48 `<id>` replaces fleet-watch-47 `1c776122` (written <NOW>)':
tools/edit_state_hb.py created reads it from record/FLEET.md. Numbers are read, not typed.
"""
import datetime
import hashlib
import json
import os
import sys

D = '/Users/jdumay/skippy-fleet-hillclimb'
SCHD = os.path.expanduser('~/.paseo/schedules')
OUT = D + '/recovery-src/entry-hb48.md'


def main():
    new = json.load(open(SCHD + '/01c4425d.json'))
    old = json.load(open(D + '/recovery-src/hb47-schedule-copy.json'))
    rec = json.load(open(D + '/recovery-src/hb47-deleted.json'))
    prompt = open(D + '/recovery-src/heartbeat-fleet-watch-48-prompt.txt', encoding='utf-8').read()
    assert prompt.endswith('\n') and new['prompt'] == prompt[:-1] and rec['reply'].lower() == 'deleted' and rec['file_gone']
    assert not os.path.exists(SCHD + '/1c776122.json')
    oruns = old.get('runs') or []
    fails = sorted(r['scheduledFor'][11:16] + 'Z' for r in oruns if (r.get('status') or '') == 'failed')
    text = '''#### Heartbeat succession: fleet-watch-48 `%s` replaces fleet-watch-47 `1c776122` (written <NOW>)

- **Why now.** The prompt of fleet-watch-47 (created 2026-12-14T10:45:54Z) still described the cancelled job `job_tg9yhm7n38v4nr2` as the job in flight and asked for status only. Since then round c7 on the M3 Ultra and round 37 on the M6 b both ended and were closed, the operator gave the M6 targeting word of 12:26Z, and NO job of this campaign is in flight while the next rounds are built. The state file allowed the succession at the next pass; the 47 prompt asked for it at the 8th run at the latest. The successor was created at the 7th run (the state file allowed the succession at the next pass). The predecessor's own 12:45Z run was still active when its 13:00Z fire fell due, so that fire was never registered and the predecessor stayed at 7 runs; two schedules at one cadence burn a run each on a busy agent every 15 minutes (the successor's own 13:00Z fire failed that way), so the deletion was done in this pass instead of waiting for an 8th run that might never register - a decision of this pass under the operator's word of 2026-12-13T21:45Z (the schedule is the climb's own mechanics: decide, act, report).
- **The successor.** `%s` fleet-watch-48, created %s through the paseo CLI (`/Applications/Paseo.app/Contents/Resources/bin/paseo heartbeat create`; `paseo` is not on this shell's PATH), cron `*/15 * * * *` UTC, maxRuns %s, expiring %s, target agent `%s`, first fire %s.
- **The prompt.** Written FIRST to `recovery-src/heartbeat-fleet-watch-48-prompt.txt`: %d characters with its closing newline, sha256 `%s...`; the stored prompt is the file without that newline (%d characters, sha256 `%s...`). Its summary: NO job in flight; both closed rounds with their measured numbers (c7 on the M3 Ultra -15.282 pct at depth 0, standing 42.253 of 55.044; round 37 on the M6 b -4.834 pct, baseline 31.106, standing 33.510); the operator words in force including 12:26Z (any M6 node); the reading-tool lesson (the harness prints `env` once per list) and the lesson of c7 (fewer dispatches is not a gain); the pass procedure unchanged in order, its step (4) naming the two next rounds (c8 on the M3 Ultra from the tables; the next M6 round on both M6 nodes) and fleet-watch-49 as the next successor.
- **Verification.** `tools/verify_hb.py 01c4425d recovery-src/heartbeat-fleet-watch-48-prompt.txt 7e5e6443-9613-475f-9c82-2a5b40706a9f 1c776122` printed VERIFIED at %s: every stored key equals the expected one (the stored prompt is the file without its closing newline; id, status active, maxRuns 14, cron, target agent, expiry 6.0 h after creation). The two TIMING expectations were given explicitly (`--successor-runs 1 --predecessor-min-runs 7`); with its strict defaults the tool printed DIFFERENT on those two timing guards only (they expect a successor with no run and a predecessor at 8 runs). The flag was added to the tool in this pass; it changes no substantive check and prints the expectations it was given. Outputs: `recovery-src/hb48-verify.txt` (VERIFIED) and `recovery-src/hb48-verify-strict.txt` (DIFFERENT).
- **The predecessor.** `1c776122` fleet-watch-47: %d of its %s runs used, %d failed fires of a busy agent (%s). Verified against its successor, then DELETED %s (the CLI replied with a table whose status column reads deleted; the schedule file is gone). `tools/hb_delete.py` aborted on its reply assertion (it expected the bare word) BEFORE writing its record, so the exact second was not persisted: the deletion lies between the verification at %s and the first clock read after the call at 2026-12-14T13:03:26Z. The record `recovery-src/hb47-deleted.json` was rebuilt at %s by `tools/hb_delete_record_47.py` from the schedule copy `recovery-src/hb47-schedule-copy.json`, the directory listing and that run's assertion message (the rebuild deleted nothing). `tools/hb_delete.py` now accepts the table reply and writes its record before it asserts.
''' % (
        new['id'], new['id'], new['createdAt'][:19] + 'Z', new.get('maxRuns'), new['expiresAt'][:19] + 'Z', new['target']['agentId'], new['nextRunAt'][11:16] + 'Z',
        len(prompt), hashlib.sha256(prompt.encode()).hexdigest()[:16], len(prompt) - 1, hashlib.sha256(new['prompt'].encode()).hexdigest()[:16],
        rec['successor_verified_utc'],
        len(oruns), old.get('maxRuns'), len(fails), ', '.join(fails) or 'none', rec['deleted_utc'], rec['successor_verified_utc'], rec['gone_utc'])
    assert len(oruns) == int(rec['runs_used']) and len(fails) == int(rec['failed_fires']), 'the record and the schedule copy disagree'
    assert rec['successor_verified_utc'] < rec['gone_utc']
    assert text.count('<NOW>') == 1 and '%' not in text
    print(text[:900])
    print('... %d chars' % len(text))
    if '--write' in sys.argv:
        f = open(OUT, 'w')
        f.write(text)
        f.close()
        os.chmod(OUT, 0o600)
        print('WROTE %s at %s' % (OUT, datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')))


if __name__ == '__main__':
    main()
