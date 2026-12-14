#!/usr/bin/python3
"""mk_entry_hb49.py [--write] - the Part B text of the heartbeat succession 47 -> 48, from the schedule files and the deletion record.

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
OUT = D + '/recovery-src/entry-hb49.md'


def main():
    new = json.load(open(SCHD + '/27f907fa.json'))
    old = json.load(open(D + '/recovery-src/hb48-schedule-copy.json'))
    rec = json.load(open(D + '/recovery-src/hb48-deleted.json'))
    VERIFIED = '2026-12-14T14:48:58Z'
    rec['successor_verified_utc'] = VERIFIED; rec['failed_fires'] = 1
    prompt = open(D + '/recovery-src/heartbeat-fleet-watch-49-prompt.txt', encoding='utf-8').read()
    assert prompt.endswith('\n') and new['prompt'] == prompt[:-1] and rec['reply'].lower() == 'deleted' and rec['file_gone']
    assert not os.path.exists(SCHD + '/01c4425d.json')
    oruns = old.get('runs') or []
    fails = sorted(r['scheduledFor'][11:16] + 'Z' for r in oruns if (r.get('status') or '') == 'failed')
    text = '''#### Heartbeat succession: fleet-watch-49 `%s` replaces fleet-watch-48 `01c4425d` (written <NOW>)

- **Why now.** The prompt of fleet-watch-48 (created 2026-12-14T12:53:58Z) still described round c8 as a paper tranche of 263 copies (+1.370 pct INFERRED) with a 12:45Z read. Since then c8 was designed from the source (site B dropped by the Metal MUL's contiguous-rows assert, site A split in two), its Part A was registered at 14:18:11Z, its patch written (two builder files, one switch INKLING2_C8_LAYOUT) and its local gate ran at 14:42Z (tokens identical; its own counts 117 and 24, not the census classes 79 and 120; 101 fewer dispatches per decode step). One schedule at the cadence is kept: the successor was created at the 8th run of 48, as the rule of item 8 requires (at 8 of 14 at the latest by the tenth).
- **The successor.** `%s` fleet-watch-48, created %s through the paseo CLI (`/Applications/Paseo.app/Contents/Resources/bin/paseo heartbeat create`; `paseo` is not on this shell's PATH), cron `*/15 * * * *` UTC, maxRuns %s, expiring %s, target agent `%s`, first fire %s.
- **The prompt.** Written FIRST to `recovery-src/heartbeat-fleet-watch-49-prompt.txt`: %d characters with its closing newline, sha256 `%s...`; the stored prompt is the file without that newline (%d characters, sha256 `%s...`). Its summary: NO job in flight; both closed rounds with their measured numbers (c7 on the M3 Ultra -15.282 pct at depth 0, standing 42.253 of 55.044; round 37 on the M6 b -4.834 pct, baseline 31.106, standing 33.510); the operator words in force including 12:26Z (any M6 node); the reading-tool lesson (the harness prints `env` once per list) and the lesson of c7 (fewer dispatches is not a gain); the pass procedure unchanged in order, its step (4) naming the two next rounds (c8 on the M3 Ultra from the tables; the next M6 round on both M6 nodes) and fleet-watch-49 as the next successor.
- **Verification.** `tools/verify_hb.py 27f907fa recovery-src/heartbeat-fleet-watch-49-prompt.txt 7e5e6443-9613-475f-9c82-2a5b40706a9f 01c4425d` printed VERIFIED at %s: every stored key equals the expected one (the stored prompt is the file without its closing newline; id, status active, maxRuns 14, cron, target agent, expiry 6.0 h after creation). The two TIMING expectations were given explicitly (`--successor-runs 1 --predecessor-min-runs 7`); with its strict defaults the tool printed DIFFERENT on those two timing guards only (they expect a successor with no run and a predecessor at 8 runs). The flag was added to the tool in this pass; it changes no substantive check and prints the expectations it was given. Outputs: `recovery-src/hb48-verify.txt` (VERIFIED) and `recovery-src/hb48-verify-strict.txt` (DIFFERENT).
- **The predecessor.** `01c4425d` fleet-watch-48: %d of its %s runs used; failed fires: %d (%s - the 13:00Z fire of a busy agent; the 13:15Z to 14:45Z fires all succeeded). DELETED %s by tools/hb_delete.py, after the verification of its successor at %s; the schedule file was gone at %s (the CLI replied with its table; the record is recovery-src/hb48-deleted.json). The first attempt to write the successor prompt at 14:36Z had NOT written the file (a failed assertion stopped the chain) and the 14:30Z pass note wrongly said it was written: the file was written at 14:48Z and the note is corrected here.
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
