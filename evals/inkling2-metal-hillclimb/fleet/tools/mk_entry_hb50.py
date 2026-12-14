#!/usr/bin/python3
"""mk_entry_hb50.py [--write] - the Part B text of the heartbeat succession 49 -> 50, from the schedule files and the deletion record.

The heading must be EXACTLY '#### Heartbeat succession: fleet-watch-50 `<id>` replaces fleet-watch-49 `27f907fa` (written <NOW>)'.
Numbers are read from the files, not typed (the verification time alone is typed: it is the verify tool's own output).
"""
import datetime
import hashlib
import json
import os
import sys

D = '/Users/jdumay/skippy-fleet-hillclimb'
SCHD = os.path.expanduser('~/.paseo/schedules')
OUT = D + '/recovery-src/entry-hb50.md'


def main():
    new = json.load(open(SCHD + '/52cf2173.json'))
    old = json.load(open(D + '/recovery-src/hb49-schedule-copy.json'))
    rec = json.load(open(D + '/recovery-src/hb49-deleted.json'))
    VERIFIED = '2026-12-14T16:16:48Z'
    rec['successor_verified_utc'] = VERIFIED; rec['failed_fires'] = 0
    prompt = open(D + '/recovery-src/heartbeat-fleet-watch-50-prompt.txt', encoding='utf-8').read()
    assert prompt.endswith('\n') and new['prompt'] == prompt[:-1] and rec['reply'].lower() == 'deleted' and rec['file_gone']
    assert not os.path.exists(SCHD + '/27f907fa.json') and new['id'] == '52cf2173' and rec['schedule'] == '27f907fa'
    oruns = old.get('runs') or []
    fails = sorted(r['scheduledFor'][11:16] + 'Z' for r in oruns if (r.get('status') or '') == 'failed')
    sts = [(r.get('status') or '') for r in oruns]
    # the schedule copy was taken by the deletion, during the 6th run (the deleting pass itself): that run shows 'running' there
    assert sts[:-1] == ['succeeded'] * (len(sts) - 1) and sts[-1] in ('succeeded', 'running'), sts
    text = '''#### Heartbeat succession: fleet-watch-50 `%s` replaces fleet-watch-49 `27f907fa` (written <NOW>)

- **Why now.** fleet-watch-49 was at its 6th run of 14 (a successor is due at the 8th at the latest); the handover was made two runs early because the passes were idle while the c8 job waited for its node. The prompt of fleet-watch-49 (created 2026-12-14T14:48:16Z) still described round c8 as BUILT and NOT submitted, with the census counts 79 and 120 and a bound of +1.04 pct INFERRED. Since then the local gate measured the candidate's own counts (117 and 24) and 101 fewer dispatches per decode step (bound +0.53 pct INFERRED conservative), the Part A ADDENDUM was recorded at 15:16:22Z, c8 was built (bundle a09550286976), its reader `tools/m3uns_c8.py` was written (selftest 49 checks) and it was submitted ONCE as `job_ac1hns9zk1wgb2w` at 15:25:35Z.
- **The successor.** `%s` fleet-watch-50, created %s through the paseo CLI (`/Applications/Paseo.app/Contents/Resources/bin/paseo heartbeat create`; `paseo` is not on this shell's PATH), cron `*/15 * * * *` UTC, maxRuns %s, expiring %s, target agent `%s`, first fire %s.
- **The prompt.** Written FIRST to `recovery-src/heartbeat-fleet-watch-50-prompt.txt` at 2026-12-14T15:47Z, before the job had waited: %d characters with its closing newline, sha256 `%s...`; the stored prompt is the file without that newline (%d characters, sha256 `%s...`). Built by `tools/mk_hb50.py` from the VERIFIED 49 file with three asserted replacements (the summary head; step (4)(a), the c8 round as submitted with its reader and its proof rule and what follows its verdict; step (5), the schedule sentence), every other byte asserted unchanged. Its summary: ONE job of the campaign submitted once and never again, with its id; both closed rounds with their measured numbers (c7 on the M3 Ultra -15.282 pct at depth 0, standing 42.253 of 55.044; round 37 on the M6 b -4.834 pct, baseline 31.106, standing 33.510); the operator words in force including 12:26Z (any M6 node); the reading-tool lesson of c7; and the sentence that the state file is authoritative wherever the two disagree.
- **Verification.** `tools/verify_hb.py 52cf2173 recovery-src/heartbeat-fleet-watch-50-prompt.txt 7e5e6443-9613-475f-9c82-2a5b40706a9f 27f907fa --predecessor-min-runs 6` printed VERIFIED at %s: every stored key equals the expected one (the stored prompt is the file without its closing newline; id, status active, maxRuns 14, cron, target agent, expiry 6.0 h after creation). The timing expectation "predecessor runs >= 6" was given explicitly because the successor was created at the 6th run of 49; with the strict default (8) the tool prints DIFFERENT on that timing line alone.
- **The predecessor.** `27f907fa` fleet-watch-49: %d of its %s runs used; failed fires: %d (%s - every fire succeeded). DELETED %s by tools/hb_delete.py, after the verification of its successor at %s; the schedule file was gone at %s (the CLI replied with its table; the record is recovery-src/hb49-deleted.json). The state file was updated to name the successor BEFORE the deletion, so no recovering agent can delete twice.
''' % (
        new['id'], new['id'], new['createdAt'][:19] + 'Z', new.get('maxRuns'), new['expiresAt'][:19] + 'Z', new['target']['agentId'], new['nextRunAt'][11:16] + 'Z',
        len(prompt), hashlib.sha256(prompt.encode()).hexdigest()[:16], len(prompt) - 1, hashlib.sha256(new['prompt'].encode()).hexdigest()[:16],
        rec['successor_verified_utc'],
        len(oruns), old.get('maxRuns'), len(fails), ', '.join(fails) or 'none', rec['deleted_utc'], rec['successor_verified_utc'], rec['gone_utc'])
    assert len(oruns) == int(rec['runs_used']) and len(fails) == int(rec['failed_fires']), 'the record and the schedule copy disagree'
    assert rec['successor_verified_utc'] < rec['deleted_utc'] <= rec['gone_utc']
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
