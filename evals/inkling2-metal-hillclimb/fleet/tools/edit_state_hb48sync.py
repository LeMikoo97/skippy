#!/usr/bin/python3
"""edit_state_hb48sync.py --pushed HH:MMZ [--write] - the item 0 SYNC bullet of the record refresh bee15096 and REMAINING (iv) DONE.

The SYNC ledger line must already be written (its number is read from the ledger and must be the LAST line).
"""
import collections
import json
import re
import sys
import time

S = '/Users/jdumay/skippy-fleet-hillclimb/RECOVERY-STATE.md'
LED = '/Users/jdumay/skippy-fleet-hillclimb/record/ledger-fleet.jsonl'
TIP = 'bee15096'


def main():
    pushed = sys.argv[sys.argv.index('--pushed') + 1]
    assert len(pushed) == 6 and pushed.endswith('Z') and pushed[2] == ':'
    led = [json.loads(l) for l in open(LED) if l.strip()]
    no = [i + 1 for i, l in enumerate(led) if l['id'] == 'fleet-sync' and l['status'] == 'SYNC_BRANCH_PUSHED' and TIP in l['context']]
    assert len(no) == 1 and no[0] == len(led), (no, len(led))
    text = open(S, encoding='utf-8').read()
    assert text.count('tip `%s`' % TIP) == 0, 'already recorded'
    ms = list(re.finditer(r'^   - SYNC \(pushed; tip `', text, re.M))
    assert len(ms) >= 1
    NEW = ("   - SYNC (pushed; tip `%s` at %s Dec 14 - ROUND 37 (M6B-NS) MEASURED AND REVERTED ON THE M6 b, THE M6 TARGETING WORD AND\n"
           "     HEARTBEAT SUCCESSION: fleet-watch-48 `01c4425d` created 2026-12-14T12:53:58Z at the 7th run of fleet-watch-47 `1c776122` and VERIFIED\n"
           "     2026-12-14T13:03:06Z (cron */15 UTC, maxRuns 14, runs 1 at the write - its 13:00Z fire failed on a busy agent, first real fire\n"
           "     13:15Z, expiring 2026-12-14T18:53:58Z; prompt `recovery-src/heartbeat-fleet-watch-48-prompt.txt`, 12009 chars, sha256\n"
           "     a7b18275723b594a...; written directly, not by a maker; `tools/verify_hb.py` printed VERIFIED with the timing expectations given\n"
           "     explicitly); the predecessor was DELETED between 13:03:06Z and 13:03:26Z in the same pass, after the verification and the creation\n"
           "     records (7 of 14 runs used; its deletion record was REBUILT 13:05:23Z after a reply-format defect in `tools/hb_delete.py`, now\n"
           "     fixed). Carried: round 37 `job_zfy3pf72mpxth77` ended 2026-12-14T12:44:20Z, new-c7-d0 against new-kept-d0 -4.834 pct at depth 0,\n"
           "     REVERT, the M6 b baseline 31.106 and standing 33.510 tok/s (kept set + c6, +7.728 pct over that baseline); the operator word of\n"
           "     12:26Z (M6 jobs target BOTH M6 nodes; `tools/m6_target.py`); Part B 12:32:07Z, 12:50:17Z and 13:06:46Z; ledger 239-242; the\n"
           "     trail `record/decision-trail-m6b-nospec.tsv`; the README Round 37 section; the result file `m6bns-c7-m6b-5e0f86e6a4a8.json`; this\n"
           "     bullet and ledger %d are carried by the next refresh. BRANCH CHECKS PASSED. PREVIOUS BULLET, kept:\n") % (TIP, pushed, no[0])
    rem_old = [l for l in text.split('\n') if l.startswith('REMAINING = ')]
    assert len(rem_old) == 1
    m = re.search(r'\(iv\) the record refresh and push \(.*?\): it carries .*? and this file\.', rem_old[0], re.S)
    assert m and rem_old[0].count('(iv) the record refresh and push (') == 1 and text.count(m.group(0)) == 1
    REM = ('(iv) DONE %s - the record refresh and push: tip %s pushed %s Dec 14 after BRANCH CHECKS PASSED (tools/sync_branch_refresh.py --no-push, '
          'branch_checks.py, the push from sync-main, the SYNC ledger line %d, the item 0 SYNC bullet); it carried the operator word of 12:26Z, the round 37 '
          'verdict, the README Round 37 section, the succession records and this file.') % (pushed, TIP, pushed, no[0])
    assert '`' not in REM and '%' not in REM
    new = text[:ms[0].start()] + NEW + text[ms[0].start():]
    new = new.replace(m.group(0), REM, 1)
    assert new.count('tip `%s`' % TIP) == 1 and new.count('\nREMAINING = ') + new.startswith('REMAINING = ') == 1
    rem = [l for l in new.split('\n') if l.startswith('REMAINING = ')]
    assert len(rem) == 1 and '`' not in rem[0] and '%' not in rem[0]
    co, cn = collections.Counter(text.split('\n')), collections.Counter(new.split('\n'))
    gone, added = co - cn, cn - co
    assert sum(gone.values()) == 1 and sum(added.values()) == NEW.count('\n') + 1, (sum(gone.values()), sum(added.values()))
    newl = NEW.split('\n') + [rem[0]]
    assert all(l in newl for l in added) and all(l.startswith('REMAINING = ') for l in gone), 'only the bullet and the REMAINING line change'
    print('lines %d -> %d | ledger %d | bullet %d lines | REMAINING (iv) DONE %s' % (text.count('\n'), new.count('\n'), no[0], NEW.count('\n') + 1, pushed))
    if '--write' in sys.argv:
        open('/tmp/RECOVERY-STATE.md.bak-hb48sync-%d' % int(time.time()), 'w', encoding='utf-8').write(text)   # scratch only
        open(S, 'w', encoding='utf-8').write(new)
        assert open(S, encoding='utf-8').read() == new, 'read-back'
        print('written at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    else:
        print('DRY RUN - pass --write to apply')


if __name__ == '__main__':
    main()
