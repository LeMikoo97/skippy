#!/usr/bin/python3
"""hb_delete_record_47.py [--write] - build the deletion record of fleet-watch-47 AFTER the fact.

Why: tools/hb_delete.py 1c776122 48 01c4425d ... --write copied the schedule, ran `paseo heartbeat delete 1c776122`
(the CLI answered with a table - 'ID STATUS / 1c776122 deleted' - not the bare word 'deleted'), then aborted on its
reply assertion BEFORE writing recovery-src/hb47-deleted.json. The schedule was deleted; only the record is missing.
This script rebuilds the record from what exists: the schedule copy made before the deletion, the directory listing
(the schedule file is gone), the successor's file and the assertion message of that run. It deletes nothing.
The exact second of the deletion was not persisted: the record carries the interval it is known to lie in.
"""
import datetime
import json
import os
import sys

D = '/Users/jdumay/skippy-fleet-hillclimb'
SCHD = os.path.expanduser('~/.paseo/schedules')
PRED, SUCC = '1c776122', '01c4425d'
OUT = D + '/recovery-src/hb47-deleted.json'
COPY = D + '/recovery-src/hb47-schedule-copy.json'
# The assertion message of the hb_delete.py run (its raw[:200]):
RAW = 'ID        STATUS \n1c776122  deleted'
VERIFIED = '2026-12-14T13:03:06Z'      # tools/verify_hb.py printed VERIFIED (recovery-src/hb48-verify.txt)
FIRST_CLOCK_AFTER = '2026-12-14T13:03:26Z'   # the first `date -u` after the failed run printed this


def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def main():
    assert not os.path.exists(OUT), 'the deletion record exists: never write it twice'
    s = json.load(open(COPY))
    assert s.get('id') == PRED and (s.get('name') or '').startswith('fleet-watch-47')
    gone = not os.path.exists('%s/%s.json' % (SCHD, PRED))
    assert gone, 'the schedule file still exists: nothing was deleted'
    succ = json.load(open('%s/%s.json' % (SCHD, SUCC)))
    assert succ.get('id') == SUCC and succ.get('status') == 'active'
    last = RAW.split('\n')[-1].split()
    assert last == [PRED, 'deleted'], ('the CLI reply of that run does not say deleted', last)
    runs = s.get('runs') or []
    fails = sum(1 for r in runs if (r.get('status') or '') == 'failed')
    t = now()
    rec = {'schedule': PRED, 'name': s.get('name', '').split(' (')[0],
           'deleted_utc': 'between %s and %s' % (VERIFIED, FIRST_CLOCK_AFTER),
           'deleted_utc_note': 'the exact second was not persisted: tools/hb_delete.py aborted on its reply-format assertion '
                               '(the CLI printed a table, not the bare word) before writing this record; rebuilt by '
                               'tools/hb_delete_record_47.py at %s from the schedule copy, the directory listing and that '
                               "run's assertion message; nothing was deleted by the rebuild" % t,
           'gone_utc': t, 'file_gone': gone, 'reply': 'deleted', 'reply_format': 'table: ' + RAW.replace('\n', ' | '),
           'raw': RAW.replace('\n', ' | '),
           'successor': SUCC, 'successor_created_utc': succ['createdAt'][:19] + 'Z',
           'successor_verified_utc': VERIFIED,
           'runs_used': len(runs), 'maxRuns': s.get('maxRuns'), 'failed_fires': fails,
           'pass': 'the 12:45Z fire of fleet-watch-47'}
    print(json.dumps(rec)[:1500])
    if '--write' not in sys.argv:
        print('DRY RUN: nothing written')
        return
    f = open(OUT, 'w')
    f.write(json.dumps(rec))
    f.close()
    os.chmod(OUT, 0o600)
    assert json.load(open(OUT)) == rec
    print('WROTE %s at %s' % (OUT, t))


if __name__ == '__main__':
    main()
