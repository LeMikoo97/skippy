#!/usr/bin/python3
"""hb_delete.py <predecessor id> <successor number N> <successor id> "<pass label>" [--write] - delete a predecessor heartbeat ONCE its successor is verified.

Dry run by default: prints what would be deleted (runs used, failed fires). With --write: copies the schedule file to
recovery-src/hb<N-1>-schedule-copy.json, runs `paseo heartbeat delete <id>`, asserts the reply and that the schedule file is gone,
and writes recovery-src/hb<N-1>-deleted.json (the record tools/edit_state_hb.py deleted reads). Never touches any other schedule.
"""
import datetime
import json
import os
import shutil
import subprocess
import sys

PASEO = '/Applications/Paseo.app/Contents/Resources/bin/paseo'
D = '/Users/jdumay/skippy-fleet-hillclimb'
SCHD = os.path.expanduser('~/.paseo/schedules')


def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def main():
    a = [x for x in sys.argv[1:] if x != '--write']
    assert len(a) == 4, __doc__
    pred, n, succ, label = a[0], int(a[1]), a[2], a[3]
    assert n >= 2 and len(pred) == 8 and len(succ) == 8 and pred != succ
    sp = '%s/%s.json' % (SCHD, pred)
    s = json.load(open(sp))
    runs = s.get('runs') or []
    fails = sum(1 for r in runs if (r.get('status') or '') == 'failed')
    assert os.path.exists('%s/%s.json' % (SCHD, succ)), 'the successor schedule exists'
    out = D + '/recovery-src/hb%d-deleted.json' % (n - 1)
    print('would delete %s (%s): runs used %d of %s, failed fires %d; successor %s; record %s' % (pred, s.get('name', '')[:30], len(runs), s.get('maxRuns'), fails, succ, out))
    if '--write' not in sys.argv:
        return
    assert not os.path.exists(out), 'the deletion record exists: never delete twice'
    shutil.copy2(sp, D + '/recovery-src/hb%d-schedule-copy.json' % (n - 1))
    os.chmod(D + '/recovery-src/hb%d-schedule-copy.json' % (n - 1), 0o600)
    t0 = now()
    r = subprocess.run([PASEO, 'heartbeat', 'delete', pred], capture_output=True, text=True)
    raw = (r.stdout + r.stderr).strip()
    # The CLI answers either the bare word or a table ('ID STATUS' / '<id> deleted'); both mean deleted (fleet-watch-47).
    last = raw.split('\n')[-1].split()
    said = raw.strip().lower() == 'deleted' or (len(last) == 2 and last[0] == pred and last[1].lower() == 'deleted')
    gone = not os.path.exists(sp)
    t1 = now()
    # The record is written BEFORE any assertion on the reply, so a format surprise never loses the real times.
    rec = {'schedule': pred, 'name': s.get('name', '').split(' (')[0], 'deleted_utc': t0, 'gone_utc': t1, 'file_gone': gone, 'reply': 'deleted' if said else raw.strip(),
           'raw': raw.replace('\n', ' | '), 'successor': succ, 'successor_created_utc': json.load(open('%s/%s.json' % (SCHD, succ)))['createdAt'][:19] + 'Z',
           'runs_used': len(runs), 'maxRuns': s.get('maxRuns'), 'failed_fires': fails, 'pass': label}
    f = open(out, 'w')
    f.write(json.dumps(rec))
    f.close()
    os.chmod(out, 0o600)
    assert r.returncode == 0 and said and gone, ('the reply or the schedule file does not show a deletion', r.returncode, raw[:200])
    print(json.dumps(rec)[:600])
    print('DELETED %s at %s (schedule file gone: %s); record %s' % (pred, t0, gone, out))


if __name__ == '__main__':
    main()
