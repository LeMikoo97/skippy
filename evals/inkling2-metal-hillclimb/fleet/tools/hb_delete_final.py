#!/usr/bin/python3
"""hb_delete_final.py <schedule id> "<pass label>" [--write] - delete the LAST heartbeat: the climb's stop condition is reached.

Written at the 18:00Z pass of 2026-12-14 for fleet-watch-50 (52cf2173): the climb report is written and the operator is
told, so NO successor is created (tools/hb_delete.py needs a verified successor; this one needs none). Modelled on it:
copies the schedule file to recovery-src/hb<N>-schedule-copy.json (N read from the name fleet-watch-N), runs
`paseo heartbeat delete <id>`, asserts the reply and that the file is gone, and writes recovery-src/hb<N>-deleted.json
BEFORE any assertion on the reply (keys: schedule, name, deleted_utc, gone_utc, file_gone, reply, raw, successor None,
reason, runs_used, maxRuns, failed_fires, pass). Never deletes twice; never touches any other schedule.
"""
import datetime
import json
import os
import re
import shutil
import subprocess
import sys

PASEO = '/Applications/Paseo.app/Contents/Resources/bin/paseo'
D = '/Users/jdumay/skippy-fleet-hillclimb'
SCHD = os.path.expanduser('~/.paseo/schedules')
REASON = 'stop condition reached: the authorized hypothesis space is exhausted, the climb report is written, the operator is told; no successor'


def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def main():
    a = [x for x in sys.argv[1:] if x != '--write']
    assert len(a) == 2, __doc__
    sid, label = a[0], a[1]
    assert re.fullmatch(r'[0-9a-f]{8}', sid), sid
    sp = '%s/%s.json' % (SCHD, sid)
    s = json.load(open(sp))
    name = (s.get('name') or '').split(' (')[0]
    m = re.fullmatch(r'fleet-watch-(\d+)', name)
    assert m, ('not a fleet-watch schedule', name)
    n = int(m.group(1))
    runs = s.get('runs') or []
    fails = sum(1 for r in runs if (r.get('status') or '') == 'failed')
    others = [f for f in os.listdir(SCHD) if f.startswith('fleet-watch-') or 'fleet-watch' in open(SCHD + '/' + f).read(400)]
    out = D + '/recovery-src/hb%d-deleted.json' % n
    print('would delete %s (%s): runs used %d of %s, failed fires %d; NO successor; record %s' % (sid, name, len(runs), s.get('maxRuns'), fails, out))
    if '--write' not in sys.argv:
        return
    assert not os.path.exists(out), 'the deletion record exists: never delete twice'
    shutil.copy2(sp, D + '/recovery-src/hb%d-schedule-copy.json' % n)
    os.chmod(D + '/recovery-src/hb%d-schedule-copy.json' % n, 0o600)
    t0 = now()
    r = subprocess.run([PASEO, 'heartbeat', 'delete', sid], capture_output=True, text=True)
    raw = (r.stdout + r.stderr).strip()
    last = raw.split('\n')[-1].split()
    said = raw.strip().lower() == 'deleted' or (len(last) == 2 and last[0] == sid and last[1].lower() == 'deleted')
    gone = not os.path.exists(sp)
    t1 = now()
    rec = {'schedule': sid, 'name': name, 'deleted_utc': t0, 'gone_utc': t1, 'file_gone': gone, 'reply': 'deleted' if said else raw.strip(),
           'raw': raw.replace('\n', ' | '), 'successor': None, 'reason': REASON, 'runs_used': len(runs), 'maxRuns': s.get('maxRuns'),
           'failed_fires': fails, 'pass': label, 'other_schedule_files_after': sorted(f for f in os.listdir(SCHD) if f != sid)}
    f = open(out, 'w')
    f.write(json.dumps(rec))
    f.close()
    os.chmod(out, 0o600)
    assert r.returncode == 0 and said and gone, ('the reply or the schedule file does not show a deletion', r.returncode, raw[:200])
    print(json.dumps(rec)[:700])


if __name__ == '__main__':
    main()
