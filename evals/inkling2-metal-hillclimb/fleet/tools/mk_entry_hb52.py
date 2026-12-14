#!/usr/bin/python3
"""mk_entry_hb52.py [--write] - the Part B text of the heartbeat succession 51 -> 52, from the schedule files and the deletion record.

The heading must be EXACTLY '#### Heartbeat succession: fleet-watch-52 `9da2cf75` replaces fleet-watch-51 `f4a0766a` (written <NOW>)'.
Numbers are read from the files, not typed (the verification time alone is typed: it is the verify tool's own output).
"""
import datetime
import hashlib
import json
import os
import sys

D = '/Users/jdumay/skippy-fleet-hillclimb'
SCHD = os.path.expanduser('~/.paseo/schedules')
OUT = D + '/recovery-src/entry-hb52.md'
PROMPT = D + '/recovery-src/heartbeat-fleet-watch-52-prompt.txt'


def main():
    new = json.load(open(SCHD + '/9da2cf75.json'))
    old = json.load(open(D + '/recovery-src/hb51-schedule-copy.json'))
    rec = json.load(open(D + '/recovery-src/hb51-deleted.json'))
    VERIFIED = '2026-12-14T20:31:46Z'
    rec['successor_verified_utc'] = VERIFIED
    prompt = open(PROMPT, encoding='utf-8').read()
    assert prompt.endswith('\n') and new['prompt'] == prompt[:-1] and rec['reply'].lower() == 'deleted' and rec['file_gone']
    assert not os.path.exists(SCHD + '/f4a0766a.json') and new['id'] == '9da2cf75' and rec['schedule'] == 'f4a0766a'
    oruns = old.get('runs') or []
    hm = lambda r: r['scheduledFor'][11:16] + 'Z'   # noqa: E731
    fails = sorted(hm(r) for r in oruns if (r.get('status') or '') == 'failed')
    sts = [(r.get('status') or '') for r in oruns]
    # the schedule copy was taken by the deletion, during the 6th run (the deleting pass itself): that run shows 'running' there
    assert sts[:-1] == ['succeeded'] * (len(sts) - 1) and sts[-1] in ('succeeded', 'running'), sts
    assert len(oruns) == int(rec['runs_used']) and len(fails) == int(rec['failed_fires']), 'the record and the schedule copy disagree'
    assert VERIFIED < rec['deleted_utc'] <= rec['gone_utc']
    ptime = datetime.datetime.fromtimestamp(os.path.getmtime(PROMPT), datetime.timezone.utc).strftime('%Y-%m-%dT%H:%MZ')
    sha_file = hashlib.sha256(prompt.encode()).hexdigest()[:16]
    sha_stored = hashlib.sha256(new['prompt'].encode()).hexdigest()[:16]
    created = new['createdAt'][:19] + 'Z'
    expires = new['expiresAt'][:19] + 'Z'
    # the FIRST fire is the creation reply's nextRunAt: the schedule's own nextRunAt has moved on once the first run has fired
    cre = json.load(open(D + '/recovery-src/hb52-create.json'))
    assert cre['id'] == '9da2cf75' and cre['nextRunAt'][:10] == created[:10], cre.get('nextRunAt')
    first = cre['nextRunAt'][11:16] + 'Z'
    agent = new['target']['agentId']
    runs_txt = '%d of its %s runs used (the fires %s to %s)' % (len(oruns), old.get('maxRuns'), hm(oruns[0]), hm(oruns[-1]))
    fails_txt = ('%d (%s)' % (len(fails), ', '.join(fails))) if fails else '0 (none - every fire succeeded)'
    text = '\n'.join([
        '#### Heartbeat succession: fleet-watch-52 `9da2cf75` replaces fleet-watch-51 `f4a0766a` (written <NOW>)',
        '',
        '- **Why now.** fleet-watch-51 was at its 6th run of 14 (a successor is due at the 8th at the latest); the handover was made two '
        'runs early because the prompt of fleet-watch-51 (created 2026-12-14T19:07:14Z) still described round c9 as THE NEXT ROUND to '
        'register, build and submit. Since then the first c9 job `job_y2tt5mp9zqv3mjh` was found mis-specified (the job command exports '
        'the environment and the first maker had changed runtime.env only, so it ran the c8 configuration), was cancelled at '
        '2026-12-14T20:07:25Z and is HISTORY, and the corrected spec was submitted once as c9b (`job_sf2sxb77wa4qy92`, 20:07:36Z) under '
        'the same Part A registration with its ADDENDUM 2. A recovering agent reading the old prompt could have submitted the round a '
        'second time. The prompt of fleet-watch-52 names c9b in flight with its job id, the rule never to submit it again and the '
        'registered sweep decision rule.',
        '- **The successor.** `9da2cf75` fleet-watch-52, created ' + created + ' through the paseo CLI '
        '(`/Applications/Paseo.app/Contents/Resources/bin/paseo heartbeat create`; `paseo` is not on this shell\'s PATH), cron '
        '`*/15 * * * *` UTC, maxRuns ' + str(new.get('maxRuns')) + ', expiring ' + expires + ', target agent `' + agent + '`, first fire ' + first + '.',
        '- **The prompt.** Written FIRST to `recovery-src/heartbeat-fleet-watch-52-prompt.txt` at ' + ptime + ', before the creation: '
        + str(len(prompt)) + ' characters with its closing newline, sha256 `' + sha_file + '...`; the stored prompt is the file without '
        'that newline (' + str(len(prompt) - 1) + ' characters, sha256 `' + sha_stored + '...`). Built by `tools/mk_hb52.py` from the '
        'VERIFIED 51 file with three asserted replacements (the head; step (4)(a), round c9b as submitted with the first c9 job as '
        'history, its reader and the sweep rule; step (5), the schedule sentence); a difflib comparison against the 51 prompt showed '
        'only those three spans changed. Its two texts are `recovery-src/hb52-head.txt` (rewritten at the creation pass with the job '
        'state of that moment) and `recovery-src/hb52-step4a.txt`; neither carries a percent sign.',
        '- **Verification.** `tools/verify_hb.py 9da2cf75 recovery-src/heartbeat-fleet-watch-52-prompt.txt ' + agent + ' f4a0766a '
        '--predecessor-min-runs 6` printed VERIFIED at ' + VERIFIED + ': every stored key equals the expected one (the stored prompt is '
        'the file without its closing newline; id, status active, maxRuns 14, cron, target agent, expiry 6.0 h after creation). The '
        'timing expectation "predecessor runs >= 6" was given explicitly because the successor was created at the 6th run of 51.',
        '- **The predecessor.** `f4a0766a` fleet-watch-51: ' + runs_txt + '; failed fires: ' + fails_txt + '. DELETED ' + rec['deleted_utc']
        + ' by tools/hb_delete.py, after the verification of its successor at ' + VERIFIED + '; the schedule file was gone at '
        + rec['gone_utc'] + ' (the record is recovery-src/hb51-deleted.json). The state file was updated to name the successor BEFORE '
        'the deletion, so no recovering agent can delete twice; its two PENDING marks were closed in the same pass at 20:36:53Z.',
        '- **Tooling note.** The generic `tools/edit_state_hb.py` (created and deleted modes) no longer matches RECOVERY-STATE.md since '
        'the 51 re-creation (item 8 keeps the predecessor entry verbatim, so its head occurs more than once; item 10 and section 5 '
        'lack its bullet shapes). This succession was recorded by bespoke anchored edits, each proved with a Counter diff (a pure '
        'insertion, or exactly the intended replacements per line).',
    ])
    assert text.count('<NOW>') == 1 and '%' not in text
    assert text.split('\n')[0] == ('#### Heartbeat succession: fleet-watch-52 `9da2cf75` replaces fleet-watch-51 `f4a0766a` (written <NOW>)')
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
