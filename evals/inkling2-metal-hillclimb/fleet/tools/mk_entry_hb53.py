#!/usr/bin/python3
"""mk_entry_hb53.py [--write] - the Part B text of the heartbeat succession 52 -> 53, from the schedule files and the deletion record.

The heading must be EXACTLY '#### Heartbeat succession: fleet-watch-53 `58f51c52` replaces fleet-watch-52 `9da2cf75` (written <NOW>)'.
Numbers are read from the files, not typed. TYPED, and marked so in the text: the verification time (the clock right after the verify
tool printed VERIFIED - the state file and ledger line 263 carry 22:04:24Z there, the start time of the recording script, corrected by
this entry) and the six fire times of the predecessor (its schedule file is deleted; the times were read from it at the 22:00Z pass).
"""
import datetime
import hashlib
import json
import os
import sys

D = '/Users/jdumay/skippy-fleet-hillclimb'
SCHD = os.path.expanduser('~/.paseo/schedules')
OUT = D + '/recovery-src/entry-hb53.md'
PROMPT = D + '/recovery-src/heartbeat-fleet-watch-53-prompt.txt'
VERIFIED = '2026-12-14T22:02:25Z'          # TYPED: the clock right after tools/verify_hb.py printed VERIFIED
FIRES = ['20:45Z', '21:00Z', '21:15Z', '21:30Z', '21:45Z', '22:00Z']   # TYPED: read from 9da2cf75.json at the 22:00Z pass


def main():
    new = json.load(open(SCHD + '/58f51c52.json'))
    rec = json.load(open(D + '/recovery-src/hb52-deleted.json'))
    rec['successor_verified_utc'] = VERIFIED
    prompt = open(PROMPT, encoding='utf-8').read()
    assert prompt.endswith('\n') and new['prompt'] == prompt[:-1] and rec['reply'].lower() == 'deleted' and rec['file_gone']
    assert not os.path.exists(SCHD + '/9da2cf75.json') and new['id'] == '58f51c52' and new['name'] == 'fleet-watch-53'
    assert int(rec['runs_used']) == len(FIRES) == 6 and int(rec['failed_fires']) == 0, (rec.get('runs_used'), rec.get('failed_fires'))
    assert VERIFIED < rec['gone_utc']
    ptime = datetime.datetime.fromtimestamp(os.path.getmtime(PROMPT), datetime.timezone.utc).strftime('%Y-%m-%dT%H:%MZ')
    sha_file = hashlib.sha256(prompt.encode()).hexdigest()[:16]
    sha_stored = hashlib.sha256(new['prompt'].encode()).hexdigest()[:16]
    created = new['createdAt'][:19] + 'Z'
    expires = new['expiresAt'][:19] + 'Z'
    cre = json.load(open(D + '/recovery-src/hb53-create.json'))
    assert cre['id'] == '58f51c52' and cre['name'] == 'fleet-watch-53', cre.get('name')
    first = cre['nextRunAt'][11:16] + 'Z'
    agent = new['target']['agentId']
    text = '\n'.join([
        '#### Heartbeat succession: fleet-watch-53 `58f51c52` replaces fleet-watch-52 `9da2cf75` (written <NOW>)',
        '',
        '- **Why now.** fleet-watch-52 was at its 6th run of 14 (a successor is due at the 8th at the latest); the handover was made two '
        'runs early because the prompt of fleet-watch-52 (created 2026-12-14T20:31:32Z) still described round c9b (`job_sf2sxb77wa4qy92`) '
        'as THE job in flight. Since then c9b ended at 2026-12-14T21:05:26Z, was read MEASURED with NO CANDIDATE and closed with all its '
        'records, and the next unswept class was registered as round c10 (Part A, 21:38:45Z), built and submitted once '
        '(`job_705gy1jekkym55v`, 21:50:42Z, running since 21:56:10Z). The state file is authoritative and said so, but a recovering agent '
        'reading the old prompt would have been sent to look for the close-out of a job that is already closed. The prompt of fleet-watch-53 '
        'names c10 in flight with its job id, the rule never to submit it again and the registered sweep decision rule.',
        '- **The successor.** `58f51c52` fleet-watch-53, created ' + created + ' through the paseo CLI '
        '(`/Applications/Paseo.app/Contents/Resources/bin/paseo heartbeat create`; a bare `paseo` is NOT on this shell\'s PATH - the first '
        'attempt of the pass failed with `command not found` and created nothing), cron `*/15 * * * *` UTC, maxRuns ' + str(new.get('maxRuns'))
        + ', expiring ' + expires + ', target agent `' + agent + '`, first fire ' + first + '.',
        '- **The prompt.** Written FIRST to `recovery-src/heartbeat-fleet-watch-53-prompt.txt` at ' + ptime + ', before the creation: '
        + str(len(prompt)) + ' characters with its closing newline, sha256 `' + sha_file + '...`; the stored prompt is the file without '
        'that newline (' + str(len(prompt) - 1) + ' characters, sha256 `' + sha_stored + '...`). Built by `tools/mk_hb53.py` from the '
        'VERIFIED 52 file with three asserted replacements (the head: c10 in flight, four rounds closed; step (4)(a), round c10 as '
        'registered and submitted with its reader, the not-measurable exception and the sweep rule; step (5), the schedule sentence); '
        'the prompt grew by 273 characters. Its two texts are `recovery-src/hb53-head.txt` and `recovery-src/hb53-step4a.txt`; neither '
        'carries a percent sign.',
        '- **Verification.** `tools/verify_hb.py 58f51c52 recovery-src/heartbeat-fleet-watch-53-prompt.txt ' + agent + ' 9da2cf75 '
        '--predecessor-min-runs 6` printed VERIFIED at ' + VERIFIED + ' (TYPED from the clock right after the tool printed): every stored '
        'key equals the expected one (the stored prompt is the file without its closing newline; id, status active, maxRuns 14, target '
        'agent, expiry 6.0 h after creation). The timing expectation "predecessor runs >= 6" was given explicitly because the successor was '
        'created at the 6th run of 52. CORRECTION recorded here: the state file and ledger line 263 first carried 22:04:24Z as the '
        'verification time - the start time of the recording script, two minutes late; the state file is corrected in the pass that writes '
        'this entry, and the ledger is append-only.',
        '- **The predecessor.** `9da2cf75` fleet-watch-52: 6 of its 14 runs used (the fires ' + FIRES[0] + ' to ' + FIRES[-1] + '; the six '
        'fire times are TYPED, read from its schedule file at the 22:00Z pass - the file is deleted); failed fires: 0 (none - every fire '
        'succeeded; the 22:00Z fire was the deleting pass itself). DELETED ' + rec.get('deleted_utc', rec['gone_utc']) + ' by '
        'tools/hb_delete.py, after the verification of its successor at ' + VERIFIED + '; the schedule file was gone at ' + rec['gone_utc']
        + ' (the record is recovery-src/hb52-deleted.json). The state file was updated to name the successor BEFORE the deletion, so no '
        'recovering agent can delete twice; its four PENDING marks were closed in the same pass at 22:05:23Z.',
        '- **Tooling note.** This succession was recorded by bespoke anchored edits, each proved line by line and with a Counter diff; '
        'the proofs stopped three slips of the recording script before any write (a miscounted anchor, and a section-5 paragraph '
        'insertion that adds two newline characters, not one). The first closing edit stopped on a bad counter expression after the '
        'deletion had succeeded; the PENDING marks stayed true until the second closed them.',
    ])
    assert text.count('<NOW>') == 1 and '%' not in text
    assert text.split('\n')[0] == ('#### Heartbeat succession: fleet-watch-53 `58f51c52` replaces fleet-watch-52 `9da2cf75` (written <NOW>)')
    print(text[:600])
    print('... %d chars' % len(text))
    if '--write' in sys.argv:
        f = open(OUT, 'w'); f.write(text); f.close(); os.chmod(OUT, 0o600)
        print('WROTE %s at %s' % (OUT, datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')))


if __name__ == '__main__':
    main()
