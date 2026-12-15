#!/usr/bin/python3
"""mk_entry_hb54.py [--write] - the Part B text of the heartbeat succession 53 -> 54, from the schedule files and the deletion record.

The heading must be EXACTLY '#### Heartbeat succession: fleet-watch-54 `4eca5a50` replaces fleet-watch-53 `58f51c52` (written <NOW>)'.
Numbers are read from the files, not typed. TYPED, and marked so in the text: the verification time (the clock right after the verify
tool printed VERIFIED) and the seven fire times of the predecessor (its schedule file is deleted; the times are those of the pass
notes of the state file and of the ledger lines).
Written at the 00:00Z pass of 2026-12-15 under fleet-watch-54 (the c11 job RUNNING since 23:45:24Z).
"""
import datetime
import glob
import hashlib
import json
import os
import sys

D = '/Users/jdumay/skippy-fleet-hillclimb'
SCHD = os.path.expanduser('~/.paseo/schedules')
OUT = D + '/recovery-src/entry-hb54.md'
PROMPT = D + '/recovery-src/heartbeat-fleet-watch-54-prompt.txt'
VERIFIED = '2026-12-14T23:46:42Z'          # TYPED: the clock right after tools/verify_hb.py printed VERIFIED
FIRES = ['22:15Z', '22:30Z', '22:45Z', '23:00Z', '23:15Z', '23:30Z', '23:45Z']   # TYPED: the seven fires of 58f51c52 (state file pass notes)
MARKS_CLOSED = '2026-12-14T23:48:47Z'      # TYPED: the clock printed by tools/pass_note.py at the end of the 23:45Z pass


def main():
    new = json.load(open(SCHD + '/4eca5a50.json'))
    rec = json.load(open(D + '/recovery-src/hb53-deleted.json'))
    prompt = open(PROMPT, encoding='utf-8').read()
    assert prompt.endswith('\n') and new['prompt'] == prompt[:-1] and rec['reply'].lower() == 'deleted' and rec['file_gone']
    assert not os.path.exists(SCHD + '/58f51c52.json') and new['id'] == '4eca5a50' and new['name'] == 'fleet-watch-54'
    assert int(rec['runs_used']) == len(FIRES) == 7 and int(rec['failed_fires']) == 0, (rec.get('runs_used'), rec.get('failed_fires'))
    assert VERIFIED < rec['deleted_utc'] <= rec['gone_utc'] < MARKS_CLOSED, (VERIFIED, rec['deleted_utc'], rec['gone_utc'])
    copies = [p for p in glob.glob(D + '/recovery-src/*') if '58f51c52' in os.path.basename(p) and p.endswith('.json') and 'deleted' not in p]
    ptime = datetime.datetime.fromtimestamp(os.path.getmtime(PROMPT), datetime.timezone.utc).strftime('%Y-%m-%dT%H:%MZ')
    sha_file = hashlib.sha256(prompt.encode()).hexdigest()[:16]
    sha_stored = hashlib.sha256(new['prompt'].encode()).hexdigest()[:16]
    created = new['createdAt'][:19] + 'Z'
    expires = new['expiresAt'][:19] + 'Z'
    cre = json.load(open(D + '/recovery-src/hb53-create.json'))
    old_created = cre['createdAt'][:19] + 'Z' if 'createdAt' in cre else '2026-12-14T22:02:24Z'
    cre = json.load(open(D + '/recovery-src/hb54-create.json'))
    assert cre['id'] == '4eca5a50' and cre['name'] == 'fleet-watch-54', cre.get('name')
    first = cre['nextRunAt'][11:16] + 'Z'
    agent = new['target']['agentId']
    src = open(D + '/recovery-src/heartbeat-fleet-watch-53-prompt.txt', encoding='utf-8').read()
    assert len(src) == 15312 and len(prompt) == 15969
    copy = ('; a schedule copy of the predecessor is kept as ' + os.path.relpath(copies[0], D)) if copies else ''
    text = '\n'.join([
        '#### Heartbeat succession: fleet-watch-54 `4eca5a50` replaces fleet-watch-53 `58f51c52` (written <NOW>)',
        '',
        '- **Why now.** fleet-watch-53 was at its 7th run of 14 (a successor is due at the 8th at the latest); the handover was made one '
        'run early because the prompt of fleet-watch-53 (created ' + old_created + ') still described round c10 (`job_705gy1jekkym55v`) '
        'as THE job in flight. Since then c10 ended at 2026-12-14T22:30:01Z, was read MEASURED with NO CANDIDATE and closed with all its '
        'records, the last two Metal environment knobs were closed by bound and by source reading without a job (Part B, 22:48Z), and the '
        'next class was registered as round c11 (Part A, 23:04:19Z, a host-side call-stack PROFILE of the kept state at depth 0), built and '
        'submitted once (`job_pyh6qyqe5h000dw`, 23:35:03Z; queued at the 23:45Z pass behind a CI job of another workstream, running since '
        '23:45:24Z). The state file is authoritative and said so, but a recovering agent reading the old prompt would have been sent to '
        'look for the close-out of a job that is already closed. The prompt of fleet-watch-54 names c11 in flight with its job id, the rule '
        'never to submit it again, ADDENDUM 2 and the registered profile rule (VALID: c12 by the two outcomes of the hypothesis; INVALID: '
        'the ONE jy rerun).',
        '- **The successor.** `4eca5a50` fleet-watch-54, created ' + created + ' through the paseo CLI '
        '(`/Applications/Paseo.app/Contents/Resources/bin/paseo heartbeat create`; a bare `paseo` is NOT on this shell\'s PATH), cron '
        '`*/15 * * * *` UTC, maxRuns ' + str(new.get('maxRuns')) + ', expiring ' + expires + ', target agent `' + agent + '`, first fire '
        + first + '.',
        '- **The prompt.** Written FIRST to `recovery-src/heartbeat-fleet-watch-54-prompt.txt` at ' + ptime + ', before the creation: '
        + str(len(prompt)) + ' characters with its closing newline, sha256 `' + sha_file + '...`; the stored prompt is the file without '
        'that newline (' + str(len(prompt) - 1) + ' characters, sha256 `' + sha_stored + '...`). Built by `tools/mk_hb54.py` (generated '
        'by `recovery-src/gen-hb54-maker.py` from `tools/mk_hb53.py` by 22 asserted replacements, so the tool has the 53 tool\'s shape) '
        'from the VERIFIED 53 file with three asserted replacements (the head: c11 queued, five rounds closed; step (4)(a), round c11 as '
        'registered with its two addenda, the reader it is read with and the profile rule; step (5), the schedule sentence); the prompt '
        'grew by ' + str(len(prompt) - len(src)) + ' characters. Its two texts are `recovery-src/hb54-head.txt` and '
        '`recovery-src/hb54-step4a.txt`; neither carries a percent sign.',
        '- **Verification.** `tools/verify_hb.py 4eca5a50 recovery-src/heartbeat-fleet-watch-54-prompt.txt ' + agent + ' 58f51c52 '
        '--predecessor-min-runs 7` printed VERIFIED at ' + VERIFIED + ' (TYPED from the clock right after the tool printed): every stored '
        'key equals the expected one (the stored prompt is the file without its closing newline; id, status active, maxRuns 14, target '
        'agent, expiry 6.0 h after creation). The timing expectation "predecessor runs >= 7" was given explicitly because the successor was '
        'created at the 7th run of 53. The state file and ledger line 274 carry the same time.',
        '- **The predecessor.** `58f51c52` fleet-watch-53: 7 of its 14 runs used (the fires ' + FIRES[0] + ' to ' + FIRES[-1] + '; the seven '
        'fire times are TYPED, from the pass notes of the state file and the ledger lines - its schedule file is deleted' + copy + '); failed '
        'fires: ' + str(int(rec['failed_fires'])) + ' (every fire succeeded; the 23:45Z fire was the deleting pass itself). DELETED '
        + rec.get('deleted_utc', rec['gone_utc']) + ' by tools/hb_delete.py, after the verification of its successor at ' + VERIFIED
        + '; the schedule file was gone at ' + rec['gone_utc'] + ' (the record is recovery-src/hb53-deleted.json). The state file was '
        'updated to name the successor BEFORE the deletion, so no recovering agent can delete twice; its four PENDING marks were closed '
        'in the same pass at ' + MARKS_CLOSED + '.',
        '- **Tooling note.** This succession was recorded by bespoke anchored edits, each proved before its write; the proofs stopped three '
        'slips of the recording script before any write (a wrong index expectation on the section-5 paragraph, a miscounted marker in item '
        '8 - the predecessor entries carry the same marker - and an operator-precedence slip: a percent-format applied to the last literal '
        'of a string concatenation). The c11 reader `tools/m3uns_c11.py` was built and self-tested in the same pass, after the deletion.',
    ])
    assert text.count('<NOW>') == 1 and '%' not in text
    assert text.split('\n')[0] == ('#### Heartbeat succession: fleet-watch-54 `4eca5a50` replaces fleet-watch-53 `58f51c52` (written <NOW>)')
    print(text[:500])
    print('... %d chars' % len(text))
    if '--write' in sys.argv:
        assert not os.path.exists(OUT), 'the entry file exists: never overwrite'
        f = open(OUT, 'x'); f.write(text); f.close(); os.chmod(OUT, 0o600)
        print('WROTE %s at %s' % (OUT, datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')))


if __name__ == '__main__':
    main()
