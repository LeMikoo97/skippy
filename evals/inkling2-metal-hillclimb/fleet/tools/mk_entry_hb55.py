#!/usr/bin/python3
"""mk_entry_hb55.py [--write] - the Part B text of the heartbeat succession 54 -> 55, from the schedule files and the deletion record.
The heading must be EXACTLY '#### Heartbeat succession: fleet-watch-55 `cbb2b564` replaces fleet-watch-54 `4eca5a50` (written <NOW>)'.
Numbers are read from the files, not typed. TYPED, and marked so in the text: the verification time (the clock right after the verify
tool printed VERIFIED), the seven fire times of the predecessor (its schedule file is deleted) and the mark-closing time.
Written at the 01:45Z pass of 2026-12-15 under fleet-watch-55 (run 1; the c11b and m6bns c11b jobs RUNNING). The shape is that of
tools/mk_entry_hb54.py.
"""
import datetime
import glob
import hashlib
import json
import os
import sys
D = '/Users/jdumay/skippy-fleet-hillclimb'
SCHD = os.path.expanduser('~/.paseo/schedules')
OUT = D + '/recovery-src/entry-hb55.md'
PROMPT = D + '/recovery-src/heartbeat-fleet-watch-55-prompt.txt'
VERIFIED = '2026-12-15T01:34:34Z'          # TYPED: the clock right after tools/verify_hb.py printed VERIFIED
FIRES = ['00:00Z', '00:15Z', '00:30Z', '00:45Z', '01:00Z', '01:15Z', '01:30Z']   # TYPED: the seven fires of 4eca5a50 (state file pass notes)
MARKS_CLOSED = '2026-12-15T01:36:02Z'      # TYPED: the time the four PENDING marks were closed with (read back from the state file)
HEAD = '#### Heartbeat succession: fleet-watch-55 `cbb2b564` replaces fleet-watch-54 `4eca5a50` (written <NOW>)'


def main():
    new = json.load(open(SCHD + '/cbb2b564.json'))
    rec = json.load(open(D + '/recovery-src/hb54-deleted.json'))
    prompt = open(PROMPT, encoding='utf-8').read()
    assert prompt.endswith('\n') and new['prompt'] == prompt[:-1] and rec['reply'].lower() == 'deleted' and rec['file_gone']
    assert not os.path.exists(SCHD + '/4eca5a50.json') and new['id'] == 'cbb2b564' and new['name'] == 'fleet-watch-55'
    assert int(rec['runs_used']) == len(FIRES) == 7 and int(rec['failed_fires']) == 0, (rec.get('runs_used'), rec.get('failed_fires'))
    assert rec['successor'] == 'cbb2b564' and rec['schedule'] == '4eca5a50'
    assert VERIFIED < rec['deleted_utc'] <= rec['gone_utc'] < MARKS_CLOSED, (VERIFIED, rec['deleted_utc'], rec['gone_utc'])
    copies = [p for p in glob.glob(D + '/recovery-src/hb54-schedule-copy*')]
    ptime = datetime.datetime.fromtimestamp(os.path.getmtime(PROMPT), datetime.timezone.utc).strftime('%Y-%m-%dT%H:%MZ')
    sha_file = hashlib.sha256(prompt.encode()).hexdigest()[:16]
    sha_stored = hashlib.sha256(new['prompt'].encode()).hexdigest()[:16]
    created = new['createdAt'][:19] + 'Z'
    expires = new['expiresAt'][:19] + 'Z'
    cre = json.load(open(D + '/recovery-src/hb55-create.json'))
    assert cre['id'] == 'cbb2b564' and cre['name'] == 'fleet-watch-55', cre.get('name')
    first = cre['nextRunAt'][11:16] + 'Z'
    agent = new['target']['agentId']
    src = open(D + '/recovery-src/heartbeat-fleet-watch-54-prompt.txt', encoding='utf-8').read()
    assert len(src) == 15969 and len(prompt) == 16805
    old_created = '2026-12-14T23:46:41Z'   # TYPED: the creation of 4eca5a50 (state file item 8)
    copy = ('; a schedule copy of the predecessor is kept as ' + os.path.relpath(copies[0], D)) if copies else ''
    text = '\n'.join([
        HEAD,
        '',
        '- **Why now.** fleet-watch-54 was at its 7th run of 14 (a successor is due at the 8th at the latest, 01:45Z). The handover was '
        'made at the 7th run because the prompt of fleet-watch-54 (created ' + old_created + ') still described round c11 '
        '(`job_pyh6qyqe5h000dw`) as THE job in flight, queued, with "INVALID -> the ONE jy rerun" as its rule. Since then that job ended at '
        '2026-12-15T00:31:09Z SUCCEEDED with ZERO samples: the watcher had never fired - a tool defect (ADDENDUM 3 to round c11: the repeat is '
        'the corrected spec c11b, never a jy rerun of the identical command). Round 38 on the M6 (`job_vkfmws6z68dqa6z`) ended the same way at '
        '00:57:37Z (the ADDENDUM to Round 38). The corrected watcher was built and tested locally; the two repeats were submitted once each '
        '(`job_0wv91q3gjnma7ja` 01:06:01Z, `job_w1y3c2tw41bp9v5` 01:17:07Z) and were running at the handover. The state file is authoritative '
        'and said so, but a recovering agent reading the old prompt would have been sent to re-run a job whose command is known to be '
        'defective. The prompt of fleet-watch-55 names the two jobs in flight with their ids, the rule never to submit them again, the two '
        'INVALID readings as closed, the WATCH diagnostics to read first and the rule "invalid again is NOT MEASURED".',
        '- **The successor.** `cbb2b564` fleet-watch-55, created ' + created + ' through the paseo CLI '
        '(`/Applications/Paseo.app/Contents/Resources/bin/paseo heartbeat create`; a bare `paseo` is NOT on this shell\'s PATH), cron '
        '`*/15 * * * *` UTC, maxRuns ' + str(new.get('maxRuns')) + ', expiring ' + expires + ', target agent `' + agent + '`, first fire '
        + first + '.',
        '- **The prompt.** Written FIRST to `recovery-src/heartbeat-fleet-watch-55-prompt.txt` at ' + ptime + ', before the creation: '
        + str(len(prompt)) + ' characters with its closing newline, sha256 `' + sha_file + '...`; the stored prompt is the file without '
        'that newline (' + str(len(prompt) - 1) + ' characters, sha256 `' + sha_stored + '...`). Built by `tools/mk_hb55.py` (generated '
        'by `recovery-src/gen-hb55-maker.py` from `tools/mk_hb54.py` by 26 asserted replacements, so the tool has the 54 tool\'s shape; the '
        'span bound of the step-(4)(a) text was raised from 2500 to 3000 because the c11 text it replaces spans 2562 characters) from the '
        'VERIFIED 54 file with three asserted replacements (the head: two jobs in flight, two readings closed INVALID, five rounds closed; '
        'step (4)(a), round c11b as registered with its three addenda, the reader it is read with, the WATCH lines and the profile rule; '
        'step (5), the schedule sentence); the prompt grew by ' + str(len(prompt) - len(src)) + ' characters. Its two texts are '
        '`recovery-src/hb55-head.txt` and `recovery-src/hb55-step4a.txt`; neither carries a percent sign.',
        '- **Verification.** `tools/verify_hb.py cbb2b564 recovery-src/heartbeat-fleet-watch-55-prompt.txt ' + agent + ' 4eca5a50 '
        '--predecessor-min-runs 7` printed VERIFIED at ' + VERIFIED + ' (TYPED from the clock right after the tool printed): every stored '
        'key equals the expected one (the stored prompt is the file without its closing newline; id, status active, maxRuns 14, target '
        'agent, expiry 6.0 h after creation). The timing expectation "predecessor runs >= 7" was given explicitly because the successor was '
        'created at the 7th run of 54. The state file and ledger line 286 carry the same time.',
        '- **The predecessor.** `4eca5a50` fleet-watch-54: 7 of its 14 runs used (the fires ' + FIRES[0] + ' to ' + FIRES[-1] + '; the seven '
        'fire times are TYPED, from the pass notes of the state file - its schedule file is deleted' + copy + '); failed '
        'fires: ' + str(int(rec['failed_fires'])) + ' (every fire succeeded; the 01:30Z fire was the deleting pass itself). DELETED '
        + rec.get('deleted_utc', rec['gone_utc']) + ' by tools/hb_delete.py, after the verification of its successor at ' + VERIFIED
        + '; the schedule file was gone at ' + rec['gone_utc'] + ' (the record is recovery-src/hb54-deleted.json). The state file was '
        'updated to name the successor BEFORE the deletion, so no recovering agent can delete twice; its four PENDING marks were closed '
        'in the same pass at ' + MARKS_CLOSED + '.',
        '- **Tooling note.** This succession was recorded by bespoke anchored edits, each proved before its write (the generic tool '
        'tools/edit_state_hb.py no longer finds item 8\'s head and failed before writing anything). The generator\'s first anchor missed by '
        'one token ("mk_hb52\'s" for "mk_hb52.py\'s") and two count assertions were off by the number of legitimate mentions; all three were '
        'corrected before the maker was written.',
    ])
    assert text.count('<NOW>') == 1 and '%' not in text
    assert text.split('\n')[0] == HEAD
    print(text[:500])
    print('... %d chars' % len(text))
    if '--write' in sys.argv:
        assert not os.path.exists(OUT), 'the entry file exists: never overwrite'
        f = open(OUT, 'x'); f.write(text); f.close(); os.chmod(OUT, 0o600)
        print('WROTE %s at %s' % (OUT, datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')))


if __name__ == '__main__':
    main()
