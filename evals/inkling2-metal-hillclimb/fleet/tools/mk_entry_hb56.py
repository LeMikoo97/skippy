#!/usr/bin/python3
"""mk_entry_hb56.py [--write] - the Part B text of the heartbeat succession 55 -> 56, from the schedule files and the deletion record.
The heading must be EXACTLY '#### Heartbeat succession: fleet-watch-56 `a3a06355` replaces fleet-watch-55 `cbb2b564` (written <NOW>)'.
Numbers are read from the files, not typed. TYPED, and marked so in the text: the seven fire times of the predecessor (its schedule file
is deleted; each is asserted to be a pass note of the state file) and the time at which the four PENDING marks were corrected.
Written at the 03:45Z pass of 2026-12-15 under fleet-watch-56 (run 2; the c12 job QUEUED on the M3 Ultra). The shape is that of
tools/mk_entry_hb55.py.
"""
import datetime
import glob
import hashlib
import json
import os
import sys
D = '/Users/jdumay/skippy-fleet-hillclimb'
SCHD = os.path.expanduser('~/.paseo/schedules')
OUT = D + '/recovery-src/entry-hb56.md'
PROMPT = D + '/recovery-src/heartbeat-fleet-watch-56-prompt.txt'
SRC = D + '/recovery-src/heartbeat-fleet-watch-55-prompt.txt'
STATE = D + '/RECOVERY-STATE.md'
FLEET = D + '/record/FLEET.md'
VERIFIED = '2026-12-15T03:19:07Z'          # read back from the state file (section 5 and item 8): asserted below
FIRES = ['01:45Z', '02:00Z', '02:15Z', '02:30Z', '02:45Z', '03:00Z', '03:15Z']   # TYPED: the seven fires of cbb2b564; each asserted a state file pass note
MARKS_FIXED = 'about 03:21Z'                # TYPED: the time the four PENDING marks were corrected in (not on disk)
HEAD = '#### Heartbeat succession: fleet-watch-56 `a3a06355` replaces fleet-watch-55 `cbb2b564` (written <NOW>)'


def main():
    new = json.load(open(SCHD + '/a3a06355.json'))
    rec = json.load(open(D + '/recovery-src/hb55-deleted.json'))
    prompt = open(PROMPT, encoding='utf-8').read()
    src = open(SRC, encoding='utf-8').read()
    state = open(STATE, encoding='utf-8').read()
    fleet = open(FLEET, encoding='utf-8').read()
    assert prompt.endswith('\n') and new['prompt'] == prompt[:-1] and rec['reply'].lower() == 'deleted' and rec['file_gone']
    assert not os.path.exists(SCHD + '/cbb2b564.json') and new['id'] == 'a3a06355' and new['name'] == 'fleet-watch-56'
    assert int(rec['runs_used']) == len(FIRES) == 7 and int(rec['failed_fires']) == 0, (rec.get('runs_used'), rec.get('failed_fires'))
    assert rec['successor'] == 'a3a06355' and rec['schedule'] == 'cbb2b564' and rec['name'] == 'fleet-watch-55'
    assert VERIFIED < rec['deleted_utc'] <= rec['gone_utc'], (VERIFIED, rec['deleted_utc'], rec['gone_utc'])
    copies = sorted(glob.glob(D + '/recovery-src/hb55-schedule-copy*'))
    copyrec = json.load(open(copies[0]))
    assert copyrec['id'] == 'cbb2b564' and len(copyrec['runs']) == 7
    remaining = [l for l in state.split('\n') if l.startswith('REMAINING = ')]
    assert len(remaining) == 1
    for n, f in enumerate(FIRES, 1):
        assert remaining[0].count('PASS %s (written ' % f) >= 1 and ('run %d of 14)' % n) in remaining[0], ('fire', n, f)
    assert state.count('VERIFIED ' + VERIFIED) >= 2 and 'job_ysb9y4vemm5xtkk' in state and '03:10:31Z' in state
    page = json.load(open(D + '/fleet-jobs-all.json'))
    jobs = page if isinstance(page, list) else page.get('jobs', [])
    job = [j for j in jobs if j.get('id') == 'job_ysb9y4vemm5xtkk']
    assert job and job[0]['created_at'].startswith('2026-12-15T03:10:31') and job[0]['status'] == 'queued', job[:1]
    assert 'written 2026-12-15T02:38:40Z' in fleet and 'written 2026-12-15T02:56:36Z, BEFORE any spec' in fleet
    ptime = datetime.datetime.fromtimestamp(os.path.getmtime(PROMPT), datetime.timezone.utc).strftime('%Y-%m-%dT%H:%MZ')
    sha_file = hashlib.sha256(prompt.encode()).hexdigest()[:16]
    sha_stored = hashlib.sha256(new['prompt'].encode()).hexdigest()[:16]
    assert sha_stored == 'e7cd0ec16cbc1667', sha_stored            # the state file's number
    created = new['createdAt'][:19] + 'Z'
    expires = new['expiresAt'][:19] + 'Z'
    cre = json.load(open(D + '/recovery-src/hb56-create.json'))
    assert cre['id'] == 'a3a06355' and cre['name'] == 'fleet-watch-56', cre.get('name')
    first = cre['nextRunAt'][11:16] + 'Z'
    agent = new['target']['agentId']
    assert len(src) == 16805 and len(prompt) == 16225 and len(prompt) - len(src) == -580
    old_created = copyrec['createdAt'][:19] + 'Z'
    copy = ('; a schedule copy of the predecessor is kept as ' + os.path.relpath(copies[0], D)) if copies else ''
    text = '\n'.join([
        HEAD,
        '',
        '- **Why now.** fleet-watch-55 was at its 7th run of 14 (a successor is due at the 8th at the latest, 03:30Z). The handover was '
        'made at the 7th run because the prompt of fleet-watch-55 (created ' + old_created + ') still described round c11b '
        '(`job_0wv91q3gjnma7ja`) and the repeat of Round 38 (`job_w1y3c2tw41bp9v5`) as THE two jobs in flight, running, with their '
        'verdict rules. Since then both jobs ended SUCCEEDED with ZERO samples (01:48:04Z and 01:54:01Z): the corrected watcher counted '
        'prompt tokens only, wrong by design, so both readings are INVALID and c11 and Round 38 are NOT MEASURED. Round c12 was then '
        'registered in Part A (2026-12-15T02:38:40Z) with its ADDENDUM (02:56:36Z), gated locally (the harness clean; its own verdict '
        'failed on the two old arms only - the registration\'s proof text assumed the old binary prints the tuning line, it prints none - '
        'and the same outputs were re-judged PASS by `recovery-src/climb-c12/verdict-c12.py`) and submitted once at 03:10:31Z '
        '(`job_ysb9y4vemm5xtkk`), QUEUED at the handover. The state file is authoritative and said so, but a recovering agent reading '
        'the old prompt would have been sent to read two jobs whose readings are closed INVALID. The prompt of fleet-watch-56 names the '
        'ONE job in flight with its id, the rule never to submit it again, the FOUR readings closed INVALID (c11, c11b, Round 38, Round '
        '38 c11b), the reader it is read with and the proof lines it checks.',
        '- **The successor.** `a3a06355` fleet-watch-56, created ' + created + ' through the paseo CLI '
        '(`/Applications/Paseo.app/Contents/Resources/bin/paseo heartbeat create`; a bare `paseo` is NOT on this shell\'s PATH), cron '
        '`*/15 * * * *` UTC, maxRuns ' + str(new.get('maxRuns')) + ', expiring ' + expires + ', target agent `' + agent + '`, first fire '
        + first + '.',
        '- **The prompt.** Written FIRST to `recovery-src/heartbeat-fleet-watch-56-prompt.txt` at ' + ptime + ', before the creation: '
        + str(len(prompt)) + ' characters with its closing newline, sha256 `' + sha_file + '...`; the stored prompt is the file without '
        'that newline (' + str(len(prompt) - 1) + ' characters, sha256 `' + sha_stored + '...`). Built by `tools/mk_hb56.py` (generated '
        'by `recovery-src/gen-hb56-maker.py` from `tools/mk_hb55.py` by 27 asserted replacements, so the tool has the 55 tool\'s shape; '
        'the span bound of the step-(4)(a) text stays 3000) from the VERIFIED 55 file with three asserted replacements (the head: ONE '
        'job in flight, FOUR readings closed INVALID, five rounds closed; step (4)(a), round c12 as registered with its ADDENDUM, the '
        'reader it is read with and the proof it checks; step (5), the schedule sentence). The prompt SHRANK by ' + str(len(src) - len(prompt))
        + ' characters (' + str(len(src)) + ' to ' + str(len(prompt)) + ' with the closing newline; the 54 to 55 prompt had grown by '
        '836): the maker asserts that it does not grow. Its two texts are `recovery-src/hb56-head.txt` and `recovery-src/hb56-step4a.txt`.',
        '- **Verification.** `tools/verify_hb.py a3a06355 recovery-src/heartbeat-fleet-watch-56-prompt.txt ' + agent + ' cbb2b564 '
        '--predecessor-min-runs 7` printed VERIFIED at ' + VERIFIED + ' (read back from the state file, section 5 and item 8): every '
        'stored key equals the expected one (the stored prompt is the file without its closing newline; id, status active, maxRuns 14, '
        'target agent, expiry 6.0 h after creation). The timing expectation "predecessor runs >= 7" was given explicitly because the '
        'successor was created at the 7th run of 55. Ledger line 291 (`a3a06355`, HEARTBEAT_CREATED) carries it.',
        '- **The predecessor.** `cbb2b564` fleet-watch-55: 7 of its 14 runs used (the fires ' + FIRES[0] + ' to ' + FIRES[-1] + '; the seven '
        'fire times are TYPED and each is a pass note of the state file - its schedule file is deleted' + copy + '); failed '
        'fires: ' + str(int(rec['failed_fires'])) + ' (every fire succeeded; the 03:15Z fire was the deleting pass itself). DELETED '
        + rec.get('deleted_utc', rec['gone_utc']) + ' by tools/hb_delete.py, after the verification of its successor at ' + VERIFIED
        + '; the schedule file was gone at ' + rec['gone_utc'] + ' (the record is recovery-src/hb55-deleted.json). The state file was '
        'updated to name the successor BEFORE the deletion, so no recovering agent can delete twice; its four PENDING marks carry the '
        'deletion time.',
        '- **Tooling note.** The first closing script looked for keys the deletion record does not have (deleted_at, time, deleted, now, '
        'at; the record uses deleted_utc and gone_utc), so the four marks briefly received the record\'s JSON text in place of a time; '
        'the text was replaced by the deletion time in the same pass, before the 03:30Z fire (' + MARKS_FIXED + ', TYPED: the time of '
        'that edit is not on disk). This succession was again recorded by bespoke anchored edits, each proved before its write.',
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
