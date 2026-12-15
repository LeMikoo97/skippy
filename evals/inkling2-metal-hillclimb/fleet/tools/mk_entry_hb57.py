#!/usr/bin/python3
"""mk_entry_hb57.py [--write] - the Part B text of the heartbeat succession 56 -> 57, from the schedule files and the deletion record.
The heading must be EXACTLY '#### Heartbeat succession: fleet-watch-57 `49d2255d` replaces fleet-watch-56 `a3a06355` (written <NOW>)'.
Numbers are read from the files, not typed. TYPED, and marked so in the text: the six fire times of the predecessor (its schedule file
is deleted; each is asserted to be a pass note of the state file). No mark had to be corrected by hand this time: the four PENDING
marks were closed from the deletion record's own keys.
Written at the 05:00Z pass of 2026-12-15 under fleet-watch-57 (run 1; the c12 job QUEUED on the M3 Ultra). The shape is that of
tools/mk_entry_hb56.py.
"""
import datetime
import glob
import hashlib
import json
import os
import sys
D = '/Users/jdumay/skippy-fleet-hillclimb'
SCHD = os.path.expanduser('~/.paseo/schedules')
OUT = D + '/recovery-src/entry-hb57.md'
PROMPT = D + '/recovery-src/heartbeat-fleet-watch-57-prompt.txt'
SRC = D + '/recovery-src/heartbeat-fleet-watch-56-prompt.txt'
STATE = D + '/RECOVERY-STATE.md'
LEDGER = D + '/record/ledger-fleet.jsonl'
VERIFIED = '2026-12-15T04:47:35Z'          # read back from the state file (section 5 and item 8): asserted below
FIRES = ['03:30Z', '03:45Z', '04:00Z', '04:15Z', '04:30Z', '04:45Z']   # TYPED: the six fires of a3a06355; each asserted a state file pass note
HEAD = '#### Heartbeat succession: fleet-watch-57 `49d2255d` replaces fleet-watch-56 `a3a06355` (written <NOW>)'


def main():
    new = json.load(open(SCHD + '/49d2255d.json'))
    rec = json.load(open(D + '/recovery-src/hb56-deleted.json'))
    prompt = open(PROMPT, encoding='utf-8').read()
    src = open(SRC, encoding='utf-8').read()
    state = open(STATE, encoding='utf-8').read()
    assert prompt.endswith('\n') and new['prompt'] == prompt[:-1] and rec['reply'].lower() == 'deleted' and rec['file_gone']
    assert not os.path.exists(SCHD + '/a3a06355.json') and new['id'] == '49d2255d' and new['name'] == 'fleet-watch-57'
    assert int(rec['runs_used']) == len(FIRES) == 6 and int(rec['failed_fires']) == 0, (rec.get('runs_used'), rec.get('failed_fires'))
    assert rec['successor'] == '49d2255d' and rec['schedule'] == 'a3a06355' and rec['name'] == 'fleet-watch-56'
    assert VERIFIED < rec['deleted_utc'] <= rec['gone_utc'], (VERIFIED, rec['deleted_utc'], rec['gone_utc'])
    copies = sorted(glob.glob(D + '/recovery-src/hb56-schedule-copy*'))
    copyrec = json.load(open(copies[0]))
    assert copyrec['id'] == 'a3a06355' and len(copyrec['runs']) == 6
    remaining = [l for l in state.split('\n') if l.startswith('REMAINING = ')]
    assert len(remaining) == 1
    for f in FIRES:
        assert remaining[0].count('PASS %s (written ' % f) >= 1, ('fire', f)
    assert 'run 6 of 14, the LAST of fleet-watch-56' in remaining[0]
    assert state.count('VERIFIED ' + VERIFIED) >= 2 and 'job_ysb9y4vemm5xtkk' in state
    assert state.count('DELETED at ' + rec['deleted_utc']) == 4, ('the four marks', state.count('DELETED at ' + rec['deleted_utc']))
    led = [l for l in open(LEDGER).read().split('\n') if l.strip()]
    ln = [i + 1 for i, l in enumerate(led) if json.loads(l).get('id') == '49d2255d' and json.loads(l).get('status') == 'HEARTBEAT_CREATED']
    assert len(ln) == 1, ln
    ptime = datetime.datetime.fromtimestamp(os.path.getmtime(PROMPT), datetime.timezone.utc).strftime('%Y-%m-%dT%H:%MZ')
    sha_file = hashlib.sha256(prompt.encode()).hexdigest()[:16]
    sha_stored = hashlib.sha256(new['prompt'].encode()).hexdigest()[:16]
    assert sha_stored == 'f470e2c5a4eb217d', sha_stored            # the state file's number
    created = new['createdAt'][:19] + 'Z'
    expires = new['expiresAt'][:19] + 'Z'
    cre = json.load(open(D + '/recovery-src/hb57-create.json'))
    assert cre['id'] == '49d2255d' and cre['name'] == 'fleet-watch-57', cre.get('name')
    first = cre['nextRunAt'][11:16] + 'Z'
    agent = new['target']['agentId']
    assert len(src) == 16225 and len(prompt) == 16201 and len(prompt) - len(src) == -24
    old_created = copyrec['createdAt'][:19] + 'Z'
    copy = ('; a schedule copy of the predecessor is kept as ' + os.path.relpath(copies[0], D)) if copies else ''
    text = '\n'.join([
        HEAD,
        '',
        '- **Why now.** fleet-watch-56 was at its 6th run of 14 (a successor is due at the 8th at the latest, 05:15Z). The handover was '
        'made one pass early, at the 6th run, for two reasons: the step (4)(a) text of the fleet-watch-56 prompt (created ' + old_created + ') '
        'listed "the command-buffer chunk size (256 nodes per chunk, unswept)" as a class for the round after c12, which the record '
        'contradicts (its knobs were swept in round c9: NO CANDIDATE, best arm +0.909 pct; the kept source has no hard-coded '
        'nodes-per-chunk constant - found at the 04:00Z pass and recorded in the state file), and its head still said "QUEUED at 03:15Z" '
        'while the c12 job (`job_ysb9y4vemm5xtkk`, submitted once at 03:10:31Z) had not started at 04:45Z. Two spare passes before the '
        'deadline also protect the close-out: if c12 ends, its close-out may take a whole pass. The prompt of fleet-watch-57 carries the '
        'corrected class list, names the ONE job in flight as still queued, and keeps every rule (never submitted twice; the four '
        'readings closed INVALID; the reader and its proof).',
        '- **The successor.** `49d2255d` fleet-watch-57, created ' + created + ' through the paseo CLI '
        '(`/Applications/Paseo.app/Contents/Resources/bin/paseo heartbeat create`; a bare `paseo` is NOT on this shell\'s PATH), cron '
        '`*/15 * * * *` UTC, maxRuns ' + str(new.get('maxRuns')) + ', expiring ' + expires + ', target agent `' + agent + '`, first fire '
        + first + '.',
        '- **The prompt.** Written FIRST to `recovery-src/heartbeat-fleet-watch-57-prompt.txt` at ' + ptime + ', before the creation: '
        + str(len(prompt)) + ' characters with its closing newline, sha256 `' + sha_file + '...`; the stored prompt is the file without '
        'that newline (' + str(len(prompt) - 1) + ' characters, sha256 `' + sha_stored + '...`). Built by `tools/mk_hb57.py` (generated '
        'by `recovery-src/gen-hb57-maker.py` from `tools/mk_hb56.py` by 25 asserted replacements; the 56 file\'s sha256 prefix and the '
        'length of its c12 span are COMPUTED in the generator from the files; the span bound stays 3000) from the VERIFIED 56 file with '
        'three asserted replacements (the head: c12 still QUEUED at 04:45Z; step (4)(a): the c12 text with the command-buffer chunk class '
        'marked CLOSED and three sentences shortened; step (5), the schedule sentence). The prompt SHRANK by ' + str(len(src) - len(prompt))
        + ' characters (' + str(len(src)) + ' to ' + str(len(prompt)) + ' with the closing newline); the maker asserts that it does not grow. '
        'Its two texts are `recovery-src/hb57-head.txt` and `recovery-src/hb57-step4a.txt`. The generator and the maker were prepared one '
        'pass early (the 04:30Z pass) and tested in preview mode with test texts; no prompt file was written before the creation pass.',
        '- **Verification.** `tools/verify_hb.py 49d2255d recovery-src/heartbeat-fleet-watch-57-prompt.txt ' + agent + ' a3a06355 '
        '--predecessor-min-runs 6` printed VERIFIED at ' + VERIFIED + ' (read back from the state file, section 5 and item 8): non-equal '
        'opcodes 1 (the stored prompt is the file without its closing newline), expiry 6.0 h after creation, predecessor runs 6; id, status '
        'active, maxRuns 14 and target agent equal. The timing expectation "predecessor runs >= 6" was given explicitly because the '
        'successor was created at the 6th run of 56. Ledger line ' + str(ln[0]) + ' (`49d2255d`, HEARTBEAT_CREATED) carries it.',
        '- **The predecessor.** `a3a06355` fleet-watch-56: 6 of its 14 runs used (the fires ' + FIRES[0] + ' to ' + FIRES[-1] + '; the six '
        'fire times are TYPED and each is a pass note of the state file - its schedule file is deleted' + copy + '); failed '
        'fires: ' + str(int(rec['failed_fires'])) + ' (every fire succeeded; the 04:45Z fire was the deleting pass itself). DELETED '
        + rec.get('deleted_utc', rec['gone_utc']) + ' by tools/hb_delete.py, after the verification of its successor at ' + VERIFIED
        + '; the schedule file was gone at ' + rec['gone_utc'] + ' (the record is recovery-src/hb56-deleted.json). The state file was '
        'updated to name the successor BEFORE the deletion, so no recovering agent can delete twice; its four PENDING marks were closed '
        'in the same pass from the record\'s own keys (deleted_utc, gone_utc, runs_used, failed_fires) - asserted here: the deletion time '
        'appears in exactly four places.',
        '- **Tooling note.** Two deviations of the prescribed order in that pass, neither with an effect on the end state: (1) the first '
        'attempt at the state edit asserted that the state file held no PENDING mark and stopped on one descriptive mention of the mark in '
        'the history text - nothing was written; the assertion became "base plus four" and the edit was written before the deletion; (2) '
        'because the shell ran the next command after that failed attempt, the HEARTBEAT_CREATED ledger line was written BEFORE the state '
        'edit instead of after it (still before the deletion). Rule kept: the successor is verified before the predecessor is deleted.',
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
