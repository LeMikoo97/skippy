#!/usr/bin/python3
"""edit_state_fw43.py <created|deleted> [--write] - the heartbeat succession fleet-watch-42 -> fleet-watch-43 in RECOVERY-STATE.md.

Dry run by default; --write applies (backup in /tmp). Anchors asserted unique.
  created : item 8 gets the fleet-watch-43 entry at its head (the 42 entry is kept verbatim as the predecessor, its deletion marked PENDING),
            item 10's operator-word bullet names the new schedule, section 5's heartbeat sentence names it (deletion PENDING).
  deleted : the two PENDING marks are replaced by the real deletion time read from recovery-src/hb42-deleted.json
            {"deleted_utc": ..., "gone_utc": ..., "reply": ...} written by the pass right after `paseo heartbeat delete 4b48c602`.
The facts of the creation are read from the schedule file of 8340e3d8 and re-asserted (id, active, cadence, maxRuns, createdAt, expiresAt, target).
"""
import json
import os
import sys
import time

P = 'RECOVERY-STATE.md'
mode = [a for a in sys.argv[1:] if not a.startswith('--')]
assert len(mode) == 1 and mode[0] in ('created', 'deleted'), __doc__
mode = mode[0]
text = open(P, encoding='utf-8').read()
sch = json.load(open(os.path.expanduser('~/.paseo/schedules/8340e3d8.json')))
assert sch.get('id') == '8340e3d8' and sch.get('status') == 'active' and sch.get('maxRuns') == 14
assert sch['cadence']['expression'] == '*/15 * * * *' and sch['cadence']['timezone'] == 'UTC'
assert sch['target'] == {'type': 'agent', 'agentId': '7e5e6443-9613-475f-9c82-2a5b40706a9f'}
CREATED = sch['createdAt'][:19] + 'Z'
EXPIRES = sch['expiresAt'][:19] + 'Z'
assert CREATED == '2026-12-14T01:16:34Z' and EXPIRES == '2026-12-14T07:16:34Z', (CREATED, EXPIRES)

PEND8 = ('is DELETED as the last step of this pass (DELETION PENDING at this write; the real time follows in the closing edit), after the '
         'verification, with 8 of its 14 runs used.')
PEND5 = ' - DELETION PENDING at this write)'

if mode == 'created':
    assert '8340e3d8' not in text, 'fleet-watch-43 is already in the state file'
    # (1) item 8: the new entry at the head; the 42 entry follows verbatim as the predecessor
    OLD8 = '8. Heartbeat: `4b48c602` fleet-watch-42 ACTIVE (created 2026-12-13T21:46:11Z through the paseo CLI,'
    NEW8 = ('8. Heartbeat: `8340e3d8` fleet-watch-43 ACTIVE (created %s through the paseo CLI, `paseo heartbeat create --cron "*/15 * * * *"\n'
            '   --timezone UTC --name "<name>" --max-runs 14 --expires-in 6h --json "$(cat <file>)"`, the prompt READ from the file, nothing typed;\n'
            '   verified 2026-12-14T01:16:50Z; cron */15 UTC; maxRuns 14; runs 0; first fire 01:30Z; expiring %s = 6.000 h after creation;\n'
            '   target agent 7e5e6443-9613-475f-9c82-2a5b40706a9f). It is the SUCCESSOR of `4b48c602` fleet-watch-42, created at the predecessor\'s\n'
            '   8th run of 14 (the registered threshold: at 8 at the latest by the 10th) by the 01:15Z pass, while round 34 c6 `job_bqqv0nm5gjvdptf`\n'
            '   sits in the lab\'s queue (submitted 2026-12-13T23:21:02Z; priority 50 behind priority-55 jobs of another workstream); it is KEPT\n'
            '   while the climb is active on the operator\'s words of 2026-12-13T21:45Z and 23:48Z (the loop: submit, watch with the heartbeat,\n'
            '   analyse on return, continue climbing) and is deleted only at the climb\'s stop condition or on "stop" - the real deletion time is\n'
            '   then recorded here. Its successor is named fleet-watch-44 (a NEW prompt file in recovery-src/ first, summary up to date; the maker\n'
            '   pattern is `tools/mk_hb43.py`). Its prompt is a NEW file - `recovery-src/heartbeat-fleet-watch-43-prompt.txt`, 11533 chars, sha256\n'
            '   5926f6d5fef0e896... - built by `tools/mk_hb43.py` from the verified 42 file by five asserted replacements (the summary with c6 IN\n'
            '   FLIGHT and its status read from the complete lab view, step (2) nothing left to build for c6, step (3) 36 timed records as\n'
            '   registered for this round, step (5) fleet-watch-43 and successor fleet-watch-44, the operator\'s restated word of 23:48Z). It\n'
            '   DEFERS TO THIS STATE FILE. `tools/verify_hb.py 8340e3d8 <file> 7e5e6443-... 4b48c602` printed VERIFIED (id, active, cadence\n'
            '   */15 UTC, maxRuns 14, runs 0, target agent, the 6.000 h expiry, next fire 01:30Z, the stored prompt equal to the file minus its\n'
            '   trailing newline - ONE non-equal opcode; the predecessor at 8 runs). Records: Part B 2026-12-14T01:17:52Z, ledger 220. THE\n'
            '   PREDECESSOR `4b48c602` fleet-watch-42 %s ENTRY OF THE PREDECESSOR, kept verbatim: `4b48c602` fleet-watch-42 (created\n'
            '   2026-12-13T21:46:11Z through the paseo CLI,') % (CREATED, EXPIRES, PEND8)
    # (2) item 10: the operator-word bullet's heartbeat name
    OLD10 = '`4b48c602` fleet-watch-42, active and KEPT while the climb is active (item 8);'
    NEW10 = ('`8340e3d8` fleet-watch-43 (since 2026-12-14T01:16:34Z; its predecessor `4b48c602` fleet-watch-42 is deleted in the same pass), active\n'
             '      and KEPT while the climb is active (item 8);')
    # (3) section 5: the heartbeat sentence of the jobs line (from its start marker to the end of its successor clause)
    A5 = 'HEARTBEAT `4b48c602` fleet-watch-42 ACTIVE (created 2026-12-13T21:46:11Z, verified 21:46Z,'
    B5 = 'its successor is named fleet-watch-43 (item 8 holds the entry and the word).'
    NEW5 = ('HEARTBEAT `8340e3d8` fleet-watch-43 ACTIVE (created 2026-12-14T01:16:34Z, verified 01:16:50Z, cron */15 UTC, maxRuns 14, runs 0, first\n'
            'fire 01:30Z, expiring 2026-12-14T07:16:34Z; the SUCCESSOR of `4b48c602` fleet-watch-42, created at its 8th run of 14 and deleted as the\n'
            'last step of the 01:15Z pass once the successor was verified%s - created on the operator\'s words "can you setup the hillclimb again,\n'
            'stop asking me." (21:45Z) and "when you schedule a jy job, you monitor with a heartbeat. when the job returns, you analyse and continue\n'
            'climbing." (23:48Z) and KEPT while the climb is active (the c6 job `job_bqqv0nm5gjvdptf` is queued), which supersedes the\n'
            'in-flight-only rule for this climb; its successor is named fleet-watch-44 (item 8 holds the entry and the words).') % PEND5
    for name, old in (('item 8 head', OLD8), ('item 10 name', OLD10), ('section 5 start', A5), ('section 5 end', B5)):
        assert text.count(old) == 1, '%s anchor count %d' % (name, text.count(old))
    i, j = text.index(A5), text.index(B5) + len(B5)
    assert i < j and text.count(text[i:j]) == 1
    new = text[:i] + NEW5 + text[j:]
    new = new.replace(OLD8, NEW8, 1).replace(OLD10, NEW10, 1)
    assert new.count('DELETION PENDING') == 2 and new.count('8340e3d8') == 4 and '8. Heartbeat: `4b48c602`' not in new
else:
    rec = json.load(open('recovery-src/hb42-deleted.json'))
    assert rec['reply'].strip().lower() == 'deleted' and not os.path.exists(os.path.expanduser('~/.paseo/schedules/4b48c602.json'))
    D, G = rec['deleted_utc'], rec['gone_utc']
    assert D.startswith('2026-12-14T01:') and G.startswith('2026-12-14T01:') and D <= G
    assert text.count(PEND8) == 1 and text.count(PEND5) == 1, (text.count(PEND8), text.count(PEND5))
    REAL8 = ('was DELETED at %s with `paseo heartbeat delete 4b48c602` (returned `deleted`), and `~/.paseo/schedules/4b48c602.json` was\n'
             '   confirmed GONE at %s - the last step of the 01:15Z pass, after the verification, with 8 of its 14 runs used (the pass that\n'
             '   built, gated and submitted c6, then status-only passes). ') % (D, G)
    new = text.replace(PEND8, REAL8, 1).replace(PEND5, '', 1)
    assert 'DELETION PENDING' not in new and '8340e3d8' in new

print(mode, '| lines', text.count('\n'), '->', new.count('\n'))
if '--write' in sys.argv:
    bak = '/tmp/RECOVERY-STATE.md.bak-fw43-%s-%d' % (mode, int(time.time()))
    open(bak, 'w', encoding='utf-8').write(text)
    open(P, 'w', encoding='utf-8').write(new)
    assert open(P, encoding='utf-8').read() == new, 'read-back'
    print('backup', bak)
    print('written at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
else:
    print('DRY RUN - pass --write to apply')
