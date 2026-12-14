#!/usr/bin/python3
"""edit_state_fw44.py <created|deleted|sync> [--verified <UTC time>] [--pushed <HH:MM>Z] [--write]

The heartbeat succession fleet-watch-43 -> fleet-watch-44 in RECOVERY-STATE.md. Dry run by default; --write applies (backup in /tmp).
Anchors asserted unique.
  created : item 8 gets the fleet-watch-44 entry at its head (the 43 entry is kept verbatim as the predecessor, its deletion marked PENDING),
            item 10's operator-word bullet names the new schedule, section 5's heartbeat sentence names it (deletion PENDING).
            Needs --verified (the time tools/verify_hb.py printed). The Part B time is read from the heading of the entry in
            record/FLEET.md; the ledger number from record/ledger-fleet.jsonl.
  deleted : the two PENDING marks are replaced by the real deletion time read from recovery-src/hb43-deleted.json
            {"deleted_utc": ..., "gone_utc": ..., "reply": "deleted"} written by the pass right after `paseo heartbeat delete 8340e3d8`.
  sync    : item 0 gets the SYNC bullet of the record refresh that carries the succession (needs --pushed; the tip is read from sync-main and
            must equal the pushed remote branch).
The creation facts are read from the schedule file of the successor (the ONE active schedule named "fleet-watch-44 ...") and re-asserted
(id, active, cadence, maxRuns, createdAt, expiresAt = createdAt + 6 h, target agent, the stored prompt equal to the prompt file).
"""
import calendar
import glob
import hashlib
import json
import os
import subprocess
import sys
import time

P = 'RECOVERY-STATE.md'
D = '/Users/jdumay/skippy-fleet-hillclimb'
PREV = '8340e3d8'
AGENT = '7e5e6443-9613-475f-9c82-2a5b40706a9f'
PF = D + '/recovery-src/heartbeat-fleet-watch-44-prompt.txt'
args = sys.argv[1:]
flagvals = {args[k + 1] for k, a in enumerate(args) if a in ('--verified', '--pushed') and k + 1 < len(args)}   # option values are not positionals
mode = [a for a in args if not a.startswith('--') and a not in flagvals]
assert len(mode) == 1 and mode[0] in ('created', 'deleted', 'sync'), __doc__
mode = mode[0]


def opt(name):
    assert name in args, 'missing ' + name
    return args[args.index(name) + 1]


ep = lambda x: calendar.timegm(time.strptime(x[:19], '%Y-%m-%dT%H:%M:%S'))   # noqa: E731
text = open(P, encoding='utf-8').read()

# the successor: the ONE active schedule named fleet-watch-44 (...)
cands = []
for p in glob.glob(os.path.expanduser('~/.paseo/schedules/*.json')):
    try:
        s = json.load(open(p))
    except Exception:
        continue
    if (s.get('name') or '').startswith('fleet-watch-44 (') and s.get('status') == 'active':
        cands.append(s)
assert len(cands) == 1, ('expected ONE active fleet-watch-44 schedule', len(cands))
sch = cands[0]
NID = sch['id']
assert NID != PREV and len(NID) == 8 and sch.get('maxRuns') == 14
assert sch['cadence']['expression'] == '*/15 * * * *' and sch['cadence']['timezone'] == 'UTC'
assert sch['target'] == {'type': 'agent', 'agentId': AGENT}
CREATED = sch['createdAt'][:19] + 'Z'
EXPIRES = sch['expiresAt'][:19] + 'Z'
assert CREATED.startswith('2026-12-14T03:') and ep(EXPIRES) - ep(CREATED) == 6 * 3600, (CREATED, EXPIRES)
NEXT = sch['nextRunAt'][11:16] + 'Z'
prompt = open(PF, encoding='utf-8').read()
assert prompt.endswith('\n') and (sch.get('prompt') or '') == prompt[:-1], 'the stored prompt differs from the file'
NCH, SHA = len(prompt), hashlib.sha256(prompt.encode()).hexdigest()

PEND8 = ('is DELETED as the last step of this pass (DELETION PENDING at this write; the real time follows in the closing edit), after the '
         'verification, with 8 of its 14 runs used.')
PEND5 = ' - DELETION PENDING at this write)'

if mode == 'created':
    VER = opt('--verified')
    assert VER.startswith('2026-12-14T03:') and VER >= CREATED and len(VER) == 20, VER
    assert NID not in text, 'fleet-watch-44 is already in the state file'
    H = '#### Heartbeat succession: fleet-watch-44 `%s` replaces fleet-watch-43 `8340e3d8` (written ' % NID
    fl = open(D + '/record/FLEET.md', encoding='utf-8').read()
    assert fl.count(H) == 1, 'the Part B entry of the succession must be recorded first'
    PARTB = fl[fl.index(H) + len(H):].split(')')[0]
    assert PARTB.startswith('2026-12-14T03:') and len(PARTB) == 20, PARTB
    led = [json.loads(l) for l in open(D + '/record/ledger-fleet.jsonl').read().split('\n') if l.strip()]
    idx = [i + 1 for i, l in enumerate(led) if l['id'] == 'fleet-watch' and l['device'] == NID and l['status'] == 'HEARTBEAT_CREATED']
    assert len(idx) == 1 and idx[0] == 222, ('the HEARTBEAT_CREATED ledger line of the successor', idx)
    # (1) item 8: the new entry at the head; the 43 entry follows verbatim as the predecessor
    OLD8 = '8. Heartbeat: `8340e3d8` fleet-watch-43 ACTIVE (created 2026-12-14T01:16:34Z through the paseo CLI,'
    NEW8 = ('8. Heartbeat: `%s` fleet-watch-44 ACTIVE (created %s through the paseo CLI, `paseo heartbeat create --cron "*/15 * * * *"\n'
            '   --timezone UTC --name "<name>" --max-runs 14 --expires-in 6h --json "$(cat <file>)"`, the prompt READ from the file, nothing typed;\n'
            '   verified %s; cron */15 UTC; maxRuns 14; runs 0; first fire %s; expiring %s = 6.000 h after creation;\n'
            '   target agent %s). It is the SUCCESSOR of `8340e3d8` fleet-watch-43, created at the predecessor\'s\n'
            '   8th run of 14 (the registered threshold: at 8 at the latest by the 10th) by the 03:15Z pass, while round 34 c6 `job_bqqv0nm5gjvdptf`\n'
            '   sits in the lab\'s queue (submitted 2026-12-13T23:21:02Z; 234 minutes at the 03:15Z read, priority 50 behind a priority-55 job of\n'
            '   another workstream that holds the node); it is KEPT\n'
            '   while the climb is active on the operator\'s words of 2026-12-13T21:45Z and 23:48Z (the loop: submit, watch with the heartbeat,\n'
            '   analyse on return, continue climbing) and is deleted only at the climb\'s stop condition or on "stop" - the real deletion time is\n'
            '   then recorded here. Its successor is named fleet-watch-45 (a NEW prompt file in recovery-src/ first, summary up to date; the maker\n'
            '   pattern is `tools/mk_hb44.py`: asserted replacements on the verified predecessor file - it REFUSES once c6 has ended, because the\n'
            '   successor summary is then written from the close-out, as `tools/mk_hb43.py` was). Its prompt is a NEW file -\n'
            '   `recovery-src/heartbeat-fleet-watch-44-prompt.txt`, %d chars, sha256 %s... - built by `tools/mk_hb44.py` from the\n'
            '   verified 43 file by three asserted replacements (the summary\'s read time and its status fact of the c6 job, read from the complete\n'
            '   lab view - the node\'s holder, the higher-priority queue and the same-priority queue split into newer and older jobs; step (5)\n'
            '   fleet-watch-44 and successor fleet-watch-45). It DEFERS TO THIS STATE FILE. `tools/verify_hb.py %s <file> 7e5e6443-... 8340e3d8`\n'
            '   printed VERIFIED (id, active, cadence */15 UTC, maxRuns 14, runs 0, target agent, the 6.000 h expiry, next fire %s, the stored\n'
            '   prompt equal to the file minus its trailing newline - ONE non-equal opcode; the predecessor at 8 runs). Records: Part B %s, ledger\n'
            '   222. THE PREDECESSOR `8340e3d8` fleet-watch-43 %%s ENTRY OF THE PREDECESSOR, kept verbatim: `8340e3d8` fleet-watch-43 (created\n'
            '   2026-12-14T01:16:34Z through the paseo CLI,') % (NID, CREATED, VER, NEXT, EXPIRES, AGENT, NCH, SHA, NID, NEXT, PARTB)
    NEW8 = NEW8 % PEND8
    # (2) item 10: the operator-word bullet's heartbeat name
    OLD10 = ('`8340e3d8` fleet-watch-43 (since 2026-12-14T01:16:34Z; its predecessor `4b48c602` fleet-watch-42 is deleted in the same pass), active\n'
             '      and KEPT while the climb is active (item 8);')
    NEW10 = ('`%s` fleet-watch-44 (since %s; its predecessor `8340e3d8` fleet-watch-43 is deleted in the same pass), active\n'
             '      and KEPT while the climb is active (item 8);') % (NID, CREATED)
    # (3) section 5: the heartbeat sentence of the jobs line (from its start marker to the end of its successor clause)
    A5 = ('HEARTBEAT `8340e3d8` fleet-watch-43 ACTIVE (created 2026-12-14T01:16:34Z, verified 01:16:50Z, cron */15 UTC, maxRuns 14, runs 0, first')
    B5 = 'its successor is named fleet-watch-44 (item 8 holds the entry and the words).'
    NEW5 = ('HEARTBEAT `%s` fleet-watch-44 ACTIVE (created %s, verified %s, cron */15 UTC, maxRuns 14, runs 0, first\n'
            'fire %s, expiring %s; the SUCCESSOR of `8340e3d8` fleet-watch-43, created at its 8th run of 14 and deleted in the\n'
            'same 03:15Z pass once the successor was verified and its creation recorded%s - created on the operator\'s words "can you setup the\n'
            'hillclimb again, stop asking me." (21:45Z) and "when you schedule a jy job, you monitor with a heartbeat. when the job returns, you\n'
            'analyse and continue climbing." (23:48Z) and KEPT while the climb is active (the c6 job `job_bqqv0nm5gjvdptf` is queued), which\n'
            'supersedes the in-flight-only rule for this climb; its successor is named fleet-watch-45 (item 8 holds the entry and the words).'
            ) % (NID, CREATED, VER[11:16] + 'Z', NEXT, EXPIRES, PEND5)
    for name, old in (('item 8 head', OLD8), ('item 10 name', OLD10), ('section 5 start', A5), ('section 5 end', B5)):
        assert text.count(old) == 1, '%s anchor count %d' % (name, text.count(old))
    i, j = text.index(A5), text.index(B5) + len(B5)
    assert i < j and text.count(text[i:j]) == 1
    new = text[:i] + NEW5 + text[j:]
    new = new.replace(OLD8, NEW8, 1).replace(OLD10, NEW10, 1)
    assert new.count('DELETION PENDING') == 2 and new.count(NID) == 4 and '8. Heartbeat: `8340e3d8`' not in new, (
        new.count('DELETION PENDING'), new.count(NID))
    assert '%' not in NEW8 and '%' not in NEW5 and '%' not in NEW10
elif mode == 'deleted':
    rec = json.load(open(D + '/recovery-src/hb43-deleted.json'))
    assert rec['reply'].strip().lower() == 'deleted' and not os.path.exists(os.path.expanduser('~/.paseo/schedules/%s.json' % PREV))
    DL, G = rec['deleted_utc'], rec['gone_utc']
    assert DL.startswith('2026-12-14T03:') and G.startswith('2026-12-14T03:') and DL <= G and len(DL) == 20 and len(G) == 20
    assert text.count(PEND8) == 1 and text.count(PEND5) == 1, (text.count(PEND8), text.count(PEND5))
    REAL8 = ('was DELETED at %s with `paseo heartbeat delete 8340e3d8` (returned `deleted`), and `~/.paseo/schedules/8340e3d8.json` was\n'
             '   confirmed GONE at %s - in the same 03:15Z pass, after the verification and the creation records, with 8 of its 14 runs used (the\n'
             '   passes of 01:30Z-03:00Z were status-only while c6 sat in the queue). ') % (DL, G)
    new = text.replace(PEND8, REAL8, 1).replace(PEND5, '', 1)
    assert 'DELETION PENDING' not in new and NID in new and len(open(P, encoding='utf-8').read()) == len(text)
else:
    PUSHED = opt('--pushed')
    assert len(PUSHED) == 6 and PUSHED.endswith('Z') and PUSHED[:2].isdigit() and PUSHED[2] == ':', PUSHED
    rec = json.load(open(D + '/recovery-src/hb43-deleted.json'))
    DL = rec['deleted_utc']
    assert rec['reply'].strip().lower() == 'deleted' and DL.startswith('2026-12-14T03:')
    assert 'DELETION PENDING' not in text, 'the deletion must be recorded first'
    assert NID in text and '8. Heartbeat: `%s`' % NID in text
    H = '#### Heartbeat succession: fleet-watch-44 `%s` replaces fleet-watch-43 `8340e3d8` (written ' % NID
    fl = open(D + '/record/FLEET.md', encoding='utf-8').read()
    assert fl.count(H) == 1
    PARTB = fl[fl.index(H) + len(H):].split(')')[0]
    git = lambda *a: subprocess.run(['git', '-C', D + '/sync-main'] + list(a), capture_output=True, text=True).stdout.strip()   # noqa: E731
    TIP = git('rev-parse', '--short=8', 'HEAD')
    REMOTE = git('rev-parse', 'origin/inkling2-fleet-sync')
    assert len(TIP) == 8 and TIP != 'bb9fcca9' and REMOTE.startswith(TIP), ('the refresh must be committed AND pushed first', TIP, REMOTE)
    VER = text[text.index('8. Heartbeat: `%s`' % NID):].split('verified ', 1)[1][:20]
    assert VER.startswith('2026-12-14T03:')
    OLD = ("   - SYNC (pushed; tip `bb9fcca9` at 01:19Z Dec 14 - HEARTBEAT SUCCESSION: fleet-watch-43 `8340e3d8` created 2026-12-14T01:16:34Z at the 8th run of")
    NEW = ("   - SYNC (pushed; tip `%s` at %s Dec 14 - HEARTBEAT SUCCESSION: fleet-watch-44 `%s` created %s at the 8th run of\n"
           "     fleet-watch-43 `8340e3d8` and VERIFIED %s (cron */15 UTC, maxRuns 14, runs 0, first fire %s, expiring %s;\n"
           "     prompt `recovery-src/heartbeat-fleet-watch-44-prompt.txt`, %d chars, sha256 %s...; built by `tools/mk_hb44.py`); the predecessor\n"
           "     was DELETED %s in the same pass, after the verification and the creation records. Carried: state items 5, 8 and 10 with the\n"
           "     creation and the deletion, Part B %s, ledger 222, the status-only pass lines of 01:30Z-03:00Z and the two new tools (mk_hb44.py,\n"
           "     edit_state_fw44.py); this bullet and ledger 223 are carried by the next refresh. BRANCH CHECKS PASSED. PREVIOUS BULLET, kept:\n"
           ) % (TIP, PUSHED, NID, CREATED, VER, NEXT, EXPIRES, NCH, SHA, DL, PARTB)
    assert text.count(OLD) == 1, 'anchor count %d' % text.count(OLD)
    assert text.count('tip `%s`' % TIP) == 0, 'already recorded'
    new = text.replace(OLD, NEW + OLD, 1)
    assert new.count('tip `%s`' % TIP) == 1 and '%' not in NEW

print(mode, '| successor', NID, '| created', CREATED, '| expires', EXPIRES, '| next', NEXT, '| prompt chars', NCH, '| lines',
      text.count('\n'), '->', new.count('\n'))
if '--write' in sys.argv:
    bak = '/tmp/RECOVERY-STATE.md.bak-fw44-%s-%d' % (mode, int(time.time()))
    open(bak, 'w', encoding='utf-8').write(text)
    open(P, 'w', encoding='utf-8').write(new)
    assert open(P, encoding='utf-8').read() == new, 'read-back'
    print('backup', bak)
    print('written at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
else:
    print('DRY RUN - pass --write to apply')
