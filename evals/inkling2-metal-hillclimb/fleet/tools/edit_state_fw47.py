#!/usr/bin/python3
"""edit_state_fw47.py <created|deleted|sync> [--verified <UTC time>] [--pushed <HH:MM>Z] [--write]

The heartbeat succession fleet-watch-46 -> fleet-watch-47 in RECOVERY-STATE.md (a copy of tools/edit_state_fw46.py, adapted).
Dry run by default; --write applies (backup in /tmp). Anchors asserted unique.
  created : item 8 gets the fleet-watch-47 entry at its head (the 46 entry is kept verbatim as the predecessor, its deletion marked PENDING),
            item 10's operator-word bullet names the new schedule, section 5's heartbeat sentence names it (deletion PENDING).
            Needs --verified (the time tools/verify_hb.py printed). The Part B time is read from the heading of the entry in
            record/FLEET.md; the ledger number from record/ledger-fleet.jsonl. The c7 job's status phrase is read from `jy job` (status only).
  deleted : the two PENDING marks are replaced by the real deletion time read from recovery-src/hb46-deleted.json
            {"deleted_utc": ..., "gone_utc": ..., "reply": "deleted", "runs_used": 8, "successor": ...} written by the pass right after
            `paseo heartbeat delete d340fb41`.
  sync    : item 0 gets the SYNC bullet of the record refresh that carries the succession (needs --pushed; the tip is read from sync-main and
            must equal the pushed remote branch).
The creation facts are read from the schedule file of the successor (the ONE active schedule named "fleet-watch-47 ...") and re-asserted
(id, active, cadence, maxRuns, createdAt, expiresAt = createdAt + 6 h, target agent, the stored prompt equal to the prompt file).
"""
import calendar
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import time

P = 'RECOVERY-STATE.md'
D = '/Users/jdumay/skippy-fleet-hillclimb'
PREV = 'd340fb41'
AGENT = '7e5e6443-9613-475f-9c82-2a5b40706a9f'
PF = D + '/recovery-src/heartbeat-fleet-watch-47-prompt.txt'
RES = D + '/record/results/m3uns-c6-m3ultra-1f27d40bb9c0.json'
PASS = '10:45Z'          # the fire of the pass that executes this succession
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

# the successor: the ONE active schedule named fleet-watch-47 (...)
cands = []
for p in glob.glob(os.path.expanduser('~/.paseo/schedules/*.json')):
    try:
        s = json.load(open(p))
    except Exception:
        continue
    if (s.get('name') or '').startswith('fleet-watch-47 (') and s.get('status') == 'active':
        cands.append(s)
assert len(cands) == 1, ('expected ONE active fleet-watch-47 schedule', len(cands))
sch = cands[0]
NID = sch['id']
assert NID != PREV and re.fullmatch(r'[0-9a-f]{8}', NID) and sch.get('maxRuns') == 14
assert sch['cadence']['expression'] == '*/15 * * * *' and sch['cadence']['timezone'] == 'UTC'
assert sch['target'] == {'type': 'agent', 'agentId': AGENT}
CREATED = sch['createdAt'][:19] + 'Z'
EXPIRES = sch['expiresAt'][:19] + 'Z'
assert re.match(r'2026-12-14T(10|11):', CREATED) and ep(EXPIRES) - ep(CREATED) == 6 * 3600, (CREATED, EXPIRES)
NEXT = sch['nextRunAt'][11:16] + 'Z'
prompt = open(PF, encoding='utf-8').read()
assert prompt.endswith('\n') and (sch.get('prompt') or '') == prompt[:-1], 'the stored prompt differs from the file'
NCH, SHA = len(prompt), hashlib.sha256(prompt.encode()).hexdigest()
SHORT = len(open(D + '/recovery-src/heartbeat-fleet-watch-46-prompt.txt', encoding='utf-8').read()) - NCH
assert SHORT in (0, 2), SHORT          # the same length, or 2 chars shorter when the c7 job is RUNNING at the read
r6 = json.load(open(RES))
assert r6['decision'] == 'KEPT' and r6['valid'] is True and r6['job'] == 'job_bqqv0nm5gjvdptf'
GAIN, STAND = '%.3f' % r6['gain_d0']['mean_pct'], '%.3f' % r6['means']['c6_d0']
assert (GAIN, STAND) == ('4.972', '42.253'), (GAIN, STAND)
LENPH = 'the same length as its predecessor' if SHORT == 0 else '%d chars shorter than its predecessor' % SHORT

PEND8 = ('is DELETED as the last step of this pass (DELETION PENDING at this write; the real time follows in the closing edit), after the '
         'verification, with 8 of its 14 runs used.')
PEND5 = ' - DELETION PENDING at this write)'


def partb_time():
    H = '#### Heartbeat succession: fleet-watch-47 `%s` replaces fleet-watch-46 `d340fb41` (written ' % NID
    fl = open(D + '/record/FLEET.md', encoding='utf-8').read()
    assert fl.count(H) == 1, 'the Part B entry of the succession must be recorded first'
    t = fl[fl.index(H) + len(H):].split(')')[0]
    assert re.match(r'2026-12-14T(10|11):', t) and len(t) == 20, t
    return t


def ledger_no(status, device):
    led = [json.loads(l) for l in open(D + '/record/ledger-fleet.jsonl').read().split('\n') if l.strip()]
    if status == 'SYNC_BRANCH_PUSHED':
        return [i + 1 for i, l in enumerate(led) if l['id'] == 'fleet-sync' and l['status'] == status]
    idx = [i + 1 for i, l in enumerate(led) if l['id'] == 'fleet-watch' and l['device'] == device and l['status'] == status]
    return idx


def job_phrase():
    """the c7 job's status as a phrase (status only: never a spec's environment)."""
    q = subprocess.run(['/usr/bin/env', 'PATH=/opt/homebrew/bin:/usr/local/bin:/Users/jdumay/.local/bin:$PATH', 'jy', 'job', 'job_tg9yhm7n38v4nr2'],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert q.returncode == 0, 'jy job failed'
    st = json.loads(q.stdout.decode()).get('status')
    assert st in ('queued', 'running'), ('the c7 job is no longer in flight', st)
    return 'is ' + st


if mode == 'created':
    VER = opt('--verified')
    assert re.match(r'2026-12-14T(10|11):', VER) and VER >= CREATED and len(VER) == 20, VER
    assert NID not in text, 'fleet-watch-47 is already in the state file'
    PARTB = partb_time()
    idx = ledger_no('HEARTBEAT_CREATED', NID)
    assert len(idx) == 1 and idx[0] == 233, ('the HEARTBEAT_CREATED ledger line of the successor', idx)
    JS = job_phrase()
    # (1) item 8: the new entry at the head; the 46 entry follows verbatim as the predecessor
    OLD8 = '8. Heartbeat: `d340fb41` fleet-watch-46 ACTIVE (created 2026-12-14T08:49:38Z through the paseo CLI,'
    NEW8 = ('8. Heartbeat: `%s` fleet-watch-47 ACTIVE (created %s through the paseo CLI, `paseo heartbeat create --cron "*/15 * * * *"\n'
            '   --timezone UTC --name "<name>" --max-runs 14 --expires-in 6h --json "$(cat <file>)"`, the prompt READ from the file, nothing typed;\n'
            '   verified %s; cron */15 UTC; maxRuns 14; runs 0; first fire %s; expiring %s = 6.000 h after creation;\n'
            '   target agent %s). It is the SUCCESSOR of `d340fb41` fleet-watch-46, created at the predecessor\'s\n'
            '   8th run of 14 (the registered threshold: at 8 at the latest by the 10th) by the %s pass, with ONE job IN FLIGHT: round 34 c7\n'
            '   `job_tg9yhm7n38v4nr2` (submitted ONCE 2026-12-14T08:20:25Z, %s at this write), round 34 c6 KEPT (+%s pct at depth 0; the\n'
            '   standing number %s tok/s) with its close-out DONE and the kept patch committed as `bf87613f` on the climb branch; it is KEPT\n'
            '   while the climb is active on the operator\'s words of 2026-12-13T21:45Z and 23:48Z (the loop: submit, watch with the heartbeat,\n'
            '   analyse on return, continue climbing) and is deleted only at the climb\'s stop condition or on "stop" - the real deletion time is\n'
            '   then recorded here. Its successor is named fleet-watch-48 (a NEW prompt file in recovery-src/ first, summary up to date; while c7\n'
            '   is in flight `tools/mk_hb47.py` is the maker - two asserted line replacements on the verified predecessor file, the summary\'s\n'
            '   head and step (5)\'s schedule sentence; once c7 has ENDED the summary must be rebuilt from the c7 result file after the\n'
            '   close-out, so that maker REFUSES). Its prompt is a NEW file - `recovery-src/heartbeat-fleet-watch-47-prompt.txt`, %d chars,\n'
            '   sha256 %s... - built by `tools/mk_hb47.py` from the verified 46 file (every other line asserted unchanged: the summary - c7 IN\n'
            '   FLIGHT with its job, its proof rule, its gate counts and the dormancy caveat; c6 KEPT, the standing number; step (2) one job in\n'
            '   flight - status only; step (3) the c7 reading tool, its result file and the commit on top of `bf87613f`; step (4) the next round\n'
            '   only after c7\'s close-out); %s - the prompt-length flag (8) is not acted on). It DEFERS TO THIS STATE FILE.\n'
            '   `tools/verify_hb.py %s <file> 7e5e6443-... d340fb41`\n'
            '   printed VERIFIED (id, active, cadence */15 UTC, maxRuns 14, runs 0, target agent, the 6.000 h expiry, next fire %s, the stored\n'
            '   prompt equal to the file minus its trailing newline - ONE non-equal opcode; the predecessor at 8 runs). Records: Part B %s, ledger\n'
            '   233. THE PREDECESSOR `d340fb41` fleet-watch-46 %%s ENTRY OF THE PREDECESSOR, kept verbatim: `d340fb41` fleet-watch-46 (created\n'
            '   2026-12-14T08:49:38Z through the paseo CLI,') % (NID, CREATED, VER, NEXT, EXPIRES, AGENT, PASS, JS, GAIN, STAND, NCH, SHA, LENPH,
                                                                NID, NEXT, PARTB)
    NEW8 = NEW8 % PEND8
    # (2) item 10: the operator-word bullet's heartbeat name
    OLD10 = ('`d340fb41` fleet-watch-46 (since 2026-12-14T08:49:38Z; its predecessor `4af90e00` fleet-watch-45 is deleted in the same pass), active\n'
             '      and KEPT while the climb is active (item 8);')
    NEW10 = ('`%s` fleet-watch-47 (since %s; its predecessor `d340fb41` fleet-watch-46 is deleted in the same pass), active\n'
             '      and KEPT while the climb is active (item 8);') % (NID, CREATED)
    # (3) section 5: the heartbeat sentence of the jobs line (from its start marker to the end of its successor clause)
    A5 = 'HEARTBEAT `d340fb41` fleet-watch-46 ACTIVE (created 2026-12-14T08:49:38Z, verified 08:49:48Z, cron */15 UTC, maxRuns 14,'
    B5 = 'its successor is named fleet-watch-47 (item 8 holds the\nentry and the words).'
    NEW5 = ('HEARTBEAT `%s` fleet-watch-47 ACTIVE (created %s, verified %s, cron */15 UTC, maxRuns 14, runs 0, first\n'
            'fire %s, expiring %s; the SUCCESSOR of `d340fb41` fleet-watch-46, created at its 8th run of 14 and deleted in the\n'
            'same %s pass once the successor was verified and its creation recorded%s - created on the operator\'s words "can you setup the\n'
            'hillclimb again, stop asking me." (21:45Z) and "when you schedule a jy job, you monitor with a heartbeat. when the job returns, you\n'
            'analyse and continue climbing." (23:48Z) and KEPT while the climb is active (round 34 c6 is KEPT and its close-out is done; the c7 job\n'
            '`job_tg9yhm7n38v4nr2` %s), which supersedes the in-flight-only rule for this climb; its successor is named fleet-watch-48 (item 8 holds the\n'
            'entry and the words).') % (NID, CREATED, VER[11:19] + 'Z', NEXT, EXPIRES, PASS, PEND5, JS)
    for name, old in (('item 8 head', OLD8), ('item 10 name', OLD10), ('section 5 start', A5), ('section 5 end', B5)):
        assert text.count(old) == 1, '%s anchor count %d' % (name, text.count(old))
    i, j = text.index(A5), text.index(B5) + len(B5)
    assert i < j and text.count(text[i:j]) == 1 and '4af90e00' in text[i:j] and text[i:j].count('HEARTBEAT `') == 1
    new = text[:i] + NEW5 + text[j:]
    new = new.replace(OLD8, NEW8, 1).replace(OLD10, NEW10, 1)
    assert new.count('DELETION PENDING') == 2 and new.count(NID) == 4 and '8. Heartbeat: `d340fb41`' not in new, (
        new.count('DELETION PENDING'), new.count(NID))
    assert '%' not in NEW8 and '%' not in NEW5 and '%' not in NEW10
elif mode == 'deleted':
    rec = json.load(open(D + '/recovery-src/hb46-deleted.json'))
    assert rec['reply'].strip().lower() == 'deleted' and not os.path.exists(os.path.expanduser('~/.paseo/schedules/%s.json' % PREV))
    assert rec['successor'] == NID
    DL, G = rec['deleted_utc'], rec['gone_utc']
    assert re.match(r'2026-12-14T(10|11):', DL) and re.match(r'2026-12-14T(10|11):', G) and DL <= G and len(DL) == 20 and len(G) == 20
    RU = rec['runs_used']
    assert isinstance(RU, int) and 8 <= RU <= 10, RU
    assert text.count(PEND8) == 1 and text.count(PEND5) == 1, (text.count(PEND8), text.count(PEND5))
    REAL8 = ('was DELETED at %s with `paseo heartbeat delete d340fb41` (returned `deleted`), and `~/.paseo/schedules/d340fb41.json` was\n'
             '   confirmed GONE at %s - in the same %s pass, after the verification and the creation records, with %d of its 14 runs used (its runs\n'
             '   before this one kept c7 under watch - status only - and narrowed the dormancy caveat; %s is the pass of this succession). ') % (DL, G, PASS, RU, PASS)
    new = text.replace(PEND8, REAL8, 1).replace(PEND5, '', 1)
    assert 'DELETION PENDING' not in new and NID in new and len(open(P, encoding='utf-8').read()) == len(text)
else:
    PUSHED = opt('--pushed')
    assert len(PUSHED) == 6 and PUSHED.endswith('Z') and PUSHED[:2].isdigit() and PUSHED[2] == ':', PUSHED
    rec = json.load(open(D + '/recovery-src/hb46-deleted.json'))
    DL = rec['deleted_utc']
    assert rec['reply'].strip().lower() == 'deleted' and re.match(r'2026-12-14T(10|11):', DL)
    assert 'DELETION PENDING' not in text, 'the deletion must be recorded first'
    assert NID in text and '8. Heartbeat: `%s`' % NID in text
    PARTB = partb_time()
    git = lambda *a: subprocess.run(['git', '-C', D + '/sync-main'] + list(a), capture_output=True, text=True).stdout.strip()   # noqa: E731
    TIP = git('rev-parse', '--short=8', 'HEAD')
    REMOTE = git('rev-parse', 'origin/inkling2-fleet-sync')
    assert len(TIP) == 8 and TIP != 'c541864f' and REMOTE.startswith(TIP), ('the refresh must be committed AND pushed first', TIP, REMOTE)
    led = [json.loads(l) for l in open(D + '/record/ledger-fleet.jsonl') if l.strip()]
    no = [i + 1 for i, l in enumerate(led) if l['id'] == 'fleet-sync' and l['status'] == 'SYNC_BRANCH_PUSHED' and TIP in l['context']]
    assert len(no) == 1 and no[0] == 234 and TIP in led[no[0] - 1]['context'], (no, [l['status'] for l in led[-3:]])
    VER = text[text.index('8. Heartbeat: `%s`' % NID):].split('verified ', 1)[1][:20]
    assert re.match(r'2026-12-14T(10|11):', VER)
    OLD = "   - SYNC (pushed; tip `c541864f` at 08:55Z Dec 14 - HEARTBEAT SUCCESSION: fleet-watch-46 `d340fb41` created 2026-12-14T08:49:38Z at the 8th run of"
    NEW = ("   - SYNC (pushed; tip `%s` at %s Dec 14 - HEARTBEAT SUCCESSION: fleet-watch-47 `%s` created %s at the 8th run of\n"
           "     fleet-watch-46 `d340fb41` and VERIFIED %s (cron */15 UTC, maxRuns 14, runs 0, first fire %s, expiring %s;\n"
           "     prompt `recovery-src/heartbeat-fleet-watch-47-prompt.txt`, %d chars, sha256 %s...; built by `tools/mk_hb47.py`); the predecessor\n"
           "     was DELETED %s in the same pass, after the verification and the creation records. Carried: state items 5, 8 and 10 with the\n"
           "     creation and the deletion, Part B %s, ledger 233, the status-only pass lines written since the previous refresh and the tools\n"
           "     of this succession (mk_hb47.py, edit_state_fw47.py - written one pass early, at 10:30Z); this bullet and ledger 234 are carried\n"
           "     by the next refresh. BRANCH CHECKS PASSED. PREVIOUS BULLET, kept:\n") % (TIP, PUSHED, NID, CREATED, VER, NEXT, EXPIRES, NCH, SHA, DL, PARTB)
    assert text.count(OLD) == 1, 'anchor count %d' % text.count(OLD)
    assert text.count('tip `%s`' % TIP) == 0, 'already recorded'
    new = text.replace(OLD, NEW + OLD, 1)
    assert new.count('tip `%s`' % TIP) == 1 and '%' not in NEW

print(mode, '| successor', NID, '| created', CREATED, '| expires', EXPIRES, '| next', NEXT, '| prompt chars', NCH, '| lines',
      text.count('\n'), '->', new.count('\n'))
if '--write' in sys.argv:
    bak = '/tmp/RECOVERY-STATE.md.bak-fw47-%s-%d' % (mode, int(time.time()))
    open(bak, 'w', encoding='utf-8').write(text)
    open(P, 'w', encoding='utf-8').write(new)
    assert open(P, encoding='utf-8').read() == new, 'read-back'
    print('backup', bak)
    print('written at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
else:
    print('DRY RUN - pass --write to apply')
