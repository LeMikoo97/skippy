#!/usr/bin/python3
"""edit_state_hb.py <created|deleted|sync> --n <new schedule number> [options] [--write]

A heartbeat succession in RECOVERY-STATE.md for this climb (generic: the predecessor is read from item 8's head). Dry run by default.
  created : needs --verified <UTC time> --pass <HH:MMZ> --runs <the predecessor's run count> --reason "<why now>" --inflight "<the jobs in flight>".
            Item 8 gets the new entry at its head (the predecessor's entry kept verbatim, its deletion marked PENDING), item 10's
            operator-word bullet and section 5's jobs line name the new schedule (deletion PENDING). The Part B time and the ledger
            number are read from the record; the jobs' statuses from `jy job` (status only); the job counts from fleet-jobs-all.json.
  deleted : the two PENDING marks are replaced by the real times read from recovery-src/hb<predecessor number>-deleted.json.
  sync    : item 0 gets the SYNC bullet of the record refresh that carries the succession (needs --pushed <HH:MMZ> --carried "<text>"; the
            tip is read from sync-main and must be in the SYNC ledger line).
--sim <dir> simulates on <dir>/RECOVERY-STATE.md with <dir>/schedules/ and <dir>/prompt.txt (no ledger, no Part B, no git: pass --partb,
--rec, --tip instead). All insertions are applied from the BACK of the file.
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

D = '/Users/jdumay/skippy-fleet-hillclimb'
AGENT = '7e5e6443-9613-475f-9c82-2a5b40706a9f'
OPTS = ('--n', '--verified', '--pushed', '--pass', '--runs', '--reason', '--inflight', '--carried', '--sim', '--state', '--partb', '--rec', '--tip')
argv = sys.argv[1:]
WRITE = '--write' in argv
argv = [a for a in argv if a != '--write']
opts, pos = {}, []
k = 0
while k < len(argv):
    if argv[k] in OPTS:
        assert k + 1 < len(argv) and argv[k] not in opts, argv[k]
        opts[argv[k]] = argv[k + 1]
        k += 2
    else:
        pos.append(argv[k])
        k += 1
assert len(pos) == 1 and pos[0] in ('created', 'deleted', 'sync'), __doc__
mode = pos[0]
SIM = opts.get('--sim')
SCHD = (SIM + '/schedules') if SIM else os.path.expanduser('~/.paseo/schedules')
P = opts.get('--state') or (SIM + '/RECOVERY-STATE.md' if SIM else D + '/RECOVERY-STATE.md')
ep = lambda x: calendar.timegm(time.strptime(x[:19], '%Y-%m-%dT%H:%M:%S'))   # noqa: E731
text = open(P, encoding='utf-8').read()

# the current schedule from item 8's head; the predecessor: the current one's (created) or the one its entry names (deleted, sync)
m8 = list(re.finditer(r'^8\. Heartbeat: `([0-9a-f]{8})` fleet-watch-(\d+) ACTIVE \(created (\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ) through the paseo CLI,', text, re.M))
assert len(m8) == 1, len(m8)
CUR, CURN, CURC = m8[0].group(1), int(m8[0].group(2)), m8[0].group(3)
N = int(opts['--n'])
assert opts.get('--pass', '').endswith('Z')
if mode == 'created':
    PREV, PREVN, PREVC = CUR, CURN, CURC
    assert N == PREVN + 1, (N, PREVN)
else:
    seg = text[m8[0].start():]                      # the CURRENT entry of item 8 names its own predecessor first
    mp = re.search(r'It is the SUCCESSOR of `([0-9a-f]{8})` fleet-watch-(\d+)', seg)
    assert mp and CURN == N, (bool(mp), CURN, N)
    PREV, PREVN = mp.group(1), int(mp.group(2))
    PREVC = re.search(r'ENTRY OF THE PREDECESSOR, kept verbatim: `%s` fleet-watch-%d \(created (\S+?) through' % (PREV, PREVN), seg).group(1)
ORD = lambda r: {1: '1st', 2: '2nd', 3: '3rd'}.get(r, '%dth' % r)   # noqa: E731
HEAD8 = m8[0].group(0)
PEND8_HEAD = 'is DELETED as the last step of this pass (DELETION PENDING at this write; the real time follows in the closing edit), after the '
PEND8 = PEND8_HEAD + 'verification, with %s of its 14 runs used.' % opts.get('--runs', '\x00')
PEND5 = ' - DELETION PENDING at this write)'

if mode == 'created':
    cands = []
    for p in glob.glob(SCHD + '/*.json'):
        try:
            s = json.load(open(p))
        except Exception:
            continue
        if (s.get('name') or '').startswith('fleet-watch-%d (' % N) and s.get('status') == 'active':
            cands.append(s)
    assert len(cands) == 1, ('expected ONE active fleet-watch-%d schedule' % N, len(cands))
    sch = cands[0]
    NID = sch['id']
    assert NID != PREV and re.fullmatch(r'[0-9a-f]{8}', NID) and sch.get('maxRuns') == 14
    assert sch['cadence']['expression'] == '*/15 * * * *' and sch['cadence']['timezone'] == 'UTC'
    assert sch['target'] == {'type': 'agent', 'agentId': AGENT}
    CREATED = sch['createdAt'][:19] + 'Z'
    EXPIRES = sch['expiresAt'][:19] + 'Z'
    assert ep(EXPIRES) - ep(CREATED) == 6 * 3600, (CREATED, EXPIRES)
    NEXT = sch['nextRunAt'][11:16] + 'Z'
    prompt = open(SIM + '/prompt.txt' if SIM else D + '/recovery-src/heartbeat-fleet-watch-%d-prompt.txt' % N, encoding='utf-8').read()
    assert prompt.endswith('\n') and (sch.get('prompt') or '') == prompt[:-1], 'the stored prompt differs from the file'
    NCH, SHA = len(prompt), hashlib.sha256(prompt.encode()).hexdigest()
    VER = opts['--verified']
    assert len(VER) == 20 and VER[:16] >= CREATED[:16], VER
    assert NID not in text, 'fleet-watch-%d is already in the state file' % N
    RUNS = int(opts['--runs'])
    assert 1 <= RUNS <= 10
    REASON, INFLIGHT = opts['--reason'], opts['--inflight']
    assert '\n' not in REASON and '\n' not in INFLIGHT and '`' not in REASON
    if SIM:
        PARTB, LNO = opts['--partb'], 'n/a'
    else:
        fl = open(D + '/record/FLEET.md', encoding='utf-8').read()
        H = '#### Heartbeat succession: fleet-watch-%d `%s` replaces fleet-watch-%d `%s` (written ' % (N, NID, PREVN, PREV)
        assert fl.count(H) == 1, 'the Part B entry of the succession must be recorded first'
        PARTB = fl[fl.index(H) + len(H):].split(')')[0]
        led = [json.loads(l) for l in open(D + '/record/ledger-fleet.jsonl') if l.strip()]
        idx = [i + 1 for i, l in enumerate(led) if l['id'] == 'fleet-watch' and l['device'] == NID and l['status'] == 'HEARTBEAT_CREATED']
        assert len(idx) == 1 and idx[0] == len(led), ('the HEARTBEAT_CREATED ledger line of the successor', idx, len(led))
        LNO = str(idx[0])
    m10 = list(re.finditer(r'`([0-9a-f]{8})` fleet-watch-(\d+) \(since (\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ); its predecessor `([0-9a-f]{8})` fleet-watch-(\d+) '
                          r'is deleted in the same pass\), active\n      and KEPT while the climb is active \(item 8\);', text))
    assert len(m10) == 1, len(m10)
    assert (m10[0].group(1), int(m10[0].group(2)), m10[0].group(3)) == (PREV, PREVN, PREVC), m10[0].groups()
    NEW10 = ('`%s` fleet-watch-%d (since %s; its predecessor `%s` fleet-watch-%d is deleted in the same pass), active\n'
             '      and KEPT while the climb is active (item 8);') % (NID, N, CREATED, PREV, PREVN)
    A5 = 'HEARTBEAT `%s` fleet-watch-%d ACTIVE (created %s,' % (PREV, PREVN, PREVC)
    B5 = 'its successor is named fleet-watch-%d (item 8 holds the\nentry and the words).' % N
    assert text.count(A5) == 1 and text.count(B5) == 1
    i, j = text.index(A5), text.index(B5) + len(B5)
    ls = text.rfind('\n', 0, i) + 1
    line = text[ls:j]
    assert line.startswith('- ') and ' jobs, ' in line and line.count('HEARTBEAT `') == 1 and PREVN >= 2, line[:60]
    if SIM:
        cnt = (89, 85, 0, 2, 1, 1)
    else:
        rows = json.load(open(D + '/fleet-jobs-all.json'))
        rows = rows if isinstance(rows, list) else rows.get('jobs', [])
        st = [r.get('status') for r in rows]
        cnt = (len(rows), st.count('succeeded'), st.count('failed'), st.count('running'), st.count('queued'), st.count('cancelled'))
    NEW5 = ('- %d jobs, %d succeeded, %d failed, %d running, %d queued, %d cancelled - IN FLIGHT: %s. HEARTBEAT `%s` fleet-watch-%d ACTIVE (created %s,\n'
            'verified %s, cron */15 UTC, maxRuns 14, runs 0, first fire %s, expiring %s; the SUCCESSOR of `%s` fleet-watch-%d, created at its %s run of 14 and\n'
            'deleted in the same %s pass once the successor was verified and its creation recorded%s - created on the operator\'s words "can you setup the\n'
            'hillclimb again, stop asking me." (21:45Z) and "when you schedule a jy job, you monitor with a heartbeat. when the job returns, you\n'
            'analyse and continue climbing." (23:48Z) and KEPT while the climb is active, which supersedes the in-flight-only rule for this climb;\n'
            '%s') % (cnt + (INFLIGHT, NID, N, CREATED, VER[11:19] + 'Z', NEXT, EXPIRES, PREV, PREVN, ORD(int(opts['--runs'])), opts['--pass'], PEND5, B5))
    NEW8 = ('8. Heartbeat: `%s` fleet-watch-%d ACTIVE (created %s through the paseo CLI, `paseo heartbeat create --cron "*/15 * * * *"\n'
            '   --timezone UTC --name "<name>" --max-runs 14 --expires-in 6h --json "$(cat <file>)"`, the prompt READ from the file, nothing typed;\n'
            '   verified %s; cron */15 UTC; maxRuns 14; runs 0; first fire %s; expiring %s = 6.000 h after creation;\n'
            '   target agent %s). It is the SUCCESSOR of `%s` fleet-watch-%d, created at the predecessor\'s\n'
            '   %s run of 14 by the %s pass: %s. It is KEPT\n'
            '   while the climb is active on the operator\'s words of 2026-12-13T21:45Z and 23:48Z (the loop: submit, watch with the heartbeat,\n'
            '   analyse on return, continue climbing) and is deleted only at the climb\'s stop condition or on "stop" - the real deletion time is\n'
            '   then recorded here. Its successor is named fleet-watch-%d (a NEW prompt file in recovery-src/ first, summary up to date; its maker is\n'
            '   `tools/mk_hb%d.py`, modelled on `tools/mk_hb%d.py`; once a job has ENDED the summary is rebuilt from its result file after the\n'
            '   close-out, so a maker REFUSES). Its prompt is a NEW file - `recovery-src/heartbeat-fleet-watch-%d-prompt.txt`, %d chars,\n'
            '   sha256 %s... - built by `tools/mk_hb%d.py` from the verified %d file; it names the jobs in flight with their re-run ids and DEFERS TO THIS\n'
            '   STATE FILE. `tools/verify_hb.py %s <file> 7e5e6443-... %s`\n'
            '   printed VERIFIED (id, active, cadence */15 UTC, maxRuns 14, runs 0, target agent, the 6.000 h expiry, next fire %s, the stored\n'
            '   prompt equal to the file minus its trailing newline). Records: Part B %s, ledger %s. THE PREDECESSOR `%s` fleet-watch-%d %s\n'
            '   ENTRY OF THE PREDECESSOR, kept verbatim: `%s` fleet-watch-%d (created %s through the paseo CLI,') % (
        NID, N, CREATED, VER, NEXT, EXPIRES, AGENT, PREV, PREVN, ORD(int(opts['--runs'])), opts['--pass'], REASON, N + 1, N + 1, N, N, NCH, SHA, N, PREVN,
        NID, PREV, NEXT, PARTB, LNO, PREV, PREVN, PEND8, PREV, PREVN, PREVC)
    new = text[:m10[0].start()] + NEW10 + text[m10[0].end():]          # item 10 (the latest of the three)
    new = new[:ls] + NEW5 + new[j:]                                      # section 5's jobs line
    new = new.replace(HEAD8, NEW8, 1)                                    # item 8 (string replace: position independent)
    assert ls < m10[0].start()
    assert new.count('DELETION PENDING') == 2 and new.count(NID) == 4 and new.count('8. Heartbeat: `') == 1, (
        new.count('DELETION PENDING'), new.count(NID), new.count('8. Heartbeat: `'))
    assert '%' not in NEW8 and '%' not in NEW5 and '%' not in NEW10
    print('created | successor', NID, 'fleet-watch-%d' % N, '| created', CREATED, '| verified', VER, '| next', NEXT, '| expires', EXPIRES,
          '| prompt chars', NCH, '| Part B', PARTB, '| ledger', LNO, '| jobs', cnt)
elif mode == 'deleted':
    rec = json.load(open(opts['--rec'] if SIM else D + '/recovery-src/hb%d-deleted.json' % PREVN))
    assert rec['reply'].strip().lower() == 'deleted' and not os.path.exists('%s/%s.json' % (SCHD, PREV))
    DL, G = rec['deleted_utc'], rec['gone_utc']
    assert len(DL) == 20 and len(G) == 20 and DL <= G
    RU = rec['runs_used']
    assert isinstance(RU, int) and 1 <= RU <= 10, RU
    NIDX = re.search(r'^8\. Heartbeat: `([0-9a-f]{8})`', text, re.M).group(1)
    if not SIM:
        assert rec['successor'] == NIDX, (rec.get('successor'), NIDX)
    assert text.count(PEND8_HEAD) == 1 and text.count(PEND5) == 1, (text.count(PEND8_HEAD), text.count(PEND5))
    FAILS = rec.get('failed_fires', 0)
    REAL8 = ('was DELETED at %s with `paseo heartbeat delete %s` (returned `deleted`), and `~/.paseo/schedules/%s.json` was\n'
             '   confirmed GONE at %s - in the same %s pass, after the verification and the creation records, with %d of its 14 runs used (%d of them\n'
             '   failed fires of a busy agent). ') % (DL, PREV, PREV, G, opts['--pass'], RU, FAILS)
    k8 = text.index(PEND8_HEAD)
    k8e = k8 + len(PEND8_HEAD) + len('verification, with %s of its 14 runs used.' % RU)
    assert text[k8:k8e].count('runs used.') == 1
    new = text[:k8] + REAL8.rstrip(' ') + ' ' + text[k8e:]
    new = new.replace(PEND5, '', 1)
    assert 'DELETION PENDING' not in new and NIDX in new and new.count('\n') == text.count('\n') + 2, 'line count must grow by two'
    print('deleted | predecessor', PREV, 'fleet-watch-%d' % PREVN, '| deleted', DL, '| gone', G, '| runs used', RU, '| failed fires', FAILS)
else:
    PUSHED = opts['--pushed']
    assert len(PUSHED) == 6 and PUSHED.endswith('Z') and PUSHED[2] == ':'
    rec = json.load(open(opts['--rec'] if SIM else D + '/recovery-src/hb%d-deleted.json' % PREVN))
    DL = rec['deleted_utc']
    assert rec['reply'].strip().lower() == 'deleted' and 'DELETION PENDING' not in text
    NID = re.search(r'^8\. Heartbeat: `([0-9a-f]{8})`', text, re.M).group(1)
    CARRIED = opts['--carried']
    assert '`' not in CARRIED and '%' not in CARRIED and '\n' not in CARRIED
    if SIM:
        TIP, PARTB, LNO = opts['--tip'], opts['--partb'], 'n/a'
    else:
        git = lambda *a: subprocess.run(['git', '-C', D + '/sync-main'] + list(a), capture_output=True, text=True).stdout.strip()   # noqa: E731
        TIP = git('rev-parse', '--short=8', 'HEAD')
        REMOTE = git('rev-parse', 'origin/inkling2-fleet-sync')
        assert len(TIP) == 8 and REMOTE.startswith(TIP), ('the refresh must be committed AND pushed first', TIP, REMOTE)
        led = [json.loads(l) for l in open(D + '/record/ledger-fleet.jsonl') if l.strip()]
        no = [i + 1 for i, l in enumerate(led) if l['id'] == 'fleet-sync' and l['status'] == 'SYNC_BRANCH_PUSHED' and TIP in l['context']]
        assert len(no) == 1, no
        LNO = str(no[0])
        fl = open(D + '/record/FLEET.md', encoding='utf-8').read()
        H = '#### Heartbeat succession: fleet-watch-%d `%s` replaces fleet-watch-%d `%s` (written ' % (N, NID, PREVN, PREV)
        assert fl.count(H) == 1
        PARTB = fl[fl.index(H) + len(H):].split(')')[0]
    assert text.count('tip `%s`' % TIP) == 0, 'already recorded'
    e8 = text.index(HEAD8) + len(HEAD8)
    VER = re.search(r'verified (\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)', text[e8:]).group(1)
    CREATED = re.search(r'^8\. Heartbeat: `[0-9a-f]{8}` fleet-watch-\d+ ACTIVE \(created (\S+?) through', text, re.M).group(1)
    sch = [json.load(open(p)) for p in glob.glob(SCHD + '/*.json') if (json.load(open(p)).get('id') == NID)]
    assert len(sch) == 1
    s = sch[0]
    prompt = open(SIM + '/prompt.txt' if SIM else D + '/recovery-src/heartbeat-fleet-watch-%d-prompt.txt' % N, encoding='utf-8').read()
    NCH, SHA = len(prompt), hashlib.sha256(prompt.encode()).hexdigest()
    ms = list(re.finditer(r'^   - SYNC \(pushed; tip `', text, re.M))
    assert len(ms) >= 1
    NEW = ("   - SYNC (pushed; tip `%s` at %s Dec 14 - HEARTBEAT SUCCESSION: fleet-watch-%d `%s` created %s at the %s run of\n"
           "     fleet-watch-%d `%s` and VERIFIED %s (cron */15 UTC, maxRuns 14, runs 0, first fire %s, expiring %s;\n"
           "     prompt `recovery-src/heartbeat-fleet-watch-%d-prompt.txt`, %d chars, sha256 %s...; built by `tools/mk_hb%d.py`); the predecessor\n"
           "     was DELETED %s in the same pass, after the verification and the creation records. Carried: %s; this bullet and ledger %s are carried\n"
           "     by the next refresh. BRANCH CHECKS PASSED. PREVIOUS BULLET, kept:\n") % (
        TIP, PUSHED, N, NID, CREATED, ORD(int(opts['--runs'])), PREVN, PREV, VER, s['nextRunAt'][11:16] + 'Z', s['expiresAt'][:19] + 'Z', N, NCH, SHA, N, DL,
        CARRIED, str(int(LNO) + 1) if LNO != 'n/a' else 'n/a')
    k = ms[0].start()
    new = text[:k] + NEW + text[k:]
    assert new.count('tip `%s`' % TIP) == 1 and '%' not in NEW
    print('sync | tip', TIP, '| pushed', PUSHED, '| ledger', LNO, '| Part B', PARTB)

print(mode, '| predecessor', PREV, 'fleet-watch-%d' % PREVN, '| lines', text.count('\n'), '->', new.count('\n'))
if WRITE:
    bak = '/tmp/RECOVERY-STATE.md.bak-hb%d-%s-%d' % (N, mode, int(time.time()))
    open(bak, 'w', encoding='utf-8').write(text)
    open(P, 'w', encoding='utf-8').write(new)
    assert open(P, encoding='utf-8').read() == new, 'read-back'
    print('backup', bak)
    print('written at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
else:
    print('DRY RUN - pass --write to apply')
