#!/usr/bin/python3
"""edit_state_m6bns.py [--write] - record Round 37 (M6B-NS) and the TWO jobs in flight in RECOVERY-STATE.md.

Dry run by default; --write applies (backup in /tmp). Anchors asserted unique. Three paragraphs: at the top of section 5 (above the
REPRIORITY paragraph), under item 10's heading, and in the operator-words section. Facts are read from recovery-src/m6bns-c7-m6b-submit.json
and the ledger (line 236) and re-asserted; the M3 Ultra job's start time is read from its status (status, started_at only).
"""
import json
import re
import subprocess
import sys
import time

P = 'RECOVERY-STATE.md'
D = '/Users/jdumay/skippy-fleet-hillclimb'
M3, M6 = 'job_m82zfz49dvmrh3v', 'job_zfy3pf72mpxth77'
rec = json.load(open(D + '/recovery-src/m6bns-c7-m6b-submit.json'))
assert rec['job'] == M6 and rec['round'] == 37 and rec['status'] == 'queued' and rec['note_utc'] == '2026-12-14T11:29:08Z'
led = [json.loads(l) for l in open(D + '/record/ledger-fleet.jsonl') if l.strip()]
no = [i + 1 for i, l in enumerate(led) if l['id'] == 'm6bns' and l['status'] == 'ROUND_37_M6BNS_SUBMITTED']
assert len(no) == 1 and no[0] == 236 and M6 in json.dumps(led[235]), no
q = subprocess.run(['jy', 'job', M3], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
assert q.returncode == 0, 'jy job failed'
j = json.loads(q.stdout.decode())
j = j['job'] if isinstance(j.get('job'), dict) else j
ST, START = j.get('status'), str(j.get('started_at') or ((j.get('runs') or [{}])[0].get('started_at') if j.get('runs') else ''))[:19] + 'Z'
assert ST in ('running', 'succeeded') and START == '2026-12-14T11:20:43Z', (ST, START)
t = open(P, encoding='utf-8').read()
assert M6 not in t, 'already recorded'
NOW = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())

PARA5 = ('ROUND 37 (M6B-NS) AND TWO JOBS IN FLIGHT (written %s). OPERATOR WORD of 2026-12-14T11:21Z: "Even if you need to baseline again in m6 do that" (after\n'
         '"Should we instead use the m6 machines?" of 10:54Z, answered NOT instead). ACTED ON: Part A "Round 37 - the M6 b no-speculation climb (M6B-NS)"\n'
         'registered in record/FLEET.md at 11:28:22Z BEFORE the spec; the c7 job on the M6 b submitted ONCE by `tools/submit_m6bns.py` at 11:29:08Z as\n'
         '`%s` (name `skippy-inkling2-m6bns-c7-m6b-5e0f86e6a4a8`, node `macmini-2x4jx1`, node_hw M6-24GB, priority 50, QUEUED at this write; the c7 spec with\n'
         'exactly four asserted differences: name, node, node_hw, priority; record recovery-src/m6bns-c7-m6b-submit.json, ledger 236, Part B 11:30:24Z).\n'
         'THE TWO LIVE JOBS OF THIS CAMPAIGN: (1) round c7 on the M3 Ultra - `%s`, RUNNING since 2026-12-14T11:20:43Z (dispatched next to a CI build; the\n'
         'rounds before took 47 to 49 minutes of run time, so its end is expected near 12:10Z; its budget ends 15:20:43Z); (2) round 37 on the M6 b -\n'
         '`%s`, QUEUED since 11:29:08Z (at 11:22:58Z the M6 b ran another workstream\'s job `job_cd6bbtf7cr04nf9` and held its row `job_ngakq3csxpf30k4`\n'
         'at priority 5 - never touched). RULES FROM HERE: (a) each pass reads the status of BOTH jobs (`jy job <id>`, whitelisted fields) - status\n'
         'only while they run: pass note, brief reply; (b) NEVER submit either again - a re-run of each is `jy rerun <its own id>`, at most ONE, only on\n'
         'an INVALID reading; (c) when a job HAS ended: `bash tools/save_logs.sh fleet-jobs-all.json` (after `tools/jobs_status.py` - both ids are in\n'
         'the list of 89), then in ONE step ITS reading tool and the MLflow export: the M3 Ultra job by `tools/m3uns_dispatch.py 7 --write` ->\n'
         'record/results/m3uns-c7-m3ultra-5e0f86e6a4a8.json, its close-out order is item 10 and Part A round c7 AS WRITTEN (KEPT -> ONE commit on\n'
         'inkling2-m3uns-climb on top of bf87613f AFTER the verdict); the M6 b job by `tools/m6bns_dispatch.py 7 --write` ->\n'
         'record/results/m6bns-c7-m6b-5e0f86e6a4a8.json, its close-out is Part A Round 37 AS WRITTEN: the decision new-c7-d0 against new-kept-d0 on\n'
         'the M6 b is RECORDED ONLY (Part B, trail row, ledger, gbrain, items 5 and 10, the README Round 37 section) - it commits nothing and never\n'
         'alters the M3 Ultra verdict; old-d0 of that job is the M6 b baseline; (d) two jobs may end in the same pass: the M3 Ultra close-out FIRST\n'
         'and complete, then the M6 b\'s - each its own step with its own pass note; (e) the heartbeat prompt of fleet-watch-47 (`1c776122`) names ONE\n'
         'job and the cancelled id: THIS STATE FILE IS AUTHORITATIVE; its successor fleet-watch-48 names BOTH jobs (`tools/mk_hb48.py`, prompt file to\n'
         'be written to recovery-src) at the next pass or at its 8th run at the latest; (f) the operator\'s M6 target (100 tok/s on the fixed protocol)\n'
         'is noted and not acted on numerically: the M6 b reports against its own baseline.') % (NOW, M6, M3, M6)

PARA10 = ('ROUND 37 (M6B-NS), written %s - the M6 b is a second device on the operator\'s word of 2026-12-14T11:21Z ("Even if you need to baseline again in m6 do\n'
          'that"): Part A "Round 37" registered 11:28:22Z before the spec; the c7 job on the M6 b submitted ONCE 11:29:08Z as `%s` (priority 50, node\n'
          '`macmini-2x4jx1`). Its verdict is RECORDED ONLY (reading tool `tools/m6bns_dispatch.py 7`, result file\n'
          'record/results/m6bns-c7-m6b-5e0f86e6a4a8.json, selftest 41 checks OK); the baseline of the M6 b is that job\'s old-d0 arm. The M3 Ultra c7 job\n'
          '`%s` is RUNNING since 11:20:43Z: its close-out order below is unchanged. The paragraph at the top of section 5 holds the rules (a)-(f) for\n'
          'two jobs in flight.') % (NOW, M6, M3)

PARA1 = ('OPERATOR WORD of 2026-12-14T11:21Z (read during the 11:15Z pass): **"Even if you need to baseline again in m6 do that"** - THE WORD FOR THE M6 B: acted on as Round 37\n'
         '(M6B-NS) - Part A registered 11:28:22Z, the c7 job on the M6 b `macmini-2x4jx1` submitted once 11:29:08Z as `%s` (section 5, top paragraph;\n'
         'recovery-src/m6bns-c7-m6b-submit.json; ledger 236). It answers the 10:54Z question "Should we instead use the m6 machines?": NOT instead - the M3 Ultra c7 job\n'
         '`%s` was dispatched at 11:20:43Z and keeps its registered decision - and IN ADDITION on the M6 b, with a baseline of its own (the job\'s old-d0 arm).\n'
         'The M6 b verdict is recorded only: no commit, nothing to PR #404 without a word. The operator\'s M6 target (100 tok/s on the fixed protocol,\n'
         '2026-12-10T05:12Z) is noted; no numeric M6 target is acted on in this round. At 11:22:58Z the M6 b ran another workstream\'s job and held one of\n'
         'its rows at priority 5: nothing of it was touched (MEASURED). The question "Can you hillclimb on m6 machines" is thereby answered for the M6 b:\n'
         'the climb is ON there from Round 37; the M6 a stays off-limits.') % (M6, M3)

m = list(re.finditer(r'^## 5\. Jobs \(state read [^)\n]*\)\n\n', t, re.M))
assert len(m) == 1, len(m)
i5 = m[0].end()
assert t[i5:].startswith('REPRIORITY OF c7 - THE LIVE JOB IS'), t[i5:i5 + 60]
m10 = list(re.finditer(r'^(?:## )?10\. ROUND 34[^\n]*\n', t, re.M))
assert len(m10) == 1, len(m10)
A1 = 'OPERATOR ANSWERS of 2026-12-11 (read 05:13Z;'
assert t.count(A1) == 1, t.count(A1)
i1 = t.index(A1)
assert t[i1 - 1] == '\n'
e10 = m10[0].end()
assert i1 < i5 < e10, (i1, i5, e10)
new = t[:e10] + '\n' + PARA10 + '\n' + t[e10:]          # from the BACK of the file, so every offset stays valid (the flaw of edit_state_c7reprio.py)
new = new[:i5] + PARA5 + '\n\n' + new[i5:]
new = new[:i1] + PARA1 + '\n' + new[i1:]
h5 = list(re.finditer(r'^## 5\. Jobs \(state read [^)\n]*\)\n\n', new, re.M))
h10 = list(re.finditer(r'^(?:## )?10\. ROUND 34[^\n]*\n', new, re.M))
assert len(h5) == 1 and len(h10) == 1 and new[h5[0].end():].startswith('ROUND 37 (M6B-NS) AND TWO JOBS IN FLIGHT')
assert new[h10[0].end():].startswith('\nROUND 37 (M6B-NS), written') and new[new.index('OPERATOR ANSWERS of 2026-12-11 (read 05:13Z;') - 1] == '\n'
assert new[new.index(PARA1) + len(PARA1):].startswith('\nOPERATOR ANSWERS of 2026-12-11')
assert new.count(M6) == 4 and new.count('RULES FROM HERE: (a) each pass reads the status of BOTH jobs') == 1
assert new.count('ROUND 37 (M6B-NS), written') == 1 and new.count('THE WORD FOR THE M6 B') == 1
print('round 37 | M6 b job', M6, '| M3 Ultra job', M3, ST, START, '| lines', t.count('\n'), '->', new.count('\n'))
if '--write' in sys.argv:
    bak = '/tmp/RECOVERY-STATE.md.bak-m6bns-%d' % int(time.time())
    open(bak, 'w', encoding='utf-8').write(t)
    open(P, 'w', encoding='utf-8').write(new)
    assert open(P, encoding='utf-8').read() == new, 'read-back'
    print('backup', bak)
    print('written at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
else:
    print('DRY RUN - pass --write to apply')
