#!/usr/bin/python3
"""edit_state_c7reprio.py [--write] - record the operator-directed REPRIORITY of round c7 in RECOVERY-STATE.md.

Facts are read from recovery-src/m3uns-c7-m3ultra-reprio.json (written by the pass that cancelled the unrun job and
submitted the same spec at a higher priority) and from the ledger. Dry run by default; --write applies (backup in /tmp).
Anchors asserted unique.
  section 5 : a new top paragraph (THE LIVE JOB IS ...) right under the heading, above the IN FLIGHT paragraph
  item 10   : a new paragraph right under the heading
  section 1 : the operator words of 2026-12-14T10:54Z, inserted before the OPERATOR ANSWERS of 2026-12-11
The REMAINING line is rewritten by r34-local/gate-c7/mk_remaining_reprio.py (run AFTER this, so that its read is current).
"""
import json
import re
import sys
import time

P = 'RECOVERY-STATE.md'
D = '/Users/jdumay/skippy-fleet-hillclimb'
OLD, NEW = 'job_tg9yhm7n38v4nr2', 'job_m82zfz49dvmrh3v'
rec = json.load(open(D + '/recovery-src/m3uns-c7-m3ultra-reprio.json'))
assert rec['old_job'] == OLD and rec['job'] == NEW and rec['old_runs'] == 0 and rec['priority'] == 55
assert rec['same_spec_except_priority'] is True and rec['old_status_after'] == 'cancelled'
led = [json.loads(l) for l in open(D + '/record/ledger-fleet.jsonl') if l.strip()]
no = [i + 1 for i, l in enumerate(led) if l['id'] == 'm3uns' and l['status'] == 'ROUND_34_C7_REPRIORITIZED']
assert len(no) == 1 and no[0] == 235 and NEW in led[234]['context'], no
t = open(P, encoding='utf-8').read()
assert NEW not in t, 'already recorded'
NOW = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())

PARA5 = ('REPRIORITY OF c7 - THE LIVE JOB IS `%s` (written %s). OPERATOR WORD of 2026-12-14T10:54Z: "Bump priority here a bit so we can get some time on it". The `jy`\n'
         'CLI (every command of `jy --help`) has no in-place priority change, so the unrun queued job `%s` (priority 50, 0 runs) was CANCELLED at %s\n'
         '(`jy cancel` replied cancelled true, runs_aborted 0) and the SAME spec with priority 55 (`recovery-src/specs/m3uns-c7-m3ultra-prio55.json`, mode 600,\n'
         'identical except priority) was submitted ONCE as `%s` at %s - QUEUED at this write; same name `skippy-inkling2-m3uns-c7-m3ultra-5e0f86e6a4a8`,\n'
         'same bundle, rev, tree, the sixteen patches, 12 chunks, budget 14400 s, node `macstudio-4f19n3`. WHY IT WORKS (read 11:00Z in the lab\'s source checkout,\n'
         'INFERRED to be the deployed behaviour: `pilot/api/src/core/scheduler.ts` - ORDER BY priority DESC, created_at ASC): 55 puts c7 ahead of every\n'
         'priority-50 row for the node (the three Metal perf jobs of 07:40Z-07:41Z, the four post-wave rows of 08:31Z-08:32Z, the CI Metal build of 09:17Z).\n'
         'RULES FROM HERE: (a) `%s` is HISTORY - its status "cancelled" is NOT the end of round c7: never close the round out on it, never save or read\n'
         'its log as a measurement; (b) the live job is `%s` - read ITS status (`jy job %s`), and when IT has ended the close-out order of item 10\n'
         'and Part A applies unchanged (the reading tool finds the round\'s job by NAME in fleet-jobs-all.json - its id is the last of the 88 in\n'
         'recovery-src/job-ids-from-page.json - and takes that one); (c) NEVER submit c7 again - a re-run is `jy rerun %s`, at most ONE; (d) wherever\n'
         'this file, Part A or the heartbeat prompt of fleet-watch-47 names `%s` as the in-flight job, read `%s`: the prompt of fleet-watch-47\n'
         '(`1c776122`) still names the cancelled id and is replaced by its successor fleet-watch-48 (prompt with the live id) at the next pass or at its 8th\n'
         'run at the latest. Records: recovery-src/m3uns-c7-m3ultra-reprio.json, ledger 235, Part B.') % (
    NEW, NOW, OLD, rec['cancelled_utc'], NEW, rec['created_at'][:19] + 'Z', OLD, NEW, NEW, NEW, OLD, NEW)

PARA10 = ('REPRIORITY (operator word 2026-12-14T10:54Z "Bump priority here a bit so we can get some time on it"; written %s): round c7\'s LIVE job is `%s` at\n'
          'priority 55, QUEUED since %s; the unrun first submission `%s` (priority 50, 0 runs) was CANCELLED %s - history, not a measurement, never the\n'
          'end of the round. The paragraph at the top of section 5 holds the rules (a)-(d). The re-run, if ever needed, is `jy rerun %s` - at most ONE.\n'
          'The operator\'s second message of 10:54Z - "Should we instead use the m6 machines?" - is answered in the operator-words section: not instead.\n'
          'The M6 b question stays OPEN.') % (NOW, NEW, rec['created_at'][:19] + 'Z', OLD, rec['cancelled_utc'], NEW)

PARA1 = ('OPERATOR WORDS of 2026-12-14T10:54Z (read during the 10:45Z pass): **"Bump priority here a bit so we can get some time on it"** and **"Should we instead use the m6\n'
         'machines?"** (1) THE BUMP - acted on 2026-12-14T11:01:53-54Z: the lab CLI has no in-place priority change, so the unrun c7 job `%s` (priority 50, 0 runs) was\n'
         'cancelled and the same spec at priority 55 submitted once as `%s` (section 5, top paragraph; recovery-src/m3uns-c7-m3ultra-reprio.json; ledger 235). The lab\n'
         'scheduler orders priority DESC then created_at ASC (read in its source checkout), so c7 now stands ahead of every priority-50 row for the M3 Ultra.\n'
         '(2) THE M6 - answered, NOT instead: this climb\'s target is defined on the M3 Ultra (`macstudio-4f19n3`: 100 tok/s on "this change, no speculation",\n'
         'milestone +50 pct); an M6 b measurement is another device with another baseline (30.803 tok/s at depth 0 in the PR #404 row) and is not evidence for\n'
         'this climb; c7\'s spec is pinned to the M3 Ultra node. The M6 b (`macmini-2x4jx1`) is online with no running row at the 10:49Z read (MEASURED): it can host\n'
         'a SEPARATE M6 b no-speculation climb or an informational port check of the c7 candidate, which needs the operator\'s word on the M6 target (the question\n'
         '"Can you hillclimb on m6 machines" stays OPEN). Nothing is registered for the M6.') % (OLD, NEW)

m = list(re.finditer(r'^## 5\. Jobs \(state read [^)\n]*\)\n\n', t, re.M))
assert len(m) == 1, len(m)
i5 = m[0].end()
assert t[i5:].startswith('IN FLIGHT (read 2026-12-14T08:22:08Z): climb round c7'), t[i5:i5 + 60]
m10 = list(re.finditer(r'^(?:## )?10\. ROUND 34[^\n]*\n', t, re.M))
assert len(m10) == 1, len(m10)
A1 = 'OPERATOR ANSWERS of 2026-12-11 (read 05:13Z;'
assert t.count(A1) == 1, t.count(A1)
i1 = t.index(A1)
assert t[i1 - 1] == '\n'
# apply from the back so that the offsets stay valid
new = t[:i1] + PARA1 + '\n' + t[i1:]
e10 = m10[0].end()
new = new[:e10] + '\n' + PARA10 + '\n' + new[e10:]
new = new[:i5] + PARA5 + '\n\n' + new[i5:]
assert new.count(NEW) == 9 and new.count(OLD) == t.count(OLD) + 5, (new.count(NEW), new.count(OLD), t.count(OLD))   # section 5: 6 live / 3 cancelled; item 10: 2 / 1; section 1: 1 / 1
for a in ('RULES FROM HERE: (a)', 'ORDER BY priority DESC, created_at ASC', 'THE M6 - answered, NOT instead'):
    assert new.count(a) == 1, a
print('repriority | live job', NEW, '| cancelled', OLD, rec['cancelled_utc'], '| lines', t.count('\n'), '->', new.count('\n'), '| new id mentions', new.count(NEW))
if '--write' in sys.argv:
    bak = '/tmp/RECOVERY-STATE.md.bak-c7reprio-%d' % int(time.time())
    open(bak, 'w', encoding='utf-8').write(t)
    open(P, 'w', encoding='utf-8').write(new)
    assert open(P, encoding='utf-8').read() == new, 'read-back'
    print('backup', bak)
    print('written at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
else:
    print('DRY RUN - pass --write to apply')
