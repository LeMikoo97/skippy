#!/usr/bin/python3
"""edit_state_r37done.py [--write] - record the round 37 (M6B-NS) close-out in RECOVERY-STATE.md (dry run by default).

Three anchored edits by string replace on the CURRENT text: section 5 (a first paragraph, before the M6 TARGETING paragraph),
item 10 (right after the heading) and the REMAINING line (rewritten whole: no backticks, no percent sign). Numbers from the result file.
"""
import collections
import datetime
import json
import shutil
import sys

D = '/Users/jdumay/skippy-fleet-hillclimb'
S = D + '/RECOVERY-STATE.md'
R = D + '/record/results/m6bns-c7-m6b-5e0f86e6a4a8.json'
A5 = 'M6 TARGETING - ANY M6 NODE (operator word 2026-12-14T12:26Z'
H10 = '10. ROUND 34 - THE M3 ULTRA NO-SPECULATION CLIMB'
M6 = 'job_zfy3pf72mpxth77'


def main():
    o = json.load(open(R))
    assert o['valid'] and o['decision'] == 'REVERT' and o['job'] == M6
    gd, kv, m = o['gain_d0'], o['kept_vs_old_d0'], o['means']
    t = open(S).read()
    lines = t.split('\n')
    assert sum(1 for l in lines if l.startswith('REMAINING = ')) == 1
    assert t.count(A5) == 1 and sum(1 for l in lines if l.startswith(H10)) == 1 and 'ROUND 37 (M6B-NS) CLOSED' not in t
    now = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    runs = len(json.load(open(__import__('os').path.expanduser('~/.paseo/schedules/1c776122.json')))['runs'])
    para5 = ('ROUND 37 (M6B-NS) CLOSED - MEASURED ON THE M6 b, REVERT, RECORDED ONLY (written %s). `%s` (`skippy-inkling2-m6bns-c7-m6b-5e0f86e6a4a8`, priority 50) '
             'ended 2026-12-14T12:44:20Z (started 11:46:18Z, 58.0 minutes, a quiet node: records clean). By the rule as written on the M6 b: `new-c7-d0` against '
             '`new-kept-d0` %s pct (se %s; 0 of 6 pairs; robust %s) = REVERT (a resolving loss): the c7 patch is dropped here too; NOTHING committed, nothing to the '
             'review branch or PR #404. Depth-0 means old %s | kept %s | c7 %s tok/s: the M6 b BASELINE of this climb is the job old-d0 arm (%s tok/s) and its STANDING '
             'NUMBER is the kept arm (kept set + c6, switch set) %s tok/s = +%s pct over that baseline (6 of 6). Result file '
             '`record/results/m6bns-c7-m6b-5e0f86e6a4a8.json` (written once, 12:46:14Z), MLflow run `dee1b906bb2c46ac91cab26627814ecf` (once); Part B 12:50:17Z, '
             'the trail `record/decision-trail-m6b-nospec.tsv` (2 rows), ledger 240, gbrain 1598. NEVER re-read, re-run or re-export `%s`. '
             'RULES FROM HERE: (a) NO job of this campaign is in flight; (b) the next jobs are built one hypothesis at a time, each in Part A BEFORE its spec: round c8 on the '
             'M3 Ultra (from the tables in item 10) and the next M6 round (its spec lists both M6 nodes from `tools/m6_target.py`); at most one job per device in flight; '
             'when a job is submitted its id, its reading tool and its rules are written here at once.' % (
        now, M6, gd['mean_pct'], gd['se_pct'], gd['robust_gain_pct'], m['old_d0'], m['kept_d0'], m['c7_d0'], m['old_d0'], m['kept_d0'], kv['mean_pct'], M6))
    para10 = ('ROUND 37 (M6B-NS) ON THE M6 b - CLOSED %s: `%s` ran 2026-12-14T11:46:18Z-12:44:20Z: `new-c7-d0` against `new-kept-d0` %s pct (pairs %s; se %s; 0 of 6; '
              'robust %s) -> REVERT, recorded only; depth-0 means old %s | kept %s | c7 %s; kept against old-d0 %s pct (6 of 6). The M6 b baseline is %s and its standing '
              'number %s tok/s at depth 0 (kept set + c6). c7 now loses at depth 0 on both devices measured (M3 Ultra -15.282 pct, M6 b %s pct). The M3 Ultra standing '
              'number stays 42.253. NO job in flight. NEXT: round c8 on the M3 Ultra and the next M6 round (any M6 node, operator word 12:26Z), each registered in Part A '
              'before its spec.' % (now, M6, gd['mean_pct'], ', '.join('%.3f' % p for p in gd['pair_gains_pct']), gd['se_pct'], gd['robust_gain_pct'], m['old_d0'],
                                   m['kept_d0'], m['c7_d0'], kv['mean_pct'], m['old_d0'], m['kept_d0'], gd['mean_pct']))
    rem = ('REMAINING = NO JOB OF THIS CAMPAIGN IS IN FLIGHT (state written %s). CLOSED ROUNDS - never re-read, re-run, re-export or resubmit: round 34 c7 on the M3 Ultra '
           '(job_m82zfz49dvmrh3v, REVERT -15.282 pct at depth 0, closed 12:14Z; standing 42.253 tok/s = +15.143 pct over round zero 36.696; target 55.044 NOT reached) and '
           'round 37 M6B-NS on the M6 b (job_zfy3pf72mpxth77, ended 12:44:20Z, REVERT -4.834 pct at depth 0, closed 12:50Z; the M6 b baseline 31.106 and standing 33.510 tok/s '
           '= kept set + c6, +7.728 pct over that baseline; result file record/results/m6bns-c7-m6b-5e0f86e6a4a8.json, MLflow run dee1b906bb2c46ac91cab26627814ecf, '
           'trail record/decision-trail-m6b-nospec.tsv, ledger 240). STILL TO DO: (i) the heartbeat succession 47 -> 48 NOW (the prompt of fleet-watch-47 1c776122 - %d of 14 '
           'runs used at this write, expiring 16:45:54Z - is STALE: it names the cancelled job_tg9yhm7n38v4nr2 as the job in flight): write '
           'recovery-src/heartbeat-fleet-watch-48-prompt.txt with a NEW maker (modelled on tools/mk_hb47.py and tools/mk_hb48.py; summary: NO job in flight, c7 REVERTED on both '
           'devices, M3 Ultra standing 42.253, M6 b baseline 31.106 and standing 33.510, M6 jobs target both M6 nodes, next rounds c8 and the next M6 round), create through the '
           'paseo CLI (cron every 15 minutes UTC, max-runs 14, expires-in 6h, name starting fleet-watch-48 (), verify with tools/verify_hb.py, Part B heading EXACTLY '
           '"Heartbeat succession: fleet-watch-48 <id> replaces fleet-watch-47 1c776122", the HEARTBEAT_CREATED ledger line (the LAST ledger line when the state editor runs), '
           'tools/edit_state_hb.py created (dry run first - it was written for the two-jobs state and reads item 8 and the jobs line: re-check its assumptions against this file, '
           'or use a small dedicated editor), paseo heartbeat delete 1c776122 with recovery-src/hb47-deleted.json (reply, deleted_utc, gone_utc, runs_used, failed_fires, '
           'successor), the state edits for the deletion, this REMAINING line; (ii) round c8 on the M3 Ultra: ONE hypothesis with its bound from the tables in item 10 (after the '
           'c7 REVERT the only candidate at or above the bar is one paper tranche of copy elisions, 263 ops = +1.370 pct INFERRED; the 199 view copies +1.036 pct and the 120 tiny '
           'matmuls +0.625 pct are below it), stated in Part A BEFORE its spec (tools/record_part_a.py; model the round on c6: tools/make_m3uns_c6.py, tools/submit_m3uns.py, a '
           'reader with a proof line, a local gate on the gate host - counts only, its tokens per second never count), then ONE submit on macstudio-4f19n3; if the tables give no '
           'candidate at or above the bar, write the climb report, record that the only remaining lever is fewer bytes and tell the operator ONCE without asking; (iii) the next '
           'M6 round after that design: its spec takes both M6 nodes from tools/m6_target.py (operator word 12:26Z: Just target whatever m6 is available; the M6 a co-tenant is '
           'never touched), registered in Part A before its spec; (iv) the record refresh and push (tools/sync_branch_refresh.py --no-push, branch_checks.py must print BRANCH '
           'CHECKS PASSED, git -C sync-main push origin HEAD:refs/heads/inkling2-fleet-sync, the SYNC ledger line, the item 0 SYNC bullet): it carries the operator word of 12:26Z, '
           'the round 37 verdict, the README Round 37 section and this file. The lesson of c7 for the next rounds: a dispatch count is not a gain - the round that removed 362 '
           'dispatches per decode step lost 15.282 pct on the M3 Ultra and 4.834 pct on the M6 b. Rules that stay: never submit a job twice; never wait in a sleep loop; never '
           'print a spec env or any key; the only push to the review branch inkling2-fleet-sync is the record refresh from sync-main; the main checkout is untouched; record '
           'timestamps equal the real write time; a pre-registered rule is applied as written; never rebuild a measured number from memory; another workstream and CI jobs are never '
           'touched; no percent sign and no backticks in pass notes and in this line; keep each pass inside the 15-minute cadence (an overrun makes the next fire fail and burns '
           'a run).') % (now[11:16] + 'Z', runs)
    assert '`' not in rem and '%' not in rem and '\n' not in rem and rem.count('REMAINING = ') == 1
    new = t.replace(A5, para5 + '\n\n' + A5)
    i10 = new.index(H10)
    eol = new.index('\n', i10)
    new = new[:eol + 1] + '\n' + para10 + '\n' + new[eol + 1:]
    L, L0 = new.split('\n'), lines
    idx = [i for i, l in enumerate(L) if l.startswith('REMAINING = ')]
    assert len(idx) == 1
    old_rem = L[idx[0]]
    L[idx[0]] = rem
    new = '\n'.join(L)
    added = collections.Counter(L) - collections.Counter(L0)
    gone = collections.Counter(L0) - collections.Counter(L)
    assert added == collections.Counter({para5: 1, para10: 1, '': 2, rem: 1}) and gone == collections.Counter({old_rem: 1}), 'only the two paragraphs, two blanks and REMAINING'
    i5 = [i for i, l in enumerate(L) if l.startswith(A5)][0]
    assert L[i5 - 2] == para5 and L[i5 - 1] == '' and L[i5 - 3] == '' and L[i5 - 4].startswith('ROUND 34 c7 ON THE M3 ULTRA')
    ih = [i for i, l in enumerate(L) if l.startswith(H10)][0]
    assert L[ih + 1] == '' and L[ih + 2] == para10 and L[ih + 3] == ''
    assert len(L) == len(L0) + 4 and new.endswith('\n') == t.endswith('\n')
    print('dry run: section 5 paragraph at line %d; item 10 paragraph at line %d; REMAINING %d -> %d chars; lines %d -> %d'
          % (i5 - 1, ih + 3, len(old_rem), len(rem), len(L0), len(L)))
    if '--write' in sys.argv:
        bak = '/tmp/RECOVERY-STATE.md.bak-r37done-%d' % int(datetime.datetime.now().timestamp())
        shutil.copy2(S, bak)
        open(S, 'w').write(new)
        assert open(S).read() == new
        print('WROTE %s (backup %s) at %s' % (S, bak, datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')))


if __name__ == '__main__':
    main()
