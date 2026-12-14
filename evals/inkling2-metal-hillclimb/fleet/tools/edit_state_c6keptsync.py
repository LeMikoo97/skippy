#!/usr/bin/python3
"""edit_state_c6keptsync.py - item 0: the SYNC bullet of the record refresh that carries the c6 close-out (tip read from sync-main).

Dry run by default; --write applies (backup in /tmp). One anchor: the previous (newest) SYNC bullet. Numbers come from the result file,
the commit id from recovery-src/climb-c6/COMMIT.txt, the tip from the worktree (which must equal the remote ref).
"""
import json
import os
import subprocess
import sys
import time

os.chdir('/Users/jdumay/skippy-fleet-hillclimb')
P = 'RECOVERY-STATE.md'
text = open(P, encoding='utf-8').read()

r = json.load(open('record/results/m3uns-c6-m3ultra-1f27d40bb9c0.json'))
assert r['decision'] == 'KEPT'
g, c6 = r['gain_d0'], r['means']['c6_d0']
commit = open('recovery-src/climb-c6/COMMIT.txt').read().split()[0][:8]
tip = subprocess.run(['git', '-C', 'sync-main', 'rev-parse', '--short=8', 'HEAD'], capture_output=True, text=True).stdout.strip()
remote = subprocess.run(['git', '-C', 'sync-main', 'ls-remote', 'origin', 'refs/heads/inkling2-fleet-sync'], capture_output=True, text=True).stdout.split()[0]
assert remote.startswith(tip) and tip != '70df76d4', (tip, remote)
ledger = [json.loads(x) for x in open('record/ledger-fleet.jsonl') if x.strip()]
syncno = [i + 1 for i, l in enumerate(ledger) if l['id'] == 'fleet-sync' and l['status'] == 'SYNC_BRANCH_PUSHED' and tip in l['context']]
assert len(syncno) == 1, syncno

OLD = "   - SYNC (pushed; tip `70df76d4` at 03:22Z Dec 14 - HEARTBEAT SUCCESSION: fleet-watch-44 `105ea0e4` created"
NEW = ("   - SYNC (pushed; tip `%s` at 05:07Z Dec 14 - ROUND 34 c6 MEASURED AND KEPT: the dispatch class, +%.3f pct at depth 0 (`job_bqqv0nm5gjvdptf`\n"
       "     ended 2026-12-14T04:36:40Z; the standing number is now %.3f tok/s at depth 0 = +15.143 pct over round zero 36.696; the target 55.044 is NOT\n"
       "     reached). ONE climb-branch commit `%s` on `inkling2-m3uns-climb` on top of `4f6d1159` (pushed 04:58Z: the patch as measured, a MANIFEST\n"
       "     and a README under evals/inkling2-metal-hillclimb/climb/m3uns-c6). Carried: the job log `job_bqqv0nm5gjvdptf.log` (73606 bytes), the result\n"
       "     file, the MLflow run 6dc463b49ef5480f99ea9c0b1e6a4970, Part B 'Round 34 c6 - MEASURED AND KEPT' (05:01:27Z), the README Round 34 c6 section\n"
       "     (05:02:06Z), trail row 23, ledger 224, the tools climb_commit_c6.py, edit_readme_c6kept.py, edit_state_c6verdict.py, edit_state_c6done.py; this\n"
       "     bullet and ledger %d are carried by the next refresh. BRANCH CHECKS PASSED. PREVIOUS BULLET, kept:\n"
       % (tip, g['mean_pct'], c6, commit, syncno[0])) + OLD

assert text.count(OLD) == 1, 'anchor count %d' % text.count(OLD)
assert text.count('tip `%s`' % tip) == 0, 'already recorded'
new = text.replace(OLD, NEW, 1)
assert new.count('tip `%s`' % tip) == 1 and '%' not in NEW
print('lines', text.count('\n'), '->', new.count('\n'))
if '--write' in sys.argv:
    bak = '/tmp/RECOVERY-STATE.md.bak-c6keptsync-%d' % int(time.time())
    open(bak, 'w', encoding='utf-8').write(text)
    open(P, 'w', encoding='utf-8').write(new)
    assert open(P, encoding='utf-8').read() == new, 'read-back'
    print('backup', bak)
    print('written at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
else:
    print('DRY RUN - pass --write to apply')
