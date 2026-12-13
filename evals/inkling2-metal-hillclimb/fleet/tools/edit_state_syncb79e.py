#!/usr/bin/python3
"""Item 0 SYNC bullet of the push of 2026-12-12T01:25:17Z (tip b79ecf5c). Usage: edit_state_syncb79e.py [--write]"""
import sys, time, shutil
P = '/Users/jdumay/skippy-fleet-hillclimb/RECOVERY-STATE.md'
WRITE = '--write' in sys.argv
src = open(P, encoding='utf-8').read()
A = '   - SYNC (pushed; tip `4ce4c56b` at 00:09:07Z Dec 12 - HEARTBEAT SUCCESSION fleet-watch-34 `6e526006` -> fleet-watch-35 `fb7ca0dd` (Part B'
assert src.count(A) == 1, src.count(A)
NEW = (
    '   - SYNC (pushed; tip `b79ecf5c` at 01:25:17Z Dec 12 - HEARTBEAT STOPPED BY THE OPERATOR (`fb7ca0dd` fleet-watch-35 DELETED on the word "Stop\n'
    '     heart beat", its file confirmed gone 01:23:17Z, no successor; state file item 8, section 5 and item 10, ledger line 184, gbrain #1521):\n'
    '     `tools/edit_state_hb35del.py`, `tools/edit_state_working.py` (the guard sentence removed), the state file edits and the pass lines after 00:15Z\n'
    '     Dec 12, ledger line 184, the job log of `job_yay05byk7p911yc` already carried by the last push; main `299e68ca` unchanged; BRANCH CHECKS PASSED\n'
    '     (b79ecf5c against origin/main); nothing is in flight and no schedule exists, so no pass will run until a job is submitted; NOT yet on the branch:\n'
    '     this bullet, ledger line 185 and later, and the pass line of this pass; the heartbeat prompt files are not carried (recovery-src/heartbeat files\n'
    '     are not copied by the refresh).\n')
out = src.replace(A, NEW + A)
assert '\t' not in out
last = [l for l in out.split('\n') if l.strip()][-1]
assert last.startswith('- 2026-'), 'the file must keep a pass line last'
print('lines', len(src.split('\n')), '->', len(out.split('\n')))
if WRITE:
    bak = '/tmp/dir1/STATE.before-syncb79e-' + time.strftime('%H%M%S', time.gmtime()) + '.md'
    shutil.copy2(P, bak)
    open(P, 'w', encoding='utf-8').write(out)
    print('WRITTEN at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
else:
    print('dry run - nothing written')
