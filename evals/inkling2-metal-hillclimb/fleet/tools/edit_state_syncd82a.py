#!/usr/bin/python3
"""Item 0 SYNC bullet of the push of 2026-12-13T08:31:13Z (tip d82a7913). Usage: edit_state_syncd82a.py [--write]"""
import sys, time, shutil
P = '/Users/jdumay/skippy-fleet-hillclimb/RECOVERY-STATE.md'
WRITE = '--write' in sys.argv
src = open(P, encoding='utf-8').read()
A = '   - SYNC (pushed; tip `7c8eac7f` at 07:47:22Z Dec 13 - ROUND 34 c3 SUBMITTED'
assert src.count(A) == 1, src.count(A)
NEW = (
    '   - SYNC (pushed; tip `d82a7913` at 08:31:13Z Dec 13 - HEARTBEAT REINSTATED on the operator\'s word "Reinstate heartbeat":\n'
    '     `f445df58` fleet-watch-36, created 08:30:15Z through the paseo CLI with the prompt read from the NEW shorter file\n'
    '     `recovery-src/heartbeat-fleet-watch-36-prompt.txt` (7465 chars, sha256 c839ae3b) that defers to this state file - flag (8)\n'
    '     answered - and verified 08:30:18Z; cron `*/15 * * * *` UTC, maxRuns 14, first fire 08:45Z, expiring 2026-12-13T14:30:15Z; kept\n'
    '     for the ONE in-flight job (`job_2pn2ypxcs1wge4x`, the climb round c3); state file items 8 and 5, `tools/edit_state_hb36.py`,\n'
    '     ledger lines 188-189, gbrain #1528, the pass line: main `ab26ce28` unchanged; BRANCH CHECKS PASSED; NOT yet on the branch: this\n'
    '     bullet, ledger line 190 and later, and any pass line after 08:30:59Z.\n')
out = src.replace(A, NEW + A)
assert '\t' not in out
last = [l for l in out.split('\n') if l.strip()][-1]
assert last.startswith('- 2026-'), 'the file must keep a pass line last'
print('lines', len(src.split('\n')), '->', len(out.split('\n')))
if WRITE:
    bak = '/tmp/dir1/STATE.before-syncd82a-' + time.strftime('%H%M%S', time.gmtime()) + '.md'
    shutil.copy2(P, bak)
    open(P, 'w', encoding='utf-8').write(out)
    print('WRITTEN at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
else:
    print('dry run - nothing written')
