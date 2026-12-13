#!/usr/bin/python3
"""Item 0 SYNC bullet of the push of 2026-12-13T07:47:22Z (tip 7c8eac7f). Usage: edit_state_sync7c8e.py [--write]"""
import sys, time, shutil
P = '/Users/jdumay/skippy-fleet-hillclimb/RECOVERY-STATE.md'
WRITE = '--write' in sys.argv
src = open(P, encoding='utf-8').read()
A = '   - SYNC (pushed; tip `b79ecf5c` at 01:25:17Z Dec 12 - HEARTBEAT STOPPED BY THE OPERATOR'
assert src.count(A) == 1, src.count(A)
NEW = (
    '   - SYNC (pushed; tip `7c8eac7f` at 07:47:22Z Dec 13 - ROUND 34 c3 SUBMITTED: `job_2pn2ypxcs1wge4x`,\n'
    '     bundle `e00741379c76` queued on macstudio-4f19n3; Part B 2026-12-13T07:45:59Z, ledger lines 186-187, gbrain #1526, the trail\n'
    '     row c3 submitted, the state file item 10 c3 SUBMITTED, section 5 and item 8; the plain-C rebuild of the diagnostic\n'
    '     (`tools/fix_nodeprof.py`, r34-local/nodeprof/context.nodeprof3.m, the rebuilt `dspark-nodeprof.patch`), `tools/make_m3uns_c3.py`,\n'
    '     `tools/nodeprof_harness.py`, the fixed `tools/m3uns_nodeprof.py` (self-test 8/8), the round-3 EXPECT row of `tools/submit_m3uns.py`,\n'
    '     `tools/edit_state_c3.py`, `tools/edit_state_c3sub.py`, `tools/edit_readme_c3sub.py`, the README Round 34 c2 result + c3): main\n'
    '     `ab26ce28` (moved by others since b79ecf5c; the CI it triggers is not monitored); BRANCH CHECKS PASSED. ONE job in flight (c3); NO\n'
    '     schedule exists (the operator\'s "Stop heart beat" stands), so the job is read only when the operator says continue; NOT yet on\n'
    '     the branch: this bullet, ledger lines 188 and later, and the pass line of this pass.\n')
out = src.replace(A, NEW + A)
assert '\t' not in out
last = [l for l in out.split('\n') if l.strip()][-1]
assert last.startswith('- 2026-'), 'the file must keep a pass line last'
print('lines', len(src.split('\n')), '->', len(out.split('\n')))
if WRITE:
    bak = '/tmp/dir1/STATE.before-sync7c8e-' + time.strftime('%H%M%S', time.gmtime()) + '.md'
    shutil.copy2(P, bak)
    open(P, 'w', encoding='utf-8').write(out)
    print('WRITTEN at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
else:
    print('dry run - nothing written')
