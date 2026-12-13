#!/usr/bin/python3
"""Item 0 SYNC bullet of the push of 2026-12-13T09:11:31Z (tip cee19f0d; the climb branch 4f6d1159). Usage: edit_state_synccee1.py [--write]"""
import sys, time, shutil
P = '/Users/jdumay/skippy-fleet-hillclimb/RECOVERY-STATE.md'
WRITE = '--write' in sys.argv
src = open(P, encoding='utf-8').read()
A = '   - SYNC (pushed; tip `d82a7913` at 08:31:13Z Dec 13 - HEARTBEAT REINSTATED'
assert src.count(A) == 1, src.count(A)
NEW = (
    '   - SYNC (pushed; tip `cee19f0d` at 09:11:31Z Dec 13, and the NEW climb branch `inkling2-m3uns-climb` at `4f6d1159` pushed\n'
    '     09:10:11Z - THE KEPT SET COMMITTED, one commit, under `evals/inkling2-metal-hillclimb/climb/m3uns-c1/`, and PR #404\'s\n'
    '     description updated with a separate climb section: the operator\'s word of 09:09Z, flag (9) answered in form (2) - Part B\n'
    '     09:10:51Z, ledger lines 190-191, gbrain #1530, the trail row, the state file item 0 flag (9) and item 10, the README Round 34\n'
    '     commit paragraph, `tools/edit_state_keptset.py`; main `ab26ce28` unchanged; BRANCH CHECKS PASSED; the PR\'s own table and diff\n'
    '     unchanged and nothing merged; NOT yet on the branch: this bullet, ledger line 192 and later, and the pass line of this pass.\n')
out = src.replace(A, NEW + A)
assert '\t' not in out
last = [l for l in out.split('\n') if l.strip()][-1]
assert last.startswith('- 2026-'), 'the file must keep a pass line last'
print('lines', len(src.split('\n')), '->', len(out.split('\n')))
if WRITE:
    bak = '/tmp/dir1/STATE.before-synccee1-' + time.strftime('%H%M%S', time.gmtime()) + '.md'
    shutil.copy2(P, bak)
    open(P, 'w', encoding='utf-8').write(out)
    print('WRITTEN at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
else:
    print('dry run - nothing written')
