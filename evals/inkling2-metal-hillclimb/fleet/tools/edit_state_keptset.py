#!/usr/bin/python3
"""edit_state_keptset.py <ledger line> <gbrain id> [--write]

The operator's word of 2026-12-13T09:09Z ("commit and push the 40 tok/s work ... and update the PR description table"):
flag (9) becomes ANSWERED for the form chosen (one commit of the fourteen files as measured, on the branch
`inkling2-m3uns-climb`, 4f6d1159), item 10 records it, and the queue-entry conversion stays open. Unique anchors.
"""
import os
import shutil
import sys
import time

P = '/Users/jdumay/skippy-fleet-hillclimb/RECOVERY-STATE.md'
args = sys.argv[1:]
write = '--write' in args
pos = [a for a in args if not a.startswith('--')]
assert len(pos) == 2 and pos[0].startswith('line ') and pos[1].startswith('#'), __doc__
led, gb = pos
src = open(P, encoding='utf-8').read()
out = src
n = 0


def rep(a, b):
    global out, n
    assert src.count(a) == 1, ('anchor count in the source', src.count(a), a[:90])
    assert out.count(a) == 1, ('anchor count in the evolving text', out.count(a), a[:90])
    out = out.replace(a, b)
    n += 1


# [1] item 0, flag (9): ANSWERED for the form chosen; the queue-entry conversion stays open
A1 = ('     recipe identity file); options offered: (1) fourteen core entries with agent-written messages, (2) one squashed commit of the\n'
      '     fourteen files as measured, (3) no commit until the climb ends. Until the word: no commit, no branch, no push of code; the flag\n'
      '     does not gate a profile round (c2).')
B1 = ('     recipe identity file); options offered: (1) fourteen core entries with agent-written messages, (2) one squashed commit of the\n'
      '     fourteen files as measured, (3) no commit until the climb ends.\n'
      '     ANSWERED 2026-12-13T09:09Z - the operator\'s word: "can we commit and push the 40 tok/s work while we wait and update the PR\n'
      '     description table". Taken as the word, and done in form (2): the branch `inkling2-m3uns-climb`, ONE commit `4f6d1159` on top of the\n'
      '     review branch\'s tip `d82a7913`, holding the fourteen `dspark-*.patch` files byte-identical to the ones the job applied under\n'
      '     `evals/inkling2-metal-hillclimb/climb/m3uns-c1/` plus a README and a MANIFEST (each sha256, the order, the tree `07e94090`), pushed\n'
      '     2026-12-13T09:10:11Z; AND PR #404\'s description updated (`gh pr edit` 09:10:26Z, head still `inkling2-fleet-sync`): a new section\n'
      '     "The M3 Ultra climb - a separate branch, not this PR\'s code" with 36.696 -> 40.432 tok/s (+10.189 pct paired, 6 of 6) and the\n'
      '     statement that the set is measured on the M3 Ultra only. The PR\'s own five-row table is NOT edited (its columns are one tree).\n'
      '     STILL OPEN: the conversion into numbered queue entries (option 1) - messages, placement, the two server-instrumentation patches and\n'
      '     the recipe identity file; and the depth-0 qualification of the kept set on the other five measurable devices. Nothing of the set is\n'
      '     in PR #404\'s diff and nothing was merged (ledger {led}; gbrain {gb}).').format(led=led, gb=gb)
rep(A1, B1)

# [2] item 10: the c1 close-out bullet's OPEN line
A2 = 'A pass that reads this bullet does NOT repeat a DONE step. OPEN in the climb: the c2 job (next bullet) and flag (9).'
B2 = ('A pass that reads this bullet does NOT repeat a DONE step. THE CLIMB-BRANCH COMMIT IS DONE (' + led + '; gbrain ' + gb + '):\n'
      '    the branch `inkling2-m3uns-climb` at `4f6d1159` holds the fourteen patches as measured, under\n'
      '    `evals/inkling2-metal-hillclimb/climb/m3uns-c1/`, and PR #404\'s description carries the climb\'s two-row table; the queue-entry\n'
      '    conversion stays a review decision. OPEN in the climb: the c2 job (next bullet), c3 (queued) and c4.')
rep(A2, B2)

last = [l for l in out.split('\n') if l.strip()][-1]
assert last.startswith('- 2026-'), last[:120]
print('edits:', n, 'lines', len(src.split('\n')), '->', len(out.split('\n')))
if not write:
    print('dry run only (pass --write)')
    sys.exit(0)
os.makedirs('/tmp/dir1', exist_ok=True)
shutil.copy2(P, '/tmp/dir1/STATE.before-keptset.md')
open(P, 'w', encoding='utf-8').write(out)
print('WRITTEN at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
