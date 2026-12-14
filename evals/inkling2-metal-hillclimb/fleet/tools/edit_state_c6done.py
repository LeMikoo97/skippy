#!/usr/bin/python3
"""edit_state_c6done.py - item 10: the c6 bullet gets its COMMITTED AND RECORDED paragraph (the kept patch as ONE climb-branch commit,
the Part B entry, gbrain, the README section) and the next round's status.

Dry run by default; --write applies (backup in /tmp). One anchor: the c5 bullet head that follows the c6 bullet. The commit id is read
from recovery-src/climb-c6/COMMIT.txt and the Part B time from record/FLEET.md - nothing typed by hand.
"""
import json
import os
import re
import sys
import time

os.chdir('/Users/jdumay/skippy-fleet-hillclimb')
P = 'RECOVERY-STATE.md'
text = open(P, encoding='utf-8').read()

commit = open('recovery-src/climb-c6/COMMIT.txt').read().split()[0]
assert re.match(r'^[0-9a-f]{40}$', commit) and commit.startswith('bf87613f'), commit
fleet = open('record/FLEET.md', encoding='utf-8').read()
head = re.search(r'^#### Round 34 c6 - MEASURED AND KEPT: .*?\(written (\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)\)$', fleet, re.M)
assert head, 'the Part B entry of the c6 verdict is not in FLEET.md'
partb = head.group(1)
r = json.load(open('record/results/m3uns-c6-m3ultra-1f27d40bb9c0.json'))
assert r['decision'] == 'KEPT'
c6 = r['means']['c6_d0']
remote = os.popen("git -C /Users/jdumay/code/skippy ls-remote origin refs/heads/inkling2-m3uns-climb").read().split()[0]
assert remote == commit, ('the remote tip of the climb branch is not the c6 commit', remote)

ANCHOR = '    - c5 - REGISTERED 2026-12-13T16:07Z'
assert text.count(ANCHOR) == 1, 'anchor count %d' % text.count(ANCHOR)
assert text.count('COMMITTED AND RECORDED (the 04:45Z pass') == 0, 'already recorded'
PARA = (
    "      COMMITTED AND RECORDED (the 04:45Z pass, run 9f40357d): ONE commit `%s` on `inkling2-m3uns-climb` on top of the kept set's `4f6d1159`, pushed\n"
    "      2026-12-14T04:58Z and read back as the remote tip (three files under evals/inkling2-metal-hillclimb/climb/m3uns-c6: the patch as measured -\n"
    "      sha256 3a776a38219..., 45878 bytes - a MANIFEST.json and a README.md whose numbers come from the result file; built by\n"
    "      `tools/climb_commit_c6.py` with git's plumbing on a temporary index - no worktree, no checkout, no local branch, the main checkout untouched; a\n"
    "      copy of the three files in recovery-src/climb-c6/). THE KEPT STATE IS NOW THE KEPT SET + THIS PATCH WITH `GGML_METAL_C6_DISPATCH` NON-ZERO.\n"
    "      Part B 'Round 34 c6 - MEASURED AND KEPT' recorded %s; gbrain two facts (the verdict, the commit); the README Round 34 c6 section\n"
    "      written 2026-12-14T05:02:06Z. The standing number is %.3f tok/s at depth 0 (round zero 36.696: +15.143 pct; the target 55.044 needs 30.3 pct\n"
    "      more - INFERRED arithmetic 55.044 / %.3f - 1). NEXT ROUND c7: NOT REGISTERED YET - ONE hypothesis with its bound FROM the decided round's tables,\n"
    "      in Part A BEFORE its spec (see section 5: nothing in flight).\n"
) % (commit[:8], partb, c6, c6)
new = text.replace(ANCHOR, PARA + ANCHOR, 1)
assert '%' not in PARA and new.count('COMMITTED AND RECORDED (the 04:45Z pass') == 1
print('lines', text.count('\n'), '->', new.count('\n'))
if '--write' in sys.argv:
    bak = '/tmp/RECOVERY-STATE.md.bak-c6done-%d' % int(time.time())
    open(bak, 'w', encoding='utf-8').write(text)
    open(P, 'w', encoding='utf-8').write(new)
    assert open(P, encoding='utf-8').read() == new, 'read-back'
    print('backup', bak)
    print('written at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
else:
    print('DRY RUN - pass --write to apply')
