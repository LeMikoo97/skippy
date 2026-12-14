#!/usr/bin/python3
"""edit_state_fw43sync.py - item 0: the SYNC bullet of the record refresh that carries the heartbeat succession (tip bb9fcca9).

Dry run by default; --write applies (backup in /tmp). One anchor: the previous (newest) SYNC bullet.
"""
import sys
import time

P = 'RECOVERY-STATE.md'
text = open(P, encoding='utf-8').read()
OLD = ("   - SYNC (pushed; tip `439b51d8` at 23:37Z Dec 13 - ROUND 34 c6 BUILT, GATED AND SUBMITTED ONCE: the dispatch class behind ONE switch")
NEW = ("   - SYNC (pushed; tip `bb9fcca9` at 01:19Z Dec 14 - HEARTBEAT SUCCESSION: fleet-watch-43 `8340e3d8` created 2026-12-14T01:16:34Z at the 8th run of\n"
       "     fleet-watch-42 `4b48c602` and VERIFIED 01:16:50Z (cron */15 UTC, maxRuns 14, runs 0, first fire 01:30Z, expiring 2026-12-14T07:16:34Z;\n"
       "     prompt `recovery-src/heartbeat-fleet-watch-43-prompt.txt`, 11533 chars, sha256 5926f6d5...; built by `tools/mk_hb43.py`); the predecessor\n"
       "     was DELETED 2026-12-14T01:20:16Z as the last step of that pass. Carried: state items 5, 8 and 10 with the creation (the deletion marked\n"
       "     PENDING at that write), Part B 01:17:52Z, ledger 220, the operator's restated word of 23:48Z, the status-only pass lines and the five new\n"
       "     tools; the deletion time, this bullet and ledger 222 are carried by the next refresh. Main moved to `4757261a` by others (was `e42014a0`;\n"
       "     not this campaign's push); BRANCH CHECKS PASSED. PREVIOUS BULLET, kept:\n"
       + OLD)
assert text.count(OLD) == 1, 'anchor count %d' % text.count(OLD)
assert text.count('tip `bb9fcca9`') == 0, 'already recorded'
new = text.replace(OLD, NEW, 1)
assert new.count('tip `bb9fcca9`') == 1 and '%' not in NEW
print('lines', text.count('\n'), '->', new.count('\n'))
if '--write' in sys.argv:
    bak = '/tmp/RECOVERY-STATE.md.bak-fw43sync-%d' % int(time.time())
    open(bak, 'w', encoding='utf-8').write(text)
    open(P, 'w', encoding='utf-8').write(new)
    assert open(P, encoding='utf-8').read() == new, 'read-back'
    print('backup', bak)
    print('written at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
else:
    print('DRY RUN - pass --write to apply')
