#!/usr/bin/python3
"""edit_state_c6sync.py - item 0: the SYNC bullet of the record refresh that carries the c6 build (tip 439b51d8).

Dry run by default; --write applies (backup in /tmp). One anchor: the previous (newest) SYNC bullet.
"""
import sys
import time

P = 'RECOVERY-STATE.md'
text = open(P, encoding='utf-8').read()

OLD = ("   - SYNC (pushed; tip `11097b48` at 21:47Z Dec 13 - HEARTBEAT REINSTATED ON THE OPERATOR'S WORD \"can you setup the hillclimb again, stop asking me.\"")
NEW = ("   - SYNC (pushed; tip `439b51d8` at 23:37Z Dec 13 - ROUND 34 c6 BUILT, GATED AND SUBMITTED ONCE: the dispatch class behind ONE switch\n"
       "     `GGML_METAL_C6_DISPATCH` (`job_bqqv0nm5gjvdptf`, submitted 2026-12-13T23:21:02Z, queued at 23:28Z; section 5 and item 10). Carried:\n"
       "     the patch in bundle `1f27d40bb9c0` (35 files), the `r34-local/gate-c6` runner and its passing log (23:14:54Z-23:16:49Z), the c6\n"
       "     maker, the reading tool `tools/m3uns_dispatch.py`, the exporter's `m3uns-dispatch` branch, EXPECT row 6, the Part A addendum of\n"
       "     23:18:11Z, trail row 22 and ledger 218; this bullet and ledger 219 are carried by the next refresh. Main `e42014a0` unchanged;\n"
       "     BRANCH CHECKS PASSED. PREVIOUS BULLET, kept:\n"
       + OLD)

assert text.count(OLD) == 1, 'anchor count %d' % text.count(OLD)
assert text.count('tip `439b51d8`') == 0, 'already recorded'
new = text.replace(OLD, NEW, 1)
assert new.count('tip `439b51d8`') == 1 and '%' not in NEW
print('lines', text.count('\n'), '->', new.count('\n'))
if '--write' in sys.argv:
    bak = '/tmp/RECOVERY-STATE.md.bak-c6sync-%d' % int(time.time())
    open(bak, 'w', encoding='utf-8').write(text)
    open(P, 'w', encoding='utf-8').write(new)
    assert open(P, encoding='utf-8').read() == new, 'read-back'
    print('backup', bak)
    print('written at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
else:
    print('DRY RUN - pass --write to apply')
