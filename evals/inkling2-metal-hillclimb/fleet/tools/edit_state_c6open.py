#!/usr/bin/python3
"""edit_state_c6open.py - item 10, the c1 close-out bullet's OPEN list: c6 IN FLIGHT (job_bqqv0nm5gjvdptf).

Dry run by default; --write applies (backup in /tmp). One anchor.
"""
import sys
import time

P = 'RECOVERY-STATE.md'
text = open(P, encoding='utf-8').read()
OLD = ('   c3 measured, c2 measured.\n')
NEW = ('      c3 measured, c2 measured; c6 IN FLIGHT since 2026-12-13T23:21:02Z (`job_bqqv0nm5gjvdptf`, queued at 23:28Z - the c6 bullet\n'
       '      below, BUILT, GATED AND SUBMITTED ONCE).\n')
assert text.count(OLD) == 1, 'anchor count %d' % text.count(OLD)
new = text.replace(OLD, NEW, 1)
print('lines', text.count('\n'), '->', new.count('\n'))
if '--write' in sys.argv:
    bak = '/tmp/RECOVERY-STATE.md.bak-c6open-%d' % int(time.time())
    open(bak, 'w', encoding='utf-8').write(text)
    open(P, 'w', encoding='utf-8').write(new)
    assert open(P, encoding='utf-8').read() == new, 'read-back'
    print('written at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
else:
    print('DRY RUN - pass --write to apply')
