#!/usr/bin/python3
"""edit_state_opword2348.py - item 10: the operator's restated word of 2026-12-13T23:48Z (the loop: submit, heartbeat, analyse, continue).

Dry run by default; --write applies (backup in /tmp). One anchor: the last line of the 21:45Z operator-word bullet in item 10.
"""
import sys
import time

P = 'RECOVERY-STATE.md'
text = open(P, encoding='utf-8').read()
now = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
OLD = ('      (a model-file precision change, a protocol change, merging into PR #404, the M1 Ultra node rule, the M6 target) and the four flags.\n')
NEW = OLD + (
    '      RESTATED BY THE OPERATOR 2026-12-13T23:48Z (read and answered "Understood" at 23:48Z; recorded %s): "The way I want you to work\n'
    '      is to continue the hilclimbing. when you schedule a jy job, you monitor with a heartbeat. when the job returns, you analyse and\n'
    '      continue climbing." -> the loop is the registered one and changes nothing in the registration: submit ONCE, watch with the heartbeat\n'
    '      while the job is queued or running, read and decide when it returns, record, then register and build the next round - decide, act,\n'
    '      report. It is carried into the fleet-watch-43 prompt: `tools/mk_hb43.py <lab view> [--preview] [--write]` builds that prompt from the\n'
    '      verified 42 file by asserted replacements once the 42 schedule has 8 runs (its --preview passed on the 00:30Z lab view of 2026-12-14);\n'
    '      the successor is then created, verified with `tools/verify_hb.py`, and 4b48c602 deleted as the last step of that pass (item 8).\n' % now)
assert text.count(OLD) == 1, 'anchor count %d' % text.count(OLD)
assert 'RESTATED BY THE OPERATOR 2026-12-13T23:48Z' not in text, 'already recorded'
new = text.replace(OLD, NEW, 1)
assert '%' not in NEW
print('lines', text.count('\n'), '->', new.count('\n'))
if '--write' in sys.argv:
    bak = '/tmp/RECOVERY-STATE.md.bak-opword-%d' % int(time.time())
    open(bak, 'w', encoding='utf-8').write(text)
    open(P, 'w', encoding='utf-8').write(new)
    assert open(P, encoding='utf-8').read() == new, 'read-back'
    print('written at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
else:
    print('DRY RUN - pass --write to apply (the write time would be %s)' % now)
