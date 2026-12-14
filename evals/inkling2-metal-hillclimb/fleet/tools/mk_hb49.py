#!/usr/bin/python3
"""mk_hb49.py - build the fleet-watch-49 prompt from the VERIFIED fleet-watch-48 file (asserted replacements only).

NO job of the campaign is in flight; round c8 is BUILT and NOT submitted (Part A recorded 2026-12-14T14:18:11Z, the patch
written, the local gate r34-local/gate-c8 running or decided). Three replacements against the 48 file:
  - the summary's head (schedule name, the lab read time, the c8 state);
  - step (4)(a): the c8 round as registered and built;
  - step (5): the schedule sentence (fleet-watch-49, successor fleet-watch-50).
Every other byte is asserted unchanged. The schedule itself is created in a later pass through the paseo CLI, never here.
usage: mk_hb49.py [--preview] [--write]     (--write creates recovery-src/heartbeat-fleet-watch-49-prompt.txt ONCE, O_EXCL, mode 600)
"""
import hashlib, os, sys

D = '/Users/jdumay/skippy-fleet-hillclimb'
SRC = D + '/recovery-src/heartbeat-fleet-watch-48-prompt.txt'
OUT = D + '/recovery-src/heartbeat-fleet-watch-49-prompt.txt'
src = open(SRC).read()
assert src.endswith('\n'); src = src[:-1]   # the stored prompt is the file minus its trailing newline
assert len(src) == 12008 and hashlib.sha256(src.encode()).hexdigest().startswith('99320418a08df723'), ('the 48 file is not the verified one', len(src))
R = [
 ('(fleet-watch-48; NO job of this campaign in flight at the 2026-12-14T12:45Z read -',
  '(fleet-watch-49; NO job of this campaign in flight at the 2026-12-14T14:30Z read; round c8 is BUILT and NOT submitted - its Part A is recorded, its patch is written, its local gate is running or decided and the state file says which -'),
 ('(a) round c8 on the M3 Ultra - after the c7 REVERT the only candidate at or above the bar left in the tables is one paper tranche of copy elisions (263 ops = +1.370 pct INFERRED; the 199 view copies +1.036 pct and the 120 tiny matmuls +0.625 pct are below it): build it as round c6 was built',
  '(a) round c8 on the M3 Ultra - the layout class, REGISTERED in Part A at 2026-12-14T14:18:11Z: the 199 copies of the mix slices per decode step disappear by layout (A1 the 79 no-op copies are not built; A2 the 120 strided slices are served by a channel-major mix result from the same two matmul operands in the other order), bound +1.04 pct INFERRED conservative, two proof counts (C8PROOF a1=79 a2=120), the swapped matmul kernel-path risk stated; its patch is recovery-src/climb-c8/dspark-c8-layout.patch behind ONE switch INKLING2_C8_LAYOUT; its local gate is r34-local/gate-c8 (run.sh, correctness.log): build the rest as round c6 was built'),
 ('THIS schedule is fleet-watch-48 (the state file\'s item 8 holds its id and creation time); its successor is fleet-watch-49 (a NEW name;',
  'THIS schedule is fleet-watch-49 (the state file\'s item 8 holds its id and creation time); its successor is fleet-watch-50 (a NEW name;'),
]
new = src
for a, b in R:
    assert new.count(a) == 1, ('anchor', a[:60], new.count(a))
    new = new.replace(a, b)
assert new.count('fleet-watch-48') == 0 and new.count('fleet-watch-49') == 2 and new.count('fleet-watch-50') == 1
assert new.count('\n') == src.count('\n')
print('prompt chars', len(new), 'sha256', hashlib.sha256(new.encode()).hexdigest()[:16], 'lines', new.count('\n') + 1)
if '--preview' in sys.argv:
    open('/tmp/hb49.preview.txt', 'w').write(new)
if '--write' in sys.argv:
    fd = os.open(OUT, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.write(fd, (new + '\n').encode()); os.close(fd)   # the file ends with ONE newline; the stored prompt is the file minus it
    assert open(OUT).read() == new + '\n'
    print('WRITTEN', OUT, 'chars', len(new))
