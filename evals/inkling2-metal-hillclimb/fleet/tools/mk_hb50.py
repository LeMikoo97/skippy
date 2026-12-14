#!/usr/bin/python3
"""mk_hb50.py - build the fleet-watch-50 prompt from the VERIFIED fleet-watch-49 file (asserted replacements only).

ONE job of the campaign has been submitted ONCE (round c8 job_ac1hns9zk1wgb2w, 2026-12-14T15:25:35Z) and is never submitted
again; the state file says at each pass whether it is queued, running or ended and whether its close-out is done. Three
replacements against the 49 file:
  - the summary's head (schedule name, the job in flight);
  - step (4)(a): the c8 round as submitted, with its reader and its proof rule, and what follows its verdict;
  - step (5): the schedule sentence (fleet-watch-50, successor fleet-watch-51).
Every other byte is asserted unchanged. The schedule itself is created in a later pass through the paseo CLI, never here.
usage: mk_hb50.py [--preview] [--write]     (--write creates recovery-src/heartbeat-fleet-watch-50-prompt.txt ONCE, O_EXCL, mode 600)
"""
import hashlib, os, sys

D = '/Users/jdumay/skippy-fleet-hillclimb'
SRC = D + '/recovery-src/heartbeat-fleet-watch-49-prompt.txt'
OUT = D + '/recovery-src/heartbeat-fleet-watch-50-prompt.txt'
src = open(SRC).read()
assert src.endswith('\n'); src = src[:-1]   # the stored prompt is the file minus its trailing newline
assert len(src) == 12513 and hashlib.sha256(src.encode()).hexdigest().startswith('8eff955436e5d033'), ('the 49 file is not the verified one', len(src))
R = [
 ('(fleet-watch-49; NO job of this campaign in flight at the 2026-12-14T14:30Z read; round c8 is BUILT and NOT submitted - its Part A is recorded, its patch is written, its local gate is running or decided and the state file says which -',
  '(fleet-watch-50; ONE job of this campaign has been submitted and is never submitted again - round c8 job_ac1hns9zk1wgb2w on the M3 Ultra, once, at 2026-12-14T15:25:35Z; at each pass the state file says whether it is queued, running or ended and whether its close-out is done -'),
 ('THIS schedule is fleet-watch-49 (the state file\'s item 8 holds its id and creation time); its successor is fleet-watch-50 (a NEW name;',
  'THIS schedule is fleet-watch-50 (the state file\'s item 8 holds its id and creation time); its successor is fleet-watch-51 (a NEW name;'),
]
new = src
for a, b in R:
    assert new.count(a) == 1, ('anchor', a[:60], new.count(a))
    new = new.replace(a, b)
A = '(a) round c8 on the M3 Ultra - the layout class, REGISTERED in Part A at 2026-12-14T14:18:11Z:'
B = 'submit ONCE on macstudio-4f19n3 and write its id, its reading tool and its rules into the state file at once.'
assert new.count(A) == 1 and new.count(B) == 1, ('the (4)(a) anchors', new.count(A), new.count(B))
i, j = new.index(A), new.index(B) + len(B)
assert 500 < j - i < 1500, ('the (4)(a) span', j - i)
NEW_A = ('(a) round c8 on the M3 Ultra - the layout class, REGISTERED in Part A at 2026-12-14T14:18:11Z with its ADDENDUM at 15:16:22Z (the local gate '
         'MEASURED the proof counts a1=117 a2=24 and 101 fewer dispatches per decode step; bound +0.53 pct INFERRED conservative, below the bar: a measurement '
         'that decides): it is BUILT, GATED, READ and SUBMITTED ONCE - job_ac1hns9zk1wgb2w, bundle a09550286976, patch recovery-src/climb-c8/dspark-c8-layout.patch '
         'behind ONE switch INKLING2_C8_LAYOUT, reader tools/m3uns_c8.py 8 (proof rule: one distinct C8PROOF line a1=117 a2=24 n_tokens=1 in every c8 depth-0 run, '
         'anything else INVALID). NEVER submit, rebuild or resubmit it: status only until it ends, then its close-out as step (3) says; if it is not KEPT the dispatch '
         'class is CLOSED and the NEXT round on the M3 Ultra is none - go to the climb report below.')
new = new[:i] + NEW_A + new[j:]
assert new.count('fleet-watch-49') == 0 and new.count('fleet-watch-50') == 2 and new.count('fleet-watch-51') == 1
assert 'a1=79' not in new and '+1.04' not in new and '14:30Z read' not in new
assert new.count('\n') == src.count('\n')
print('prompt chars', len(new), 'sha256', hashlib.sha256(new.encode()).hexdigest()[:16], 'lines', new.count('\n') + 1)
if '--preview' in sys.argv:
    open('/tmp/hb50.preview.txt', 'w').write(new)
if '--write' in sys.argv:
    fd = os.open(OUT, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.write(fd, (new + '\n').encode()); os.close(fd)   # the file ends with ONE newline; the stored prompt is the file minus it
    assert open(OUT).read() == new + '\n'
    print('WRITTEN', OUT, 'chars', len(new))
