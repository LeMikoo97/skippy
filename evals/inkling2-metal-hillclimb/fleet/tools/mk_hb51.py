#!/usr/bin/python3
"""mk_hb51.py - build the fleet-watch-51 prompt from the VERIFIED fleet-watch-50 file (asserted replacements only).

Written at the 17:00Z pass of 2026-12-14 (the c8 job RUNNING), BEFORE the creation pass, so that the creation pass only
selects texts, writes the file, creates, verifies and deletes. THREE replacements against the 50 file:
  - the summary's head: the whole text from '(fleet-watch-50;' to its closing ' -' comes from the HEAD file, because the
    job state (running, or ended and closed out with its verdict) is known only at the creation pass;
  - step (4)(a): the c8 text from its first words to 'go to the climb report below.' comes from the STEP4A file (what
    follows the verdict depends on the verdict);
  - step (5): the schedule sentence (fleet-watch-51, successor fleet-watch-52).
Every other byte is asserted unchanged. The schedule itself is created in a later pass through the paseo CLI, never here.
The HEAD and STEP4A texts are written by the pass that creates the schedule, with every number read from the state file
or a result file (never from memory); both files end with ONE newline or none.
usage: mk_hb51.py <head file> <step4a file> [--preview] [--write]
  --write creates recovery-src/heartbeat-fleet-watch-51-prompt.txt ONCE (O_EXCL, mode 600) and refuses once the creation
  reply recovery-src/hb51-create.json exists (after the creation the prompt must not change).
"""
import hashlib, os, sys

D = '/Users/jdumay/skippy-fleet-hillclimb'
SRC = D + '/recovery-src/heartbeat-fleet-watch-50-prompt.txt'
OUT = D + '/recovery-src/heartbeat-fleet-watch-51-prompt.txt'
CREATED = D + '/recovery-src/hb51-create.json'

args = [a for a in sys.argv[1:] if not a.startswith('--')]
assert len(args) == 2, __doc__
head = open(args[0]).read().rstrip('\n')
s4a = open(args[1]).read().rstrip('\n')

src = open(SRC).read()
assert src.endswith('\n'); src = src[:-1]   # the stored prompt is the file minus its trailing newline
assert len(src) == 12478 and hashlib.sha256(src.encode()).hexdigest().startswith('a71c9a14c41d9058'), ('the 50 file is not the verified one', len(src))

OLD_HEAD = ('(fleet-watch-50; ONE job of this campaign has been submitted and is never submitted again - round c8 job_ac1hns9zk1wgb2w on the M3 Ultra, '
            'once, at 2026-12-14T15:25:35Z; at each pass the state file says whether it is queued, running or ended and whether its close-out is done -')
OLD_5 = ('THIS schedule is fleet-watch-50 (the state file\'s item 8 holds its id and creation time); its successor is fleet-watch-51 (a NEW name;')
NEW_5 = ('THIS schedule is fleet-watch-51 (the state file\'s item 8 holds its id and creation time); its successor is fleet-watch-52 (a NEW name;')
A = '(a) round c8 on the M3 Ultra - the layout class, REGISTERED in Part A at 2026-12-14T14:18:11Z with its ADDENDUM at 15:16:22Z'
B = 'go to the climb report below.'

# the new texts must be shaped like the ones they replace
assert head.startswith('(fleet-watch-51;') and head.endswith(' -') and '\n' not in head, ('the head', head[:40], head[-10:])
assert 'job_ac1hns9zk1wgb2w' in head and 'fleet-watch-50' not in head and 'fleet-watch-52' not in head, 'the head must name the once-submitted job and no other schedule'
assert s4a.startswith(A) and s4a.endswith(B) and '\n' not in s4a, ('the (4)(a) text', s4a[:60], s4a[-40:])
assert 'fleet-watch-5' not in s4a and '%' not in head and '%' not in s4a

for a in (OLD_HEAD, OLD_5, A, B):
    assert src.count(a) == 1, ('anchor', a[:50], src.count(a))

new = src.replace(OLD_HEAD, head).replace(OLD_5, NEW_5)
# the span is located on the text AFTER the head replacement: the head changes the length, so indices taken on src would be stale
for a in (A, B):
    assert new.count(a) == 1, ('anchor after the head replacement', a[:50], new.count(a))
i, j = new.index(A), new.index(B) + len(B)
assert 500 < j - i < 1500, ('the (4)(a) span', j - i)
assert i > len(head) and new.index(NEW_5) > j, 'the span must sit after the summary and before step (5)'
new = new[:i] + s4a + new[j:]
assert new[new.index(A):new.index(A) + len(s4a)] == s4a and new.count(s4a) == 1, 'the (4)(a) text is not in place exactly once'
assert new[new.index(head):new.index(head) + len(head)] == head and new.count(head) == 1, 'the head is not in place exactly once'
assert new.count('fleet-watch-50') == 0, ('the old name left', new.count('fleet-watch-50'))
assert new.count('fleet-watch-51') == 2 and new.count('fleet-watch-52') == 1, (new.count('fleet-watch-51'), new.count('fleet-watch-52'))
assert new.count('\n') == src.count('\n')
assert len(new) < len(src) + 1600, ('the prompt grows by more than 1600 chars', len(new) - len(src))   # 19:06Z: the operator word of 19:03Z and the c9 plan need room (growth 1450)
print('prompt chars', len(new), '(was', len(src), ') sha256', hashlib.sha256(new.encode()).hexdigest()[:16], 'lines', new.count('\n') + 1)
if '--preview' in sys.argv:
    open('/tmp/hb51.preview.txt', 'w').write(new)
    print('PREVIEW /tmp/hb51.preview.txt')
if '--write' in sys.argv:
    assert not os.path.exists(CREATED), 'the schedule is already created: the prompt file must not change'
    fd = os.open(OUT, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.write(fd, (new + '\n').encode()); os.close(fd)   # the file ends with ONE newline; the stored prompt is the file minus it
    assert open(OUT).read() == new + '\n'
    print('WRITTEN', OUT, 'chars', len(new))
