#!/usr/bin/python3
"""repair_state_c7reprio.py [--write] - put back the two paragraphs that edit_state_c7reprio.py inserted at the wrong offsets.

That editor applied its three insertions from the FRONT (operator words, item 10, section 5) while using offsets of the original text, so the
item-10 paragraph and the section-5 paragraph landed len(previous insertions) characters too early, each splitting one line. No text was
lost. This script removes the two paragraphs where they are (re-joining the split lines), inserts them right after their headings, and
proves each re-joined line against the backup taken before that write. Dry run by default.
"""
import glob
import re
import sys
import time

P = 'RECOVERY-STATE.md'
S5 = 'REPRIORITY OF c7 - THE LIVE JOB IS `job_m82zfz49dvmrh3v` (written 2026-12-14T11:03:48Z).'
E5 = 'Records: recovery-src/m3uns-c7-m3ultra-reprio.json, ledger 235, Part B.'
S10 = ('REPRIORITY (operator word 2026-12-14T10:54Z "Bump priority here a bit so we can get some time on it"; written 2026-12-14T11:03:48Z): '
       'round c7\'s LIVE job is')
E10 = 'The M6 b question stays OPEN.'
t = open(P, encoding='utf-8').read()
assert t.count(S5) == 1 and t.count(S10) == 1, (t.count(S5), t.count(S10))
baks = sorted(glob.glob('/tmp/RECOVERY-STATE.md.bak-c7reprio-*'))
assert baks, 'the backup taken before the flawed write is needed to prove the re-joined lines'
bak = open(baks[-1], encoding='utf-8').read()
assert 'REPRIORITY OF c7' not in bak and 'OPERATOR WORDS of 2026-12-14T10:54Z' not in bak


def line_at(x, i):
    a = x.rfind('\n', 0, i) + 1
    b = x.find('\n', i)
    return x[a:b if b >= 0 else len(x)]


# (1) the section-5 paragraph: inserted INSIDE a line, followed by its own blank line
s5 = t.index(S5)
e5 = t.index(E5, s5) + len(E5)
P5 = t[s5:e5]
n5 = P5.count('\n')
assert t[s5 - 1] != '\n' and t[e5:e5 + 2] == '\n\n' and 8 <= n5 <= 20, (t[e5:e5 + 2], n5)
split5 = line_at(t, s5 - 1)
head5 = split5[:split5.index(S5)]
tail5 = t[e5 + 2:t.find('\n', e5 + 2)]
assert bak.count(head5 + tail5) == 1, 'the re-joined line is not the original one'
t2 = t[:s5] + t[e5 + 2:]
assert t2.count('\n') == t.count('\n') - (n5 + 2) and t2[t2.index(head5):].startswith(head5 + tail5)
# (2) the item-10 paragraph: inserted BETWEEN the two halves of a line, each half now on its own line
s10 = t2.index(S10)
e10 = t2.index(E10, s10) + len(E10)
P10 = t2[s10:e10]
n10 = P10.count('\n')
assert t2[s10 - 1] == '\n' and t2[e10] == '\n' and t2[e10 + 1] != '\n' and 3 <= n10 <= 12, n10
head10 = line_at(t2, s10 - 2)
tail10 = line_at(t2, e10 + 1)
assert bak.count(head10 + tail10) == 1, 'the re-joined line is not the original one'
t3 = t2[:s10 - 1] + t2[e10 + 1:]
assert t3.count('\n') == t2.count('\n') - (n10 + 2) and S5 not in t3 and S10 not in t3
# (3) insert each right after its heading, from the back of the file
m10 = list(re.finditer(r'^(?:## )?10\. ROUND 34[^\n]*\n', t3, re.M))
assert len(m10) == 1, len(m10)
e = m10[0].end()
t4 = t3[:e] + '\n' + P10 + '\n' + t3[e:]
m5 = list(re.finditer(r'^## 5\. Jobs \(state read [^)\n]*\)\n\n', t4, re.M))
assert len(m5) == 1, len(m5)
i5 = m5[0].end()
assert t4[i5:].startswith('IN FLIGHT (read 2026-12-14T08:22:08Z): climb round c7')
new = t4[:i5] + P5 + '\n\n' + t4[i5:]
assert new.count('\n') == t.count('\n'), 'the repair must not change the line count'
# the proof: t3 (both paragraphs removed, the two lines re-joined) must equal the backup plus the operator-words paragraph (inserted
# correctly at the time) plus the edits written since (the REMAINING line, two pass lines, the section-5 heading time)
from collections import Counter
S1 = 'OPERATOR WORDS of 2026-12-14T10:54Z (read during the 10:45Z pass):'
E1 = 'Nothing is registered for the M6.'
assert t3.count(S1) == 1 and t3.count(E1) == 1
s1 = t3.index(S1)
p1 = t3[s1:t3.index(E1, s1) + len(E1)]
assert t3[s1 + len(p1):].startswith('\nOPERATOR ANSWERS of 2026-12-11 (read 05:13Z;') and t3[s1 - 1] == '\n'
c3 = Counter(t3.split('\n'))
for l in p1.split('\n'):
    c3[l] -= 1
cb = Counter(bak.split('\n'))
more = list((c3 - cb).elements())
less = list((cb - c3).elements())
assert len(more) <= 4 and len(less) <= 2, (len(more), len(less))
assert sum(l.startswith('REMAINING = ') for l in more) == 1 and sum(l.startswith('REMAINING = ') for l in less) == 1
assert all(l.startswith('- 2026-12-14T11:') or l.startswith('REMAINING = ') or l.startswith('## 5. Jobs (state read ') for l in more)
assert all(l.startswith('REMAINING = ') or l.startswith('## 5. Jobs (state read ') for l in less)
print('proof: besides the operator-words paragraph, the text differs from the pre-write backup only in the REMAINING line, %d pass lines and the heading time'
      % sum(l.startswith('- 2026-') for l in more))
print('split line (section 5 paragraph was inside it): %d + %d chars; re-joined line found in the backup' % (len(head5), len(tail5)))
print('split line (item 10 paragraph was inside it): %d + %d chars; re-joined line found in the backup' % (len(head10), len(tail10)))
print('section 5 paragraph now at line %d; item 10 paragraph now at line %d | lines %d (unchanged)' % (
    new[:new.index(S5)].count('\n') + 1, new[:new.index(S10)].count('\n') + 1, new.count('\n')))
if '--write' in sys.argv:
    bk = '/tmp/RECOVERY-STATE.md.bak-repair-%d' % int(time.time())
    open(bk, 'w', encoding='utf-8').write(t)
    open(P, 'w', encoding='utf-8').write(new)
    assert open(P, encoding='utf-8').read() == new
    print('backup', bk)
    print('written at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
else:
    print('DRY RUN - pass --write to apply')
