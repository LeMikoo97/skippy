#!/usr/bin/python3
"""edit_state_c8plan.py [--write] - name the c8 candidate and its next steps in RECOVERY-STATE.md (groundwork only: NO Part A, NO spec, NO submit).

Edits: REMAINING (ii) is rewritten (the candidate, its bound, why it is not a switch and not a compute fusion, the next steps in order) and the
'state written' time is the real write time; section 5 gets one newest-first paragraph above the Round 37 close-out paragraph.
Proof: only those lines change (collections.Counter).
"""
import collections
import re
import sys
import time

S = '/Users/jdumay/skippy-fleet-hillclimb/RECOVERY-STATE.md'
A5 = 'ROUND 37 (M6B-NS) CLOSED - MEASURED ON THE M6 b, REVERT, RECORDED ONLY (written 2026-12-14T12:51:51Z).'
RI = re.compile(r'\(ii\) round c8 on the M3 Ultra: ONE hypothesis with its bound from the tables in item 10 .*? \(iii\) the next M6 round after that design')


def build(text, T):
    hm = T[11:16] + 'Z'
    rem = [l for l in text.split('\n') if l.startswith('REMAINING = ')]
    assert len(rem) == 1 and '`' not in rem[0] and '%' not in rem[0]
    m = RI.search(rem[0])
    assert m and rem[0].count('(ii) round c8 on the M3 Ultra') == 1 and text.count(m.group(0)) == 1
    OLD_RI = m.group(0)
    NEW_RI = ('(ii) round c8 on the M3 Ultra - GROUNDWORK IN PROGRESS (started 13:15Z Dec 14; NO Part A yet, NO spec, NO submit): the candidate is the '
              'copy-elision tranche of 263 standalone CONT dispatches per decode compute with c6 ON = the 199 view copies of 9K plus the 64 named copies of '
              '4K (recovery-src/round34-c7-census-notes.md section 10: their readers are CONT 48, CONCAT 72, none 24, RMS_NORM 31, MUL 64; the 120 '
              'transposed copies were c7 - REVERTED - and the 13 mask-chain copies are mostly inside fused groups); bound 263 x 1.23 us = +1.370 pct '
              'INFERRED on the conservative calibration (263 x 1.90 us = +2.11 pct at the rate c6 itself measured). It is NOT a dormant switch (section 8: '
              'none is left) and it must NOT be a fusion of compute kernels (the c7 lesson: 362 fewer dispatches, -15.282 pct): the mechanism has to let a '
              'READER take a strided source or a PRODUCER write the layout so that the copy dispatch disappears without a new compute kernel. NEXT STEPS in '
              'order: (1) a census BY NAME of the 263 nodes from r34-local/count-c6/decode-graph.txt (producer, reader, the strides of the source) and a read '
              'of the kept tree builder (sync-main/.deps/llama.cpp/src/models/inkling2.cpp) and of the Metal backend support rules for strided sources - '
              'which readers already accept them: if the reader accepts a strided source the builder-side cont call is redundant and the round is '
              'builder-side (low risk); where only a kernel change would do, weigh it against the +1.370 pct; (2) ONE patch dspark-c8-copies.patch behind '
              'ONE switch; (3) the local gate on the gate host (counts only, its tokens per second never count); (4) Part A BEFORE the spec '
              '(tools/record_part_a.py), a maker modelled on tools/make_m3uns_c7.py, the EXPECT row 8 in tools/submit_m3uns.py, a reader with its own '
              'proof line and selftest, then ONE submit on macstudio-4f19n3 with its id, its reading tool and its rules written here at once; if step (1) '
              'shows that every elision needs a new compute kernel or a slower read pattern, the candidate falls below the bar: write the climb report, '
              'record that the only remaining lever is fewer bytes and tell the operator ONCE without asking; (iii) the next M6 round after that design')
    OLD_RH = re.search(r'^REMAINING = NO JOB OF THIS CAMPAIGN IS IN FLIGHT \(state written [^)]*\)\.', text, re.M).group(0)
    NEW_RH = 'REMAINING = NO JOB OF THIS CAMPAIGN IS IN FLIGHT (state written %s).' % hm
    assert text.count(A5) == 1
    NEW5 = ('ROUND c8 GROUNDWORK - THE CANDIDATE NAMED, NOTHING REGISTERED (written %s). NO job of this campaign is in flight (lab view read '
            '13:15:16Z: 29 running or queued jobs, none ours; the M3 Ultra carries another workstream job and two CI Release jobs - not touched; the M6 b '
            'carries another workstream job; the M6 a shows no running or queued row). c8 candidate: the copy-elision tranche of 263 standalone CONT '
            'dispatches per decode compute with c6 ON (199 view copies of 9K + 64 named copies of 4K; readers CONT 48, CONCAT 72, none 24, RMS_NORM 31, '
            'MUL 64 - census notes section 10), bound +1.370 pct INFERRED at the conservative 1.23 us per dispatch (+2.11 pct at 1.90 us). It is not a '
            'dormant switch and must not be a compute fusion (c7 lost 15.282 pct). Next: the by-name census, the builder and the backend strided-source '
            'rules, then ONE patch behind ONE switch, the gate, Part A BEFORE the spec, the submit. Details and the order of the steps are in the REMAINING '
            'line (ii).\n\n') % hm
    new = text.replace(A5, NEW5 + A5, 1)
    new = new.replace(OLD_RI, '\x00RI\x00', 1).replace(OLD_RH, '\x00RH\x00', 1)
    new = new.replace('\x00RI\x00', NEW_RI, 1).replace('\x00RH\x00', NEW_RH, 1)
    assert '\x00' not in new
    rem2 = [l for l in new.split('\n') if l.startswith('REMAINING = ')]
    assert len(rem2) == 1 and '`' not in rem2[0] and '%' not in rem2[0]
    co, cn = collections.Counter(text.split('\n')), collections.Counter(new.split('\n'))
    gone, added = co - cn, cn - co
    assert sum(gone.values()) == 1 and list(gone)[0].startswith('REMAINING = '), list(gone)[:2]
    assert sum(added.values()) == 3 and set(added) == {rem2[0], NEW5.rstrip('\n'), ''}, [l[:60] for l in added]
    return new


def main():
    text = open(S, encoding='utf-8').read()
    for attempt in range(6):
        T = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        new = build(text, T)
        if '--write' not in sys.argv:
            break
        open('/tmp/RECOVERY-STATE.md.bak-c8plan-%d' % int(time.time()), 'w', encoding='utf-8').write(text)   # scratch only
        open(S, 'w', encoding='utf-8').write(new)
        assert open(S, encoding='utf-8').read() == new, 'read-back'
        mt = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(__import__('os').stat(S).st_mtime))
        if mt == T:
            break
    print('lines %d -> %d | REMAINING (ii) new text %d chars | section 5 paragraph %d chars | time %s' % (
        text.count('\n'), new.count('\n'), len(NEW_RI), len(NEW5), T))
    if '--write' in sys.argv:
        assert mt == T, ('the state time must equal the real write time', T, mt)
        print('written at', T)
    else:
        print('DRY RUN - pass --write to apply')


if __name__ == '__main__':
    main()
