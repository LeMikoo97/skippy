#!/usr/bin/env python3
"""State editor: round 34 climb round c5 REGISTERED in Part A (2026-12-13T16:08Z).

Three edits, unique anchors, dry run by default, --write applies, backup to /tmp/dir1,
last-line pass-line assertion. Round c5 is a registration only: nothing is built, nothing
is submitted, and the c4 result and the standing number are untouched.
"""
import os
import shutil
import sys

P = '/Users/jdumay/skippy-fleet-hillclimb/RECOVERY-STATE.md'

A1 = ('it again); Part B 15:46:39Z; trail row c4 measured; ledger line 200; gbrain #1539. NEXT: c5 (Part A first, then its spec and ONE submit),\n'
      'bounded by FLASH_ATTN_EXT.')
B1 = ('it again); Part B 15:46:39Z; trail row c4 measured; ledger line 200; gbrain #1539. NEXT: c5 - REGISTERED IN PART A at 2026-12-13T16:08Z\n'
      '(the `FLASH_ATTN_EXT` bound, rank 2 of the c3 table: the vec kernel\'s decode configuration, one hypothesis, three legal decode configurations through ONE\n'
      'measurement switch, bar +1.0 pct, nothing built and nothing submitted yet); its switch, its local gate, its spec and ONE submit are the next steps.\n'
      'bounded by FLASH_ATTN_EXT.')

A2 = ('OPEN in the climb: c5 (Part A first, then its spec and ONE submit), c4 measured and its family closed,')
B2 = ('OPEN in the climb: c5 REGISTERED in Part A 2026-12-13T16:08Z (the flash-attention vec kernel\'s decode configuration on this node; the hypothesis, the\n'
      '     bound, the arms and the rule are fixed; the switch, its local gate, its spec and ONE submit are next), c4 measured and its family closed,')

A3 = '    - c4 - ENDED 2026-12-13T15:39:30Z, MEASURED (a sweep round, no verdict, standing stays 40.432; the history of the submission is this bullet):'
B3 = ('    - c5 - REGISTERED 2026-12-13T16:08Z, NOTHING BUILT, NOTHING SUBMITTED (record/FLEET.md, the entry immediately above Round 36; source\n'
      '      `recovery-src/round34-c5-partA.md`): the SECOND-ranked c3 bound, `FLASH_ATTN_EXT` on `node_89` - 48 launches per token, 38.18 us mean, 1.833 ms raw\n'
      '      (7.4 pct of T = 24.792 ms) and 1.191 ms corrected (4.8 pct). One hypothesis: the vec kernel\'s decode configuration (`ne=128,24,1,1` is dk=128 dv=128,\n'
      '      24 heads, ONE query row, so `use_vec` is true and the half4x4 branch runs; the table gives family 9 / q4_0 / 128x128 / decode `{Q=1, NE=4}` and the\n'
      '      legal decode set is NE 1, 2, 4) is not the fastest of its legal set: at least one of (1,1) and (1,2) lifts its arm\'s depth-0 mean by at least 1.0 pct over\n'
      '      the plain arm. Bound: a quarter off the launch = +1.2 pct (corrected) to +1.9 pct (raw), half = +2.4 to +3.7 pct. Arms: plain `sweep-d0` (the table\'s\n'
      '      (1,4)), `ne1` (1,1), `ne2` (1,2) and the POSITIVE CONTROL `ne4` (1,4 forced through the knob, must reproduce the plain arm within +-1.0 pct), two runs each.\n'
      '      Candidate = the c1 tree + ONE measurement switch `GGML_METAL_FA_VEC_CFG=<Q>,<NE>` (unset it changes nothing) that also prints the RESOLVED line\n'
      '      `FA_VEC_PICK family= dtype= dk=128 dv=128 ne11_b= ne01_b= cfg= src=table|knob`; NO kernel change, NO table row change, NO harness change. Local gate\n'
      '      `r34-local/gate-c5` before the submit; its tokens/s never count. Reading tool `tools/m3uns_fasweep.py 5 --write`, to be written and self-tested before the\n'
      '      job is read. NO verdict: a sweep round keeps nothing.\n'
      + A3)

def main():
    write = '--write' in sys.argv
    src = open(P).read()
    out = src
    for a, b in ((A1, B1), (A2, B2), (A3, B3)):
        if out.count(a) != 1:
            print('ANCHOR PROBLEM (%d occurrences): %r' % (out.count(a), a[:90]))
            return 1
        out = out.replace(a, b, 1)
    last = [l for l in out.split('\n') if l.strip()][-1]
    if not last.startswith('- 2026-'):
        print('LAST LINE IS NOT A PASS LINE: %r' % last[:80])
        return 1
    print('lines %d -> %d' % (src.count('\n'), out.count('\n')))
    print('c5 mentions added: %d' % (out.count('c5 - REGISTERED') + out.count('c5 REGISTERED') + out.count('climb round c5')))
    if not write:
        print('DRY RUN (pass --write)')
        return 0
    os.makedirs('/tmp/dir1', exist_ok=True)
    shutil.copy(P, '/tmp/dir1/RECOVERY-STATE.md.before-c5reg')
    open(P, 'w').write(out)
    assert open(P).read() == out
    print('WROTE %s' % P)
    return 0

if __name__ == '__main__':
    sys.exit(main())
