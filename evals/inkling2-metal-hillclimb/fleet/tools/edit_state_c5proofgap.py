#!/usr/bin/env python3
"""State-file edit: the c5 PROOF-GAP defect, disclosed before the job is read (2026-12-13T16:40Z).

The c5 spec's inline proof dump (runtime.command, inherited from the c4 spec) greps only
'IQ2XXS_MV_TUNING|MUL_MV_ID_TUNING', so the job log will carry NO FA_VEC_PICK line and the
registered V2 proof clause cannot be satisfied by this job. Dry run by default; --write rewrites
RECOVERY-STATE.md after asserting the anchor.
"""
import shutil
import sys

PATH = 'RECOVERY-STATE.md'

ANCHOR = """      and 10, the README's Round 34 section.
    - c4 - ENDED 2026-12-13T15:39:30Z, MEASURED"""

NOTE = """      and 10, the README's Round 34 section.
      DEFECT DISCLOSED BEFORE THE READ (2026-12-13T16:40Z, while the job is running): the spec's inline proof dump in `runtime.command`
      - inherited unchanged from the c4 spec, asserted only as "runtime.command changed" by the maker - greps `'IQ2XXS_MV_TUNING|MUL_MV_ID_TUNING'`
      and therefore dumps NONE of this round's `FA_VEC_PICK` lines into the job log. Checked this pass in `recovery-src/specs/m3uns-c5-m3ultra.json`:
      the command has 36 lines, `PICK` occurs 0 times, and the only proof line is `echo "KNOBPROOF tag=${t#server-} $(grep -E 'IQ2XXS_MV_TUNING|MUL_MV_ID_TUNING' ...)"`.
      Consequence, stated before any arm number is read: the registered V2 clause "the plain arm prints `FA_VEC_PICK` with `src=table` and
      `cfg=1,4`; each knob arm prints its own `FA_VEC_PICK` with `src=knob`" CANNOT be satisfied from this job's log, and the tool
      `tools/m3uns_fasweep.py 5` reports exactly that (its two proof checks fail -> INVALID). What is NOT lost: the four arms' depth-0 tok/s
      (one binary, one env leaf apart), which are read and reported as measured; what IS lost: the pipeline-side attribution of each arm's
      configuration on this device. The local gate (an M5 Max, 16:19-16:20Z) proved the mechanism and the q4_0 KV type, so the gap is the
      JOB-SIDE DUMP, not the patch. The registered rule is applied as written: V2 fails -> the round's ONE `jy rerun` is available, but the
      rerun re-uses the job's IMMUTABLE spec (`jy rerun` = a new job from an existing spec), so it cannot close the gap - burning it would
      produce the same INVALID. This is a DECISION FOR THE OPERATOR: (a) read the round as NOT MEASURED under the registration (its arm table
      reported as evidence only) and register a c5b with the proof grep widened to `FA_VEC_PICK`, or (b) take the arm table as the round's
      measurement with the gate's proof standing in for the job's, which the registration does not allow. NOTHING is decided or re-submitted
      here; the c6 hypothesis needs the operator's word on this alone.
    - c4 - ENDED 2026-12-13T15:39:30Z, MEASURED"""


def main():
    write = '--write' in sys.argv
    with open(PATH, encoding='utf-8') as fh:
        text = fh.read()
    before = text.count('\n')
    assert text.count(ANCHOR) == 1, 'anchor'
    text = text.replace(ANCHOR, NOTE)
    assert 'DEFECT DISCLOSED BEFORE THE READ' in text
    after = text.count('\n')
    print('lines %d -> %d' % (before, after))
    if not write:
        print('dry run: no write')
        return
    shutil.copyfile(PATH, '/tmp/dir1/RECOVERY-STATE.md.before-proofgap')
    with open(PATH, 'w', encoding='utf-8') as fh:
        fh.write(text)
    print('written', PATH)


if __name__ == '__main__':
    main()
