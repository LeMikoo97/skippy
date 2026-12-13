#!/usr/bin/env python3
"""State-file edit: round 34 c5b registered and submitted (the 19:28Z pass on the operator's word).

Dry run by default; --write rewrites RECOVERY-STATE.md after asserting every anchor.
Adds the section-5 IN FLIGHT paragraph, updates the jobs line, the item-10 OPEN line and inserts a
c5b bullet above the c5 bullet. The heartbeat (item 8) is edited by tools/edit_state_hb41.py once the
new schedule is verified.
"""
import shutil
import sys

PATH = 'RECOVERY-STATE.md'

INFLIGHT = """IN FLIGHT (read 2026-12-13T19:30:15Z): climb round c5b - the SAME `FLASH_ATTN_EXT` vec-kernel decode-configuration question as c5,
re-registered on the operator's word "Rerun it" (2026-12-13T19:28Z) with the proof line in the job log - `job_cc3nmk01cea1gjc` (name
`skippy-inkling2-m3uns-c5b-m3ultra-8e12995bd9f6`, bundle `8e12995bd9f6` REUSED byte for byte: the fourteen patches plus
`dspark-favec-knob.patch` LAST, the c2 harness, no new patch and no harness change; candidate tree `dbabaffccd08` on rev `c1d8ffcd`; budget
14400 s), submitted ONCE 2026-12-13T19:30:05Z by `tools/submit_m3uns.py 5b --write` after its EXPECT row (`5b`) and its spec
(`tools/make_m3uns_c5b.py --write`, dry run first: EXACTLY FOUR leaves changed against the c5 spec - name, runtime.command,
env.INKLING2_CANDIDATE, flags.candidate - every bundle chunk and the digest unchanged; the command is one line different, its proof `grep`
gaining `FA_VEC_PICK`, and `bash -n` clean). QUEUED at this read. Arms unchanged: plain `sweep-d0` + `ne1` (1,1) + `ne2` (1,2) + the control
`ne4` (1,4), two runs each; bar +1.0 pct; bound 1.833 ms raw / 1.191 ms corrected per token; control outside +-1.0 pct -> INVALID. A
MEASUREMENT SWEEP: no verdict, the standing number stays 40.432. Reading tool `tools/m3uns_fasweep.py 5b` (generalised to a round label).
c5's job stays INVALID AS REGISTERED with its ONE rerun UNSPENT.

"""

JOBS_OLD = ('- 84 jobs, 84 succeeded, 0 failed, 0 running, 0 queued (c5 `job_0f2wvzv9bzhr3e6` ended 2026-12-13T17:04:00Z, INVALID as '
            'registered; c4 ended MEASURED 2026-12-13T15:39:30Z; c3 ended MEASURED 2026-12-13T14:04:46Z), 0 UNKNOWN (read '
            '2026-12-13T17:15Z).')
JOBS_NEW = ('- 85 jobs, 84 succeeded, 0 failed, 0 running, 1 queued (c5b `job_cc3nmk01cea1gjc` queued since 2026-12-13T19:30:05Z; c5 '
            '`job_0f2wvzv9bzhr3e6` ended 2026-12-13T17:04:00Z, INVALID as registered; c4 ended MEASURED 2026-12-13T15:39:30Z), 0 UNKNOWN '
            '(read 2026-12-13T19:30Z).')

OPEN_OLD = """OPEN in the climb: c5 READ 2026-12-13T17:16Z - `job_0f2wvzv9bzhr3e6` ended 17:04:00Z and the round is INVALID AS REGISTERED (V2's
     two proof clauses, the spec's proof dump carries no `FA_VEC_PICK`), its four-arm table carried as EVIDENCE ONLY and the operator's decision on
     (a) NOT MEASURED + a c5b, or (b) the table with the gate's proof standing in; c4 measured and its family closed,"""
OPEN_NEW = """OPEN in the climb: c5b SUBMITTED ONCE 2026-12-13T19:30:05Z as `job_cc3nmk01cea1gjc` (the operator's word "Rerun it" chose option
     (a): c5 NOT MEASURED under its registration, table as evidence only, and the same question re-registered with the proof dump widened to
     `FA_VEC_PICK`; same bundle, same arms, same bar; QUEUED at the 19:30Z read), c5 INVALID as registered with its one rerun unspent, c4
     measured and its family closed,"""

C5_HEAD = '    - c5 - REGISTERED 2026-12-13T16:07Z, SUBMITTED ONCE 2026-12-13T16:32:29Z, ENDED 2026-12-13T17:04:00Z AND INVALID AS REGISTERED'
C5B = """    - c5b - REGISTERED IN PART A 2026-12-13T19:28Z (record/FLEET.md, the entry immediately above Round 36; source
      `recovery-src/round34-c5b-partA.md`) on the operator's word "Rerun it" (19:28Z), and SUBMITTED ONCE 2026-12-13T19:30:05Z as
      `job_cc3nmk01cea1gjc` (queued at that read): the SAME question, the same hypothesis restated (NOT stacked) - at least one of (Q=1, NE=1)
      and (Q=1, NE=2) lifts its arm's depth-0 mean by >= +1.0 pct over the plain arm - the same arms (plain, `ne1` 1,1, `ne2` 1,2, control
      `ne4` 1,4, two runs each), the same bar and the same bound (1.833 ms raw / 1.191 ms corrected per token), and the SAME CANDIDATE: bundle
      `8e12995bd9f6` reused byte for byte (the fourteen patches + `dspark-favec-knob.patch` LAST, the c2 harness, tree `dbabaffccd08` on rev
      `c1d8ffcd`), because c5's defect was never in the code. What changed is ONE line of the job's own inline proof dump in `runtime.command`:
      its `grep -E` pattern gains `FA_VEC_PICK`, so the log carries every arm's resolved configuration - the V2 clause c5 could not satisfy. The
      spec `recovery-src/specs/m3uns-c5b-m3ultra.json` (mode 600, shasum 8970b4a65986bbcc) was derived by `tools/make_m3uns_c5b.py` (dry run
      first: bundle dir == its tar and its own digest, the gated patch and harness inside it, Part A present above Round 36, REV an ancestor with
      an empty registered diff and a clean sync-main, EXACTLY FOUR leaves changed, one command line different, `bash -n` clean, EXPECT row equal
      to the spec's environment); EXPECT row `5b` was registered in `tools/submit_m3uns.py` BEFORE the submit (the tool now takes a round label);
      reading tool `tools/m3uns_fasweep.py 5b`, generalised to a round label and re-self-tested (6 cases). NO new gate: no code and no harness
      changed, so the c5 gate (`r34-local/gate-c5`) still covers exactly this binary. THE LESSON RECORDED for every later maker: assert WHICH
      proof lines the command dumps, not only that `runtime.command` changed. Records: trail row 19, ledger 210, gbrain #1550. c5's job stays
      INVALID with its ONE rerun UNSPENT (a rerun of ITS immutable spec would fail V2 identically). Standing 40.432 at depth 0, target 55.044.
"""


def main():
    write = '--write' in sys.argv
    with open(PATH, encoding='utf-8') as fh:
        text = fh.read()
    before = text.count('\n')
    i = text.index('NOTHING IN FLIGHT (read 2026-12-13T17:15Z)')
    text = text[:i] + INFLIGHT + text[i:]
    assert text.count(JOBS_OLD) == 1, 'jobs anchor'
    text = text.replace(JOBS_OLD, JOBS_NEW)
    assert text.count(OPEN_OLD) == 1, 'open anchor'
    text = text.replace(OPEN_OLD, OPEN_NEW)
    assert text.count(C5_HEAD) == 1, 'c5 bullet anchor'
    text = text.replace(C5_HEAD, C5B + C5_HEAD)
    after = text.count('\n')
    print('lines %d -> %d' % (before, after))
    if not write:
        print('dry run: no write')
        return
    shutil.copyfile(PATH, '/tmp/dir1/RECOVERY-STATE.md.before-c5b')
    with open(PATH, 'w', encoding='utf-8') as fh:
        fh.write(text)
    print('written', PATH)


if __name__ == '__main__':
    main()
