#!/usr/bin/env python3
"""State-file item 10 edit: the c5 bullet gets its SUBMITTED facts (16:30Z pass).

Dry run by default; --write rewrites RECOVERY-STATE.md after asserting anchors.
Also corrects the patch's line count to the measured `wc -l` (85, not 83).
"""
import shutil
import sys

PATH = 'RECOVERY-STATE.md'

OPEN_OLD = """OPEN in the climb: c5 REGISTERED in Part A 2026-12-13T16:07Z (the flash-attention vec kernel's decode configuration on this node; the hypothesis, the
     bound, the arms and the rule are fixed; the switch, its local gate, its spec and ONE submit are next), c4 measured and its family closed,"""
OPEN_NEW = """OPEN in the climb: c5 SUBMITTED ONCE 2026-12-13T16:32:29Z as `job_0f2wvzv9bzhr3e6` (the flash-attention vec kernel's decode
     configuration on this node; RUNNING at the 16:34Z read; bundle 8e12995bd9f6, its reading tool next), c4 measured and its family closed,"""

HEAD_OLD = '- c5 - REGISTERED 2026-12-13T16:07Z, NOTHING BUILT, NOTHING SUBMITTED (record/FLEET.md, the entry immediately above Round 36; source'
HEAD_NEW = '- c5 - REGISTERED 2026-12-13T16:07Z, SUBMITTED ONCE 2026-12-13T16:32:29Z (record/FLEET.md, the entry immediately above Round 36; source'

PATCH_OLD = 'sha256 02f34a604639f3517cb95bd7eee483673954e4f6ca6b97029a7092b93ed9a0b8, 83 lines, one file'
PATCH_NEW = 'sha256 02f34a604639f3517cb95bd7eee483673954e4f6ca6b97029a7092b93ed9a0b8, 85 lines (wc -l), one file'

NEXT_OLD = """no kernel, no table row, no harness change. NEXT: the c5
      bundle (the fourteen + this patch, tar + bid + manifest), `tools/make_m3uns_c5.py`, EXPECT row 5, ONE submit, and `tools/m3uns_fasweep.py 5
      --write` (written and self-tested) before the job is read."""
NEXT_NEW = """no kernel, no table row, no harness change.
      BUILT, GATED, BUNDLED AND SUBMITTED ONCE (2026-12-13T16:32:29Z): the bundle `8e12995bd9f6` (35 files = the c2 order with the fourteen
      patches and the c2 harness plus `dspark-favec-knob.patch` LAST, so the harness apply order is unchanged; tar.xz 83448 B, 11 chunks; the
      maker asserts the fourteen-patch tree is still `07e94090`, the tree c1 measured), candidate tree `dbabaffccd08` on rev `c1d8ffcd`; the spec
      `recovery-src/specs/m3uns-c5-m3ultra.json` (mode 600, derived from the c4 spec by exactly 7 leaves: name, runtime.command,
      env.INKLING2_CANDIDATE, env.INKLING2_PATCHES, env.INKLING2_SWEEP_EXTRA, flags.candidate, flags.bundle_digest; node `macstudio-4f19n3`,
      budget 14400 s); EXPECT row 5 registered in `tools/submit_m3uns.py` BEFORE the submit; `tools/make_m3uns_c5.py` (dry run first, every check
      taken from the gated artifacts) wrote the bundle, the spec and the manifest. Job `job_0f2wvzv9bzhr3e6` = `skippy-inkling2-m3uns-c5-m3ultra-8e12995bd9f6`,
      RUNNING since 16:32:29Z; id list 83 -> 84; submit record `recovery-src/m3uns-c5-m3ultra-submit.json`. ONE job, one re-run at most. NEXT:
      `tools/m3uns_fasweep.py 5 --write` (written and self-tested) BEFORE the job is read; then the close-out order of this item: save_logs
      (refresh the job table first), the reading tool with --write and ONE MLflow export in the same step, the decision by the registered rule
      (INVALID -> ONE `jy rerun job_0f2wvzv9bzhr3e6`, twice -> NOT MEASURED and STOP), VALID -> Part B, trail row, ledger, gbrain, state items 5
      and 10, the README's Round 34 section."""


def main():
    write = '--write' in sys.argv
    with open(PATH, encoding='utf-8') as fh:
        text = fh.read()
    before = text.count('\n')
    for name, old in (('open', OPEN_OLD), ('head', HEAD_OLD), ('patch', PATCH_OLD), ('next', NEXT_OLD)):
        assert text.count(old) == 1, name
    text = text.replace(OPEN_OLD, OPEN_NEW)
    text = text.replace(HEAD_OLD, HEAD_NEW)
    text = text.replace(PATCH_OLD, PATCH_NEW)
    text = text.replace(NEXT_OLD, NEXT_NEW)
    assert 'NOTHING BUILT, NOTHING SUBMITTED' not in text, 'stale'
    after = text.count('\n')
    print(f'lines {before} -> {after}')
    if not write:
        print('dry run: no write')
        return
    shutil.copyfile(PATH, '/tmp/dir1/RECOVERY-STATE.md.before-c5sub2')
    with open(PATH, 'w', encoding='utf-8') as fh:
        fh.write(text)
    print('written', PATH)


if __name__ == '__main__':
    main()
