#!/usr/bin/env python3
"""State-file edit for the c5 SUBMISSION of the 16:30Z pass (2026-12-13).

Dry run by default; --write rewrites RECOVERY-STATE.md after asserting every
anchor. Three edits: section 5 heading + a new IN FLIGHT paragraph, the jobs
line and the heartbeat sentence, and the closing sentence of the c5 NEXT block.
"""
import shutil
import sys

PATH = 'RECOVERY-STATE.md'

HEAD_OLD = '## 5. Jobs (state read 2026-12-13T16:21:25Z)'
HEAD_NEW = '## 5. Jobs (state read 2026-12-13T16:34Z)'

INFLIGHT = """IN FLIGHT (read 2026-12-13T16:34:29Z): climb round c5 - the `FLASH_ATTN_EXT` vec-kernel decode-configuration sweep at depth 0 on
`macstudio-4f19n3` - `job_0f2wvzv9bzhr3e6` (name `skippy-inkling2-m3uns-c5-m3ultra-8e12995bd9f6`, bundle `8e12995bd9f6`, rev `c1d8ffcd`,
candidate tree `dbabaffccd08`, budget 14400 s), submitted ONCE 2026-12-13T16:32:29Z by `tools/submit_m3uns.py 5 --write` after its EXPECT row
(round 5) and its spec (`tools/make_m3uns_c5.py --write`, dry run first: 7 leaves changed against the c4 spec, the bundle chunks unchanged);
RUNNING since 16:32:29Z at this read - no arm measured yet. Arms: plain `server-sweep-d0` + `ne1` (`GGML_METAL_FA_VEC_CFG=1,1`) + `ne2`
(`1,2`) + the positive control `ne4` (`1,4`, the table's own decode configuration forced through the knob), two runs each. Bar +1.0 pct of the
plain arm's depth-0 mean; bound = the c3 rank-2 entry (1.833 ms raw / 1.191 ms corrected per token). A MEASUREMENT SWEEP: no verdict, the
standing number stays 40.432. Its reading tool `tools/m3uns_fasweep.py 5 --write` must be written and self-tested BEFORE the job is read.

"""

JOBS_OLD = ('- 83 jobs, 83 succeeded, 0 running, 0 queued (c4 ended MEASURED 2026-12-13T15:39:30Z; c3 ended MEASURED 2026-12-13T14:04:46Z), '
            '0 UNKNOWN (read 2026-12-13T15:47Z).')
JOBS_NEW = ('- 84 jobs, 83 succeeded, 0 failed, 1 running, 0 queued (c5 `job_0f2wvzv9bzhr3e6` RUNNING on `macstudio-4f19n3` since '
            '2026-12-13T16:32:29Z; c4 ended MEASURED 2026-12-13T15:39:30Z; c3 ended MEASURED 2026-12-13T14:04:46Z), 0 UNKNOWN (read '
            '2026-12-13T16:34Z).')

HB_OLD = ("ONE HEARTBEAT EXISTS: `966725af` fleet-watch-39 (created 2026-12-13T14:31:25Z, verified 2026-12-13T14:31:28Z; cron */15 UTC, "
          "maxRuns 14, first fire 14:45Z, expiring 2026-12-13T20:31:25Z; the SUCCESSOR of `1dede5c3` fleet-watch-38, which was DELETED at "
          "2026-12-13T14:34:41Z once the successor was verified - `1dede5c3` had 8 of its 14 runs used, all status-only); it is kept while a "
          "lab job is in flight or an ordered item is due - NO job of this campaign is in flight now (c4 ended MEASURED "
          "2026-12-13T15:39:30Z) but the next round c5 is being prepared and the climb is\nstanding work (INFERRED): the schedule stays for "
          "now and a new one is created only when the c5 job is submitted;")
HB_NEW = ("ONE HEARTBEAT EXISTS: `926bfe48` fleet-watch-40 (created 2026-12-13T16:30:38Z, verified 2026-12-13T16:30:53Z; cron */15 UTC, "
          "maxRuns 14, first fire 16:45Z, expiring 2026-12-13T22:30:38Z; the SUCCESSOR of `966725af` fleet-watch-39, which was DELETED at "
          "2026-12-13T16:34:33Z once the successor was verified - `966725af` had 8 of its 14 runs used, all status-only until the last); it is "
          "kept because a lab job is in flight (round 34 c5 `job_0f2wvzv9bzhr3e6` submitted 2026-12-13T16:32:29Z) -")

NEXT_OLD = """measurement switch, bar +1.0 pct). NOTHING SUBMITTED: the switch `recovery-src/dspark-favec-knob.patch` (sha256 02f34a60...) is written and its
local gate `r34-local/gate-c5` PASSED 2026-12-13T16:20:29Z (rc=0, failed arms 0, ids identical, plain arm `cfg=1,4 src=table` at the decode buckets 1
and 2, each knob arm its own `cfg=... src=knob` line); its bundle, maker, EXPECT row 5, ONE submit and its reading tool are the next steps."""
NEXT_NEW = """measurement switch, bar +1.0 pct). SUBMITTED ONCE 2026-12-13T16:32:29Z as `job_0f2wvzv9bzhr3e6` (the IN FLIGHT paragraph at the head
of this section): the switch `recovery-src/dspark-favec-knob.patch` (sha256 02f34a60...) passed its local gate `r34-local/gate-c5` at
2026-12-13T16:20:29Z (rc=0, failed arms 0, ids identical, plain arm `cfg=1,4 src=table` at the decode buckets 1 and 2, each knob arm its own
`cfg=... src=knob` line); its bundle `8e12995bd9f6`, its maker, its EXPECT row 5 and its ONE submit are done; its reading tool
`tools/m3uns_fasweep.py 5` is the next step and must be self-tested before the read."""


def main():
    write = '--write' in sys.argv
    with open(PATH, encoding='utf-8') as fh:
        text = fh.read()
    before_lines = text.count('\n')

    assert text.count(HEAD_OLD) == 1, 'heading anchor'
    assert text.count(JOBS_OLD) == 1, 'jobs anchor'
    assert text.count(HB_OLD) == 1, 'heartbeat anchor'
    assert text.count(NEXT_OLD) == 1, 'next anchor'

    text = text.replace(HEAD_OLD, HEAD_NEW + '\n\n' + INFLIGHT.rstrip('\n'))
    text = text.replace(JOBS_OLD, JOBS_NEW)
    text = text.replace(HB_OLD, HB_NEW)
    text = text.replace(NEXT_OLD, NEXT_NEW)

    assert text.count('job_0f2wvzv9bzhr3e6') >= 4, 'c5 job id missing'
    assert 'NOTHING SUBMITTED: the switch' not in text, 'stale not-submitted sentence'
    after_lines = text.count('\n')
    print(f'lines {before_lines} -> {after_lines}')
    if not write:
        print('dry run: no write')
        return
    shutil.copyfile(PATH, '/tmp/dir1/RECOVERY-STATE.md.before-c5sub')
    with open(PATH, 'w', encoding='utf-8') as fh:
        fh.write(text)
    print('written', PATH)


if __name__ == '__main__':
    main()
