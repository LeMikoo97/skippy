#!/usr/bin/python3
"""edit_readme_c6sub.py [--write] - the README's Round 34 c6 section: built, gated and submitted once (2026-12-13T23:21:02Z).

Two anchors on the c6 heading line, dry run by default. The README lives in the review worktree (sync-main/); the refresh tool commits it.
"""
import sys
import time

P = '/Users/jdumay/skippy-fleet-hillclimb/sync-main/evals/inkling2-metal-hillclimb/fleet/README.md'
write = '--write' in sys.argv
src = open(P, encoding='utf-8').read()
out = src
n = 0
now = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def rep(a, b):
    global out, n
    assert src.count(a) == 1, ('anchor count in the source', src.count(a), a[:100])
    assert out.count(a) == 1, ('anchor count in the evolving text', out.count(a), a[:100])
    out = out.replace(a, b)
    n += 1


TAIL_OLD = ('A NEUTRAL outcome closes the class-level path too and brings the climb to its registered stop condition. '
            'Not yet built, not submitted.\n\n## Round 36 (registered 2026-12-11T18:56:16Z;')
BULLET = """A NEUTRAL outcome closes the class-level path too and brings the climb to its registered stop condition.
**Built, gated and submitted once 2026-12-13T23:21:02Z** (`job_bqqv0nm5gjvdptf`, queued at 23:28Z) - the bullet below.

- c6 BUILT, GATED AND SUBMITTED ONCE (the fleet-watch-42 22:00Z pass; written %s): the patch `dspark-c6-dispatch.patch`
  (sha256 `3a7766a38219...`, ten files, carried LAST after the fourteen) puts three dormant Metal fusions behind ONE switch
  `GGML_METAL_C6_DISPATCH` - `CONV_STORE_PLAIN` {CONCAT, VIEW, VIEW, CPY, SSM_CONV}, `L2_SCALE` {L2_NORM, SCALE} and
  `MUL_L2_SCALE` {MUL, L2_NORM, SCALE} - and prints a `C6PROOF` line once per process; unset, the build dispatches as the kept
  tree. MEASURED on the gate host (an M5 Max; counts only, no tokens/s): 4197 -> 3577 dispatches per decode compute (620 fewer =
  14.8 pct; 336 c6 groups removing 608), ids `280359ac9279c7e0` with the switch off and on. The kept set's own `CONV_STORE`,
  `MIX_PREP` and `MIX_TAIL` patterns fire 0 times in this graph (the builder's shapes changed). The first fused clip encoder
  read its strides from `ne` instead of `nb` (ids `bd64f064718c5d61`): found by the ids line and fixed before the gate; a
  barrier-less two-dispatch passthrough of the same grouping was not even reproducible, so a fused group stays one dispatch.
  The addendum (Part A, 2026-12-13T23:18:11Z, BEFORE the spec) fixed the patch, the arms and the proof rule: ONE candidate
  binary, variants `kept` and `c6`; per repetition `old-d7` | `new-kept-d7` | `new-kept-d0` | `new-c6-d7` | `new-c6-d0` |
  `old-d0`, six repetitions (36 timed records); decision `new-c6-d0` vs `new-kept-d0`; exactly one `C6PROOF` line per
  `new-c6-d0` run and none in any other run, or the job is INVALID. Local gate `r34-local/gate-c6` PASSED
  2026-12-13T23:14:54Z-23:16:49Z (failed arms 0, the ids line in all eight runs). Job `job_bqqv0nm5gjvdptf`, bundle
  `1f27d40bb9c0`, candidate tree `4c065d3a63d6` on `c1d8ffcd`; reading tool `tools/m3uns_dispatch.py` self-tested before the read. Prediction (inferred from
  the counts): about +7 to +17 pct - the job decides; standing 40.432 tok/s until it does.

## Round 36 (registered 2026-12-11T18:56:16Z;"""
rep(TAIL_OLD, BULLET % now)

assert '%' not in (BULLET % now), 'no percent sign in prose'
assert out.count('job_bqqv0nm5gjvdptf') == 2, 'the c6 job id count'
print('%d replacement(s); lines %d -> %d' % (n, src.count('\n'), out.count('\n')))
if not write:
    print('dry run: no write (the write time would be %s)' % now)
    sys.exit(0)
open(P, 'w', encoding='utf-8').write(out)
assert open(P, encoding='utf-8').read() == out, 'read-back'
print('written', P.split('fleet-hillclimb/')[-1], time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
