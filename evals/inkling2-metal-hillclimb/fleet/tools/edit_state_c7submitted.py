#!/usr/bin/python3
"""edit_state_c7submitted.py - record the c7 BUILD, GATE AND SUBMISSION in RECOVERY-STATE.md.

Modelled on tools/edit_state_c6submitted.py. Dry run by default; --write applies (backup in /tmp).
Anchored edits, each asserted unique:
  (1) section 5: the heading + an IN FLIGHT paragraph at its head (above the c6 verdict paragraph, kept as history);
  (2) section 5: the jobs / heartbeat sentence (jobs count, the UNKNOWN read time, the runs count, the kept-while sentence);
  (3) item 8: the runs count;
  (4) item 10: the c7 bullet's stale "not yet" sentence and a BUILT, GATED AND SUBMITTED paragraph.
The REMAINING line is NOT written here (tools/edit_state_c6verdict.py update --remaining) nor is the pass line (tools/pass_note.py).
"""
import sys
import time

P = 'RECOVERY-STATE.md'
READ = '2026-12-14T08:22:08Z'      # the job-status read of this pass (the c7 row; the 86 earlier rows were read 07:45Z)
RUNS = ('runs 7 at 08:20Z (05:45 failed; 06:00, 06:15, 06:30, 06:45 and 07:15 succeeded; 07:45 = the pass that built and submitted c7, '
        'running at this write; the 07:00Z and 07:30Z fires were never recorded and the 08:00Z and 08:15Z fires fell inside the 07:45Z run; '
        'the successor fleet-watch-46 is created at 8 of the 14 at the latest by the 10th)')

text = open(P, encoding='utf-8').read()


def built(now):
    return r"""      BUILT, GATED AND SUBMITTED ONCE (the 07:45Z fire of fleet-watch-45, its 7th run; written %s): IN FLIGHT as
      `job_tg9yhm7n38v4nr2` (the IN FLIGHT paragraph of section 5). NEVER submit this round again; a re-run is
      `jy rerun job_tg9yhm7n38v4nr2`, at most ONE. (a) THE PATCH `recovery-src/climb-c7/dspark-c7-mix.patch` (597 lines, nine files under
      `ggml/src/ggml-metal`, carried LAST after the fourteen and the c6 patch; sha256 1b5863bb80b96d72...; regenerated from
      `r34-local/gate-c7/scratch` with `git diff 0450b5d`, commits 68daaf6 a04164d b7ed969 2e60b66): ONE switch `GGML_METAL_C7_MIX`
      (unset = nothing changes) that lets the fusion table match the residual query mix `RES_QUERY_MIX` {MUL_MAT, SOFT_MAX, TRANSPOSE,
      CONT, MUL_MAT} and encode it as ONE dispatch (`kernel_res_query_mix_f32` in `kernels/softmax.metal`, the pipeline getter, the
      encoder, the kargs, the `C7PROOF` line printed once per process at the first steady decode compute).
      (b) THE LOCAL GATE `r34-local/gate-c7` (run.sh: three variants kept / c6 / c7 with the depth-0 arms, one repetition; this host is
      an M5 Max - its tokens/s never count): run 1 07:11:40Z FAILED on the shader compile (the kernel's threadgroup index attributes had
      mixed integer widths; fix a04164d); run 2 07:24:23Z FAILED - every c7 arm aborted at model load on the GGML_ASSERT of the
      threadgroup memory size (a multiple of 16 bytes is required; the scores buffer is padded with GGML_PAD, fix b7ed969); run 3
      07:28:46-07:30:32Z GATE VERDICT PASS (patch 8edf0a9076b3b3a7); run 4 08:05:50-08:10:19Z GATE VERDICT PASS with the SUBMITTED patch
      (the fusion lookup guarded by the switch, 2e60b66): harness rc=0, failed arms 0, the ids 280359ac9279c7e0 in every run, ONE
      `C7PROOF` line in `new-c7-d0` only (step_rq_groups=120, step_rq_elided=360: all 120 instances fuse), ONE `C6PROOF` line in
      `new-c6-d0` and in `new-c7-d0`, none elsewhere. The evidence of the failed runs is kept in `r34-local/gate-c7/failed-1/` and
      `failed-2/`; the log of run 4 is `r34-local/gate-c7/correctness.log`.
      (c) THE REDUCTION, MEASURED on the gate host (counts only): per decode step 3579 dispatches with the c7 switch off -> 3217 with
      it on = 362 fewer (360 counted by the proof, 2 beyond: one kept-set rel-bias tail group fused again); per compute 2566 -> 2083
      counted ops (MUL_MAT 977 -> 737, CONT 397 -> 276, SOFT_MAX 120 -> 0, ADD 157 -> 156, CPY 54 -> 53). The REGISTERED bound
      stays (360 counted ops = +1.875 pct conservative to +2.885 pct INFERRED); the job decides.
      (d) THE DORMANCY CAVEAT, MEASURED on the gate host 08:03-08:10Z (logs `r34-local/count-c7/dormant-*.server.log`; the result JSONs
      there hold this host's tokens/s - never print them): the c6 round's binary with its switch on shows 3577 dispatches / 2762 elided
      per decode step; the c7 binary with ITS switch off shows 3579 / 2760 - ONE rel-bias tail group (CONT, ADD, CPY of 4096x1x24x1)
      per decode compute is not fused. CAUSE NOT IDENTIFIED (ruled out: the extra can_fuse call at MUL_MAT nodes - the guard changed
      nothing; SKIPPY_OPUNFUSED; the proof code). Effect: the job's kept arm carries about 2 dispatches per step more than the standing
      state = about +0.01 to +0.016 pct in c7's favour, INFERRED, immaterial against the +1.0 pct bar; it is in the maker manifest
      (`dormant_when_off`); the reading tool reports `kept_vs_c6_round.kept_dispatches_equal` (expected false: 3579 against 3577) - a
      recorded caveat, NOT an invalidity. DECIDED: submitted as is (the c6 job waited 266 minutes in the queue); the cause is looked
      for while the job runs - it matters for the committed patch if c7 is KEPT; the patch of a submitted round is never changed.
      (e) THE READING TOOL `tools/m3uns_dispatch.py 7` -> `tools/m3uns_c7.py` (derived from the round-6 reader by
      `r34-local/gate-c7/mk_reader7.py`, every replacement asserted; the round-6 reader intact): six arms, `new-c7-d0` against
      `new-kept-d0`, the switches seen by the kept and the c7 runs only, the C7PROOF and C6PROOF rules above, `kept_vs_c6_round`.
      Self-tests at 08:15Z: `tools/m3uns_dispatch.py --selftest` 29 checks OK; `tools/m3uns_dispatch.py 7 --selftest` 41 checks OK.
      (f) BUNDLE `5e0f86e6a4a8` (36 files = the c6 bundle + the c7 patch; 12 chunks; candidate tree 9c80e81cb443 on rev c1d8ffcd),
      maker `tools/make_m3uns_c7.py` (dry run 08:16:39Z, --write 08:20:09Z; eight checks), spec
      `recovery-src/specs/m3uns-c7-m3ultra.json` (mode 600; its environment is never printed), EXPECT row 7 in `tools/submit_m3uns.py`
      BEFORE the submit (the key must be the INT 7), ONE submit 2026-12-14T08:20:25Z (`queued`, priority 50, no run yet at 08:22Z),
      submit record `recovery-src/m3uns-c7-m3ultra-submit.json` (mode 600), id list 86 -> 87.
      (g) TO WATCH at the read: a `sweep-d0` tag = the depth-sweep shape (examine BEFORE any `jy rerun`); the kept arm's c6 step 3579
      against the c6 round's 3577 is the recorded caveat of (d). A KEPT verdict: ONE commit on `inkling2-m3uns-climb` on top of
      `bf87613f` AFTER the verdict; the gate's own tokens/s never count.
      NEXT = step (3) when the job has ended: `save_logs`, `tools/m3uns_dispatch.py 7 --write` + ONE MLflow export in ONE step, V1-V4,
      the decision by the rule as written; then Part B, trail row, ledger line, gbrain, items 5 and 10, README Round 34; invalid twice
      -> NOT MEASURED and STOP the round. Records: trail row 24, ledger 229.
""" % now


INFLIGHT = r"""IN FLIGHT (read %s): climb round c7 - the tail of the model's residual query mix() in ONE dispatch behind ONE switch
`GGML_METAL_C7_MIX` at depth 0 on `macstudio-4f19n3` - `job_tg9yhm7n38v4nr2` (name `skippy-inkling2-m3uns-c7-m3ultra-5e0f86e6a4a8`,
bundle `5e0f86e6a4a8`, rev `c1d8ffcd`, candidate tree `9c80e81cb443`, the fourteen patches + `dspark-c6-dispatch.patch` +
`dspark-c7-mix.patch` LAST, 12 chunks, budget 14400 s), submitted ONCE 2026-12-14T08:20:25Z by `tools/submit_m3uns.py 7 --write` after its
EXPECT row (7) and its spec (`tools/make_m3uns_c7.py --write`, dry run first); QUEUED at this read (priority 50, no run yet) - no arm
measured yet. NEVER submit this round again (a re-run is `jy rerun job_tg9yhm7n38v4nr2`, at most ONE). ONE candidate binary, two variants:
`kept:` (the kept state = the kept set + the c6 patch with `GGML_METAL_C6_DISPATCH=1`) and
`c7:GGML_METAL_C6_DISPATCH=1 GGML_METAL_C7_MIX=1`; per repetition `old-d7` | `new-kept-d7` | `new-kept-d0` | `new-c7-d7` | `new-c7-d0` |
`old-d0`, six repetitions, three per run = 36 timed records. DECISION: `new-c7-d0` vs `new-kept-d0` paired per repetition, by the rule as
written at the +1.0 pct bar; `old-d0` = the round-zero drift reference, the d7 runs reported only. Proof rule: exactly ONE `C7PROOF` line
per `new-c7-d0` run with step_rq_elided = 3 x step_rq_groups and step_rq_groups >= 96, and NONE in any other run; the `C6PROOF` lines stay
as they are (one in each kept and c7 run, none in the old runs); a run without its dump line is INVALID, never a slow arm. On the gate host
the switch cuts 3579 -> 3217 dispatches per decode step (MEASURED counts on an M5 Max; 360 counted by the proof; registered bound +1.875 to
+2.885 pct INFERRED - the job decides). CAVEAT, MEASURED on the gate host: with its switch off the c7 binary shows 3579 / 2760 dispatches /
elided per decode step where the c6 round's binary shows 3577 / 2762 (ONE rel-bias tail group per decode compute not fused; cause NOT
identified) = about +0.01 to +0.016 pct in c7's favour, INFERRED, immaterial against the +1.0 pct bar; the reading tool reports it
(`kept_vs_c6_round.kept_dispatches_equal`, expected false). Its reading tool `tools/m3uns_dispatch.py 7` is written, self-tested (41 checks)
and was run on the gate log BEFORE the job is read. Item 10's c7 bullet (g) names what to watch at the read.

""" % READ

# (1) section 5 heading + the IN FLIGHT paragraph
HEAD_OLD = '## 5. Jobs (state read 2026-12-14T07:34:51Z)'
TOP_OLD = '\nNOTHING IN FLIGHT (read 2026-12-14T04:50:03Z): climb round c6 - the DISPATCH CLASS - `job_bqqv0nm5gjvdptf` (name\n'   # the c6 verdict paragraph: kept as history, unchanged
assert text.count(HEAD_OLD) == 1, 'heading anchor'

# (2) the jobs / heartbeat sentence
J_OLD = '- 86 jobs, 86 succeeded, 0 failed, 0 running, 0 queued (c6 `job_bqqv0nm5gjvdptf` ENDED 2026-12-14T04:36:40Z'
J_NEW = ('- 87 jobs, 86 succeeded, 0 failed, 0 running, 1 queued (c7 `job_tg9yhm7n38v4nr2` QUEUED since 2026-12-14T08:20:25Z, priority 50, '
         'no run yet at 08:22Z, the node of its spec `macstudio-4f19n3` (the 86 earlier rows read 07:45Z, all succeeded); c6 `job_bqqv0nm5gjvdptf` '
         'ENDED 2026-12-14T04:36:40Z')
U_OLD = '), 0 UNKNOWN (read 2026-12-13T23:28Z). HEARTBEAT `4af90e00` fleet-watch-45 ACTIVE (created 2026-12-14T05:33:00Z'
U_NEW = '), 0 UNKNOWN (read 2026-12-14T08:22Z). HEARTBEAT `4af90e00` fleet-watch-45 ACTIVE (created 2026-12-14T05:33:00Z'
R_OLD = 'cron */15 UTC, maxRuns 14, runs 0, first\nfire 05:45Z, expiring 2026-12-14T11:33:00Z; the SUCCESSOR of `105ea0e4` fleet-watch-44'
R_NEW = 'cron */15 UTC, maxRuns 14, ' + RUNS + ', first\nfire 05:45Z, expiring 2026-12-14T11:33:00Z; the SUCCESSOR of `105ea0e4` fleet-watch-44'
K_OLD = ('KEPT while the climb is active (round 34 c6 is KEPT and its close-out is done; round c7\n'
        'is in preparation), which supersedes the in-flight-only rule for this climb; its successor is named fleet-watch-46')
K_NEW = ('KEPT while the climb is active (round 34 c6 is KEPT and its close-out is done; the c7 job `job_tg9yhm7n38v4nr2` is\n'
        'queued), which supersedes the in-flight-only rule for this climb; its successor is named fleet-watch-46')

# (3) item 8
H_OLD = 'verified 2026-12-14T05:33:07Z; cron */15 UTC; maxRuns 14; runs 0; first fire 05:45Z; expiring 2026-12-14T11:33:00Z = 6.000 h after creation;'
H_NEW = 'verified 2026-12-14T05:33:07Z; cron */15 UTC; maxRuns 14; ' + RUNS + '; first fire 05:45Z; expiring 2026-12-14T11:33:00Z = 6.000 h after creation;'

# (4) item 10: the c7 bullet
N_OLD = ('2566 in the c6 arm; runs 1 and 2 failed and were fixed - section 5); not yet: the reading tool 7, the maker, the spec, the job. '
         'The record with the registration was pushed as\n      inkling2-fleet-sync 864e298a at 06:35Z (ledger 228).\n')
N_NEW = ('2566 in the c6 arm; runs 1 and 2 failed and were fixed - section 5) - the state at 07:35Z; the rest is DONE, see BUILT, GATED AND '
         'SUBMITTED ONCE below. The record with the\n      registration was pushed as inkling2-fleet-sync 864e298a at 06:35Z (ledger 228).\n')

for name, old in (('jobs', J_OLD), ('unknown', U_OLD), ('runs', R_OLD), ('kept', K_OLD), ('item 8', H_OLD),
                  ('c7 NEXT', N_OLD), ('top paragraph', TOP_OLD)):
    assert text.count(old) == 1, '%s anchor count %d' % (name, text.count(old))
assert text.count('job_tg9yhm7n38v4nr2') == 0, 'the c7 job id is already in the state file'
assert text.count('REMAINING = ') == 1, 'REMAINING lines %d' % text.count('REMAINING = ')
assert text.rstrip('\n').split('\n')[-1].startswith('- 2026-12-14T07:34:51Z'), 'the last line is not the 07:34Z pass line'

now = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
new = text.replace(HEAD_OLD, '## 5. Jobs (state read %s)\n\n' % now + INFLIGHT, 1)
assert new.index(TOP_OLD) > new.index('IN FLIGHT (read %s)' % READ), 'the c7 paragraph is not above the c6 verdict paragraph'
new = new.replace(J_OLD, J_NEW, 1).replace(U_OLD, U_NEW, 1).replace(R_OLD, R_NEW, 1)
new = new.replace(K_OLD, K_NEW, 1)
new = new.replace(H_OLD, H_NEW, 1)
new = new.replace(N_OLD, N_NEW + built(now), 1)
assert new.count('job_tg9yhm7n38v4nr2') == 6, 'the c7 job id count %d' % new.count('job_tg9yhm7n38v4nr2')
assert 'BUILT, GATED AND SUBMITTED ONCE (the 07:45Z fire of fleet-watch-45' in new
assert new.index('IN FLIGHT (read %s)' % READ) < new.index('IN FLIGHT (read 2026-12-13T23:28:23Z)')
lines = new.split('\n')
b0 = [i for i, l in enumerate(lines) if 'BUILT, GATED AND SUBMITTED ONCE (the 07:45Z fire' in l][0]
wide = [i + 1 for i, l in enumerate(lines) if len(l) > 150 and b0 <= i < b0 + 60]
print('lines', text.count('\n'), '->', new.count('\n'), '| the new item 10 paragraph starts at line', b0 + 1, '| wide lines:', wide)
if '--write' in sys.argv:
    bak = '/tmp/RECOVERY-STATE.md.bak-c7sub-%d' % int(time.time())
    open(bak, 'w', encoding='utf-8').write(text)
    open(P, 'w', encoding='utf-8').write(new)
    assert open(P, encoding='utf-8').read() == new, 'read-back'
    print('backup', bak)
    print('written at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
else:
    print('DRY RUN - pass --write to apply (the write time would replace %s in the c7 paragraph)' % now)
