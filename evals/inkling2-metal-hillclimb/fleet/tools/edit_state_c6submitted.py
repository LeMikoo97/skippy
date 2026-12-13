#!/usr/bin/python3
"""edit_state_c6submitted.py - record the c6 BUILD, GATE AND SUBMISSION in RECOVERY-STATE.md.

Dry run by default; --write applies (backup in /tmp). Six anchored edits, each asserted unique:
  (1) section 5: the heading + an IN FLIGHT paragraph at its head;
  (2) section 5: the jobs / heartbeat sentence;
  (3) item 8: the runs count;
  (4) item 10: the c6 bullet's stale NEXT sentence and a BUILT, GATED AND SUBMITTED paragraph;
  (5) the two stale "No patch, no spec, no submit yet." sentences (section 5, the c5b RESULT paragraph).
The pass line of section 10 is NOT written here: tools/pass_note.py appends it at the end of the pass.
"""
import sys
import time

P = 'RECOVERY-STATE.md'
READ = '2026-12-13T23:28:23Z'      # the job-status read of this pass
RUNS = ('runs 1 at 23:28Z (the 22:00Z fire - the pass that built and submitted c6; the 23:15Z fire queued behind it; '
        'the successor fleet-watch-43 is created at 8 of the 14 at the latest)')

text = open(P, encoding='utf-8').read()


def built(now):
    return r"""      BUILT, GATED AND SUBMITTED ONCE (the 22:00Z pass of fleet-watch-42, 22:56Z on; written %s): IN FLIGHT as
      `job_bqqv0nm5gjvdptf` (the IN FLIGHT paragraph of section 5). NEVER submit this round again; a re-run is
      `jy rerun job_bqqv0nm5gjvdptf`, at most ONE. (a) THE PATCH `recovery-src/dspark-c6-dispatch.patch` (sha256 3a7766a38219..., 997
      lines, ten files under `ggml/src/ggml-metal`, carried LAST after the fourteen): ONE switch `GGML_METAL_C6_DISPATCH` (unset = the kept
      tree's dispatches, no line) that enables three dormant Metal fusions written for an earlier builder - `CONV_STORE_PLAIN`
      {CONCAT, VIEW, VIEW, CPY, SSM_CONV} (the unsafe form: the CPY is dropped and SSM_CONV reads the concat), `L2_SCALE` {L2_NORM, SCALE}
      and `MUL_L2_SCALE` {MUL, L2_NORM, SCALE} (the per-head clip weights) - and the `C6PROOF` line, printed ONCE per process at the
      first steady decode compute. MEASURED on the gate host: the kept set's `CONV_STORE`, `MIX_PREP` and `MIX_TAIL` patterns fire 0
      times in this graph (the builder's shapes changed), so they were not revived; the lag-tap chain and the mix pair are NOT in c6.
      (b) THE DEFECT, found by the ids line and fixed BEFORE the gate: with the clip fusion on the ids were bd64f064718c5d61 - not
      arithmetic. A barrier-less passthrough encoding the same grouping was not even reproducible (two dispatches back to back in one
      command buffer are NOT ordered on this GPU without a memory barrier) and with a barrier it gave the reference ids, so the grouping
      was harmless and the fused encoder wrong: `GGML_TENSOR_LOCALS(uint64_t, nb0, src, ne)` read the STRIDES from `ne` in
      `ggml_metal_op_l2_scale_fused`; fixed to `nb` -> ids 280359ac9279c7e0 with the switch off and on. The 3-node check never fired (it
      assumed the norm read the MUL's input and one weight per column); rewritten for norm->src[0] == mul and [width, n_head] weight
      rows: 48 three-node groups, ids unchanged. All TEMP-DEBUG code was removed before the patch was saved (the maker asserts none).
      (c) THE REDUCTION, MEASURED on the gate host (an M5 Max - counts only, never tokens/s): per decode compute 11473 Metal nodes,
      4197 dispatches off -> 3577 on = 620 fewer (14.8 pct); 336 c6 groups: 192 conv (176 halves mode + 16 concat mode) removing 368,
      144 clip (48 three-node + 96 two-node) removing 240; the 12 beyond the 608 are kept-set groups stopping at shifted chunk
      boundaries (ids unchanged). PREDICTION (ARITHMETIC on those counts, INFERENCE on the speed-up): 620 x 5.9 us (T 24.734 ms /
      4197) = 3.7 ms = 14.8 pct of T, so about +7 to +17 pct IF the step is dispatch-bound - the job decides.
      (d) THE ADDENDUM, registered in Part A 2026-12-13T23:18:11Z BEFORE the spec (`record/FLEET.md`, the entry above Round 36;
      source `recovery-src/round34-c6-addendum.md`): the patch, the reduction, the two defects, the arms, the proof rule, the
      prediction. It SUPERSEDES the four-arm list of this bullet's registration: ONE candidate binary (the pinned tree + the fourteen
      + the c6 patch), variants `kept:` and `c6:GGML_METAL_C6_DISPATCH=1`; per repetition `old-d7` | `new-kept-d7` | `new-kept-d0` |
      `new-c6-d7` | `new-c6-d0` | `old-d0`, six repetitions; the DECISION is `new-c6-d0` vs `new-kept-d0` (patch against kept tree
      on one build), V2 for this round is 36 timed records (6 arms x 6 repetitions, 3 per run).
      (e) THE LOCAL GATE `r34-local/gate-c6` PASSED 2026-12-13T23:14:54Z-23:16:49Z (rc 0): the c1 bundle `e56817b4c437`'s harness
      unmodified (sha256 bb206545ee64...), both binaries built, A/B mode with `INKLING2_DEPTH_SWEEP` EMPTY (a '0' there runs the
      depth-sweep mode with no A/B arms), one repetition, no settle; `done (failed arms: 0)`, no FATAL, ids 280359ac9279c7e0 in all
      eight runs, exactly ONE C6PROOF line in `new-c6-d0` (3577 dispatches, 336 groups, 608 removed) and none in the other seven.
      (f) BUNDLE `1f27d40bb9c0` (35 files; candidate tree 4c065d3a63d6 on rev c1d8ffcd), maker `tools/make_m3uns_c6.py` (dry run, then
      --write; eight checks), spec `recovery-src/specs/m3uns-c6-m3ultra.json` (mode 600; its environment is never printed), EXPECT
      row 6 in `tools/submit_m3uns.py` BEFORE the submit (the key must be the INT 6 - the tool converts a digit argument), ONE submit
      2026-12-13T23:21:02Z, reading tool `tools/m3uns_dispatch.py 6` self-tested (29 checks) and run on the gate log BEFORE the job
      is read (it reads a gate log as INVALID by design: one repetition, no ab rc line).
      (g) TO WATCH at the read: if the job log shows the depth-sweep shape (a `sweep-d0` tag), the cause is the harness mode with the
      empty `INKLING2_DEPTH_SWEEP` on the lab - examine BEFORE any `jy rerun`. A KEPT verdict: ONE commit on `inkling2-m3uns-climb`
      AFTER the verdict; the gate's own tokens/s never count.
      NEXT = step (3) when the job has ended: `save_logs`, the reading tool --write + ONE MLflow export in ONE step, V1-V4, the
      decision by the rule as written; then Part B, trail row, ledger line, gbrain, items 5 and 10, README Round 34; invalid twice ->
      NOT MEASURED and STOP the round. Records: trail row 22, ledger 218, gbrain #1557-#1560.
""" % now


INFLIGHT = r"""IN FLIGHT (read %s): climb round c6 - the DISPATCH CLASS (three dormant Metal fusions behind one switch) at depth 0 on
`macstudio-4f19n3` - `job_bqqv0nm5gjvdptf` (name `skippy-inkling2-m3uns-c6-m3ultra-1f27d40bb9c0`, bundle `1f27d40bb9c0`, rev `c1d8ffcd`,
candidate tree `4c065d3a63d6`, the fourteen patches + `dspark-c6-dispatch.patch` LAST, 11 chunks, budget 14400 s), submitted ONCE
2026-12-13T23:21:02Z by `tools/submit_m3uns.py 6 --write` after its EXPECT row (6) and its spec (`tools/make_m3uns_c6.py --write`, dry
run first); QUEUED at this read - no arm measured yet. NEVER submit this round again (a re-run is `jy rerun job_bqqv0nm5gjvdptf`, at
most ONE). ONE candidate binary, two variants: `kept:` (the kept tree's dispatches) and `c6:GGML_METAL_C6_DISPATCH=1`; per repetition
`old-d7` | `new-kept-d7` | `new-kept-d0` | `new-c6-d7` | `new-c6-d0` | `old-d0`, six repetitions, three per run = 36 timed records.
DECISION: `new-c6-d0` vs `new-kept-d0` paired per repetition, by the rule as written at the +1.0 pct bar; `old-d0` = the round-zero
drift reference, the d7 runs reported only. Proof rule: exactly ONE `C6PROOF` line with step_c6_elided > 0 in each `new-c6-d0` run
and NONE in every other run; a run without its dump line is INVALID, never a slow arm. On the gate host the patch cuts 4197 -> 3577
dispatches per decode compute (MEASURED counts on an M5 Max; predicted +7 to +17 pct, INFERRED - the job decides). Its reading tool
`tools/m3uns_dispatch.py 6` is written, self-tested (29 checks) and was run on the gate log BEFORE the job is read. Item 10's c6
bullet (g) names what to watch at the read.""" % READ

# (1) section 5 heading + the IN FLIGHT paragraph
HEAD_OLD = '## 5. Jobs (state read 2026-12-13T21:48:15Z)'
assert text.count(HEAD_OLD) == 1, 'heading anchor'

# (2) the jobs / heartbeat sentence
J_OLD = ('- 85 jobs, 85 succeeded, 0 failed, 0 running, 0 queued (c5b `job_cc3nmk01cea1gjc` ended 2026-12-13T20:16:44Z, MEASURED - no candidate;')
J_NEW = ('- 86 jobs, 85 succeeded, 0 failed, 0 running, 1 queued (c6 `job_bqqv0nm5gjvdptf` QUEUED on `macstudio-4f19n3` since '
         '2026-12-13T23:21:02Z; c5b `job_cc3nmk01cea1gjc` ended 2026-12-13T20:16:44Z, MEASURED - no candidate;')
U_OLD = '), 0 UNKNOWN (read 2026-12-13T20:36Z). HEARTBEAT `4b48c602` fleet-watch-42 ACTIVE'
U_NEW = '), 0 UNKNOWN (read 2026-12-13T23:28Z). HEARTBEAT `4b48c602` fleet-watch-42 ACTIVE'
R_OLD = 'maxRuns 14, runs 0, first fire 22:00Z, expiring 2026-12-14T03:46:11Z) - created on the operator'
R_NEW = 'maxRuns 14, ' + RUNS + ', first fire 22:00Z, expiring 2026-12-14T03:46:11Z) - created on the operator'
K_OLD = 'KEPT while the climb is active (c6 is registered and being built), which supersedes'
K_NEW = 'KEPT while the climb is active (the c6 job `job_bqqv0nm5gjvdptf` is queued), which supersedes'

# (3) item 8
H_OLD = 'cron */15 UTC; maxRuns 14; runs 0; first fire 22:00Z; expiring 2026-12-14T03:46:11Z = 6.000 h after creation'
H_NEW = 'cron */15 UTC; maxRuns 14; ' + RUNS + '; first fire 22:00Z; expiring 2026-12-14T03:46:11Z = 6.000 h after creation'

# (4) item 10: the c6 bullet
N_OLD = ('      yet; NEXT = the patch, the local gate, the maker/spec/EXPECT row, ONE submit. Records: trail row 21, ledger 214.\n')
N_NEW = ('      yet at that write - all DONE by 23:21:02Z, see BUILT, GATED AND SUBMITTED ONCE below. Records: trail row 21, ledger 214.\n')
B_OLD = ('      reduction. Reading tool: `tools/m3uns_dispatch.py 6` (named in Part A).\n'
         '    - c5b - REGISTERED IN PART A 2026-12-13T19:28Z')
B_NEW = ('      reduction. Reading tool: `tools/m3uns_dispatch.py 6` (named in Part A).\n' + built('%s') +
         '    - c5b - REGISTERED IN PART A 2026-12-13T19:28Z')

# (5) the two stale sentences
S_OLD = 'No patch, no spec, no submit yet.'
S_NEW = ('BUILT, GATED AND SUBMITTED ONCE 2026-12-13T23:21:02Z as `job_bqqv0nm5gjvdptf` (queued at 23:28Z): the c6 bullet in item 10 '
         '(BUILT, GATED AND SUBMITTED ONCE) and the IN FLIGHT paragraph of section 5 hold the build.')

for name, old in (('jobs', J_OLD), ('unknown', U_OLD), ('runs', R_OLD), ('kept', K_OLD), ('item 8', H_OLD), ('c6 NEXT', N_OLD),
                  ('c6 bullet', B_OLD)):
    assert text.count(old) == 1, '%s anchor count %d' % (name, text.count(old))
assert text.count(S_OLD) == 2, 'stale sentence count %d' % text.count(S_OLD)
assert text.count('job_bqqv0nm5gjvdptf') == 0, 'the c6 job id is already in the state file'
assert text.rstrip('\n').split('\n')[-1].startswith('- 2026-12-13T21:48:15Z'), 'the last line is not the 21:48Z pass line'

now = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
new = text.replace(HEAD_OLD, '## 5. Jobs (state read %s)\n\n' % now + INFLIGHT, 1)
new = new.replace(J_OLD, J_NEW, 1).replace(U_OLD, U_NEW, 1).replace(R_OLD, R_NEW, 1).replace(K_OLD, K_NEW, 1)
new = new.replace(H_OLD, H_NEW, 1)
new = new.replace(N_OLD, N_NEW, 1).replace(B_OLD, B_NEW % now, 1)
new = new.replace(S_OLD, S_NEW)
assert new.count('job_bqqv0nm5gjvdptf') >= 8, 'the c6 job id is missing'
assert 'BUILT, GATED AND SUBMITTED ONCE (the 22:00Z pass of fleet-watch-42' in new
wide = [i + 1 for i, l in enumerate(new.split('\n')) if len(l) > 150 and '2026-12-13T2' in l and i + 1 > 1800 and i + 1 < 1930]
print('lines', text.count('\n'), '->', new.count('\n'), '| wide lines in the new paragraph:', wide)
if '--write' in sys.argv:
    bak = '/tmp/RECOVERY-STATE.md.bak-c6sub-%d' % int(time.time())
    open(bak, 'w', encoding='utf-8').write(text)
    open(P, 'w', encoding='utf-8').write(new)
    assert open(P, encoding='utf-8').read() == new, 'read-back'
    print('backup', bak)
    print('written at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
else:
    print('DRY RUN - pass --write to apply (the write time would replace %s in the c6 paragraph)' % now)
