#!/usr/bin/python3
"""edit_state_c3measured.py <now> [--write]

Section 5 (the in-flight paragraph and the jobs line), item 10's c3 bullet and item 8's reason after the c3 profile job of the
M3 Ultra climb ENDED 2026-12-13T14:04:46Z and was MEASURED (hypothesis FALSIFIED at a raw small share of 28.5 pct).
Unique anchors, dry run by default, last-line pass-line check.
"""
import os
import shutil
import sys
import time

P = '/Users/jdumay/skippy-fleet-hillclimb/RECOVERY-STATE.md'
args = sys.argv[1:]
write = '--write' in args
pos = [a for a in args if not a.startswith('--')]
assert len(pos) == 1, __doc__
now = pos[0]
src = open(P, encoding='utf-8').read()
out = src
n = 0


def rep(a, b):
    global out, n
    assert src.count(a) == 1, ('anchor count in the source', src.count(a), a[:110])
    assert out.count(a) == 1, ('anchor count in the evolving text', out.count(a), a[:110])
    out = out.replace(a, b)
    n += 1


A1 = ('In flight (read 2026-12-13T07:46Z; status only, never a wait): ONE lab job - ROUND 34 climb round c3, the op-level depth-0 PROFILE job\n'
      '`job_2pn2ypxcs1wge4x` (skippy-inkling2-m3uns-c3-m3ultra-e00741379c76; bundle e00741379c76; submitted 2026-12-13T07:45:44Z on macstudio-4f19n3,\n'
      'QUEUED at the submit) - a profile, no verdict; the standing number stays 40.432. Read it when it ends with\n'
      '`bash tools/save_logs.sh fleet-jobs-all.json` then, in ONE step, `/usr/bin/python3 tools/m3uns_nodeprof.py 3 --write &&\n'
      '.venv-mlflow/bin/python tools/mlflow_export.py --write <the result file it names>`; INVALID -> the ONE `jy rerun job_2pn2ypxcs1wge4x`. The c2 job\n'
      '`job_yay05byk7p911yc` is the history below.')
B1 = ('NOTHING IN FLIGHT (read ' + now + '): the climb round c3 job `job_2pn2ypxcs1wge4x` ENDED 2026-12-13T14:04:46Z (succeeded) and is\n'
      'MEASURED - a profile, no verdict, the standing number stays 40.432: T = 24.792 ms per token = 40.335 tok/s (six un-instrumented runs, spread\n'
      '1.344 pct, drift +0.24 pct against c1 24.733); 182 computes of the 11473-node decode graph, 8342 groups per compute of which 4078 dispatch NO\n'
      'kernel, 90.3 ms of raw command-buffer GPU time per compute; the SMALL kinds (under 1 MB of sources per launch) are 95 kinds / 3735 groups =\n'
      'raw 25.736 ms (28.5 pct) and corrected 1.11 ms (21.7 pct), the LARGE 12 kinds / 529 groups = raw 10.13 ms / corrected 3.996 ms; the registered\n'
      'hypothesis (the raw small share is at least 50 pct) is FALSIFIED below its 30 pct bar. Record: result file\n'
      'record/results/m3uns-c3-m3ultra-e00741379c76.json (written ONCE 14:16Z; MLflow run be8e03fdb3764659b77b17a9f9772f9d logged once - never export\n'
      'it again); Part B 14:18:06Z; trail row c3 measured; ledger line 194; gbrain #1534; the README Round 34 section; item 10. NEXT: round c4 is\n'
      'DEVELOPED LOCALLY (one hypothesis bounded by the c3 tables, stated in Part A before its spec; the candidate built and gate-checked on this host;\n'
      'local tokens/s never count) and only then submitted as ONE job - so no lab job of this campaign is in flight until that submit.')
rep(A1, B1)

A2 = '82 jobs, 81 succeeded, 0 running, 1 queued (c3, job_2pn2ypxcs1wge4x), 0 UNKNOWN (read 2026-12-13T07:46Z)'
B2 = '83 jobs, 82 succeeded, 0 running, 0 queued (c3 ended MEASURED 2026-12-13T14:04:46Z), 0 UNKNOWN (read ' + now + ')'
rep(A2, B2)

A3 = ('    - c3 - SUBMITTED 2026-12-13T07:45:44Z: job `job_2pn2ypxcs1wge4x`')
B3 = ('    - c3 - ENDED 2026-12-13T14:04:46Z, MEASURED (the hypothesis is FALSIFIED - the bullet below is the history of the submission): job `job_2pn2ypxcs1wge4x`')
rep(A3, B3)

A4 = ('WHEN\n      THE c3 JOB ENDS: (a) `bash tools/save_logs.sh fleet-jobs-all.json`; (b) in ONE step `/usr/bin/python3 tools/m3uns_nodeprof.py 3 --write &&\n'
      '      .venv-mlflow/bin/python tools/mlflow_export.py --write <the result file it names>`; INVALID -> the ONE `jy rerun job_2pn2ypxcs1wge4x`; invalid\n'
      '      twice -> NOT MEASURED: tell the operator and STOP; valid -> the STATE line, the table, the small / large split, the bounds; (c) Part B\n'
      '      (tools/record_entry.py), the trail row c3 measured, the ledger line, gbrain, this file items 5 and 10, the README; (d) round c4: ONE\n'
      '      hypothesis with its bound from the c3 table, in Part A BEFORE its spec; its candidate is developed on the local gate host (local runs never\n'
      '      count) and goes to the lab as an A/B job of the baseline command; (e) refresh + push, the pass note, a short reply.')
B4 = ('ORDER (a)-(c) DONE 2026-12-13T14:04:46Z-14:18Z, (d) is next, (e) closes the pass: (a) the log copied (job-logs/job_2pn2ypxcs1wge4x.log,\n'
      '      213030 bytes, 14:15:48Z) after re-reading the job table (the first save_logs call saw a stale row and copied nothing - the table must be\n'
      '      REFRESHED before it); (b) `/usr/bin/python3 tools/m3uns_nodeprof.py 3 --write` then ONE MLflow export in the same step: result file written\n'
      '      ONCE 14:16Z, MLflow run be8e03fdb3764659b77b17a9f9772f9d logged once 14:17Z - never export it again. V1 ok, V2 ok, V3 reported (settle\n'
      '      1957 s, load1 1.39 under the 1.5 limit, every thermal clause "No ..."). TWO TOOL FIXES DISCLOSED BEFORE THE WRITE (tools/m3uns_nodeprof.py:\n'
      '      an extra V2 clause "to - from + 1 == computes" that the REGISTERED V2 text does not contain - it fired on this log and reported INVALID,\n'
      '      the registered text asks only for a dumped block with a NODEPROF_DUMP header and at least 200 lines whose counts divide by the header\'s\n'
      '      computes; tools/mlflow_export.py: its profile branch assumed a dict `node` and c2\'s schema - now tolerant and with its own\n'
      '      m3uns-nodeprofile branch). THE RESULT: the small kinds (95, 3735 groups per compute) hold 28.5 pct of the RAW arm and 21.7 pct of the\n'
      '      corrected time; the LARGE kinds (12, 529 groups) 10.13 ms raw / 3.996 ms corrected; the hypothesis (raw small share >= 50 pct, falsified\n'
      '      below 30 pct) is FALSIFIED; the corrected column is an aid ONLY - its c0 = 13.36 us per no-kernel command buffer puts the whole compute at\n'
      '      5.11 ms against an un-instrumented 24.79 ms, which contradicts c2\'s measured E = 1.190 x T (INFERRED: c0 is too aggressive under\n'
      '      instrumentation), and no round is decided on it; (c) Part B recorded 14:18:06Z (record/FLEET.md, "Round 34 c3 - the op-level depth-0\n'
      '      profile MEASURED"), trail row c3 measured, ledger line 194, gbrain #1534, this file items 5 and 10, the README\'s Round 34 section;\n'
      '      (d) ROUND c4, the next step: ONE hypothesis bounded by the c3 tables and stated in Part A BEFORE its spec - the lead is (INFERRED) the\n'
      '      4078 NO-KERNEL command buffers per compute (49 pct of the groups, 60 pct of the raw arm) plus the two large-kernel bounds that survive the\n'
      '      calibration (MUL_MAT_ID iq2_xxs 1.274 ms and FLASH_ATTN_EXT 1.191 ms per token); its candidate is the c1 tree plus a new patch,\n'
      '      developed on the local gate host (local tokens/s never count), gate-checked, bundled with tools/make_m3uns_c4.py and submitted ONCE with\n'
      '      tools/submit_m3uns.py 4 --write after its EXPECT row; one job per round, one re-run at most.')
rep(A4, B4)

A5 = ('   fire 12:45Z). It is kept while a lab job is in flight or an ordered item is due - ONE job is in flight: the climb round c3\n'
      '   `job_2pn2ypxcs1wge4x`.')
B5 = ('   fire 12:45Z). It is kept while a lab job is in flight or an ordered item is due. At this write NOTHING is in flight (c3 ended MEASURED\n'
      '   2026-12-13T14:04:46Z) but the campaign\'s next round (c4) is being prepared and the operator\'s climb is standing work, so this schedule stays\n'
      '   for now (INFERRED reading of "an ordered item is due": the climb is the order); it is deleted, with no successor, as soon as no job of this\n'
      '   campaign is in flight and no round is being prepared - and a NEW schedule is created only when the c4 job is submitted.')
rep(A5, B5)

last = [l for l in out.split('\n') if l.strip()][-1]
assert last.startswith('- 2026-'), last[:120]
print('edits:', n, 'lines', len(src.split('\n')), '->', len(out.split('\n')))
if not write:
    print('dry run only (pass --write)')
    sys.exit(0)
os.makedirs('/tmp/dir1', exist_ok=True)
shutil.copy2(P, '/tmp/dir1/STATE.before-c3measured.md')
open(P, 'w', encoding='utf-8').write(out)
print('WRITTEN at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
