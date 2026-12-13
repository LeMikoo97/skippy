#!/usr/bin/python3
"""edit_state_c4submitted.py - record round 34 c4's submission (job_1mhmw0k9h8xb0z2) in RECOVERY-STATE.md.

usage: edit_state_c4submitted.py [--write]   dry run by default; backup to /tmp/dir1.
Unique anchors; the last non-empty line must remain a '- 2026-' pass line.
"""
import os
import shutil
import sys
import time

P = '/Users/jdumay/skippy-fleet-hillclimb/RECOVERY-STATE.md'
src = open(P).read()
out = src


def rep(a, b):
    global out
    assert src.count(a) == 1, ('anchor not unique or absent', a[:90], src.count(a))
    assert out.count(a) == 1, ('anchor lost', a[:90])
    out = out.replace(a, b)


NOW = time.strftime('%Y-%m-%dT%H:%MZ', time.gmtime())

# (1) section 5: the c4 job is in flight; the c3 paragraph stays as the history of what came before
A1 = 'NOTHING IN FLIGHT (read 2026-12-13T14:15Z): the climb round c3 job'
B1 = ('ONE JOB IN FLIGHT (read ' + NOW + '): climb round c4 - the iq2_xxs MoE gate/up GEMV variant sweep at depth 0 on `macstudio-4f19n3` -\n'
      '`job_1mhmw0k9h8xb0z2`, name `skippy-inkling2-m3uns-c4-m3ultra-e56817b4c437`, bundle `e56817b4c437` (the c2 bundle byte for byte: the\n'
      'fourteen patches, the c2 harness, the bench, the collectors - NO new patch and NO harness change, so the job builds the code c1 built),\n'
      'rev `c1d8ffcd`, submitted ONCE 2026-12-13T14:48:35Z by `tools/submit_m3uns.py 4 --write` after its EXPECT row (round 4) and its spec\n'
      '(`tools/make_m3uns_c4.py --write`, dry run first: 5 leaves changed against the c2 spec, the bundle chunks unchanged); QUEUED unplaced at this\n'
      'read. Hypothesis and bound are fixed in Part A (2026-12-13T14:34Z, the entry above Round 36): >= +1.0 pct of depth-0 tok/s from one of nine\n'
      '`GGML_METAL_IQ2XXS_MV` variants against the plain `cg_oh` arm, bounded by the c3 bound 1.274 ms per token = 5.1 pct of T = 24.792 ms (48\n'
      'launches at 39.91 us). Arms: warm-up at depth 7 | settle | 3 x `sweep-d0` | the nine `sweep-x-<variant>-d0` arms, two runs each (the harness\n'
      'always runs its extra arms twice, interleaved). NO verdict: a sweep round keeps nothing. Local gate `r34-local/gate-c4sw` (two arms v1 and\n'
      'r8, one repetition, no settle) read rc=0, done (failed arms: 0), no FATAL, ids `280359ac9279c7e0` in every run, the plain arm on\n'
      '`variant=cg_oh`, and each variant arm its own firing proof (`MUL_MV_ID_TUNING base=kernel_mul_mv_id_iq2_xxs_f32_v1` / `_r8`); its tokens/s\n'
      'never count. TO WRITE BEFORE THE JOB IS READ: `tools/m3uns_varsweep.py 4` (named in Part A), then read with it.\n\n'
      'BEFORE THAT, NOTHING WAS IN FLIGHT (read 2026-12-13T14:15Z): the climb round c3 job')
rep(A1, B1)

# (2) section 5: the jobs line
A2 = ('- 83 jobs, 82 succeeded, 0 running, 0 queued (c3 ended MEASURED 2026-12-13T14:04:46Z), 0 UNKNOWN (read 2026-12-13T14:15Z).')
B2 = ('- 83 jobs, 82 succeeded, 0 running, 1 queued (c4 `job_1mhmw0k9h8xb0z2`, submitted 2026-12-13T14:48:35Z, unplaced; c3 ended MEASURED\n'
      '  2026-12-13T14:04:46Z), 0 UNKNOWN (read ' + NOW + ').')
rep(A2, B2)

# (3) section 5: the heartbeat sentence of the jobs line
A3 = 'NO job of this campaign is in flight now (round c4 is registered in Part A and its candidate is being prepared);'
B3 = 'ONE job of this campaign is in flight: round c4 `job_1mhmw0k9h8xb0z2` (queued 2026-12-13T14:48:35Z);'
rep(A3, B3)

# (4) item 8: the schedule now covers a job in flight
A4 = ('   ordered item is due": the climb is the order). It was DELETED at 2026-12-13T14:34:41Z, once `966725af` fleet-watch-39 was verified, with its\n'
      '   schedule file gone at that check; a NEW schedule is created only when the c4 job is submitted.')
B4 = ('   ordered item is due": the climb is the order). It was DELETED at 2026-12-13T14:34:41Z, once `966725af` fleet-watch-39 was verified, with its\n'
      '   schedule file gone at that check; a NEW schedule is created only when the c4 job is submitted - and that job WAS submitted at\n'
      '   2026-12-13T14:48:35Z (`job_1mhmw0k9h8xb0z2`, queued on macstudio-4f19n3), so `966725af` fleet-watch-39 covers a job in flight from that\n'
      '   moment (its next fire 15:00Z).')
rep(A4, B4)

# (5) item 10: the OPEN line and the (d) paragraph as executed
A5 = '   conversion stays a review decision. OPEN in the climb: the c2 job (next bullet), c3 (queued) and c4.'
B5 = '   conversion stays a review decision. OPEN in the climb: the c4 job `job_1mhmw0k9h8xb0z2` (the bullet below), c3 measured, c2 measured.'
rep(A5, B5)

A6 = ('      calibration (MUL_MAT_ID iq2_xxs 1.274 ms and FLASH_ATTN_EXT 1.191 ms per token); its candidate is the c1 tree plus a new patch,\n'
      '      developed on the local gate host (local tokens/s never count), gate-checked, bundled with tools/make_m3uns_c4.py and submitted ONCE with\n'
      '      tools/submit_m3uns.py 4 --write after its EXPECT row; one job per round, one re-run at most.')
B6 = ('      calibration (MUL_MAT_ID iq2_xxs 1.274 ms and FLASH_ATTN_EXT 1.191 ms per token); AS REGISTERED in Part A at 2026-12-13T14:34Z and AS\n'
      '      EXECUTED: the candidate is the c1 tree UNCHANGED (no new patch, no harness change) and the round is a depth-0 variant sweep of the\n'
      '      existing GGML_METAL_IQ2XXS_MV family - nine arms through one environment knob, so the sweep itself is the measurement; the local gate\n'
      '      r34-local/gate-c4sw ran two of the arms in the job\'s configuration (rc=0, failed arms 0, both firing proofs), local tokens/s never\n'
      '      count, the spec is tools/make_m3uns_c4.py --write (5 leaves changed against the c2 spec) and the job went to the lab ONCE with\n'
      '      tools/submit_m3uns.py 4 --write after its EXPECT row; one job per round, one re-run at most.')
rep(A6, B6)

# (6) item 10: the c4 bullet, above c3's
A7 = '    - c3 - ENDED 2026-12-13T14:04:46Z, MEASURED'
B7 = ('    - c4 - SUBMITTED 2026-12-13T14:48:35Z, QUEUED (a sweep round, no verdict, standing stays 40.432): `job_1mhmw0k9h8xb0z2`, name\n'
      '      `skippy-inkling2-m3uns-c4-m3ultra-e56817b4c437`, bundle `e56817b4c437` (the c2 bundle byte for byte - the fourteen patches, the c2\n'
      '      harness, the bench, the collectors; no new patch, no harness change), rev `c1d8ffcd`, node `macstudio-4f19n3`, budget 14400 s. Part A\n'
      '      registered it at 2026-12-13T14:34Z (the entry above Round 36) BEFORE the spec. Arms: warm-up at depth 7 | settle | 3 x `sweep-d0`\n'
      '      (the default `cg_oh`) | nine `sweep-x-<variant>-d0` arms at two runs each: `off`, `v1`, `r8`, `ru_oh`, `rm_oh`, `f16c_bal`, `mk_bal`,\n'
      '      `g64m_oh`, `f4c_oh`. Local gate `r34-local/gate-c4sw/correctness.log` (2026-12-13T14:45:59Z-14:47:27Z, checkout ebc2c2cc, harness\n'
      '      bb206545, two arms v1 and r8 at one repetition, no settle): rc=0, done (failed arms: 0), no FATAL, ids `280359ac9279c7e0` in every\n'
      '      run, the plain arm `IQ2XXS_MV_TUNING variant=cg_oh selected=1`, v1 `variant=v1 smem=12288 selected=1` with\n'
      '      `MUL_MV_ID_TUNING base=kernel_mul_mv_id_iq2_xxs_f32_v1`, r8 `variant=r8 selected=1` with `..._f32_r8`; the gate\'s tokens/s never count.\n'
      '      Spec `recovery-src/specs/m3uns-c4-m3ultra.json` (mode 600) + manifest `recovery-src/m3uns-c4-m3ultra-manifest.json`; EXPECT row round\n'
      '      4 in `tools/submit_m3uns.py`; submit record `recovery-src/m3uns-c4-m3ultra-submit.json`; trail row c4 submitted; ledger line 200;\n'
      '      gbrain #1538. TO WRITE BEFORE THE JOB IS READ: `tools/m3uns_varsweep.py 4` (Part A names it): per arm the three (plain) or two\n'
      '      (variant) runs\' median tok/s, the arm mean and spread, the difference against the plain arm, every arm\'s firing proof (a variant that\n'
      '      fell back to the reference kernel is reported as NOT FIRED, never as slow), the byte arithmetic at 5.47 MB per launch, and the\n'
      '      hypothesis check at the 1.0 pct line (>= 1.0 = a candidate for c5\'s paired A/B; < 1.0 = the family is closed and c5 takes\n'
      '      FLASH_ATTN_EXT at 1.191 ms).\n'
      '    - c3 - ENDED 2026-12-13T14:04:46Z, MEASURED')
rep(A7, B7)

lines = [l for l in out.split('\n') if l.strip()]
assert lines[-1].startswith('- 2026-'), lines[-1][:60]
if '--write' in sys.argv:
    os.makedirs('/tmp/dir1', exist_ok=True)
    shutil.copy(P, '/tmp/dir1/RECOVERY-STATE.md.%d' % int(time.time()))
    open(P, 'w').write(out)
    print('written at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'lines', out.count('\n'), 'bytes', len(out.encode()))
else:
    print('dry run', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'lines', out.count('\n'), 'bytes', len(out.encode()))
