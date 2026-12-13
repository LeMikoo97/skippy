#!/usr/bin/python3
"""edit_readme_c3sub.py [--write] - the README's Round 34 section: the c2 result (measured) and the c3 submit (2026-12-13T07:45:44Z).

Unique anchors, dry run by default.
"""
import os
import sys

P = '/Users/jdumay/skippy-fleet-hillclimb/sync-main/evals/inkling2-metal-hillclimb/fleet/README.md'
write = '--write' in sys.argv
src = open(P, encoding='utf-8').read()
out = src
n = 0


def rep(a, b):
    global out, n
    assert src.count(a) == 1, ('anchor count in the source', src.count(a), a[:100])
    assert out.count(a) == 1, ('anchor count in the evolving text', out.count(a), a[:100])
    out = out.replace(a, b)
    n += 1


# [1] the heading
rep('climb round c2 submitted 2026-12-11T15:08:11Z; in flight): the M3 Ultra no-speculation climb, M3U-NS',
    'climb round c2 measured 2026-12-12T00:17:09Z; climb round c3 submitted 2026-12-13T07:45:44Z and queued): the M3 Ultra '
    'no-speculation climb, M3U-NS')

# [2] the c2 bullet: the result replaces "the bounds ... before any code."
rep('  `SKIPPY_PIPELAT=1`). The bounds of the later candidates are computed from it before any code.',
    '''  `SKIPPY_PIPELAT=1`).
- Round c2 - RESULT (measured; the job ended 2026-12-12T00:17:09Z, V1-V3 clean; a profile, no verdict - the standing number
  stays 40.432): T = 24.734 ms per token (40.430 tok/s over six un-instrumented runs, spread 2.126 pct), and the serialized GPU
  execute time per compute E = 29.439 ms = 1.190 x T, so the hypothesis HOLDS: the token is GPU-bound. Host encode K = 11.656 ms
  per compute (overlapped); pipe wake 24.651 + 0.297 from wake to the end. Per compute by class (exec ms, share, commands,
  nodes, MB, GB/s, ms above the bandwidth floor): other 11.971, 40.664 pct, 1112, 5652, 219.220, 18.35, 11.701; matmul 11.881,
  40.358 pct, 893, 1073, 16231.590, 1366.20, 0.000; recurrent 3.018, 10.252 pct; attention 1.793, 6.091 pct; kv_write 0.776,
  2.636 pct. Bounds (inferred; a cut of 25 / 50 / 100 pct of a class's exec time): other +13.8 / +31.9 / +93.8 pct tok/s, matmul
  +13.6 / +31.6 / +92.4, recurrent +3.1 / +6.5 / +13.9, attention +1.8 / +3.8 / +7.8, kv_write +0.8 / +1.6 / +3.2 - so reaching
  +50 pct needs both large classes cut at once, and matmul already runs at 1366 GB/s. An op-level read on the local host (an
  M5 Max, local times never count) shows what "other" is: 11473 nodes = 8342 fusion groups = 4264 GPU dispatches per token, 88.8
  per layer x 48, of which a dozen are large kernels and about 80 are tiny dependent dispatches (CONT, CONCAT, RMS_NORM, MUL,
  SCALE, SET_ROWS, small matmuls) - inferred: the step is bound by the number of small dependent dispatches, not by bandwidth.
- Round c3 - SUBMITTED 2026-12-13T07:45:44Z (Part A "Round 34, climb round c3", registered 2026-12-12T00:57:38Z): a second profile
  round, op-level, no A/B arm and no verdict; the standing number stays 40.432. Hypothesis (inferred): the SMALL groups of the
  node arm (under 1 MB of sources per launch) take at least 50 pct of that arm's serialized GPU time; falsified below 30 pct. The
  candidate binary is the c1 tree + one diagnostic patch `dspark-nodeprof.patch` - inactive unless `GGML_METAL_NODE_PROFILE` is
  set - which keeps, per node count and per group kind, the count, the summed and the maximum GPU time and the source bytes, and
  prints `NODEPROF_DUMP` plus one cumulative line per kind every 8 computes; the harness is the c2 harness plus a `NODEPROF`
  record. Job `job_2pn2ypxcs1wge4x`, `skippy-inkling2-m3uns-c3-m3ultra-e00741379c76` (bundle `e00741379c76` = the round-30 order
  + the diagnostic patch, 35 files); local gate `r34-local/gate-nodeprof` passed (rc=0, 11473 nodes / 8342 groups per compute,
  167 kinds, counts divide by the computes). The first diagnostic did not compile - C++ STL headers inside an Objective-C `.m`
  file - and was rebuilt in plain C; the reading tool `tools/m3uns_nodeprof.py` self-tests. Read with
  `tools/m3uns_nodeprof.py 3` when the job ends.''')

# [3] the tools line of the Round 34 section
rep('Tools: `m3uns_report.py` (the rule as written; self-test), `make_m3uns_c1.py` and `make_m3uns_c2.py` (the specs, with their\n'
    'checks), `submit_m3uns.py` (one submit per round), `c2_harness.py` (derives the c2 harness from the round-30 one),\n'
    '`m3uns_profile.py` (reads the c2 job log).',
    'Tools: `m3uns_report.py` (the rule as written; self-test), `make_m3uns_c1.py`, `make_m3uns_c2.py` and `make_m3uns_c3.py` (the\n'
    'specs, with their checks), `submit_m3uns.py` (one submit per round), `c2_harness.py` (derives the c2 harness from the round-30\n'
    'one), `nodeprof_harness.py` (derives the c3 harness), `m3uns_profile.py` (reads the c2 job log), `m3uns_nodeprof.py` (reads the\n'
    'c3 job log; self-test) and `fix_nodeprof.py` (rebuilds the diagnostic in plain C).')

assert '\t' not in out
print('edits', n, 'lines', len(src.split('\n')), '->', len(out.split('\n')))
if not write:
    print('dry run only (pass --write)')
    sys.exit(0)
open(P, 'w', encoding='utf-8').write(out)
print('WRITTEN', P)
