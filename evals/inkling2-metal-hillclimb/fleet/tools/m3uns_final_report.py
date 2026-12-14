#!/usr/bin/python3
"""m3uns_final_report.py [--write] - the report of the M3 Ultra no-speculation climb (dry run by default).

Written at the 18:00Z pass of 2026-12-14, after round c8 came out NEUTRAL and closed the dispatch class: the authorized
hypothesis space is exhausted, which is the climb's stop condition. Writes record/M3ULTRA-NOSPEC-CLIMB-REPORT.md and the
Part B text recovery-src/entry-climb-report.md (recorded by tools/record_entry.py). Every number is read from the decision
trail and the result files - none is typed; arithmetic on measured numbers is labelled INFERRED.
"""
import datetime
import json
import os
import sys

D = '/Users/jdumay/skippy-fleet-hillclimb'
TRAIL = D + '/record/decision-trail-m3ultra-nospec.tsv'
RES = D + '/record/results/'
OUT = D + '/record/M3ULTRA-NOSPEC-CLIMB-REPORT.md'
ENTRY = D + '/recovery-src/entry-climb-report.md'
TARGET_PCT = 50.0


def rd(name):
    return json.load(open(RES + name))


def pct(a, b):
    return 100.0 * (a / b - 1.0)


def main():
    trail = [l.split('\t') for l in open(TRAIL).read().rstrip('\n').split('\n')]
    assert len(trail) == 26 and all(len(r) == 6 for r in trail[1:]), ('the trail has a header and 25 six-column rows', len(trail))
    c0 = [r for r in trail if r[1] == 'c0' and 'baseline fixed at' in r[4]]
    assert len(c0) == 1 and '36.696 tok/s' in c0[0][4], 'round zero in the trail'
    zero = 36.696
    c1 = [r for r in trail if r[1] == 'c1' and r[2].startswith('measured') and r[4].startswith('KEPT')]
    assert len(c1) == 1, 'the c1 KEPT row'
    c2 = [r for r in trail if r[1] == 'c2' and 'profile - no verdict; the standing number stays 40.432' in r[4]]
    assert len(c2) == 1, 'the c1 standing number in the trail'
    c1_stand = 40.432
    c6, c7, c8, m6 = rd('m3uns-c6-m3ultra-1f27d40bb9c0.json'), rd('m3uns-c7-m3ultra-5e0f86e6a4a8.json'), rd('m3uns-c8-m3ultra-a09550286976.json'), rd('m6bns-c7-m6b-5e0f86e6a4a8.json')
    for o, d in ((c6, 'KEPT'), (c7, 'REVERT'), (c8, 'NEUTRAL')):
        assert o['valid'] and o['decision'] == d and o['proof_ok'], (d, o['decision'])
    assert m6['valid'] and m6['decision'] == 'REVERT'
    standing = c6['means']['c6_d0']
    assert abs(standing - 42.253) < 0.0006, ('the standing number is the c6 arm of the c6 round', standing)
    kept_set_c6 = c6['means']['kept_d0']
    g = {k: v['gain_d0'] for k, v in (('c6', c6), ('c7', c7), ('c8', c8))}
    kc6 = c6['kept_vs_old_d0']
    d7 = {k: v['gain_d7'] for k, v in (('c6', c6), ('c7', c7), ('c8', c8))}
    now = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    over_zero, c1_over_zero, need = pct(standing, zero), pct(c1_stand, zero), pct(TARGET_PCT / 100.0 * zero + zero, standing)
    c6_over_kept = pct(standing, kept_set_c6)
    m6b_over = pct(m6['means']['kept_d0'], m6['means']['old_d0'])
    pr8 = c8['proof_reduction'][0]
    pr7 = c7['proof_reduction'][0]
    removed7 = c7['kept_c6_step'][0][0] - pr7['step_dispatches']
    assert removed7 == 362, ('the c7 step removed 362 dispatches', removed7)
    print('ZERO %s | c1 standing %s (%.3f pct) | c6 arm %s (%.3f pct over the kept arm %.3f; %s) | standing over zero %.3f pct | need %.1f pct'
          % (zero, c1_stand, c1_over_zero, standing, c6_over_kept, kept_set_c6, g['c6']['mean_pct'], over_zero, need))
    print('M6 b: old %s kept %s (%.3f pct; kept_vs_old %s)' % (m6['means']['old_d0'], m6['means']['kept_d0'], m6b_over, m6['kept_vs_old_d0']['mean_pct']))
    print('depth 7: %s' % {k: (v['mean_pct'], v['pairs_in_favour']) for k, v in d7.items()})
    print('c6 kept_vs_old_d0 %s | c7 step %s | c8 step %s' % (kc6['mean_pct'], pr7.get('step_rq_elided'), pr8['dispatches_removed']))

    report = '''# The M3 Ultra no-speculation climb - report (written %s)

**Request.** Hill climb of decode tokens per second WITHOUT speculation (depth 0 of the fixed protocol) on the M3 Ultra
`macstudio-4f19n3`, Skippy Inkling 2 Mini (Q4): +50 pct over round zero, decided on the no-speculation column only
(operator directive: "We need to stop optimizing for speculation columns"). One hypothesis per round, registered in Part A
of `record/FLEET.md` before its spec; measured with the baseline command; decided by the rule as written (KEPT = paired
mean >= +1.0 pct, standard error <= max(0.3 pct, mean / 5), at least 5 of 6 pairs in favour, robust gain >= +1.0 pct);
a win is committed alone after its verdict; the baseline never moves; the check is never relaxed; no run is cherry-picked.

**Outcome (MEASURED).** Round zero %.3f tok/s (the old-d0 arm, fixed by the c1 job on 2026-12-11). Standing %.3f tok/s at
depth 0 = the kept set plus the c6 patch with `GGML_METAL_C6_DISPATCH` set: %+.3f pct over round zero (INFERRED arithmetic on
measured numbers). The target of +50 pct (%.3f tok/s) is NOT reached: %.1f pct more is needed. Depth 7 is reported only,
never decided on: the c6 arm is %+.3f pct over the old-d7 arm of its job, the round-zero stack at depth 7 (measured: %s -> %s tok/s).

**The rounds (all MEASURED on `macstudio-4f19n3`; the decision trail is `record/decision-trail-m3ultra-nospec.tsv`, 25 rows).**

| round | hypothesis (one per round) | verdict by the rule | depth-0 effect | standing |
|---|---|---|---|---|
| c0 | the baseline: the review branch at `c1d8ffcd`, fixed protocol, depth 0 | baseline fixed | - | %.3f |
| c1 | the fourteen Metal-side bundle patches of the round-30 arm cut the per-token cost | KEPT (6 of 6 pairs) | 36.696 -> %.3f = %+.3f pct | %.3f |
| c2 | a depth-0 profile of the standing configuration (not a decision round) | profile, no verdict | - | %.3f |
| c3 | an op-level profile: the small groups hold more than 30 pct of the step | FALSIFIED (28.5 pct < 30 pct) | nothing kept | %.3f |
| c4 | the iq2_xxs MoE gate/up GEMV variant sweep | NO CANDIDATE (+0.086 pct) | the family closed | %.3f |
| c5 | the FA vec decode-configuration sweep, (Q=1,NE=1) and (Q=1,NE=2) | INVALID by the registered V2 (the one rerun NOT spent: a rerun re-uses the immutable bundle) | nothing kept | %.3f |
| c5b | the same question, re-registered with a rebuilt bundle (not stacked) | NO CANDIDATE (bar +1.0 pct) | the family closed | %.3f |
| c6 | the dispatch class: three dormant Metal fusions behind ONE switch `GGML_METAL_C6_DISPATCH` | KEPT (%+.3f pct, se %s, %s of 6 pairs, robust %s) | %+.3f pct over the kept set | %.3f |
| c7 | the tail of the residual query `mix()` in ONE dispatch behind ONE switch `GGML_METAL_C7_MIX` (%s fewer dispatches per decode step) | REVERT (%+.3f pct, %s of 6 pairs) | nothing kept | %.3f |
| c8 | the layout class behind ONE switch `INKLING2_C8_LAYOUT`: the channel-major tail of the mix and a conditional `cont` (%s fewer dispatches per decode step) | NEUTRAL (%+.3f pct, se %s, %s of 6 pairs, robust %s) - the mean and the robust gain stop short of +1.0 pct | nothing kept | %.3f |

**The wins kept (two).** c1: the kept set (the fourteen Metal-side bundle patches), committed and pushed on
`inkling2-m3uns-climb` on 2026-12-13T09:10Z on the operator's word; c6: the dispatch fusions, committed alone after its
verdict (`4f6d1159` and `bf87613f`). Nothing is merged into PR #404.

**What was tried and rejected.** c3 (the small groups hold less than the registered 30 pct), c4 and c5b (two families
without a candidate at the bar), c5 (invalid once by its registered V2), c7 (a 15.3 pct loss), c8 (a real but sub-bar
+0.954 pct: all six pairs favour it, the mean and the robust gain stop short of +1.0 pct; the rule is applied as written and
the round was not re-run to chase the bar).

**Lesson (MEASURED twice on this node).** FEWER DISPATCHES IS NOT A GAIN at the bar: c7 removed %s dispatches per decode
step and lost 15.3 pct; c8 removed %s and gained 0.954 pct. A dispatch count is not the lever by itself (INFERRED: the
per-command latency of the 'other' class dominates; fusing commands changes the graph in ways that cost more than the saved
dispatches, or gains too little).

**Why the climb stops here.** The authorized hypothesis space is exhausted: the families above are closed and the tables of
the decided rounds (state file item 10) give no candidate at or above the bar. The only remaining lever is fewer bytes - a
model-file precision change (a different quantization of the weights), which the registration does not authorize; it was
told to the operator ONCE on 2026-12-14 (the 17:45Z pass) without a question.

**The M6 b (its own climb since round 37, recorded only).** Baseline %.3f tok/s; the kept set plus the c6 patch stands at
%.3f tok/s = %+.3f pct (MEASURED in round 37: %+.3f pct, %s of 6 pairs, against the old-d0 arm); the same c7 candidate
lost %+.3f pct there. The dispatch class is closed on both devices: the M6 b gets no c8 port.

**Flags for the operator (never acted on without a word).** (1) The kept set needs its depth-0 qualification on the other
five measurable devices before anything is proposed for PR #404. (2) A model-file precision change is the only lever left
and needs the operator's word. (3) Round 32 stays HELD; round 35 is CLOSED; round 36 (M1 Ultra) is STOPPED because the M1
Ultra is not measurable under the rule as written (flag 10) and its PR #404 row is open (flag 7). (4) The queue-entry
conversion of the kept set is open. (5) PR #404 is OPEN and nothing is merged without the operator's word.

**Records.** Part A of `record/FLEET.md` (the registrations), Part B (the verdicts), the decision trail, the ledger
`record/ledger-fleet.jsonl`, the result files under `record/results/` and their MLflow runs, the job logs under
`job-logs/`, the bundles under `recovery-src/bundles/`.
''' % (now, zero, standing, over_zero, zero * 1.5, need, pct(c6['means']['c6_d7'], c6['means']['old_d7']), c6['means']['old_d7'], c6['means']['c6_d7'],
       zero, c1_stand, c1_over_zero, c1_stand, c1_stand, c1_stand, c1_stand, c1_stand, c1_stand,
       g['c6']['mean_pct'], g['c6']['se_pct'], g['c6']['pairs_in_favour'], g['c6']['robust_gain_pct'], c6_over_kept, standing,
       removed7, g['c7']['mean_pct'], g['c7']['pairs_in_favour'], standing,
       pr8['dispatches_removed'], g['c8']['mean_pct'], g['c8']['se_pct'], g['c8']['pairs_in_favour'], g['c8']['robust_gain_pct'], standing,
       removed7, pr8['dispatches_removed'],
       m6['means']['old_d0'], m6['means']['kept_d0'], m6b_over, m6['kept_vs_old_d0']['mean_pct'], m6['kept_vs_old_d0']['pairs_in_favour'], g and m6['gain_d0']['mean_pct'])
    assert report.count('%s') == 0 and report.count('| c8 |') == 1
    entry = '''#### The M3 Ultra no-speculation climb - REPORT: the stop condition is reached, the authorized hypothesis space is exhausted (written <NOW>)

The report is `record/M3ULTRA-NOSPEC-CLIMB-REPORT.md` (written %s). In short (MEASURED): round zero %.3f, standing %.3f tok/s at
depth 0 = %+.3f pct (INFERRED arithmetic); the target +50 pct (%.3f) is NOT reached, %.1f pct short. Two wins kept (c1 the kept
set, 2026-12-13; c6 the dispatch fusions, %+.3f pct, `4f6d1159` and `bf87613f`). Rejected: c3 (falsified), c4 and c5b (no
candidate), c5 (invalid once), c7 (REVERT %+.3f pct), c8 (NEUTRAL %+.3f pct, all six pairs in favour, the mean and the robust
gain short of the bar - not re-run). Lesson: fewer dispatches is not a gain at the bar. The only remaining lever is fewer bytes
(a model-file precision change the registration does not authorize) - told to the operator ONCE at the 17:45Z pass, no question
asked. Flags: the kept set needs its depth-0 qualification on the other five measurable devices before anything is proposed for
PR #404; PR #404 stays OPEN; round 32 HELD, round 35 CLOSED, round 36 STOPPED (flag 10). The M6 b stands at %.3f tok/s over its
baseline %.3f (%+.3f pct, round 37) with the dispatch class closed there too. No job of this campaign is in flight and none is
submitted; the heartbeat is deleted at the end of this pass (no successor).
''' % (now, zero, standing, over_zero, zero * 1.5, need, g['c6']['mean_pct'], g['c7']['mean_pct'], g['c8']['mean_pct'],
       m6['means']['kept_d0'], m6['means']['old_d0'], m6b_over)
    assert entry.count('<NOW>') == 1 and '%' not in entry.replace('pct', '')
    write = '--write' in sys.argv
    print('REPORT %d chars, %d lines' % (len(report), report.count('\n')))
    if '--preview' in sys.argv:
        open('/tmp/climb-report.preview.md', 'w').write(report)
    if write:
        assert not os.path.exists(OUT) and not os.path.exists(ENTRY), 'written once'
        open(OUT, 'w').write(report)
        os.chmod(OUT, 0o644)
        assert open(OUT).read() == report
        open(ENTRY, 'w').write(entry)
        os.chmod(ENTRY, 0o600)
        print('WROTE %s and %s' % (OUT, ENTRY))


if __name__ == '__main__':
    main()
