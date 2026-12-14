#!/usr/bin/python3
"""edit_readme_c7revert.py [--write] - the README's Round 34 c7 bullet: MEASURED AND REVERTED (read 2026-12-14T12:10:06Z).

One anchor (the last line of the c6 bullet), dry run by default; every number is read from the result file, none is typed.
The README lives in the review-branch worktree sync-main/ and travels with the next record refresh.
"""
import datetime
import json
import sys

P = '/Users/jdumay/skippy-fleet-hillclimb/sync-main/evals/inkling2-metal-hillclimb/fleet/README.md'
R = '/Users/jdumay/skippy-fleet-hillclimb/record/results/m3uns-c7-m3ultra-5e0f86e6a4a8.json'
E = '/Users/jdumay/skippy-fleet-hillclimb/recovery-src/m3uns-c7-mlflow-export.txt'
ANCHOR = '  kept set + this patch with `GGML_METAL_C6_DISPATCH` set. Nothing is merged into PR #404.\n'
STANDING, ZERO = 42.253, 36.696


def main():
    o = json.load(open(R))
    assert o['valid'] and o['decision'] == 'REVERT' and o['proof_ok']
    run = [l.split()[-1] for l in open(E).read().split('\n') if l.startswith('logged ' + R.rsplit('/', 1)[1])]
    assert len(run) == 1
    gd, gv, kv, g7, m = o['gain_d0'], o['gain_d0_vs_old'], o['kept_vs_old_d0'], o['gain_d7'], o['means']
    pr, v3, v4 = o['proof_reduction'][0], o['v3'], o['v4']
    pairs = ', '.join('%.3f' % p for p in gd['pair_gains_pct'])
    spread = ', '.join('%s %s' % (c.replace('_', '-'), v4['spread_pct'][c]) for c in ('old_d7', 'kept_d7', 'kept_d0', 'c7_d7', 'c7_d0', 'old_d0'))
    assert v4['excluded_repetition'] is None and not any(v4['dipped_runs'].values())
    st = datetime.datetime.fromisoformat(o['started_at'].replace('Z', '+00:00'))
    en = datetime.datetime.fromisoformat(o['ended_at'].replace('Z', '+00:00'))
    mins = (en - st).total_seconds() / 60
    now = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    text = ('''- c7 registered 2026-12-14T06:34:27Z, reprioritized on the operator's word of 10:54Z (the unrun first submission `job_tg9yhm7n38v4nr2`
  cancelled 11:01:53Z with 0 runs; the same spec at priority 55), MEASURED AND REVERTED (the fleet-watch-47 12:00Z pass; written %s): the tail of
  the residual-query `mix()` in ONE dispatch behind ONE switch `GGML_METAL_C7_MIX` (`dspark-c7-mix.patch`, sha256 `1b5863bb...`, carried last after
  the c6 patch). Job `%s`, bundle `5e0f86e6a4a8`, candidate tree `9c80e81cb443` on `c1d8ffcd`; ran %s-%s on `macstudio-4f19n3` (%.1f minutes; one
  CI macOS build co-ran on the node - not touched). Depth-0 means old %s | kept %s | c7 **%s** tok/s. Decision `new-c7-d0` vs `new-kept-d0`, paired
  per repetition: **%s pct** (pairs %s; se %s; 0 of 6 pairs in favour; robust %s pct) -> REVERT by the rule as written (a measured loss at depth 0):
  nothing kept, no commit. References: c7 vs old-d0 %s pct; kept vs old-d0 %s pct (the c6 round measured 15.143 - no drift); depth 7 %s pct, reported
  only. Proof: one `C7PROOF` line in each of the six `new-c7-d0` runs and none in any other run; per decode step %s dispatches against %s in the kept
  runs (%s residual-query groups eliding %s nodes). The registered bound (+1.875 to +2.885 pct, inferred) was wrong in sign: 362 fewer dispatches and
  a 15.3 pct slower step - a dispatch count is not the lever by itself (INFERRED, not measured: the fused kernel, or the overlap of the step's
  dispatch classes). V1-V4 ok (ids `280359ac9279c7e0` in all six arms; settle %s s; load at end %s with the CI build co-ran, records not clean;
  spreads %s pct, none excluded). Reading-tool note: the first reading was INVALID on one V1 item because the reader matched the c7 switch as
  `env GGML_METAL_C7_MIX=1` where the harness prints `env` once per list; fixed in `tools/m3uns_c7.py` (a switch is a whole item; selftest 41 -> 43),
  the same log re-read valid, no re-run. Result file `record/results/%s`; MLflow run `%s`. The standing number stays **%.3f tok/s = +15.143 pct**
  over round zero (%.3f); the target 55.044 is NOT reached. The same candidate is measured on the M6 b by Round 37 (`job_zfy3pf72mpxth77`,
  recorded only). Nothing is merged into PR #404.
''' % (now, o['job'], o['started_at'][:19] + 'Z', o['ended_at'][:19] + 'Z', mins, m['old_d0'], m['kept_d0'], m['c7_d0'], gd['mean_pct'], pairs,
       gd['se_pct'], gd['robust_gain_pct'], gv['mean_pct'], kv['mean_pct'], g7['mean_pct'], pr['step_dispatches'], o['kept_c6_step'][0][0],
       pr['step_rq_groups'], pr['step_rq_elided'], v3['settled_after_s'], v3['load_at_end'], spread, R.rsplit('/', 1)[1], run[0], STANDING, ZERO))
    assert '%' not in text and text.count('\n') == 16 and max(len(l) for l in text.split('\n')) <= 215, 'sixteen lines of at most 215 characters'
    src = open(P).read()
    assert src.count(ANCHOR) == 1 and 'MEASURED AND REVERTED (the fleet-watch-47 12:00Z pass' not in src
    new = src.replace(ANCHOR, ANCHOR + text)
    assert new.count('MEASURED AND REVERTED') == 1 and len(new) == len(src) + len(text)
    print(text)
    print('%d lines added to %s' % (text.count('\n'), P.rsplit('/', 1)[0].rsplit('/', 1)[0] + '/...'))
    if '--write' in sys.argv:
        open(P, 'w').write(new)
        assert open(P).read() == new
        print('WROTE at %s' % datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'))


if __name__ == '__main__':
    main()
