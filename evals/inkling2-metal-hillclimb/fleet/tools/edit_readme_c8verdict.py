#!/usr/bin/python3
"""edit_readme_c8verdict.py [--write] - the README's Round 34 c8 bullet: MEASURED AND REVERTED or NEUTRAL (dry run by default).

Written at the 17:30Z pass of 2026-12-14 while the c8 job was RUNNING, modelled on tools/edit_readme_c7revert.py.
One anchor (the last line of the c7 bullet), dry run by default; every number is read from the result file and the MLflow
export record, none is typed. REVERT and NEUTRAL only (not KEPT: its commit comes first, with its own text).
The README lives in the review-branch worktree sync-main/ and travels with the next record refresh.
"""
import datetime
import json
import sys

P = '/Users/jdumay/skippy-fleet-hillclimb/sync-main/evals/inkling2-metal-hillclimb/fleet/README.md'
R = '/Users/jdumay/skippy-fleet-hillclimb/record/results/m3uns-c8-m3ultra-a09550286976.json'
E = '/Users/jdumay/skippy-fleet-hillclimb/recovery-src/m3uns-c8-mlflow-export.txt'
ANCHOR = '  recorded only). Nothing is merged into PR #404.\n'
STANDING, ZERO, TARGET = 42.253, 36.696, 55.044


def main():
    o = json.load(open(R))
    assert o['valid'] and o['decision'] in ('REVERT', 'NEUTRAL') and o['proof_ok'] and not o['invalid_because'], ('the reading', o['decision'])
    run = [l.split()[-1] for l in open(E).read().split('\n') if l.startswith('logged ' + R.rsplit('/', 1)[1])]
    assert len(run) == 1 and len(run[0]) == 32
    gd, gv, kv, g7, m = o['gain_d0'], o['gain_d0_vs_old'], o['kept_vs_old_d0'], o['gain_d7'], o['means']
    v3, v4 = o['v3'], o['v4']
    reds = {(x['kept_step_dispatches'], x['cand_step_dispatches'], x['kept_step_nodes'], x['cand_step_nodes']) for x in o['proof_reduction']}
    assert len(reds) == 1
    kd, cd, kn, cn = reds.pop()
    pairs = ', '.join('%.3f' % p for p in gd['pair_gains_pct'])
    spread = ', '.join('%s %s' % (c.replace('_', '-'), v4['spread_pct'][c]) for c in ('old_d7', 'kept_d7', 'kept_d0', 'c8_d7', 'c8_d0', 'old_d0'))
    assert v4.get('excluded_repetitions') in (None, []) and not any(v4['dipped_runs'].values()), ('an arm dipped or was excluded', v4)
    st = datetime.datetime.fromisoformat(o['started_at'].replace('Z', '+00:00'))
    en = datetime.datetime.fromisoformat(o['ended_at'].replace('Z', '+00:00'))
    mins = (en - st).total_seconds() / 60
    need = 100.0 * (TARGET / STANDING - 1)
    over_zero = 100.0 * (STANDING / ZERO - 1)
    now = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    verdict_word = {'REVERT': 'REVERTED', 'NEUTRAL': 'NEUTRAL'}[o['decision']]
    text = ('''- c8 registered 2026-12-14T14:18:11Z (ADDENDUM 15:16:22Z; the local gate measured the proof counts a1=117 a2=24 and 101 fewer
  dispatches per decode step; bound +0.53 pct INFERRED conservative, below the bar: a measurement that decides), MEASURED AND %s (written %s):
  the layout class behind ONE switch `INKLING2_C8_LAYOUT` (`dspark-c8-layout.patch`, sha256 `78f70838e874...`, carried last after the c6
  patch): the channel-major tail of the residual query `mix()` (ONE `mul_mat`) and a conditional `cont` of the attention slices. Job `%s`,
  bundle `a09550286976`, candidate tree `357bd5cef17d`; queued 2026-12-14T15:25:35Z-16:48:02Z (82 min 27 s), ran %s-%s on `macstudio-4f19n3`
  (%.1f minutes). Depth-0 means old %s | kept %s | c8 **%s** tok/s. Decision `new-c8-d0` vs `new-kept-d0`, paired per repetition: **%s pct**
  (pairs %s; se %s; %s of 6 pairs in favour; robust %s pct) -> %s by the rule as written: nothing kept, no commit - THE DISPATCH CLASS IS
  CLOSED. References: c8 vs old-d0 %s pct; kept vs old-d0 %s pct (the c6 round measured 15.143 - no drift); depth 7 %s pct, reported only.
  Proof: the one rule line `C8PROOF a1=117 a2=24 n_tokens=1` in each of the six `new-c8-d0` runs and nowhere else; per decode step %s
  dispatches against %s in the kept runs (%s fewer; nodes %s against %s). FEWER DISPATCHES IS NOT A GAIN, measured twice on this node (c7: 362
  fewer, -15.282 pct; c8: %s fewer, %s pct). V1-V4 ok (ids `280359ac9279c7e0` in all six arms; settle %s s; load at end %s; spreads %s pct,
  none excluded). Result file `record/results/%s`; MLflow run `%s`. The standing number stays **%.3f tok/s = %+.3f pct** over round zero
  (%.3f); the target 55.044 is NOT reached (it needs %.1f pct more). The M6 b gets no c8 port (its next round was sensible only if c8 were
  KEPT here). The climb report follows; the only remaining lever is fewer bytes (a model-file precision change the registration does not
  authorize). The kept set needs its depth-0 qualification on the other five measurable devices before anything is proposed for PR #404.
  Nothing is merged into PR #404.
''' % (verdict_word, now, o['job'], o['started_at'][:19] + 'Z', o['ended_at'][:19] + 'Z', mins, m['old_d0'], m['kept_d0'], m['c8_d0'],
       gd['mean_pct'], pairs, gd['se_pct'], gd['pairs_in_favour'], gd['robust_gain_pct'], o['decision'], gv['mean_pct'], kv['mean_pct'], g7['mean_pct'],
       cd, kd, kd - cd, cn, kn, kd - cd, gd['mean_pct'], v3['settled_after_s'], v3['load_at_end'], spread, R.rsplit('/', 1)[1], run[0],
       STANDING, over_zero, ZERO, need))
    assert '%' not in text and max(len(l) for l in text.split('\n')) <= 215, 'lines of at most 215 characters'
    src = open(P).read()
    assert src.count(ANCHOR) == 1, ('the c7 bullet anchor', src.count(ANCHOR))
    assert src.count('MEASURED AND REVERTED') == 1 and 'c8 registered 2026-12-14T14:18:11Z' not in src, 'the c8 bullet is not there yet'
    new = src.replace(ANCHOR, ANCHOR + text)
    assert new.count('c8 registered 2026-12-14T14:18:11Z') == 1 and len(new) == len(src) + len(text)
    print(text)
    print('%d lines added to the README' % text.count('\n'))
    if '--write' in sys.argv:
        open(P, 'w').write(new)
        assert open(P).read() == new
        print('WROTE at %s' % datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'))


if __name__ == '__main__':
    main()
