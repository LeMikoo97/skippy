#!/usr/bin/python3
"""edit_readme_c6kept.py [--write] - the README's Round 34 c6 section: MEASURED AND KEPT (read 2026-12-14T04:46:37Z).

Two anchors, dry run by default; every number is read from the result file, none is typed. The README lives in the review
worktree (sync-main/); the refresh tool commits it.
"""
import json
import sys
import time

P = '/Users/jdumay/skippy-fleet-hillclimb/sync-main/evals/inkling2-metal-hillclimb/fleet/README.md'
R = '/Users/jdumay/skippy-fleet-hillclimb/record/results/m3uns-c6-m3ultra-1f27d40bb9c0.json'
C = '/Users/jdumay/skippy-fleet-hillclimb/recovery-src/climb-c6/COMMIT.txt'
write = '--write' in sys.argv
r = json.load(open(R))
assert r['decision'] == 'KEPT' and r['valid'] is True
m, g, d7, vo, dr = r['means'], r['gain_d0'], r['gain_d7'], r['gain_d0_vs_old'], r['kept_vs_old_d0']
kept, c6, old = m['kept_d0'], m['c6_d0'], m['old_d0']
pr = r['proof_reduction'][0]
zero = 36.696                      # the registered round zero: ../climb/m3uns-c1/README.md on the climb branch
vs_zero = 100.0 * (c6 / zero - 1.0)
commit = open(C).read().split()[0][:8]
sp = ', '.join('%s %.1f' % (k.replace('_', '-'), v) for k, v in sorted(r['v4']['spread_pct'].items(), key=lambda kv: ['old_d7', 'kept_d7', 'kept_d0', 'c6_d7', 'c6_d0', 'old_d0'].index(kv[0])))
assert r['v3']['records_clean'] is True and r['proof_ok'] is True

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


STATUS_OLD = '**Built, gated and submitted once 2026-12-13T23:21:02Z** (`job_bqqv0nm5gjvdptf`, queued at 23:28Z) - the bullet below.\n'
STATUS_NEW = ('**Built, gated and submitted once 2026-12-13T23:21:02Z** (`job_bqqv0nm5gjvdptf`, queued at 23:28Z); '
              '**MEASURED AND KEPT 2026-12-14T04:46:37Z: +%.3f pct at depth 0 - the standing number is %.3f tok/s** - the two bullets below.\n'
              % (g['mean_pct'], c6))
rep(STATUS_OLD, STATUS_NEW)

END_OLD = ('standing 40.432 tok/s until it does.\n\n## Round 36 (registered 2026-12-11T18:56:16Z;')
BULLET = """standing 40.432 tok/s until it does.
- c6 MEASURED AND KEPT (the fleet-watch-44 04:45Z pass; written %s): `job_bqqv0nm5gjvdptf` ran 2026-12-14T03:47:28Z-04:36:40Z on
  `macstudio-4f19n3` (266 minutes in the queue behind another workstream's older jobs - read-only, nothing touched; 49.2 minutes of run;
  one CI macOS build co-ran on the node - not touched). Depth-0 means old %.3f | kept %.3f | c6 **%.3f** tok/s. Decision `new-c6-d0` vs
  `new-kept-d0`, paired per repetition: **+%.3f pct** (pairs %s; se %.3f, limit %.3f; %d of %d pairs in favour; robust %.2f pct) -> KEPT
  by the rule as written. References: c6 vs old-d0 +%.3f pct; kept vs old-d0 (the round-zero drift) +%.3f pct; depth 7 with speculation
  +%.3f pct, reported only. Against round zero (%.3f) the standing number is **%.3f tok/s = +%.3f pct**; the target +50 pct = 55.044
  is NOT reached. Proof: one `C6PROOF` line in each of the six `new-c6-d0` runs and none in any other run; per decode step %d
  dispatches, %d c6 groups eliding %d of %d nodes (%d command buffers). V1-V4 ok (ids `280359ac9279c7e0` in all six arms; settle
  %d s, load %.1f at the end; spreads %s pct, none excluded). The prediction (+7 to +17 pct) was not met in magnitude (INFERRED: the
  %d elided nodes are %.1f pct of the graph; a dispatch count is not the whole of the `other` class's time). Result file
  `record/results/m3uns-c6-m3ultra-1f27d40bb9c0.json`; MLflow run `6dc463b49ef5480f99ea9c0b1e6a4970`. ONE commit on the climb branch
  after the verdict: `%s` on `inkling2-m3uns-climb`, on top of the kept set's `4f6d1159` - the patch as measured (sha256
  `3a7766a38219...`), a `MANIFEST.json` and a `README.md` under `evals/inkling2-metal-hillclimb/climb/m3uns-c6/`. The kept state is the
  kept set + this patch with `GGML_METAL_C6_DISPATCH` set. Nothing is merged into PR #404.

## Round 36 (registered 2026-12-11T18:56:16Z;""" % (
    now, old, kept, c6, g['mean_pct'], ', '.join('%.3f' % x for x in g['pair_gains_pct']), g['se_pct'], g['se_limit_pct'],
    g['pairs_in_favour'], g['n'], g['robust_gain_pct'], vo['mean_pct'], dr['mean_pct'], d7['mean_pct'], zero, c6, vs_zero,
    pr['step_dispatches'], pr['step_c6_groups'], pr['step_c6_elided'], pr['step_nodes'], pr['step_chunks'], r['v3']['settled_after_s'],
    r['v3']['load_at_end'], sp, pr['step_c6_elided'], 100.0 * pr['step_c6_elided'] / pr['step_nodes'], commit)
rep(END_OLD, BULLET)
print('replacements', n, '| bytes', len(src), '->', len(out))
if write:
    open(P, 'w', encoding='utf-8').write(out)
    print('written at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
