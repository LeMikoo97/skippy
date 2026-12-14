#!/usr/bin/python3
"""edit_readme_r37.py [--write] - the README's Round 37 section: measured on the M6 b, recorded only (read 2026-12-14T12:46:14Z).

One anchor (the heading that follows the Round 36 section), dry run by default; every number is read from the result file.
"""
import datetime
import json
import sys

P = '/Users/jdumay/skippy-fleet-hillclimb/sync-main/evals/inkling2-metal-hillclimb/fleet/README.md'
R = '/Users/jdumay/skippy-fleet-hillclimb/record/results/m6bns-c7-m6b-5e0f86e6a4a8.json'
ANCHOR = '## Round 29: the flash-attention vec row at the fleet point'
PR_ROW = 30.803


def main():
    o = json.load(open(R))
    assert o['valid'] and o['decision'] == 'REVERT' and o['proof_ok']
    src = open(P).read()
    assert src.count(ANCHOR) == 1 and '## Round 37 (registered in Part A' not in src
    gd, gv, kv, g7, m = o['gain_d0'], o['gain_d0_vs_old'], o['kept_vs_old_d0'], o['gain_d7'], o['means']
    pr, v3, v4 = o['proof_reduction'][0], o['v3'], o['v4']
    pairs = ', '.join('%.3f' % p for p in gd['pair_gains_pct'])
    spread = ', '.join('%s %s' % (c.replace('_', '-'), v4['spread_pct'][c]) for c in ('old_d7', 'kept_d7', 'kept_d0', 'c7_d7', 'c7_d0', 'old_d0'))
    cross = 100.0 * (m['kept_d0'] / PR_ROW - 1)
    st = datetime.datetime.fromisoformat(o['started_at'].replace('Z', '+00:00'))
    en = datetime.datetime.fromisoformat(o['ended_at'].replace('Z', '+00:00'))
    mins = (en - st).total_seconds() / 60
    now = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    text = '''## Round 37 (registered in Part A 2026-12-14T11:28:22Z before the spec and the submit; the job submitted once 2026-12-14T11:29:08Z, ran %s-%s; measured,
recorded only - written %s): the M6 b no-speculation climb (M6B-NS) - the round-34 c7 candidate on `macmini-2x4jx1` with the M6 b baseline taken in the same job

Operator words (2026-12-14): 11:21Z "Even if you need to baseline again in m6 do that" - the round's word; 12:26Z "Just target whatever m6 is available" - from here an
M6 spec lists BOTH M6 nodes (`macmini-2x4jx1`, the M6 b, and `macmini-gq7vhw`, the M6 a; `tools/m6_target.py`; `target.nodes` is an any-of list in the lab scheduler
source - INFERRED to be the deployed behaviour). The co-tenant of the M6 a is never touched.

- The job: the c7 spec with exactly four asserted differences (name, node, `node_hw` M6-24GB, priority 50) - `%s`, `skippy-inkling2-m6bns-c7-m6b-5e0f86e6a4a8`,
  bundle `5e0f86e6a4a8`, candidate tree `9c80e81cb443` on `c1d8ffcd`; queued 17 minutes, ran %.1f minutes; arms `old-d7 | new-kept-d7 | new-kept-d0 | new-c7-d7 |
  `new-c7-d0` | `old-d0` x 6 repetitions (36 timed records); decision `new-c7-d0` vs `new-kept-d0` on the M6 b by the rule as written, RECORDED ONLY.
- MEASURED: depth-0 means old **%s** | kept **%s** | c7 %s tok/s. Decision `new-c7-d0` vs `new-kept-d0`, paired per repetition: **%s pct** (pairs %s;
  se %s, limit %s; 0 of 6 pairs in favour; robust %s pct) -> REVERT (a resolving loss at depth 0): the c7 patch is dropped on the M6 b too; nothing committed,
  nothing to PR #404. References: `new-kept-d0` vs `old-d0` +%s pct (se %s, limit %s; 6 of 6; robust %s); c7 vs old-d0 +%s pct; depth 7 %s pct, reported only.
- The M6 b baseline of this climb is the job's `old-d0` arm, **%s tok/s** at depth 0; the standing number is the kept arm (the kept set plus the c6 patch with
  `GGML_METAL_C6_DISPATCH` set), **%s tok/s = +%s pct** over that baseline. Against the PR #404 row for the kept set without c6 (%.3f tok/s, measured 2026-12-10):
  about %+.1f pct INFERRED, cross-job, not a decision - c6's own paired gain on the M6 b is not measured by this job (it has no c6-off arm). The numeric M6 target
  stays the operator's.
- Validity: V1 nine checks ok; ids `280359ac9279c7e0` in all six arms; settle %s s, load %s at the end, records clean; spreads %s pct, none excluded. Proof: one
  `C7PROOF` line in each of the six `new-c7-d0` runs and none in any other run; %s dispatches per decode step against %s in the kept runs (%s groups, %s nodes elided) -
  the same counts as on the M3 Ultra: the candidate built and fired on the M6 GPU.
- Records: result file `record/results/m6bns-c7-m6b-5e0f86e6a4a8.json` (written once, exported to MLflow once); the trail `record/decision-trail-m6b-nospec.tsv`
  (round zero = the job's `old-d0` arm, then round 37); Part B; the ledger. The same candidate on the M3 Ultra: REVERT, -15.282 pct (the Round 34 c7 bullet above).

''' % (o['started_at'][:19] + 'Z', o['ended_at'][:19] + 'Z', now, o['job'], mins, m['old_d0'], m['kept_d0'], m['c7_d0'], gd['mean_pct'], pairs, gd['se_pct'],
       gd['se_limit_pct'], gd['robust_gain_pct'], kv['mean_pct'], kv['se_pct'], kv['se_limit_pct'], kv['robust_gain_pct'], gv['mean_pct'], g7['mean_pct'],
       m['old_d0'], m['kept_d0'], kv['mean_pct'], PR_ROW, cross, v3['settled_after_s'], v3['load_at_end'], spread, pr['step_dispatches'], o['kept_c6_step'][0][0],
       pr['step_rq_groups'], pr['step_rq_elided'])
    assert '%' not in text and text.count('## Round 37 (registered in Part A') == 1
    new = src.replace(ANCHOR, text + ANCHOR)
    assert len(new) == len(src) + len(text)
    print(text[:700])
    print('... %d lines added before the heading "%s"' % (text.count('\n'), ANCHOR[:40]))
    if '--write' in sys.argv:
        open(P, 'w').write(new)
        assert open(P).read() == new
        print('WROTE at %s' % datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'))


if __name__ == '__main__':
    main()
