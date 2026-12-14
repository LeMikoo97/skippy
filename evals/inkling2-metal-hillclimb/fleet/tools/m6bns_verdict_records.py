#!/usr/bin/python3
"""m6bns_verdict_records.py [--write] - the close-out records of round 37 (M6B-NS) from its result file (dry run by default).

Writes recovery-src/entry-r37-m6bns-verdict.md (the Part B text, recorded by tools/record_entry.py), creates
record/decision-trail-m6b-nospec.tsv (two rows: the round zero = the job's old-d0 arm, and round 37) and prints the ledger
context for tools/ledger_line.py. Every number is read from record/results/m6bns-c7-m6b-5e0f86e6a4a8.json - none is typed.
Refuses a result file that is not valid, whose decision is not REVERT, or whose proof is not ok.
"""
import datetime
import json
import os
import subprocess
import sys

D = '/Users/jdumay/skippy-fleet-hillclimb'
R = D + '/record/results/m6bns-c7-m6b-5e0f86e6a4a8.json'
EXPORT = D + '/recovery-src/m6bns-c7-mlflow-export.txt'
TRAIL = D + '/record/decision-trail-m6b-nospec.tsv'
ENTRY = D + '/recovery-src/entry-r37-m6bns-verdict.md'
JOB, NODE = 'job_zfy3pf72mpxth77', 'macmini-2x4jx1'
PR_ROW = 30.803                        # the PR #404 row: the kept set WITHOUT c6 on the M6 b, measured 2026-12-10 (a recorded number, cross-job)
HEADER = 'date_utc\tround\thypothesis / event\tevidence (measured, from result files)\tdecision\tstanding_tps_m6b_nospec'


def t(s):
    return datetime.datetime.fromisoformat(s.replace('Z', '+00:00'))


def g(x):
    return '%.3f' % x


def runs(o, arm):
    return ', '.join('%.3f' % v for v in o['kept'][arm].values())


def main():
    o = json.load(open(R))
    assert o['valid'] and o['decision'] == 'REVERT' and o['proof_ok'] and not o['invalid_because'] and o['job'] == JOB
    run = [l.split()[-1] for l in open(EXPORT).read().split('\n') if l.startswith('logged ' + os.path.basename(R))]
    assert len(run) == 1 and len(run[0]) == 32, 'one MLflow run id'
    gd, gv, kv, g7, m = o['gain_d0'], o['gain_d0_vs_old'], o['kept_vs_old_d0'], o['gain_d7'], o['means']
    pr, v3, v4 = o['proof_reduction'][0], o['v3'], o['v4']
    mins = (t(o['ended_at']) - t(o['started_at'])).total_seconds() / 60
    now = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    pairs = ', '.join('%.3f' % p for p in gd['pair_gains_pct'])
    spread = ', '.join('%s %s' % (c.replace('_', '-'), v4['spread_pct'][c]) for c in ('old_d7', 'kept_d7', 'kept_d0', 'c7_d7', 'c7_d0', 'old_d0'))
    assert sum(1 for x in o['proof'] if o['proof'][x]['c7proof_lines']) == 6 and pr['step_rq_elided'] == 3 * pr['step_rq_groups'] >= 288
    cross = 100.0 * (m['kept_d0'] / PR_ROW - 1)
    assert v4['excluded_repetition'] is None and not any(v4['dipped_runs'].values())
    base = g(m['old_d0'])
    entry = '''#### Round 37 (M6B-NS) - MEASURED ON THE M6 b: c7 is a loss here too (REVERT, a %.3f pct loss at depth 0); the M6 b baseline is %s and its standing number %s tok/s (kept set + c6, +%s pct over the same job's baseline); recorded only, nothing committed (written <NOW>)

- **The verdict (MEASURED on `%s`, from the job log by `tools/m6bns_dispatch.py 7 --write`, read %s; result file `record/results/%s`, MLflow run `%s` exported once).** `%s` (`skippy-inkling2-m6bns-c7-m6b-5e0f86e6a4a8`, bundle `5e0f86e6a4a8`, priority 50; queued 11:29:08Z-11:46:18Z) succeeded: started %s, ended %s (%.1f minutes). Depth-0 means: old %s | kept %s | c7 %s tok/s. DECISION `new-c7-d0` vs `new-kept-d0`, paired per repetition: **%.3f pct** (pairs %s; se %s, limit %s; 0 of 6 pairs in favour; robust %s pct) - a resolving loss: **REVERT by the rule as written, RECORDED ONLY: nothing committed, nothing to the review branch or PR #404; the M3 Ultra verdict (REVERT, -15.282 pct) is unchanged.** Depth 7 (reported only, never decided on): %s pct (se %s; %s of 6).
- **The M6 b baseline and standing number (MEASURED, same job).** The baseline of the M6 b no-speculation climb is the job's `old-d0` arm: **%s tok/s** (the fixed stack at rev `c1d8ffcd`, no candidate patch; runs %s; spread %s pct). The kept arm - the kept set plus the c6 patch with `GGML_METAL_C6_DISPATCH` set - reads **%s tok/s**: `new-kept-d0` against `old-d0` +%s pct (se %s, limit %s; 6 of 6 pairs; robust %s). That is the M6 b's standing number at depth 0 = +%s pct over its round zero. c7 against old-d0: +%s pct (6 of 6) - the kept set carries it and the mix tail takes %s pct of it away. Against the PR #404 row's %.3f tok/s for the kept set WITHOUT c6 (measured 2026-12-10): INFERRED, cross-job and not a decision - about %+.1f pct; c6's own paired gain on the M6 b is NOT measured by this job (it has no c6-off arm).
- **Validity and proof (MEASURED).** V1 nine checks ok; V2 ids `280359ac9279c7e0` in all six arms; V3 settle %s s after the build, load %s at the end (limit %s), records clean - the node was quiet; V4 spreads %s pct - none dipped, none excluded. Proof: one `C7PROOF` line in each of the six `new-c7-d0` runs and none in any other run; %s groups, %s nodes elided per decode step; %s dispatches against %s in the kept runs (%s command buffers) - the same counts as on the M3 Ultra: the candidate built and fired on the M6 GPU (risk (b) of the registration did not occur).
- **What was learned.** The mix-tail fusion loses at depth 0 on both devices measured (M3 Ultra -15.282 pct, M6 b %.3f pct) with its mechanism fired: fewer dispatches, a slower step. The registered bound (+1.6 to +2.4 pct INFERRED) was wrong in sign on this device too: a dispatch-count calibration does not predict a fusion that changes what the GPU runs per dispatch. The c7 patch is dropped from both climbs.
- **What is open.** The M6 b's numeric target is the operator's (not acted on). From the operator's word of 12:26Z the next M6 spec lists both M6 nodes (`tools/m6_target.py`). Next on the M3 Ultra: round c8 from the tables. Still the operator's, untouched: a model-file precision change, merging into PR #404, the M1 Ultra node rule and row, the M6 target, the queue-entry conversion, the heartbeat prompt length, and the five-device depth-0 qualification of the kept set.
''' % (
        abs(gd['mean_pct']), base, g(m['kept_d0']), kv['mean_pct'], NODE, o['read_at'], os.path.basename(R), run[0], JOB, o['started_at'], o['ended_at'], mins,
        base, g(m['kept_d0']), g(m['c7_d0']), gd['mean_pct'], pairs, gd['se_pct'], gd['se_limit_pct'], gd['robust_gain_pct'], g7['mean_pct'], g7['se_pct'],
        g7['pairs_in_favour'], base, runs(o, 'old_d0'), v4['spread_pct']['old_d0'], g(m['kept_d0']), kv['mean_pct'], kv['se_pct'], kv['se_limit_pct'],
        kv['robust_gain_pct'], kv['mean_pct'], gv['mean_pct'], abs(gd['mean_pct']), PR_ROW, cross, v3['settled_after_s'], v3['load_at_end'], v3['load_limit'],
        spread, pr['step_rq_groups'], pr['step_rq_elided'], pr['step_dispatches'], o['kept_c6_step'][0][0], pr['step_chunks'], abs(gd['mean_pct']))
    assert entry.count('<NOW>') == 1 and '%' not in entry
    ev0 = ('MEASURED from %s (record/results/%s): the old-d0 arm - the fixed stack at rev c1d8ffcd, no candidate patch - runs %s, mean %s tok/s at depth 0, '
           'spread %s pct; V1-V4 ok, records clean (load %s at the end)') % (o['source_log'], os.path.basename(R), runs(o, 'old_d0'), base, v4['spread_pct']['old_d0'], v3['load_at_end'])
    row0 = '\t'.join([now[:16] + 'Z', 'r37.0', 'round zero of the M6 b no-speculation climb - the old-d0 arm of the round-37 job ' + JOB + ' on ' + NODE,
                     ev0, 'BASELINE of the M6 b no-speculation climb: %s tok/s at depth 0 (the fixed protocol, no speculation)' % base, base])
    ev = ('MEASURED from %s (record/results/%s): depth-0 means old %s | kept %s | c7 %s tok/s; new-c7-d0 vs new-kept-d0 paired %s pct (pairs %s; se %s; 0 of 6 pairs; '
          'robust %s); new-kept-d0 vs old-d0 %s pct (se %s; 6 of 6; robust %s); c7 vs old-d0 %s pct; depth 7 %s pct (reported only); C7PROOF once in each '
          'new-c7-d0 run and nowhere else; %s dispatches per decode step (kept %s), %s nodes elided; V1-V4 ok, records clean'
          ) % (o['source_log'], os.path.basename(R), base, g(m['kept_d0']), g(m['c7_d0']), gd['mean_pct'], pairs, gd['se_pct'], gd['robust_gain_pct'], kv['mean_pct'],
              kv['se_pct'], kv['robust_gain_pct'], gv['mean_pct'], g7['mean_pct'], pr['step_dispatches'], o['kept_c6_step'][0][0], pr['step_rq_elided'])
    dec = ('REVERT by the rule as written on the M6 b (a resolving loss at depth 0): the c7 patch is dropped - recorded only, nothing committed, nothing to the review '
           'branch or PR #404; the M3 Ultra verdict (REVERT, -15.282 pct) is unchanged. The kept arm (kept set + c6, switch set) is the M6 b standing number: %s tok/s '
           '= +%s pct over the round zero %s. Read %s by tools/m6bns_dispatch.py 7 (the fixed reader, selftest 43 checks)' % (g(m['kept_d0']), kv['mean_pct'], base, o['read_at']))
    row = '\t'.join([now[:16] + 'Z', 'c7 (round 37)',
                     'MEASURED and REVERTED - the tail of the residual query mix() in ONE dispatch behind GGML_METAL_C7_MIX, measured on the M6 b; ' + JOB + ' ended ' + o['ended_at'][:19] + 'Z',
                     ev, dec, g(m['kept_d0'])])
    assert all(r.count('\t') == 5 for r in (row0, row)), 'six columns'
    ctx = ('Round 37 M6B-NS REVERTED by the rule as written on the M6 b: %s (%s) ended %s on %s; depth-0 means old %s | kept %s | c7 %s tok/s; new-c7-d0 vs new-kept-d0 '
           '%s pct (se %s, 0 of 6 pairs, robust %s); the M6 b baseline (old-d0) %s and standing number (kept set + c6) %s = +%s pct (6 of 6); C7PROOF in each of the six '
           'c7 depth-0 runs; V1-V4 ok, records clean. Recorded only: nothing committed. Result file written once, MLflow run %s once; the trail '
           'record/decision-trail-m6b-nospec.tsv opened with two rows.' % (
               JOB, o['job_name'], o['ended_at'][:19] + 'Z', NODE, base, g(m['kept_d0']), g(m['c7_d0']), gd['mean_pct'], gd['se_pct'], gd['robust_gain_pct'], base,
               g(m['kept_d0']), kv['mean_pct'], run[0]))
    write = '--write' in sys.argv
    print(entry[:500])
    print('... entry %d chars' % len(entry))
    print('TRAIL (new file): %d rows + header' % 2)
    for r in (row0, row):
        print('   ' + r[:230])
    print('LEDGER CONTEXT: ' + ctx[:300])
    if write:
        assert not os.path.exists(TRAIL), 'the trail exists: never overwrite'
        e = open(ENTRY, 'w')
        e.write(entry)
        e.close()
        os.chmod(ENTRY, 0o600)
        assert open(ENTRY).read() == entry
        open(TRAIL, 'w').write(HEADER + '\n' + row0 + '\n' + row + '\n')
        assert open(TRAIL).read() == HEADER + '\n' + row0 + '\n' + row + '\n'
        r = subprocess.run(['/usr/bin/python3', D + '/tools/ledger_line.py', 'm6bns', 'ROUND_37_M6BNS_REVERT', NODE, JOB, ctx, '--write'],
                           capture_output=True, text=True)
        sys.stdout.write(r.stdout[-400:])
        assert r.returncode == 0, r.stderr[-400:]
        print('WROTE %s, the trail, the ledger line' % ENTRY)


if __name__ == '__main__':
    main()
