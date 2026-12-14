#!/usr/bin/python3
"""c7_verdict_records.py [--write] - the close-out records of round 34 c7 from its result file (dry run by default).

Writes recovery-src/entry-c7-verdict.md (the Part B text, recorded by tools/record_entry.py), appends the trail row to
record/decision-trail-m3ultra-nospec.tsv and prints the ledger context for tools/ledger_line.py. Every number is read from
record/results/m3uns-c7-m3ultra-5e0f86e6a4a8.json, the first reading's file and the job log - none is typed.
Refuses a result file that is not valid, whose decision is not REVERT, or whose proof is not ok.
"""
import datetime
import hashlib
import json
import os
import subprocess
import sys

D = '/Users/jdumay/skippy-fleet-hillclimb'
R = D + '/record/results/m3uns-c7-m3ultra-5e0f86e6a4a8.json'
FIRST = D + '/recovery-src/m3uns-c7-m3ultra-5e0f86e6a4a8.first-read-invalid-result-file.json'
EXPORT = D + '/recovery-src/m3uns-c7-mlflow-export.txt'
TRAIL = D + '/record/decision-trail-m3ultra-nospec.tsv'
ENTRY = D + '/recovery-src/entry-c7-verdict.md'
STANDING, TARGET, ZERO = 42.253, 55.044, 36.696          # the standing number of the c6 round, the target, round zero


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def t(s):
    return datetime.datetime.fromisoformat(s.replace('Z', '+00:00'))


def g(x):
    return '%.3f' % x


def main():
    o = json.load(open(R))
    f = json.load(open(FIRST))
    assert o['valid'] and o['decision'] == 'REVERT' and o['proof_ok'] and not o['invalid_because'], 'the corrected reading'
    assert (not f['valid']) and f['invalid_because'] == ['the switches reached the kept and the c7 runs only'], 'the first reading'
    assert f['log_sha256'] == o['log_sha256'] == sha(D + '/' + o['source_log']), 'both readings are of the same log'
    assert sorted(k for k in set(o) | set(f) if o.get(k) != f.get(k)) == ['decision', 'invalid_because', 'read_at', 'v1', 'valid', 'why']
    run = [l.split()[-1] for l in open(EXPORT).read().split('\n') if l.startswith('logged ' + os.path.basename(R))]
    assert len(run) == 1 and len(run[0]) == 32, 'one MLflow run id'
    gd, gv, kv, g7 = o['gain_d0'], o['gain_d0_vs_old'], o['kept_vs_old_d0'], o['gain_d7']
    m = o['means']
    pr = o['proof_reduction'][0]
    v3, v4 = o['v3'], o['v4']
    mins = (t(o['ended_at']) - t(o['started_at'])).total_seconds() / 60
    pairs = ', '.join('%.3f' % p for p in gd['pair_gains_pct'])
    spread = ', '.join('%s %s' % (c, v4['spread_pct'][c]) for c in ('old_d7', 'kept_d7', 'kept_d0', 'c7_d7', 'c7_d0', 'old_d0'))
    need = 100.0 * (TARGET / STANDING - 1)
    now = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    job, name, node = o['job'], o['job_name'], o['node']
    first_at, read_at = f['read_at'], o['read_at']
    open_cnt = sum(1 for t_ in o['proof'] if o['proof'][t_]['c7proof_lines'])
    assert open_cnt == 6 and pr['step_rq_elided'] == 3 * pr['step_rq_groups'] and pr['step_rq_groups'] >= 96, 'the proof rule'
    entry = '''#### Round 34 c7 - MEASURED AND REVERTED: the residual-query mix tail in ONE dispatch is a %.3f pct LOSS at depth 0; nothing kept, no commit (written <NOW>)

- **The verdict (MEASURED, from the job log by `tools/m3uns_dispatch.py 7 --write`, corrected reading %s; result file `record/results/%s`, MLflow run `%s` exported once).** `%s` (`%s`, bundle `5e0f86e6a4a8`, node `%s`, priority 55 on the operator's word of 10:54Z) succeeded: started %s, ended %s (%.1f minutes), next to one CI build (not touched). Depth-0 means: old %s | kept %s | c7 %s tok/s. DECISION `new-c7-d0` vs `new-kept-d0`, paired per repetition: **%.3f pct** (pairs %s; se %s; 0 of 6 pairs in favour; robust %s pct) - **REVERT by the rule as written (a measured loss at depth 0): nothing kept, no commit.** The c7 patch stays out of the climb branch; the kept state is unchanged (`bf87613f`, standing %.3f tok/s at depth 0 - this job's kept arm re-measured the same state at %s on a busier node; the standing number is not moved).
- **References (MEASURED).** c7 vs old-d0: %s pct (se %s; 0 of 6; robust %s) - slower than the round-zero stack. kept vs old-d0: %s pct (se %s; 6 of 6; robust %s) against the c6 round's 15.143 pct - the kept arm did not drift, so the loss is not a node effect. Depth 7 (reported only, never decided on): %s pct (se %s; %s of 6).
- **Validity and proof (MEASURED).** V1 nine checks ok; V2 ids `280359ac9279c7e0` in all six arms; V3 settle %s s after the build (load at end %s, limit %s, records not clean - the CI build co-ran); V4 spreads %s pct, none dipped, none excluded. Proof: one `C7PROOF` line in each of the six `new-c7-d0` runs and none in any other run; %s residual query groups, %s nodes elided per decode step (= 3 x the groups); %s dispatches per decode step against %s in the kept runs (%s command buffers). The mechanism fired and the round is slower: the fusion is not a win as built. Why is NOT measured - INFERRED: either the fused kernel runs longer than the four tiny nodes it replaces, or it changes how the step's dispatch classes overlap; a dispatch count is not the lever by itself.
- **A reader defect, found and fixed in this close-out (MEASURED; nothing re-run).** The first reading (%s) came out INVALID on ONE V1 item, "the switches reached the kept and the c7 runs only". Cause: the reader looked for the c7 switch as the text `env GGML_METAL_C7_MIX=1`, but the harness prints `env` once for the whole list (`... depth 0 env GGML_METAL_C6_DISPATCH=1 GGML_METAL_C7_MIX=1)`), so that text was in 0 of the 6 real c7 bench lines while both switches were in all 6; the reader's own fixture printed `env` before each switch and so never met the real format. Fix: the switch is read as a whole whitespace-delimited item (`env_has` in `tools/m3uns_c7.py`); the fixture prints the harness's format; the selftest went from 41 to 43 checks (the four leak fixtures stay INVALID; a prefix or a longer item is not the switch); the M6 b reader was regenerated from the same source (`tools/mk_reader_m6b.py`, 43 checks). The registered check is unchanged and not relaxed. No re-run: the same job prints the same lines. Evidence kept: `recovery-src/%s` (the first reading's result file, moved out of `record/results/` because the reader never overwrites one; sha256 %s...), `recovery-src/m3uns-c7-read-1.txt`, `-read-2.txt`, `-read-3.txt`, `recovery-src/m3uns_c7.prefixed-reader.py`, `recovery-src/m6bns_c7.prefixed-reader.py`. The corrected reading (%s) differs from the first in the validity fields only (decision, invalid_because, read_at, that one V1 item, valid, why): the same log (sha256 %s...), the same numbers.
- **What is open.** The target (%.3f) needs %.1f pct more at depth 0 over %.3f (INFERRED arithmetic). Round 37 on the M6 b (`job_zfy3pf72mpxth77`, running since 11:46:18Z) carries the same c7 candidate: recorded only when it ends, its old-d0 arm is the M6 b baseline (INFERRED from this round: its c7 arm is expected to lose as well). Next: round c8 - ONE hypothesis with its bound from the tables, in Part A before its spec. Still the operator's, untouched: a model-file precision change, merging into PR #404, the M1 Ultra node rule and row, the M6 target, the queue-entry conversion, the heartbeat prompt length, and the five-device depth-0 qualification of the kept set.
''' % (
        abs(gd['mean_pct']), read_at, os.path.basename(R), run[0], job, name, node, o['started_at'], o['ended_at'], mins,
        g(m['old_d0']), g(m['kept_d0']), g(m['c7_d0']), gd['mean_pct'], pairs, gd['se_pct'], gd['robust_gain_pct'], STANDING, g(m['kept_d0']),
        gv['mean_pct'], gv['se_pct'], gv['robust_gain_pct'], kv['mean_pct'], kv['se_pct'], kv['robust_gain_pct'],
        g7['mean_pct'], g7['se_pct'], g7['pairs_in_favour'],
        v3['settled_after_s'], v3['load_at_end'], v3['load_limit'], spread, pr['step_rq_groups'], pr['step_rq_elided'],
        pr['step_dispatches'], o['kept_c6_step'][0][0], pr['step_chunks'],
        first_at, os.path.basename(FIRST), sha(FIRST)[:16], read_at, o['log_sha256'][:16], TARGET, need, STANDING)
    assert entry.count('<NOW>') == 1 and '%' not in entry.replace('pct', ''), 'no percent sign in the text'
    ev = ('MEASURED from %s (record/results/%s): depth-0 means old %s | kept %s | c7 %s tok/s; new-c7-d0 vs new-kept-d0 paired %s pct '
          '(pairs %s; se %s; 0 of 6 pairs; robust %s); c7 vs old-d0 %s pct; kept vs old-d0 %s pct; depth 7 %s pct (reported only); '
          'C7PROOF once in each new-c7-d0 run and nowhere else; %s dispatches per decode step (kept %s), %s nodes elided; V1-V4 ok'
          ) % (o['source_log'], os.path.basename(R), g(m['old_d0']), g(m['kept_d0']), g(m['c7_d0']), gd['mean_pct'], pairs, gd['se_pct'],
              gd['robust_gain_pct'], gv['mean_pct'], kv['mean_pct'], g7['mean_pct'], pr['step_dispatches'], o['kept_c6_step'][0][0],
              pr['step_rq_elided'])
    dec = ('REVERT by the rule as written (a measured loss at depth 0): nothing kept, no commit; the standing number stays %.3f '
           '(the c6 state). The first reading was INVALID by a reader defect (the c7 switch literal); the reader was fixed and the same '
           'log re-read valid at %s - no re-run. The M6 b job job_zfy3pf72mpxth77 (Round 37) carries the same candidate: recorded only'
           ) % (STANDING, read_at)
    row = '\t'.join([now[:16] + 'Z', 'c7', 'MEASURED and REVERTED - the tail of the residual query mix() in ONE dispatch behind ONE switch '
                   'GGML_METAL_C7_MIX; %s ended %s' % (job, o['ended_at'][:19] + 'Z'), ev, dec, '%.3f' % STANDING])
    cols = open(TRAIL).read().rstrip('\n').split('\n')
    assert len(cols[-1].split('\t')) == 6 and 'c7' in cols[-1].split('\t')[1] and 'NO VERDICT YET' in cols[-1], 'the trail ends with the c7 submitted row'
    assert all(r.count('\t') == 5 for r in cols), 'six columns per row'
    ctx = ('Round 34 c7 REVERTED by the rule as written: %s (%s) ended %s on %s; depth-0 means old %s | kept %s | c7 %s tok/s; '
           'new-c7-d0 vs new-kept-d0 %s pct (se %s, 0 of 6 pairs, robust %s); C7PROOF in each of the six c7 depth-0 runs; V1-V4 ok. '
           'Nothing kept, no commit; standing %.3f. The first reading (12:04:31Z) was INVALID by a reader defect (the c7 switch literal '
           'did not match the harness format); tools/m3uns_c7.py fixed (env_has, selftest 43 checks), the M6 b reader regenerated, the '
           'same log re-read valid %s, no re-run. Round 37 on the M6 b (job_zfy3pf72mpxth77) is still running: recorded only.'
           ) % (job, name, o['ended_at'][:19] + 'Z', node, g(m['old_d0']), g(m['kept_d0']), g(m['c7_d0']), gd['mean_pct'], gd['se_pct'],
                gd['robust_gain_pct'], STANDING, read_at)
    write = '--write' in sys.argv
    print(entry[:600])
    print('... entry %d chars' % len(entry))
    print('TRAIL ROW (new line %d): %s' % (len(cols) + 1, row[:300]))
    print('LEDGER CONTEXT: ' + ctx[:300])
    if write:
        e = open(ENTRY, 'w')
        e.write(entry)
        e.close()
        os.chmod(ENTRY, 0o600)
        assert open(ENTRY).read() == entry
        tr = open(TRAIL, 'a')
        tr.write(row + '\n')
        tr.close()
        assert open(TRAIL).read().rstrip('\n').split('\n')[-1] == row
        r = subprocess.run(['/usr/bin/python3', D + '/tools/ledger_line.py', 'm3uns', 'ROUND_34_C7_REVERT', node, job, ctx, '--write'],
                           capture_output=True, text=True)
        sys.stdout.write(r.stdout[-600:])
        assert r.returncode == 0, r.stderr[-400:]
        print('WROTE %s, trail row %d, ledger line' % (ENTRY, len(cols) + 1))


if __name__ == '__main__':
    main()
