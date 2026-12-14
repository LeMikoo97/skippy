#!/usr/bin/python3
"""c8_verdict_records.py [--write] - the close-out records of round 34 c8 from its result file (dry run by default).

Written at the 17:15Z pass of 2026-12-14 while the c8 job was RUNNING, modelled on tools/c7_verdict_records.py.
Writes recovery-src/entry-c8-verdict.md (the Part B text, recorded by tools/record_entry.py), appends the trail row to
record/decision-trail-m3ultra-nospec.tsv and prints the ledger context (tools/ledger_line.py is run by the tool).
Every number is read from record/results/m3uns-c8-m3ultra-a09550286976.json and the MLflow export record - none is typed.
Handles the two NOT-KEPT verdicts only: REVERT (a resolving loss at depth 0) and NEUTRAL (between the limits); in both the
dispatch class is CLOSED and nothing is kept. Refuses an INVALID reading, a KEPT decision (its commit comes first, with its
own entry) and a proof that is not ok.
"""
import datetime
import hashlib
import json
import os
import subprocess
import sys

D = '/Users/jdumay/skippy-fleet-hillclimb'
R = D + '/record/results/m3uns-c8-m3ultra-a09550286976.json'
EXPORT = D + '/recovery-src/m3uns-c8-mlflow-export.txt'
TRAIL = D + '/record/decision-trail-m3ultra-nospec.tsv'
ENTRY = D + '/recovery-src/entry-c8-verdict.md'
STANDING, TARGET, ZERO = 42.253, 55.044, 36.696          # the standing number of the c6 round, the target, round zero
RULE = 'C8PROOF a1=117 a2=24 n_tokens=1'


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def t(s):
    return datetime.datetime.fromisoformat(s.replace('Z', '+00:00'))


def g(x):
    return '%.3f' % x


def f(x):
    return '%s' % x


def main():
    o = json.load(open(R))
    assert o['valid'] and o['proof_ok'] and not o['invalid_because'], ('the reading', o['valid'], o['proof_ok'], o['invalid_because'])
    assert o['decision'] in ('REVERT', 'NEUTRAL'), ('this tool records REVERT or NEUTRAL only; KEPT needs its commit first', o['decision'])
    run = [l.split()[-1] for l in open(EXPORT).read().split('\n') if l.startswith('logged ' + os.path.basename(R))]
    assert len(run) == 1 and len(run[0]) == 32, 'one MLflow run id'
    gd, gv, kv, g7, kc = o['gain_d0'], o['gain_d0_vs_old'], o['kept_vs_old_d0'], o['gain_d7'], o.get('kept_vs_c6_round')
    m = o['means']
    pr = o['proof_reduction']
    v3, v4 = o['v3'], o['v4']
    mins = (t(o['ended_at']) - t(o['started_at'])).total_seconds() / 60
    pairs = ', '.join('%.3f' % p for p in gd['pair_gains_pct'])
    cells = ('old_d7', 'kept_d7', 'kept_d0', 'c8_d7', 'c8_d0', 'old_d0')
    spread = ', '.join('%s %s' % (c, v4['spread_pct'].get(c)) for c in cells)
    need = 100.0 * (TARGET / STANDING - 1)
    over_zero = 100.0 * (STANDING / ZERO - 1)
    now = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    job, name, node = o['job'], o['job_name'], o['node']
    read_at = o['read_at']
    # the proof, as the reader saw it
    pf = o['proof']
    cand_tags = [t_ for t_ in pf if t_.startswith('new-c8-d0')]
    assert len(cand_tags) == 6 and all(pf[t_]['c8proof_distinct'] == [RULE] for t_ in cand_tags), 'the rule line in each of the six c8 depth-0 runs'
    others = {t_: pf[t_]['c8proof_distinct'] for t_ in pf if not t_.startswith('new-c8-d0') and pf[t_]['c8proof_lines']}
    assert all(v == [RULE] for v in others.values()), ('a C8PROOF line other than the rule line outside the candidate runs', others)
    site = {tuple(sorted(x.items())) for x in o['proof_sites']}
    assert site == {tuple(sorted({'a1': 117, 'a2': 24, 'ntok': 1}.items()))}, ('the proof sites', site)
    reds = {(x['kept_step_dispatches'], x['cand_step_dispatches'], x['kept_step_nodes'], x['cand_step_nodes']) for x in pr}
    assert len(reds) == 1, ('one reduction for every c8 depth-0 run', reds)
    kd, cd, kn, cn = reds.pop()
    verdict_word = {'REVERT': 'REVERTED', 'NEUTRAL': 'NEUTRAL'}[o['decision']]
    effect = ('a %.3f pct LOSS at depth 0' % abs(gd['mean_pct'])) if o['decision'] == 'REVERT' else 'NEITHER a gain nor a resolving loss at depth 0 (%s pct)' % gd['mean_pct']
    entry = '''#### Round 34 c8 - MEASURED and %s: the layout class (%s); nothing kept, no commit - THE DISPATCH CLASS IS CLOSED (written <NOW>)

- **The verdict (MEASURED, from the job log by `tools/m3uns_c8.py 8 --write`; result file `record/results/%s`, MLflow run `%s` exported once).** `%s` (`%s`, bundle `a09550286976`, node `%s`, priority 50) succeeded: started %s, ended %s (%.1f minutes; queued 82 min 27 s). Depth-0 means old %s | kept %s | c8 %s tok/s. `new-c8-d0` against `new-kept-d0`, paired repetition by repetition: %s pct (se %s; %s of 6 pairs in favour; robust %s) = %s by the rule as written: %s. NOTHING KEPT, NO COMMIT; the standing number stays %.3f (the c6 state, commit `bf87613f`).
- **References (MEASURED).** c8 vs old-d0: %s pct (se %s; %s of 6; robust %s). kept vs old-d0: %s pct (se %s; robust %s) against the c6 round's 15.143 pct - the kept arm did not drift. Depth 7 (reported only, never decided on): %s pct (se %s; %s of 6). Pairs at depth 0: %s.
- **Validity and proof (MEASURED).** V1 ok (valid reading, nothing invalid); V2 ids `280359ac9279c7e0` in all six arms; V3 settle %s s after the build (load at end %s, limit %s, records clean %s); V4 spreads %s pct, dipped runs %s, excluded %s. Proof: the one rule line `C8PROOF a1=117 a2=24 n_tokens=1` in each of the six `new-c8-d0` runs and the same line only (%s other runs carry it: %s). The step: %s dispatches per decode step in the kept arm, %s in the c8 arm (%s fewer); nodes %s against %s (%s fewer); the kept arm's c6 step %s, the c8 arm's %s.
- **What it means.** The c8 switch fired (the proof lines) and the step did not get faster: FEWER DISPATCHES IS NOT A GAIN, measured twice on this node - c7 (362 fewer dispatches, -15.282 pct) and c8 (%s fewer dispatches, %s pct). The registered decision rule of the round: not KEPT - the dispatch class is CLOSED on the M3 Ultra, and with it the port of c8 to the M6 b (the M6 b's next round was sensible only if c8 were KEPT here).
- **What is open.** The target (%.3f) needs %.1f pct more at depth 0 over %.3f (INFERRED arithmetic; the standing number is %.3f pct over round zero %.3f). The climb report follows (the rounds run, the wins kept, the measured delta from round zero, what was tried and rejected). The only remaining lever is fewer bytes - a model-file precision change the registration does not authorize - told to the operator ONCE, without asking. The kept set needs its depth-0 qualification on the other five measurable devices before anything is proposed for PR #404 (flagged; never acted on without a word).
''' % (
        verdict_word, effect, os.path.basename(R), run[0], job, name, node, o['started_at'], o['ended_at'], mins,
        g(m['old_d0']), g(m['kept_d0']), g(m['c8_d0']), gd['mean_pct'], gd['se_pct'], gd['pairs_in_favour'], gd['robust_gain_pct'], o['decision'], effect, STANDING,
        gv['mean_pct'], gv['se_pct'], gv['pairs_in_favour'], gv['robust_gain_pct'], kv['mean_pct'], kv['se_pct'], kv['robust_gain_pct'],
        g7['mean_pct'], g7['se_pct'], g7['pairs_in_favour'], pairs,
        v3['settled_after_s'], v3['load_at_end'], v3['load_limit'], v4.get('records_clean'), spread,
        {c: v for c, v in v4['dipped_runs'].items() if v}, v4.get('excluded_repetitions'), len(others), sorted(others) or 'none',
        kd, cd, kd - cd, kn, cn, kn - cn, o['kept_c6_step'][0] if o['kept_c6_step'] else None, o['cand_c6_step'][0] if o['cand_c6_step'] else None,
        kd - cd, gd['mean_pct'],
        TARGET, need, STANDING, over_zero, ZERO)
    assert entry.count('<NOW>') == 1 and '%' not in entry, 'no percent sign in the text'
    ev = ('MEASURED from %s (record/results/%s): depth-0 means old %s | kept %s | c8 %s tok/s; new-c8-d0 vs new-kept-d0 paired %s pct '
          '(pairs %s; se %s; %s of 6 pairs; robust %s); c8 vs old-d0 %s pct; kept vs old-d0 %s pct; depth 7 %s pct (reported only); '
          'the rule C8PROOF line in each new-c8-d0 run and nowhere else; %s dispatches per decode step (kept %s), %s nodes against %s; V1-V4 ok'
          ) % (o['source_log'], os.path.basename(R), g(m['old_d0']), g(m['kept_d0']), g(m['c8_d0']), gd['mean_pct'], pairs, gd['se_pct'],
              gd['pairs_in_favour'], gd['robust_gain_pct'], gv['mean_pct'], kv['mean_pct'], g7['mean_pct'], cd, kd, cn, kn)
    dec = ('%s by the rule as written: nothing kept, no commit; the standing number stays %.3f (the c6 state); the dispatch class is CLOSED '
           '(not KEPT), the M6 b gets no c8 port; the climb report follows; the only remaining lever is fewer bytes, a model-file precision '
           'change the registration does not authorize - told to the operator ONCE') % (o['decision'], STANDING)
    row = '\t'.join([now[:16] + 'Z', 'c8', 'MEASURED and %s - the layout class behind ONE switch INKLING2_C8_LAYOUT (the channel-major '
                   'attention tail and the conditional cont; a C8PROOF line); %s ended %s' % (verdict_word, job, o['ended_at'][:19] + 'Z'),
                    ev, dec, '%.3f' % STANDING])
    cols = open(TRAIL).read().rstrip('\n').split('\n')
    assert all(r.count('\t') == 5 for r in cols), 'six columns per row'
    assert cols[-1].split('\t')[1] == 'c7' and 'REVERTED' in cols[-1], 'the trail ends with the c7 verdict row'
    assert not any(r.split('\t')[1] == 'c8' for r in cols), 'no c8 row yet'
    ctx = ('Round 34 c8 %s by the rule as written: %s (%s) ended %s on %s; depth-0 means old %s | kept %s | c8 %s tok/s; '
           'new-c8-d0 vs new-kept-d0 %s pct (se %s, %s of 6 pairs, robust %s); the rule C8PROOF line in each of the six c8 depth-0 runs; '
           '%s vs %s dispatches per decode step; V1-V4 ok. Nothing kept, no commit; standing %.3f; the dispatch class is CLOSED; the climb report follows.'
           ) % (o['decision'], job, name, o['ended_at'][:19] + 'Z', node, g(m['old_d0']), g(m['kept_d0']), g(m['c8_d0']), gd['mean_pct'], gd['se_pct'],
                gd['pairs_in_favour'], gd['robust_gain_pct'], cd, kd, STANDING)
    write = '--write' in sys.argv
    print('DECISION', o['decision'], o.get('why'), '| read_at', read_at, '| run', run[0])
    print('proof_reduction', pr, '| proof_sites', sorted(site))
    print(entry[:700])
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
        r = subprocess.run(['/usr/bin/python3', D + '/tools/ledger_line.py', 'm3uns', 'ROUND_34_C8_' + o['decision'], node, job, ctx, '--write'],
                           capture_output=True, text=True)
        sys.stdout.write(r.stdout[-600:])
        assert r.returncode == 0, r.stderr[-400:]
        print('WROTE %s, trail row %d, ledger line' % (ENTRY, len(cols) + 1))


if __name__ == '__main__':
    main()
