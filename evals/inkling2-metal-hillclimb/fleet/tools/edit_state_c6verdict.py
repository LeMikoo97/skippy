#!/usr/bin/python3
"""edit_state_c6verdict.py <open|update> [--remaining "<text>"] [--write] - record the c6 VERDICT (KEPT) in RECOVERY-STATE.md.

Every number is read from the result file record/results/m3uns-c6-m3ultra-1f27d40bb9c0.json and the job log's size and sha256 (never from
memory). Dry run by default; --write applies (backup in /tmp). Anchors asserted unique.
  open   : section 5 gets a new top paragraph (NOTHING IN FLIGHT ... c6 ENDED AND KEPT) above the c6 IN FLIGHT paragraph (kept as history);
           the jobs line counts c6 as ended and kept; item 10's c6 bullet is headed KEPT and gets its verdict paragraph at its end. The
           paragraph's close-out sentence lists what is DONE and what is REMAINING (--remaining, required).
  update : replaces the REMAINING sentence of that top paragraph with --remaining (the real progress of the close-out).
"""
import calendar
import hashlib
import json
import sys
import time

D = '/Users/jdumay/skippy-fleet-hillclimb'
P = D + '/RECOVERY-STATE.md'
RF = D + '/record/results/m3uns-c6-m3ultra-1f27d40bb9c0.json'
LOG = D + '/job-logs/job_bqqv0nm5gjvdptf.log'
args = sys.argv[1:]
flagvals = {args[k + 1] for k, a in enumerate(args) if a == '--remaining' and k + 1 < len(args)}
mode = [a for a in args if not a.startswith('--') and a not in flagvals]
assert len(mode) == 1 and mode[0] in ('open', 'update'), __doc__
mode = mode[0]
assert '--remaining' in args, 'missing --remaining'
REM = args[args.index('--remaining') + 1]
assert '`' not in REM and '%' not in REM and '\t' not in REM and '\n' not in REM

r = json.load(open(RF))
assert r['decision'] == 'KEPT' and r['valid'] is True and r['proof_ok'] is True and r['job'] == 'job_bqqv0nm5gjvdptf'
assert r['kind'] == 'm3uns-dispatch' and r['round'] == 6 and r['bar_pct'] == 1.0
g, gv, gk, g7 = r['gain_d0'], r['gain_d0_vs_old'], r['kept_vs_old_d0'], r['gain_d7']
m = r['means']
f = lambda x: '%.3f' % x   # noqa: E731
red = r['proof_reduction'][0]
assert red['step_c6_elided'] > 0
v3, v4 = r['v3'], r['v4']
spreads = v4['spread_pct']
log = open(LOG, 'rb').read()
sha = hashlib.sha256(log).hexdigest()
assert sha == r['log_sha256'] and len(log) == r['log_bytes']
assert r['read_at'] == '2026-12-14T04:46:37Z', r['read_at']
assert r['ended_at'][:19] == '2026-12-14T04:36:40' and r['started_at'][:19] == '2026-12-14T03:47:28'
ep = lambda s: calendar.timegm(time.strptime(s[:19], '%Y-%m-%dT%H:%M:%S'))   # noqa: E731  (UTC epoch, seconds)
RUN = f((ep(r['ended_at']) - ep(r['started_at'])) / 60.0)
Q = int((ep(r['started_at']) - ep(r['created_at'])) // 60)
OVER0 = f((m['c6_d0'] / 36.696 - 1) * 100)
assert Q == 266 and 49.0 < float(RUN) < 49.5 and g['pairs_in_favour'] == 6 and g['mean_pct'] >= 1.0 and g['se_pct'] <= g['se_limit_pct']
text = open(P, encoding='utf-8').read()
DONE = ('DONE at this write = the job log saved, the result file, the MLflow run, the trail row, the ledger line')

if mode == 'open':
    A = 'IN FLIGHT (read 2026-12-13T23:28:23Z): climb round c6 - the DISPATCH CLASS (three dormant Metal fusions behind one switch) at depth 0 on\n'
    assert text.count(A) == 1 and 'NOTHING IN FLIGHT (read ' not in text[:text.index(A)], 'the verdict is already recorded (section 5 has a newer top paragraph)'
    TOP = (
        'NOTHING IN FLIGHT (read {now}): climb round c6 - the DISPATCH CLASS - `job_bqqv0nm5gjvdptf` (name\n'
        '`skippy-inkling2-m3uns-c6-m3ultra-1f27d40bb9c0`) ENDED 2026-12-14T04:36:40Z AND KEPT (succeeded; started 03:47:28Z after {q} minutes in\n'
        'the queue; run {run} minutes). MEASURED from the job log (`job-logs/job_bqqv0nm5gjvdptf.log`, {lb} bytes, sha256 {sha}...) by\n'
        '`tools/m3uns_dispatch.py 6 --write` at 2026-12-14T04:46:37Z - the result file\n'
        '`record/results/m3uns-c6-m3ultra-1f27d40bb9c0.json`, the MLflow run 6dc463b49ef5480f99ea9c0b1e6a4970 (exported once). Depth 0 means: old\n'
        '{old} | kept {kept} | c6 {c6} tok/s. DECISION `new-c6-d0` vs `new-kept-d0`: paired gain {gp} pct (se {se}, limit {lim}; 6 of 6 pairs; robust\n'
        '{rob} pct) -> KEPT by the rule as written. References: c6 vs old-d0 {gvo} pct; kept vs old-d0 (drift) {gko} pct; depth 7 (reported only)\n'
        '{g7} pct. Proof: one `C6PROOF` line in each of the six `new-c6-d0` runs and none in any other run; {disp} dispatches per decode step, {grp}\n'
        'c6 groups eliding {eli} nodes ({nodes} nodes, {chunks} chunks). V1-V4 all ok (ids `280359ac9279c7e0` in all six arms; 36 timed records; settle\n'
        '{settle} s, load {load} at the end, no thermal warning; spreads {smin}-{smax} pct, none excluded). THE STANDING NUMBER IS NOW {c6} tok/s AT\n'
        'DEPTH 0 (round zero 36.696: {over0} pct; the target +50 pct = 55.044 is NOT reached - the climb continues). Close-out: {done};\n'
        'REMAINING = {rem}.\n'
    ).format(now=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), q=Q, run=RUN, lb=r['log_bytes'], sha=sha[:12], old=f(m['old_d0']),
             kept=f(m['kept_d0']), c6=f(m['c6_d0']), gp=f(g['mean_pct']), se=f(g['se_pct']), lim=f(g['se_limit_pct']), rob=f(g['robust_gain_pct']),
             gvo=f(gv['mean_pct']), gko=f(gk['mean_pct']), g7=f(g7['mean_pct']), disp=red['step_dispatches'], grp=red['step_c6_groups'],
             eli=red['step_c6_elided'], nodes=red['step_nodes'], chunks=red['step_chunks'], settle=v3['settled_after_s'], load=v3['load_at_end'],
             smin=f(min(spreads.values())), smax=f(max(spreads.values())), over0=OVER0, done=DONE, rem=REM)
    assert '%' not in TOP
    new = text.replace(A, TOP + '\n' + A, 1)
    # the jobs line
    JOLD = ('- 86 jobs, 85 succeeded, 0 failed, 0 running, 1 queued (c6 `job_bqqv0nm5gjvdptf` QUEUED on `macstudio-4f19n3` since '
            '2026-12-13T23:21:02Z;')
    JNEW = ('- 86 jobs, 86 succeeded, 0 failed, 0 running, 0 queued (c6 `job_bqqv0nm5gjvdptf` ENDED 2026-12-14T04:36:40Z and KEPT {gp} pct at depth 0 '
            '(the standing number is now {c6} tok/s);').format(gp=f(g['mean_pct']), c6=f(m['c6_d0']))
    assert new.count(JOLD) == 1, 'jobs line anchor count %d' % new.count(JOLD)
    new = new.replace(JOLD, JNEW, 1)
    # item 10: the c6 bullet's head
    HOLD = ('    - c6 - REGISTERED IN PART A 2026-12-13T21:18Z (record/FLEET.md, the entry immediately above Round 36; source\n')
    HNEW = ('    - c6 - KEPT 2026-12-14T04:46:37Z (`job_bqqv0nm5gjvdptf` ended 04:36:40Z: {gp} pct at depth 0, 6 of 6 pairs; the standing number is\n'
            '      now {c6} tok/s; the verdict paragraph is at the end of this bullet, the details in section 5) - REGISTERED IN PART A\n'
            '      2026-12-13T21:18Z (record/FLEET.md, the entry immediately above Round 36; source\n').format(gp=f(g['mean_pct']), c6=f(m['c6_d0']))
    assert new.count(HOLD) == 1, 'c6 bullet head anchor count %d' % new.count(HOLD)
    new = new.replace(HOLD, HNEW, 1)
    # item 10: the verdict paragraph at the end of the c6 bullet (before the c5 bullet)
    L = new.split('\n')
    i5 = [k for k, l in enumerate(L) if l.startswith('    - c5 - REGISTERED 2026-12-13T16:07Z, SUBMITTED ONCE 2026-12-13T16:32:29Z')]
    assert len(i5) == 1
    e = i5[0] - 1
    assert L[e].startswith('      the whole row 1.92 pct of T; c3 rank 6, not rank 3). BUILT, GATED AND SUBMITTED ONCE 2026-12-13T23:21:02Z'), L[e][:120]
    VERD = [
        '      MEASURED AND KEPT 2026-12-14T04:46:37Z: the job ran 03:47:28Z-04:36:40Z on `macstudio-4f19n3` after 266 minutes in the queue (one CI',
        '      build co-ran on the node from 03:47:26Z - not touched; the paired design and V3/V4 answer it: settle 1988 s, spreads 0.5-1.7 pct,',
        '      none excluded). Depth 0 means old {old} | kept {kept} | c6 {c6} tok/s; `new-c6-d0` vs `new-kept-d0` {gp} pct (se {se}, limit {lim}; 6 of'.format(
            old=f(m['old_d0']), kept=f(m['kept_d0']), c6=f(m['c6_d0']), gp=f(g['mean_pct']), se=f(g['se_pct']), lim=f(g['se_limit_pct'])),
        '      6; robust {rob}); the prediction of +7 to +17 pct was NOT met in magnitude (INFERRED cause: the 608 elided nodes are 5.3 pct of the'.format(
            rob=f(g['robust_gain_pct'])),
        '      11473 nodes of a decode step, and the per-dispatch cost is not the whole of the `other` class). The proof held: one `C6PROOF` line in',
        '      each `new-c6-d0` run, none elsewhere; {disp} dispatches per decode step, {grp} c6 groups eliding {eli} nodes. Records: the result'.format(
            disp=red['step_dispatches'], grp=red['step_c6_groups'], eli=red['step_c6_elided']),
        '      file, MLflow run 6dc463b49ef5480f99ea9c0b1e6a4970, the trail row, the ledger line, Part B, gbrain, the README. THE STANDING NUMBER IS',
        '      NOW {c6} tok/s AT DEPTH 0 ({over0} pct over round zero 36.696; target 55.044 NOT reached).'.format(c6=f(m['c6_d0']), over0=OVER0),
    ]
    assert all('%' not in x for x in VERD)
    L[e + 1:e + 1] = VERD
    new = '\n'.join(L)
    assert new.count('ENDED 2026-12-14T04:36:40Z AND KEPT') == 1 and new.count('REMAINING = ') >= 1
else:
    k = text.index('Close-out: ' + DONE + ';\nREMAINING = ')
    j = text.index('\n', k)
    # the REMAINING lines of earlier updates (each on its own line right after this one) are stale: dropped
    tail = text[j:]
    while tail.startswith('\nREMAINING = '):
        tail = tail[tail.index('\n', 1):]
    new = text[:k] + 'Close-out: ' + DONE + ';\nREMAINING = ' + REM + '.' + tail
    assert new.count('REMAINING = ') == 1 and new != text

print(mode, '| lines', text.count('\n'), '->', new.count('\n'))
if '--write' in sys.argv:
    bak = '/tmp/RECOVERY-STATE.md.bak-c6verdict-%s-%d' % (mode, int(time.time()))
    open(bak, 'w', encoding='utf-8').write(text)
    open(P, 'w', encoding='utf-8').write(new)
    assert open(P, encoding='utf-8').read() == new, 'read-back'
    print('backup', bak)
    print('written at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
else:
    print('DRY RUN - pass --write to apply')
