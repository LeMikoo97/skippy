#!/usr/bin/python3
"""mk_hb45.py - build the fleet-watch-45 prompt from the VERIFIED fleet-watch-44 file (asserted replacements only).

The round c6 has ENDED and is KEPT, so tools/mk_hb_next.py refuses (it only serves a c6 still in flight); this maker writes
the summary from the close-out: every number is read from the result file and the climb commit record, nothing is typed.

usage: mk_hb45.py <labview.json> [--preview] [--write]
<labview.json>  the COMPLETE active lab view (`jy jobs --status running,queued --limit 100`): no job of this campaign may be in it.
--preview       exercises every replacement and writes /tmp/hb45.preview.txt (nothing durable).
--write         creates recovery-src/heartbeat-fleet-watch-45-prompt.txt ONCE (O_EXCL, mode 600); requires the 44 schedule to be
                ACTIVE with 8 runs or more (at 8 of its 14 runs at the latest by the tenth).
What changes against the 44 file: the summary paragraph (c6 KEPT, close-out done, c7 not registered, the standing number 42.253);
step (1) - the lab view is parsed with python, not the c2-era status_pass5.py; step (2) - nothing is left to build for c6;
step (3) - the close-out of whichever registered round has ended; step (4) - round c7; step (5) - fleet-watch-45 / 105ea0e4 / 46.
The state file stays authoritative.
"""
import calendar
import hashlib
import json
import os
import sys
import time

D = '/Users/jdumay/skippy-fleet-hillclimb'
SRC = D + '/recovery-src/heartbeat-fleet-watch-44-prompt.txt'
OUT = D + '/recovery-src/heartbeat-fleet-watch-45-prompt.txt'
SCH = os.path.expanduser('~/.paseo/schedules/105ea0e4.json')
RES = D + '/record/results/m3uns-c6-m3ultra-1f27d40bb9c0.json'
NODE = 'macstudio-4f19n3'
args = sys.argv[1:]
pos = [a for a in args if not a.startswith('--')]
assert len(pos) == 1, __doc__
write, preview = '--write' in args, '--preview' in args
assert not (write and preview), '--preview and --write exclude each other'

src = open(SRC, encoding='utf-8').read()
assert hashlib.sha256(src.encode()).hexdigest() == '17e10276ea8a015448ed5a62a936e626a24b3b13b0caabc87057c96e4654d19f', 'the 44 file as verified'
assert src.endswith('\n') and '\t' not in src and '\\' not in src
sch = json.load(open(SCH))
assert (sch.get('prompt') or '') == src[:-1], 'the stored prompt differs from the 44 file'
nruns = len(sch.get('runs') or [])
if not preview:
    assert sch.get('status') == 'active' and nruns >= 8, ('the 44 schedule is not active with 8 runs or more', sch.get('status'), nruns)
    assert nruns <= 10, ('past the tenth run', nruns)
assert not os.path.exists(OUT), 'refusing to overwrite ' + OUT

# the lab picture: nothing of this campaign in flight (read-only)
lv = json.load(open(pos[0]))
js = lv['jobs']
assert not lv.get('next_cursor') and len(js) == (lv.get('total') or len(js)), 'the lab view is not complete (read it with --limit 100)'
assert not [j for j in js if 'inkling2-m3uns' in (j.get('name') or '') or 'inkling2-m1uns' in (j.get('name') or '')], \
    'a job of this campaign is running or queued: the summary is not this maker\'s'
lv_time = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(os.stat(pos[0]).st_mtime))

# the measured numbers
r = json.load(open(RES))
assert r['decision'] == 'KEPT' and r['valid'] is True and r['job'] == 'job_bqqv0nm5gjvdptf'
m, g = r['means'], r['gain_d0']
pr = r['proof_reduction'][0]
commit = open(D + '/recovery-src/climb-c6/COMMIT.txt').read().split()[0][:8]
assert commit == 'bf87613f', commit
remote = os.popen('git -C /Users/jdumay/code/skippy ls-remote origin refs/heads/inkling2-m3uns-climb').read().split()[0]
assert remote.startswith(commit), ('the climb branch tip is not the c6 commit', remote)

L = src.split('\n')
assert len(L) == 19 and L[18] == '', len(L)


def rep(i, start, new):
    assert L[i].startswith(start), ('line', i, 'does not start as expected', L[i][:80])
    L[i] = new


rep(0, 'Pass of the Skippy Inkling 2 Mini (Q4) fleet hill climb (fleet-watch-44;',
    'Pass of the Skippy Inkling 2 Mini (Q4) fleet hill climb (fleet-watch-45; NOTHING IN FLIGHT of this campaign at the %s read: round c6 - '
    '`job_bqqv0nm5gjvdptf`, name `skippy-inkling2-m3uns-c6-m3ultra-1f27d40bb9c0`, bundle `1f27d40bb9c0`, rev `c1d8ffcd`, candidate tree '
    '`4c065d3a63d6`, submitted ONCE 2026-12-13T23:21:02Z - ENDED %s AND KEPT; its close-out is DONE). c6 WAS THE DISPATCH CLASS: ONE patch '
    '`dspark-c6-dispatch.patch` behind ONE switch `GGML_METAL_C6_DISPATCH` enabling three Metal fusions. MEASURED in the job: depth-0 means '
    'old %.3f | kept %.3f | c6 %.3f tok/s; `new-c6-d0` against `new-kept-d0`, paired per repetition, +%.3f pct (se %.3f, limit %.3f; %d of %d pairs; '
    'robust %.3f pct) - KEPT by the rule as written; proof exactly one `C6PROOF` line in each `new-c6-d0` run and none in any other run; per '
    'decode step %d dispatches, %d c6 groups eliding %d nodes; V1-V4 ok. The kept state is the kept set PLUS this patch WITH the switch set; the '
    'patch is ONE commit `%s` on the climb branch `inkling2-m3uns-climb` (on top of the kept set\'s `4f6d1159`); PR #404\'s description carries it; '
    'nothing is merged. NEVER submit that round again and never re-read it (its result file and its MLflow run exist once). ROUND c7 IS NOT '
    'REGISTERED YET: ONE hypothesis with its bound FROM the decided round\'s tables, stated in Part A BEFORE its spec - the analysis so far is in '
    'recovery-src/round34-c7-census-notes.md (NOT a registration): at c6\'s calibration (INFERRED: %.3f -> %.3f ms per token for 620 fewer '
    'dispatches is about 1.90 us per dispatch removed) the +1.0 pct bar is about 125 dispatches; the count with the switch on and a chain census '
    'come first. The standing number is %.3f tok/s at depth 0 (round zero 36.696) and the target is +50 pct = 55.044 tok/s. RECOVERY-STATE.md '
    'section 5 and item 10 are authoritative on everything. Round 36 (M1U-NS) STOPPED, the M1 Ultra NOT MEASURABLE under the rule as written '
    '(flag 10); Round 35 CLOSED (flag 7); the operator\'s M6 question is OPEN (the M6 b only, depth-0 standing 30.803 tok/s; the target needs '
    'their word) - nothing registered, nothing submitted.'
    % (lv_time, r['ended_at'][:19] + 'Z', m['old_d0'], m['kept_d0'], m['c6_d0'], g['mean_pct'], g['se_pct'], g['se_limit_pct'],
       g['pairs_in_favour'], g['n'], g['robust_gain_pct'], pr['step_dispatches'], pr['step_c6_groups'], pr['step_c6_elided'], commit,
       1000.0 / m['kept_d0'], 1000.0 / m['c6_d0'], m['c6_d0']))

a = 'Round zero 36.696, standing 40.432, target 55.044 (+50 %).'
assert L[6].count(a) == 1, 'the standing sentence of the climb paragraph'
L[6] = L[6].replace(a, 'Round zero 36.696, standing %.3f (the kept set plus the c6 patch with `GGML_METAL_C6_DISPATCH` set), target 55.044 (+50 %%).' % m['c6_d0'])

a = 'saved to a mode-600 file and parsed with tools/status_pass5.py, never printed raw'
assert L[9].count(a) == 1, 'the lab-view clause of step (1)'
L[9] = L[9].replace(a, 'saved to a mode-600 file and parsed with python (whitelisted fields only: id, status, name, priority, started_at, '
                       'machine_node; tools/status_pass5.py is c2-era and must not be used), never printed raw')

rep(10, '(2) NO job of this campaign in flight',
    '(2) Read the state file\'s section 5 first. NO job of this campaign is in flight and the c6 close-out is DONE - never submit c6 again. A next '
    'round is built exactly as c6 was - ONE hypothesis with its bound in Part A BEFORE its spec, the local gate (its tokens/s never count), the '
    'maker, the EXPECT row, ONE submit, its reading tool self-tested before the read. If the state file shows a registered round with its job in '
    'flight: status only, pass note, reply briefly.')

rep(11, '(3) If a c6 job HAS ended',
    '(3) If a job of THIS campaign HAS ended and the state file says its close-out is not done - its close-out order is item 10\'s and Part A\'s, as '
    'written: `bash tools/save_logs.sh fleet-jobs-all.json`; in ONE step the round\'s reading tool with --write and '
    '`.venv-mlflow/bin/python tools/mlflow_export.py --write <the result file it names>` (a result file once, an MLflow run once); then V1-V4 of '
    'the climb\'s registration (the ids line `280359ac9279c7e0` in every arm, the timed records as registered for that round, 3 repetitions per '
    'run, the candidate binaries differing from the fixed stack) and the decision by the rule as written at the +1.0 pct bar: KEPT (paired mean '
    '>= +1.0 pct, standard error <= max(0.3 pct, mean / 5), at least 5 of 6 pairs in favour, robust gain >= +1.0 pct) -> ONE commit on '
    '`inkling2-m3uns-climb` after the verdict; REVERT -> nothing kept; NEUTRAL -> recorded with what was learned; the job\'s own proof must show '
    'its mechanism, and an arm whose proof is missing is INVALID, never read as a slow arm. Then Part B (tools/record_entry.py), the trail row, a '
    'ledger line, gbrain, the state file items 5 and 10, and the README\'s Round 34 section. One `jy rerun` at most; invalid twice -> NOT '
    'MEASURED, record it and STOP the round.')

rep(12, '(4) Then the NEXT round',
    '(4) Then the NEXT round (c7): ONE hypothesis with its bound FROM the decided round\'s tables (c6\'s result file, its proof counts and the '
    'calibration in the summary), stated in Part A BEFORE its spec; while it is not registered, the first steps are the count with the c6 switch '
    'on (gate host: counts only, never tokens/s) and the chain census, as recovery-src/round34-c7-census-notes.md lists them; if the registered '
    'round ends NEUTRAL or REVERT and no candidate with a bound at or above the bar is left in the tables - write the climb\'s report (the '
    'rounds run, the wins kept, the measured delta from the original baseline, what was tried and rejected, the five-device qualification flag) '
    'and record that the only remaining lever is fewer bytes, which is a model-file precision change the registration does not authorize: '
    'record it and tell the operator ONCE, without asking how to proceed.')

a = ('THIS schedule is fleet-watch-44 (created at the 8th run of its predecessor fleet-watch-43 `8340e3d8`, which is deleted once this one is '
     'verified; the state file is authoritative); its successor is fleet-watch-45 (a NEW name;')
assert L[13].count(a) == 1, 'step (5) sentence'
L[13] = L[13].replace(a, 'THIS schedule is fleet-watch-45 (created at the 8th run of its predecessor fleet-watch-44 `105ea0e4`, which is '
                         'deleted once this one is verified; the state file is authoritative); its successor is fleet-watch-46 (a NEW name;')
assert L[13].count('THIS schedule is fleet-watch-45 (created at the 8th run of its predecessor fleet-watch-44 `105ea0e4`') == 1
assert L[13].count('its successor is fleet-watch-46 (a NEW name;') == 1
assert 'fleet-watch-43' not in L[13] and '8340e3d8' not in L[13]

out = '\n'.join(L)
assert out.endswith('\n') and '\t' not in out and '\\' not in out
assert 'standing 40.432' not in out and 'job_bqqv0nm5gjvdptf` QUEUED' not in out
changed = [i for i, (x, y) in enumerate(zip(src.split('\n'), L)) if x != y]
print('lines changed', changed, '| chars', len(src), '->', len(out), '| lines', len(L))
print('schedule name for the CLI: fleet-watch-45 (Round 34 c6 KEPT +%.3f pct at depth 0; standing %.3f; +50 pct = 55.044 tok/s; c7 next; '
      'kept while the climb is active on the operator\'s word)' % (g['mean_pct'], m['c6_d0']))
if preview:
    open('/tmp/hb45.preview.txt', 'w', encoding='utf-8').write(out)
    os.chmod('/tmp/hb45.preview.txt', 0o600)
    print('preview written to /tmp/hb45.preview.txt')
if write:
    fd = os.open(OUT, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.write(fd, out.encode())
    os.close(fd)
    assert open(OUT, encoding='utf-8').read() == out
    print('written', OUT, 'sha256', hashlib.sha256(out.encode()).hexdigest())
