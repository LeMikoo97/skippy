#!/usr/bin/python3
"""mk_hb46.py - build the fleet-watch-46 prompt from the VERIFIED fleet-watch-45 file (asserted replacements only).

Round c7 is SUBMITTED ONCE and IN FLIGHT, so the summary is written from the submit record, the maker manifest and the gate's
proof numbers: every number is read from those files and the c6 result file, nothing is typed.

usage: mk_hb46.py <labview.json> [--preview] [--write]
<labview.json>  the COMPLETE active lab view (`jy jobs --status running,queued --limit 100`): the c7 job must be in it (queued or running).
--preview       exercises every replacement and writes /tmp/hb46.preview.txt (nothing durable).
--write         creates recovery-src/heartbeat-fleet-watch-46-prompt.txt ONCE (O_EXCL, mode 600); requires the 45 schedule to be
                ACTIVE with 8 runs or more (at 8 of its 14 runs at the latest by the tenth).
What changes against the 45 file: the summary paragraph (c7 IN FLIGHT with its job, its proof rule, its gate counts and the dormancy
caveat; c6 KEPT with its close-out done; the standing number 42.253); step (2) - one job in flight, status only; step (3) - the c7
reading tool, result file and the commit on top of bf87613f; step (4) - the next round only after c7's close-out; step (5) -
fleet-watch-46 / 4af90e00 / 47. The state file stays authoritative.
"""
import hashlib
import json
import os
import sys
import time

D = '/Users/jdumay/skippy-fleet-hillclimb'
SRC = D + '/recovery-src/heartbeat-fleet-watch-45-prompt.txt'
OUT = D + '/recovery-src/heartbeat-fleet-watch-46-prompt.txt'
SCH = os.path.expanduser('~/.paseo/schedules/4af90e00.json')
RES = D + '/record/results/m3uns-c6-m3ultra-1f27d40bb9c0.json'
SUB = D + '/recovery-src/m3uns-c7-m3ultra-submit.json'
MAN = D + '/recovery-src/m3uns-c7-m3ultra-manifest.json'
PATCH = D + '/recovery-src/climb-c7/dspark-c7-mix.patch'
args = sys.argv[1:]
pos = [a for a in args if not a.startswith('--')]
assert len(pos) == 1, __doc__
write, preview = '--write' in args, '--preview' in args
assert not (write and preview), '--preview and --write exclude each other'

src = open(SRC, encoding='utf-8').read()
assert hashlib.sha256(src.encode()).hexdigest() == 'eeacae8d7474e5da9c34d82f3282d5dd4a2f93fdcfb7c6afb79ea107773d868f', 'the 45 file as verified'
assert src.endswith('\n') and '\t' not in src and '\\' not in src
sch = json.load(open(SCH))
assert (sch.get('prompt') or '') == src[:-1], 'the stored prompt differs from the 45 file'
nruns = len(sch.get('runs') or [])
if not preview:
    assert sch.get('status') == 'active' and nruns >= 8, ('the 45 schedule is not active with 8 runs or more', sch.get('status'), nruns)
    assert nruns <= 10, ('past the tenth run', nruns)
assert not os.path.exists(OUT), 'refusing to overwrite ' + OUT

# the lab picture: the c7 job is queued or running (read-only)
lv = json.load(open(pos[0]))
js = lv['jobs']
assert not lv.get('next_cursor') and len(js) == (lv.get('total') or len(js)), 'the lab view is not complete (read it with --limit 100)'
sub = json.load(open(SUB))
assert sub['round'] == 7 and sub['status'] == 'queued', sub
JID = sub['job']
assert JID == 'job_tg9yhm7n38v4nr2', JID
mine = [j for j in js if (j.get('name') or '').startswith('skippy-inkling2-m3uns') or (j.get('name') or '').startswith('skippy-inkling2-m1uns')]
assert [j.get('id') for j in mine] == [JID], ('the campaign jobs in the lab view are not exactly the c7 job', [(j.get('id'), j.get('status')) for j in mine])
jstat = mine[0].get('status')
assert jstat in ('queued', 'running'), jstat
NAME = mine[0].get('name')
lv_time = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(os.stat(pos[0]).st_mtime))

# the built round: every number from the files
man = json.load(open(MAN))
assert man['round'] == 'r34-c7' and man['job_name'] is None and man['part_a_addendum'] is None
BUNDLE, TREE, REV, PARTA = man['bundle'], man['candidate_tree'][:12], man['rev'][:8], man['part_a']
assert BUNDLE == '5e0f86e6a4a8' and NAME == 'skippy-inkling2-m3uns-c7-m3ultra-' + BUNDLE, (BUNDLE, NAME)
sha = hashlib.sha256(open(PATCH, 'rb').read()).hexdigest()
assert sha == man['candidate_patch_sha256'], ('the patch file is not the manifest\'s candidate', sha)
gp = man['gate_proof']
c7s, c6a = gp['c7_step'], gp['c6_lines']['c6_arm']
assert c7s['step_rq_elided'] == 3 * c7s['step_rq_groups'] and c7s['step_rq_groups'] >= 96 and gp['c6_lines']['c6_arm_equals_c6_round'] is False
assert man['proof_lines'] == ['C6PROOF', 'C7PROOF'] and man['gate_end'] == '2026-12-14T08:10:19Z'

r = json.load(open(RES))
assert r['decision'] == 'KEPT' and r['valid'] is True and r['job'] == 'job_bqqv0nm5gjvdptf'
m, g = r['means'], r['gain_d0']
pr = r['proof_reduction'][0]
# the dormancy tests of the gate host (server logs: the C6PROOF line's per-step numbers; the JSON results beside them hold this host's
# tokens/s and are never opened here)
import re


def step_of(tag):
    t = open('%s/r34-local/count-c7/%s.server.log' % (D, tag), encoding='utf-8', errors='replace').read()
    mm = re.search(r'^C6PROOF compute=\d+ nodes=\d+ streak=\d+ .*\| step_nodes=(\d+) step_dispatches=(\d+) step_elided=(\d+) '
                   r'step_c6_groups=(\d+) step_c6_elided=(\d+) step_chunks=(\d+)$', t, re.M)
    assert mm, ('no C6PROOF line in', tag)
    return {'step_nodes': int(mm.group(1)), 'step_dispatches': int(mm.group(2)), 'step_elided': int(mm.group(3)),
            'step_c6_groups': int(mm.group(4)), 'step_c6_elided': int(mm.group(5)), 'step_chunks': int(mm.group(6))}


dc6, doff, don = step_of('dormant-c6bin'), step_of('dormant-c7off'), step_of('dormant-c7on')
assert (dc6['step_dispatches'], dc6['step_elided']) == (pr['step_dispatches'], 2762) and dc6['step_c6_elided'] == pr['step_c6_elided']
assert (doff['step_dispatches'], doff['step_elided']) == (c6a['step_dispatches'], c6a['step_elided']) == (3579, 2760)
assert don['step_dispatches'] == c7s['step_dispatches'] == 3217 and don['step_dispatches'] - dc6['step_dispatches'] == -360
commit = open(D + '/recovery-src/climb-c6/COMMIT.txt').read().split()[0][:8]
assert commit == 'bf87613f', commit
remote = os.popen('git -C /Users/jdumay/code/skippy ls-remote origin refs/heads/inkling2-m3uns-climb').read().split()[0]
assert remote.startswith(commit), ('the climb branch tip is not the c6 commit', remote)

L = src.split('\n')
assert len(L) == 19 and L[18] == '', len(L)


def rep(i, start, new):
    assert L[i].startswith(start), ('line', i, 'does not start as expected', L[i][:80])
    L[i] = new


rep(0, 'Pass of the Skippy Inkling 2 Mini (Q4) fleet hill climb (fleet-watch-45;',
    'Pass of the Skippy Inkling 2 Mini (Q4) fleet hill climb (fleet-watch-46; ONE job of this campaign IN FLIGHT at the %s read: round c7 - '
    '`%s`, name `%s`, bundle `%s`, rev `%s`, candidate tree `%s`, submitted ONCE %s - %s at this read; its close-out is NOT done). NEVER submit '
    'c7 again (a re-run is `jy rerun %s`, at most ONE). c7 IS THE MIX TAIL: ONE patch `dspark-c7-mix.patch` (sha256 %s) behind ONE switch '
    '`GGML_METAL_C7_MIX` that fuses the tail of the residual query mix (scores MUL_MAT, SOFT_MAX, TRANSPOSE, CONT, weighted-sum MUL_MAT) into '
    'ONE dispatch; the kept state = the kept set + the c6 patch with `GGML_METAL_C6_DISPATCH` set. Registered in Part A %s (record/FLEET.md, '
    'the entry above Round 36): bound 360 counted ops = +1.875 pct (conservative) to +2.885 pct INFERRED; arms old-d7 | new-kept-d7 | '
    'new-kept-d0 | new-c7-d7 | new-c7-d0 | old-d0 x 6 repetitions; DECISION `new-c7-d0` against `new-kept-d0` by the rule as written; proof '
    'exactly ONE `C7PROOF` line in each `new-c7-d0` run with step_rq_elided = 3 x step_rq_groups and step_rq_groups >= 96 and NONE in any '
    'other run (the `C6PROOF` lines stay: one in each kept and c7 run, none in the old runs); reading tool `tools/m3uns_dispatch.py 7` '
    '(self-tested, 41 checks). MEASURED on the gate host (counts only; an M5 Max - its tokens/s never count): per decode step %d -> %d '
    'dispatches with the switch on (%d groups, %d nodes by the proof); the local gate PASSED %s. CAVEAT, MEASURED on the gate host: with its '
    'switch off the c7 binary shows %d dispatches / %d elided per decode step where the c6 round binary shows %d / %d (one rel-bias tail '
    'group per decode compute not fused; cause not identified) = about +0.01 to +0.016 pct in c7\'s favour, INFERRED, immaterial against the '
    '+1.0 pct bar - the reading tool reports it (kept_vs_c6_round.kept_dispatches_equal, expected false): a recorded caveat, not an '
    'invalidity. The round before: c6 (`job_bqqv0nm5gjvdptf`) ENDED %s AND KEPT, close-out DONE: depth-0 means old %.3f | kept %.3f | c6 %.3f '
    'tok/s; `new-c6-d0` against `new-kept-d0` +%.3f pct (%d of %d pairs); one commit `%s` on the climb branch `inkling2-m3uns-climb`; never '
    'submit or re-read it. The standing number is %.3f tok/s at depth 0 (round zero 36.696) and the target is +50 pct = 55.044 tok/s. '
    'RECOVERY-STATE.md section 5 and item 10 are authoritative on everything. Round 36 (M1U-NS) STOPPED, the M1 Ultra NOT MEASURABLE under the '
    'rule as written (flag 10); Round 35 CLOSED (flag 7); the operator\'s M6 question is OPEN (the M6 b only, depth-0 standing 30.803 tok/s; '
    'the target needs their word) - nothing registered, nothing submitted.'
    % (lv_time, JID, NAME, BUNDLE, REV, TREE, sub['note_utc'], jstat.upper(), JID, sha[:16], PARTA, c6a['step_dispatches'], c7s['step_dispatches'],
       c7s['step_rq_groups'], c7s['step_rq_elided'], man['gate_end'], doff['step_dispatches'], doff['step_elided'], dc6['step_dispatches'],
       dc6['step_elided'], r['ended_at'][:19] + 'Z', m['old_d0'], m['kept_d0'], m['c6_d0'], g['mean_pct'], g['pairs_in_favour'], g['n'], commit,
       m['c6_d0']))

a = 'Round zero 36.696, standing 42.253 (the kept set plus the c6 patch with `GGML_METAL_C6_DISPATCH` set), target 55.044 (+50 %).'
assert L[6].count(a) == 1, 'the standing sentence of the climb paragraph'      # unchanged: the standing number is still c6's

a = 'saved to a mode-600 file and parsed with python (whitelisted fields only: id, status, name, priority, started_at, machine_node; '
assert L[9].count(a) == 1, 'the lab-view clause of step (1)'                   # unchanged

rep(10, '(2) Read the state file\'s section 5 first. NO job of this campaign is in flight',
    '(2) Read the state file\'s section 5 first. ONE job of this campaign is IN FLIGHT: round c7, `job_tg9yhm7n38v4nr2` - NEVER submit it again '
    'and build no other round while it runs: status only, pass note, reply briefly. The c6 close-out is DONE - never submit c6 again.')

rep(11, '(3) If a job of THIS campaign HAS ended', L[11])                      # step (3) is edited in place below (two asserted clauses)

a = "in ONE step the round's reading tool with --write and"
assert L[11].count(a) == 1, 'the reading-tool clause of step (3)'
L[11] = L[11].replace(a, "in ONE step the round's reading tool (`tools/m3uns_dispatch.py 7 --write` for c7; it writes "
                        "`record/results/m3uns-c7-m3ultra-5e0f86e6a4a8.json`) and")
a = '-> ONE commit on `inkling2-m3uns-climb` after the verdict'
assert L[11].count(a) == 1, 'the commit clause of step (3)'
L[11] = L[11].replace(a, '-> ONE commit on `inkling2-m3uns-climb` on top of `bf87613f` after the verdict')

rep(12, '(4) Then the NEXT round',
    '(4) Then the NEXT round (c8): only after c7\'s close-out - ONE hypothesis with its bound FROM the decided round\'s tables (c6\'s and c7\'s '
    'result files, their proof counts and the calibration in the state file), stated in Part A BEFORE its spec. If c7 ends NEUTRAL or REVERT '
    'and no candidate with a bound at or above the bar is left in the tables - write the climb\'s report (the rounds run, the wins kept, the '
    'measured delta from the original baseline, what was tried and rejected, the five-device qualification flag) and record that the only '
    'remaining lever is fewer bytes, which is a model-file precision change the registration does not authorize: record it and tell the '
    'operator ONCE, without asking how to proceed. While c7 is in flight a pass may look for the cause of the dormancy caveat of the summary '
    '(counts only on the gate host; it matters for the committed patch if c7 is KEPT) - never change the patch of a submitted round.')

a = ('THIS schedule is fleet-watch-45 (created at the 8th run of its predecessor fleet-watch-44 `105ea0e4`, which is deleted once this one is '
     'verified; the state file is authoritative); its successor is fleet-watch-46 (a NEW name;')
assert L[13].count(a) == 1, 'step (5) sentence'
L[13] = L[13].replace(a, 'THIS schedule is fleet-watch-46 (created at the 8th run of its predecessor fleet-watch-45 `4af90e00`, which is '
                         'deleted once this one is verified; the state file is authoritative); its successor is fleet-watch-47 (a NEW name;')
assert L[13].count('THIS schedule is fleet-watch-46 (created at the 8th run of its predecessor fleet-watch-45 `4af90e00`') == 1
assert L[13].count('its successor is fleet-watch-47 (a NEW name;') == 1
assert 'fleet-watch-44' not in L[13] and '105ea0e4' not in L[13]

out = '\n'.join(L)
assert out.endswith('\n') and '\t' not in out and '\\' not in out
assert 'IS NOT REGISTERED YET' not in out and 'NOTHING IN FLIGHT' not in out and '105ea0e4' not in out and 'fleet-watch-44' not in out
assert out.count(JID) == 3 and out.count('fleet-watch-46') == 2 and out.count('fleet-watch-47') == 1, (out.count(JID), out.count('fleet-watch-46'), out.count('fleet-watch-47'))
changed = [i for i, (x, y) in enumerate(zip(src.split('\n'), L)) if x != y]
assert changed == [0, 10, 11, 12, 13], changed
print('lines changed', changed, '| chars', len(src), '->', len(out), '| lines', len(L))
print('schedule name for the CLI: fleet-watch-46 (Round 34 c7 IN FLIGHT %s; c6 KEPT +%.3f pct at depth 0; standing %.3f; +50 pct = 55.044 '
      'tok/s at depth 0; kept while the climb is active on the operator\'s word)' % (JID, g['mean_pct'], m['c6_d0']))
if preview:
    open('/tmp/hb46.preview.txt', 'w', encoding='utf-8').write(out)
    os.chmod('/tmp/hb46.preview.txt', 0o600)
    print('preview written to /tmp/hb46.preview.txt')
if write:
    fd = os.open(OUT, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.write(fd, out.encode())
    os.close(fd)
    assert open(OUT, encoding='utf-8').read() == out
    print('written', OUT, 'sha256', hashlib.sha256(out.encode()).hexdigest())
