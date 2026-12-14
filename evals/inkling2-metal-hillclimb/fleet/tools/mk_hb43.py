#!/usr/bin/python3
"""mk_hb43.py - build the fleet-watch-43 prompt from the VERIFIED fleet-watch-42 file (asserted replacements only).

usage: mk_hb43.py <labview.json> [--preview] [--write]
<labview.json> is the COMPLETE active lab view (`jy jobs --status running,queued --limit 100`): the c6 job must be in it (queued or running).
--preview  exercises every replacement on the current files WITHOUT the run-count assertion and writes /tmp/hb43.preview.txt (nothing durable).
--write    creates recovery-src/heartbeat-fleet-watch-43-prompt.txt ONCE (O_EXCL, mode 600); requires the 42 schedule to be ACTIVE with
           8 runs or more (the registered succession threshold: at 8 of its 14 runs at the latest by the tenth).
What changes against the 42 file: (1) the summary paragraph - c6 IN FLIGHT with the job's status read from the lab view; (2) step (2) - nothing
is left to build for c6; (3) step (3) - 36 timed records as registered for this round (the 42 file says 24); (4) step (5) - this schedule is
fleet-watch-43, its successor fleet-watch-44; (5) the operator's restated word of 2026-12-13T23:48Z. The state file stays authoritative.
"""
import calendar
import hashlib
import json
import os
import sys
import time

D = '/Users/jdumay/skippy-fleet-hillclimb'
SRC = D + '/recovery-src/heartbeat-fleet-watch-42-prompt.txt'
OUT = D + '/recovery-src/heartbeat-fleet-watch-43-prompt.txt'
SCH = os.path.expanduser('~/.paseo/schedules/4b48c602.json')
C6 = 'job_bqqv0nm5gjvdptf'
NODE = 'macstudio-4f19n3'
args = sys.argv[1:]
pos = [a for a in args if not a.startswith('--')]
assert len(pos) == 1, __doc__
write, preview = '--write' in args, '--preview' in args
assert not (write and preview), '--preview and --write exclude each other'
NOW = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
t = lambda x: calendar.timegm(time.strptime(x[:19], '%Y-%m-%dT%H:%M:%S'))   # noqa: E731  (UTC epoch)

src = open(SRC, encoding='utf-8').read()
assert hashlib.sha256(src.encode()).hexdigest() == '6c0dfaec86f8eaf5b9fcbfe8b355ca57649ed9058736b4084bb4599063708371', 'the 42 file as verified'
assert src.endswith('\n') and '\t' not in src and '\\' not in src
sch = json.load(open(SCH))
assert (sch.get('prompt') or '') == src[:-1], 'the stored prompt differs from the 42 file'
nruns = len(sch.get('runs') or [])
if not preview:
    assert sch.get('status') == 'active' and nruns >= 8, ('the 42 schedule is not active with 8 runs or more', sch.get('status'), nruns)
assert not os.path.exists(OUT), 'refusing to overwrite ' + OUT

# the lab picture every number of the status fact is taken from
lv = json.load(open(pos[0]))
js = lv['jobs']
assert not lv.get('next_cursor') and len(js) == (lv.get('total') or len(js)), 'the lab view is not complete (read it with --limit 100)'
mine = [j for j in js if j.get('id') == C6]
assert len(mine) == 1 and mine[0].get('status') in ('queued', 'running'), \
    'c6 is not queued or running in this view: its close-out comes first and the summary is written from it, not by this tool'
mine = mine[0]
lv_time = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(os.stat(pos[0]).st_mtime))
created = mine['created_at'][:19] + 'Z'
assert created == '2026-12-13T23:21:02Z', created
prio = mine.get('priority')
q = int((t(lv_time) - t(created)) // 60)
if mine['status'] == 'queued':
    on_node = [j for j in js if j.get('machine_node') == NODE and j.get('status') == 'running']
    ahead = [j for j in js if j.get('status') == 'queued' and j.get('id') != C6 and isinstance(j.get('priority'), int)
             and isinstance(prio, int) and j['priority'] > prio]
    fact = ('QUEUED at the {lv} read ({q} minutes in the queue; attempts {att}). The lab orders its queue by priority: this job\'s is '
            '{prio}; running on `{node}` now: {on}; queued with a higher priority: {ah} (the listing does not show which node a queued job '
            'waits for) - jobs of other workstreams, read-only observations, NEVER touched; no end time is known, so no ETA is claimed'.format(
                lv=lv_time, q=q, att=mine.get('attempts'), prio=prio, node=NODE,
                on=', '.join('"{0}" since {1}'.format((j.get('name') or '')[:44], (j.get('started_at') or '')[:19] + 'Z') for j in on_node) or 'none',
                ah=', '.join('"{0}" (priority {1})'.format((j.get('name') or '')[:44], j['priority']) for j in ahead) or 'none'))
else:
    started = mine['started_at'][:19] + 'Z'
    co = [j for j in js if j.get('machine_node') == NODE and j.get('id') != C6 and j.get('status') == 'running']
    fact = ('RUNNING on `{node}` since {start} after {q} minutes in the queue (read {lv}); about 35-50 minutes of arms plus a settle of up to '
            '2400 s once started, INFERRED from c1, c4 and c5; {n} other job(s) run on the same node ({co}) - not this campaign\'s, never touched; '
            'whether they disturb the arms is for the reading tool\'s validity lines to say'.format(
                node=NODE, start=started, q=int((t(started) - t(created)) // 60), lv=lv_time, n=len(co),
                co=', '.join('"{0}"'.format((j.get('name') or '')[:44]) for j in co) or 'none'))

out = src
n = 0


def rep(a, b):
    """Replace an anchor that occurs once (asserted on the original and on the evolving text)."""
    global out, n
    assert src.count(a) == 1, ('anchor count in the source', src.count(a), a[:80])
    assert out.count(a) == 1, ('anchor count in the evolving text', out.count(a), a[:80])
    out = out.replace(a, b)
    n += 1


def between(a, b, new):
    """Replace the text from a start marker (inclusive) to an end marker (exclusive); both must occur once, a before b."""
    global out, n
    assert src.count(a) == 1 and src.count(b) == 1, ('marker count in the source', src.count(a), src.count(b), a[:60], b[:60])
    assert out.count(a) == 1 and out.count(b) == 1, ('marker count in the evolving text', out.count(a), out.count(b), a[:60], b[:60])
    i, j = out.index(a), out.index(b)
    assert i < j, 'the start marker must precede the end marker'
    out = out[:i] + new + out[j:]
    n += 1


# [1] the summary paragraph
between('Pass of the Skippy Inkling 2 Mini (Q4) fleet hill climb (fleet-watch-42;', '\n\nOPERATOR WORD OF 2026-12-13T21:45Z',
        'Pass of the Skippy Inkling 2 Mini (Q4) fleet hill climb (fleet-watch-43; ONE lab job of this campaign in flight at the {lv} read: round c6 '
        '- `{c6}`, name `skippy-inkling2-m3uns-c6-m3ultra-1f27d40bb9c0`, bundle `1f27d40bb9c0`, rev `c1d8ffcd`, candidate tree `4c065d3a63d6`, '
        'submitted ONCE 2026-12-13T23:21:02Z - {fact}. NEVER submit this round again: a re-run is `jy rerun {c6}`, at most ONE, and only for an INVALID '
        'job whose cause is understood. c6 IS THE DISPATCH CLASS: ONE patch `dspark-c6-dispatch.patch` behind ONE switch `GGML_METAL_C6_DISPATCH` '
        'enables three dormant Metal fusions; MEASURED on the gate host (an M5 Max; counts, never tokens/s) 4197 -> 3577 dispatches per decode compute '
        '(620 fewer = 14.8 pct), ids `280359ac9279c7e0` in every mode; the prediction of about +7 to +17 pct is INFERRED - the job decides. ONE '
        'candidate binary, two variants: `kept` (the kept tree\'s dispatches) and `c6` (the switch on); per repetition `old-d7` | `new-kept-d7` | '
        '`new-kept-d0` | `new-c6-d7` | `new-c6-d0` | `old-d0`, six repetitions = 36 timed records. DECISION: `new-c6-d0` against `new-kept-d0`, '
        'paired per repetition, +1.0 pct bar; `old-d0` is the round-zero drift reference, the d7 runs are reported only. PROOF RULE: exactly ONE '
        '`C6PROOF` line (step_c6_elided > 0) in each `new-c6-d0` run and NONE in every other run; a run without its dump line is INVALID, never a slow '
        'arm. Its reading tool `tools/m3uns_dispatch.py 6` is written and self-tested. Earlier rounds: c5b MEASURED - no candidate (the FA vec decode '
        'family closed); c5 INVALID as registered; c4, c3 and c2 measured profiles; c1 KEPT +10.189 pct. The standing number is 40.432 tok/s at depth 0 '
        '(round zero 36.696) and the target is +50 pct = 55.044 tok/s. RECOVERY-STATE.md item 10 is authoritative on everything (section 5 holds the '
        'IN FLIGHT paragraph); the kept set is on the climb branch `inkling2-m3uns-climb` at 4f6d1159 and PR #404\'s description carries it. Round 36 '
        '(M1U-NS) STOPPED, the M1 Ultra NOT MEASURABLE under the rule as written (flag 10); Round 35 CLOSED (flag 7); the operator\'s M6 question is '
        'OPEN (the M6 b only, depth-0 standing 30.803 tok/s; the target needs their word) - nothing registered, nothing submitted.'.format(
            lv=lv_time, c6=C6, fact=fact))

# [2] the operator's restated word
rep('and for the flags already listed; everything else is decided and reported, not asked.',
    'and for the flags already listed; everything else is decided and reported, not asked. RESTATED BY THE OPERATOR 2026-12-13T23:48Z: "The way '
    'I want you to work is to continue the hillclimbing. when you schedule a jy job, you monitor with a heartbeat. when the job returns, you '
    'analyse and continue climbing." - the same loop: submit, watch with the heartbeat, read and decide when the job returns, record, register the '
    'next round. Decide, act, report.')

# [3] step (2): nothing is left to build for c6
between('(2) NO job of this campaign in flight -> do the NEXT step of item 10', '\n(3) If a c6 job HAS ended',
        '(2) NO job of this campaign in flight -> never submit the same round twice: c6\'s build (the patch, the local gate, the maker and its bundle, '
        'the spec, EXPECT row 6, ONE submit, the reading tool) is DONE. If the c6 job HAS ended, its close-out is (3) and the next round is (4); a next '
        'round is built exactly as c6 was - ONE hypothesis with its bound in Part A BEFORE its spec, the local gate (its tokens/s never count), the '
        'maker, the EXPECT row, ONE submit, its reading tool self-tested before the read. If the c6 job IS in flight: status only, pass note, reply '
        'briefly.')

# [4] step (3): the record count registered for this round
rep('in every arm, 24 timed records, 3 repetitions per run,',
    'in every arm, 36 timed records = 6 arms x 6 repetitions (as registered for this round), 3 repetitions per run,')

# [5] the heartbeat step
rep('Its successor is fleet-watch-43 (a NEW name;',
    'THIS schedule is fleet-watch-43 (created at the {ord} run of its predecessor fleet-watch-42 `4b48c602`, which is deleted once this one is '
    'verified; the state file is authoritative); its successor is fleet-watch-44 (a NEW name;'.format(
        ord='%dth' % nruns))

# checks
assert '\t' not in out and '\\' not in out and out.endswith('\n')
for gone in ('being BUILT', 'do the NEXT step of item 10', '24 timed records', 'NO lab job of this campaign in flight at 2026-12-13T21:45Z'):
    assert gone not in out, ('a stale text survived', gone)
assert out.count('fleet-watch-42') == 1 and out.count('fleet-watch-43') == 2, (out.count('fleet-watch-42'), out.count('fleet-watch-43'))
assert out.count('fleet-watch-44') == 1 and out.count('4b48c602') == 1 and out.count(C6) == 2
print('replacements', n, '| chars', len(src), '->', len(out), '| lines', src.count('\n'), '->', out.count('\n'),
      '| sha256', hashlib.sha256(out.encode()).hexdigest())
print('c6', mine['status'], '| priority', prio, '| queue minutes', q, '| view', lv_time, len(js), 'active | 42 runs', nruns, 'of', sch.get('maxRuns'))
print('schedule name for the CLI: fleet-watch-43 (Round 34 c6 IN FLIGHT - {0} {1}; standing 40.432; +50 pct = 55.044 tok/s at depth 0; kept while '
      'the climb is active on the operator\'s word)'.format(C6, mine['status'].upper()))
if write:
    fd = os.open(OUT, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write(out)
    print('WRITTEN', OUT, 'at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
else:
    p = '/tmp/hb43.preview.txt'
    open(p, 'w', encoding='utf-8').write(out)
    os.chmod(p, 0o600)
    print('dry run - nothing durable written; preview', p)
