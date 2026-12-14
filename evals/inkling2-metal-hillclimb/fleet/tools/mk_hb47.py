#!/usr/bin/python3
"""mk_hb47.py - build the fleet-watch-47 prompt from the VERIFIED fleet-watch-46 file (asserted replacements only).

Round c7 is still SUBMITTED ONCE and IN FLIGHT (queued or running), so only TWO lines change against the 46 file:
line 0  - the summary's head (schedule name, the lab read time and the c7 job's status, read from the COMPLETE lab view);
line 13 - step (5)'s schedule sentence (fleet-watch-47 / d340fb41 / 48).
Every other line is asserted unchanged; every identifier is read from the 46 file, the submit record and the maker manifest -
nothing is typed. If the c7 job has ENDED the maker REFUSES: its summary must then be rebuilt from the c7 result file after
the close-out (the pattern is tools/mk_hb46.py).

usage: mk_hb47.py <labview.json> [--preview] [--write]
<labview.json>  the COMPLETE active lab view (`jy jobs --status running,queued --limit 100`): the c7 job must be in it (queued or running).
--preview       exercises every replacement and writes /tmp/hb47.preview.txt (nothing durable).
--write         creates recovery-src/heartbeat-fleet-watch-47-prompt.txt ONCE (O_EXCL, mode 600); requires the 46 schedule to be
                ACTIVE with 8 runs or more (at 8 of its 14 runs at the latest by the tenth).
The state file stays authoritative.
"""
import hashlib
import json
import os
import re
import sys
import time

D = '/Users/jdumay/skippy-fleet-hillclimb'
SRC = D + '/recovery-src/heartbeat-fleet-watch-46-prompt.txt'
OUT = D + '/recovery-src/heartbeat-fleet-watch-47-prompt.txt'
SCH = os.path.expanduser('~/.paseo/schedules/d340fb41.json')
RES = D + '/record/results/m3uns-c6-m3ultra-1f27d40bb9c0.json'
SUB = D + '/recovery-src/m3uns-c7-m3ultra-submit.json'
MAN = D + '/recovery-src/m3uns-c7-m3ultra-manifest.json'
args = sys.argv[1:]
pos = [a for a in args if not a.startswith('--')]
assert len(pos) == 1, __doc__
write, preview = '--write' in args, '--preview' in args
assert not (write and preview), '--preview and --write exclude each other'

src = open(SRC, encoding='utf-8').read()
assert hashlib.sha256(src.encode()).hexdigest() == '11d8c9e53821867344dfa06d3c5c466688b1d388dd5a288fef0421a4cf49a675', 'the 46 file as verified'
assert src.endswith('\n') and '\t' not in src and '\\' not in src
sch = json.load(open(SCH))
assert (sch.get('prompt') or '') == src[:-1], 'the stored prompt differs from the 46 file'
nruns = len(sch.get('runs') or [])
if not preview:
    assert sch.get('status') == 'active' and nruns >= 8, ('the 46 schedule is not active with 8 runs or more', sch.get('status'), nruns)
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
assert jstat in ('queued', 'running'), ('the c7 job is no longer in flight: rebuild the summary from its result file after the close-out', jstat)
lv_time = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(os.stat(pos[0]).st_mtime))

man = json.load(open(MAN))
r = json.load(open(RES))
assert r['decision'] == 'KEPT' and r['valid'] is True and r['job'] == 'job_bqqv0nm5gjvdptf'
g, m = r['gain_d0'], r['means']

L = src.split('\n')
assert len(L) == 19 and L[18] == '', len(L)

# line 0: only the head changes - it is parsed from the 46 file, cross-checked against the files, and rebuilt with the new read time
HEAD = ('Pass of the Skippy Inkling 2 Mini (Q4) fleet hill climb (fleet-watch-46; ONE job of this campaign IN FLIGHT at the %s read: round c7 - '
        '`%s`, name `%s`, bundle `%s`, rev `%s`, candidate tree `%s`, submitted ONCE %s - %s at this read; its close-out is NOT done).')
mm = re.match(r'^Pass of the Skippy Inkling 2 Mini \(Q4\) fleet hill climb \(fleet-watch-46; ONE job of this campaign IN FLIGHT at the '
              r'(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ) read: round c7 - `([^`]+)`, name `([^`]+)`, bundle `([0-9a-f]+)`, rev `([0-9a-f]+)`, '
              r'candidate tree `([0-9a-f]+)`, submitted ONCE (\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ) - (QUEUED|RUNNING) at this read; its close-out is '
              r'NOT done\)\.(.*)$', L[0])
assert mm and mm.group(0) == L[0], 'line 0 does not start with the expected summary head'
OLD = mm.groups()
head_old = HEAD % OLD[:8]
assert head_old == L[0][:len(head_old)] and L[0][len(head_old):] == OLD[8], 'the parsed head does not rebuild line 0'
assert (OLD[1], OLD[6]) == (JID, sub['note_utc']) and OLD[3] == man['bundle'] == '5e0f86e6a4a8'
assert OLD[2] == 'skippy-inkling2-m3uns-c7-m3ultra-' + man['bundle'] and OLD[2] == mine[0].get('name'), OLD[2]
assert (OLD[4], OLD[5]) == (man['rev'][:8], man['candidate_tree'][:12]), (OLD[4], OLD[5])
NEW = (lv_time,) + OLD[1:7] + (jstat.upper(),)
head = HEAD % NEW
assert head.count('hill climb (fleet-watch-46;') == 1
head = head.replace('hill climb (fleet-watch-46;', 'hill climb (fleet-watch-47;', 1)
L[0] = head + OLD[8]
assert L[0].count('hill climb (fleet-watch-47; ONE job of this campaign IN FLIGHT at the ' + lv_time + ' read') == 1
assert L[0].endswith(OLD[8]) and len(L[0]) == len(mm.group(0)) + len(jstat.upper()) - len(OLD[7]), 'only the head may change'

# the lines that stay as they are while c7 is in flight (asserted, not assumed)
a = 'Round zero 36.696, standing 42.253 (the kept set plus the c6 patch with `GGML_METAL_C6_DISPATCH` set), target 55.044 (+50 %).'
assert L[6].count(a) == 1, 'the standing sentence of the climb paragraph'
assert L[10].startswith('(2) Read the state file\'s section 5 first. ONE job of this campaign is IN FLIGHT: round c7, `job_tg9yhm7n38v4nr2`'), 'step (2)'
assert L[11].count('`tools/m3uns_dispatch.py 7 --write` for c7') == 1 and L[11].count('on top of `bf87613f` after the verdict') == 1, 'step (3)'
assert L[12].startswith('(4) Then the NEXT round (c8): only after c7\'s close-out'), 'step (4)'

# line 13: step (5)'s schedule sentence
a = ('THIS schedule is fleet-watch-46 (created at the 8th run of its predecessor fleet-watch-45 `4af90e00`, which is deleted once this one is '
     'verified; the state file is authoritative); its successor is fleet-watch-47 (a NEW name;')
assert L[13].count(a) == 1, 'step (5) sentence'
L[13] = L[13].replace(a, 'THIS schedule is fleet-watch-47 (created at the 8th run of its predecessor fleet-watch-46 `d340fb41`, which is '
                         'deleted once this one is verified; the state file is authoritative); its successor is fleet-watch-48 (a NEW name;')
assert L[13].count('THIS schedule is fleet-watch-47 (created at the 8th run of its predecessor fleet-watch-46 `d340fb41`') == 1
assert L[13].count('its successor is fleet-watch-48 (a NEW name;') == 1
assert '4af90e00' not in L[13] and 'fleet-watch-45' not in L[13]

out = '\n'.join(L)
assert out.endswith('\n') and '\t' not in out and '\\' not in out
assert out.count(JID) == 3 and out.count('fleet-watch-46') == 1 and out.count('fleet-watch-47') == 2 and out.count('fleet-watch-48') == 1, (
    out.count(JID), out.count('fleet-watch-46'), out.count('fleet-watch-47'), out.count('fleet-watch-48'))
assert out.count('d340fb41') == 1 and '4af90e00' not in out
changed = [i for i, (x, y) in enumerate(zip(src.split('\n'), L)) if x != y]
assert changed == [0, 13], changed
print('lines changed', changed, '| chars', len(src), '->', len(out), '| lines', len(L), '| read', lv_time, '| c7', jstat)
print('schedule name for the CLI: fleet-watch-47 (Round 34 c7 IN FLIGHT %s; c6 KEPT +%.3f pct at depth 0; standing %.3f; +50 pct = 55.044 '
      'tok/s at depth 0; kept while the climb is active on the operator\'s word)' % (JID, g['mean_pct'], m['c6_d0']))
if preview:
    open('/tmp/hb47.preview.txt', 'w', encoding='utf-8').write(out)
    os.chmod('/tmp/hb47.preview.txt', 0o600)
    print('preview written to /tmp/hb47.preview.txt')
if write:
    fd = os.open(OUT, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.write(fd, out.encode())
    os.close(fd)
    assert open(OUT, encoding='utf-8').read() == out
    print('written', OUT, 'sha256', hashlib.sha256(out.encode()).hexdigest())
