#!/usr/bin/python3
"""edit_state_hb48.py [--write] - the heartbeat succession 47 -> 48 in RECOVERY-STATE.md (a dedicated editor: the facts of THIS
succession differ from the clean case tools/edit_state_hb.py was written for - the successor has one burned run and the predecessor
was deleted at 7 runs, between two known clock reads).

Edits (each by string replace on the CURRENT text, asserted to match exactly once):
  item 8      : the new entry at its head; the predecessor's entry kept verbatim below it (it is DELETED - stated above it)
  item 10     : the heartbeat bullet names the new schedule
  section 5   : the jobs line's HEARTBEAT sentence names the new schedule
  REMAINING   : STILL TO DO (i) becomes DONE; the 'state written' time is the real write time
Proof: no untouched line is removed or duplicated (collections.Counter of lines).
"""
import collections
import json
import os
import re
import sys
import time

S = '/Users/jdumay/skippy-fleet-hillclimb/RECOVERY-STATE.md'
D = '/Users/jdumay/skippy-fleet-hillclimb'
SCHD = os.path.expanduser('~/.paseo/schedules')


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def build(text, T, partb, lno):
    hm = T[11:16] + 'Z'
    rec = json.load(open(D + '/recovery-src/hb47-deleted.json'))
    old = json.load(open(D + '/recovery-src/hb47-schedule-copy.json'))
    new48 = json.load(open(SCHD + '/01c4425d.json'))
    fails = sorted(r['scheduledFor'][11:16] + 'Z' for r in (old.get('runs') or []) if (r.get('status') or '') == 'failed')
    assert fails == ['11:00Z', '11:30Z', '12:30Z'] and len(old.get('runs') or []) == 7 and old.get('maxRuns') == 14
    assert new48.get('status') == 'active' and len(new48.get('runs') or []) == 1 and not os.path.exists(SCHD + '/1c776122.json')
    assert new48['createdAt'][:19] + 'Z' == '2026-12-14T12:53:58Z' and new48['expiresAt'][:19] + 'Z' == '2026-12-14T18:53:58Z'
    assert new48['nextRunAt'][11:16] + 'Z' == '13:15Z' and rec['successor_verified_utc'] == '2026-12-14T13:03:06Z'
    NEW = {}
    # ---- item 8
    h8 = '8. Heartbeat: `1c776122` fleet-watch-47 ACTIVE (created 2026-12-14T10:45:54Z through the paseo CLI,'
    NEW['8'] = (
        '8. Heartbeat: `01c4425d` fleet-watch-48 ACTIVE (created 2026-12-14T12:53:58Z through the paseo CLI, the prompt READ from the file\n'
        '   recovery-src/heartbeat-fleet-watch-48-prompt.txt, nothing typed; verified 2026-12-14T13:03:06Z - every stored key as expected (the stored\n'
        '   prompt is the file minus its trailing newline), the two TIMING expectations GIVEN EXPLICITLY to tools/verify_hb.py\n'
        '   (--successor-runs 1 --predecessor-min-runs 7; the strict defaults printed DIFFERENT on those two timing guards only:\n'
        '   recovery-src/hb48-verify.txt and recovery-src/hb48-verify-strict.txt); cron */15 UTC; maxRuns 14; runs 1 at this write (its 13:00Z\n'
        '   fire FAILED - the agent was mid-pass - a burned run); first real fire 13:15Z; expiring 2026-12-14T18:53:58Z = 6.000 h after\n'
        '   creation; target agent 7e5e6443-9613-475f-9c82-2a5b40706a9f). It is the SUCCESSOR of `1c776122` fleet-watch-47, created at the\n'
        "   predecessor's 7th run of 14 by the 12:45Z pass (the state file allowed the succession at the next pass; its prompt was STALE - it\n"
        '   named the cancelled job_tg9yhm7n38v4nr2 as the job in flight): NO job of this campaign is in flight (c7 REVERTED on the M3 Ultra\n'
        '   at 12:14Z and round 37 REVERTED on the M6 b at 12:50Z; the M3 Ultra standing 42.253 of the 55.044 target; the M6 b baseline 31.106,\n'
        '   standing 33.510; M6 jobs target BOTH M6 nodes - operator word 12:26Z; the next rounds are c8 on the M3 Ultra and the next M6\n'
        "   round). It is KEPT while the climb is active on the operator's words of 2026-12-13T21:45Z and 23:48Z (the loop: submit, watch with\n"
        "   the heartbeat, analyse on return, continue climbing) and is deleted only at the climb's stop condition or on \"stop\" - the real\n"
        '   deletion time is then recorded here. Its successor is named fleet-watch-49 (a NEW prompt file in recovery-src/ first, summary up to\n'
        '   date, modelled on tools/mk_hb47.py; created at 8 of its 14 runs at the latest by the tenth - RUNS counted in\n'
        '   ~/.paseo/schedules/01c4425d.json, a failed fire counts; tools/verify_hb.py takes the timing expectations as explicit flags when\n'
        '   the clean case is impossible; delete the predecessor ONCE its successor is verified, as the last step of a pass, with\n'
        '   tools/hb_delete.py). Prompt: 12009 chars, sha256 a7b18275723b594a... (the stored prompt 12008 chars, sha256 99320418a08df723...).\n'
        '   Records: Part B %s (the entry "Heartbeat succession: fleet-watch-48 ..."), ledger %s (HEARTBEAT_CREATED 12:56:27Z).\n'
        '   THE PREDECESSOR `1c776122` fleet-watch-47 was DELETED between 2026-12-14T13:03:06Z (the verification) and 2026-12-14T13:03:26Z (the\n'
        '   first clock read after the call) with paseo heartbeat delete 1c776122 (the CLI replied with a table: ID STATUS / 1c776122 deleted);\n'
        '   ~/.paseo/schedules/1c776122.json was confirmed GONE at %s and again at this write - in the 12:45Z pass, after the verification\n'
        '   and the creation records, with 7 of its 14 runs used (3 of them failed fires of a busy agent: %s). NOT held for an 8th run: the\n'
        "   predecessor's own 12:45Z run was still active at its 13:00Z fire, which was never registered, and two schedules at one cadence\n"
        "   burn a run each on a busy agent every 15 minutes (the successor's own 13:00Z fire failed that way) - a decision of this pass under\n"
        "   the operator's word of 21:45Z, reported. TOOL DEFECT, FIXED: tools/hb_delete.py aborted on its reply assertion (it expected the\n"
        '   bare word "deleted") BEFORE writing its record, so the exact second is not persisted; recovery-src/hb47-deleted.json was REBUILT\n'
        "   %s by tools/hb_delete_record_47.py from the schedule copy recovery-src/hb47-schedule-copy.json, the directory listing and that\n"
        "   run's assertion message (the rebuild deleted nothing); tools/hb_delete.py now accepts the table reply and writes its record\n"
        '   before it asserts.\n'
        '   ENTRY OF THE PREDECESSOR, kept verbatim: `1c776122` fleet-watch-47 (created 2026-12-14T10:45:54Z through the paseo CLI,'
    ) % (partb, lno, rec['gone_utc'], ', '.join(fails), '2026-12-14T13:05:23Z')
    OLD = {'8': h8}
    # ---- item 10
    m10 = list(re.finditer(r'`([0-9a-f]{8})` fleet-watch-(\d+) \(since (\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ); its predecessor `([0-9a-f]{8})` fleet-watch-(\d+) '
                           r'is deleted in the same pass\), active\n      and KEPT while the climb is active \(item 8\);', text))
    assert len(m10) == 1 and m10[0].groups()[:2] == ('1c776122', '47'), [m.groups() for m in m10]
    OLD['10'] = m10[0].group(0)
    NEW['10'] = ('`01c4425d` fleet-watch-48 (since 2026-12-14T12:53:58Z; its predecessor `1c776122` fleet-watch-47 is deleted in the same pass), active\n'
                 '      and KEPT while the climb is active (item 8);')
    # ---- section 5's jobs line (its HEARTBEAT sentence)
    A5 = 'HEARTBEAT `1c776122` fleet-watch-47 ACTIVE (created 2026-12-14T10:45:54Z,'
    B5 = 'its successor is named fleet-watch-48 (item 8 holds the\nentry and the words).'
    assert text.count(A5) == 1 and text.count(B5) == 1
    OLD['5'] = text[text.index(A5):text.index(B5) + len(B5)]
    NEW['5'] = ('HEARTBEAT `01c4425d` fleet-watch-48 ACTIVE (created 2026-12-14T12:53:58Z, verified 13:03:06Z, cron */15 UTC, maxRuns 14, runs 1 at the %s\n'
                'write - its 13:00Z fire failed on a busy agent; first real fire 13:15Z, expiring 2026-12-14T18:53:58Z; the SUCCESSOR of `1c776122` fleet-watch-47,\n'
                'created at its 7th run of 14, which is DELETED at 13:03Z; created on the operator\'s words "can you setup the hillclimb again, stop asking me."\n'
                '(21:45Z) and "when you schedule a jy job, you monitor with a heartbeat. when the job returns, you analyse and continue climbing." (23:48Z) and\n'
                'KEPT while the climb is active - NO job of this campaign is in flight since 12:44Z (see the paragraphs above), which supersedes the\n'
                'in-flight-only rule for this climb; its successor is named fleet-watch-49 (item 8 holds the entry and the words).') % hm
    # ---- REMAINING
    mr = re.search(r'^REMAINING = NO JOB OF THIS CAMPAIGN IS IN FLIGHT \(state written ([^)]*)\)\.', text, re.M)
    assert mr and text.count('\nREMAINING = ') + text.startswith('REMAINING = ') == 1
    OLD['rh'] = mr.group(0)
    NEW['rh'] = 'REMAINING = NO JOB OF THIS CAMPAIGN IS IN FLIGHT (state written %s).' % hm
    m = re.search(r'STILL TO DO: \(i\) the heartbeat succession 47 -> 48 NOW .*?\(ii\) round c8 on the M3 Ultra', text, re.S)
    assert m and text.count('STILL TO DO: (i) ') == 1
    OLD['ri'] = m.group(0)
    NEW['ri'] = ('STILL TO DO: (i) DONE %s - the heartbeat succession 47 to 48 is COMPLETE: fleet-watch-48 01c4425d created 12:53:58Z, verified 13:03:06Z '
                 '(tools/verify_hb.py printed VERIFIED with the timing expectations given explicitly: successor runs 1, predecessor runs at least 7), '
                 'Part B 13:06:46Z, ledger 241, state items 5, 8 and 10 written %s; the predecessor fleet-watch-47 1c776122 is DELETED between '
                 '13:03:06Z and 13:03:26Z with 7 of its 14 runs used (the exact second is not persisted: tools/hb_delete.py aborted on its reply '
                 'assertion before writing its record; recovery-src/hb47-deleted.json was rebuilt 13:05:23Z; the tool is fixed); the 13:15Z fire is '
                 'the first real pass of fleet-watch-48 and NO successor is created before 8 of its 14 runs are used (ii) round c8 on the M3 Ultra') % (hm, hm)
    for k in ('8', '10', '5', 'rh', 'ri'):
        assert text.count(OLD[k]) == 1, (k, text.count(OLD[k]))
    new = text
    for k in ('8', '10', '5', 'rh', 'ri'):
        new = new.replace(OLD[k], '\x00%s\x00' % k, 1)
    for k in ('8', '10', '5', 'rh', 'ri'):
        new = new.replace('\x00%s\x00' % k, NEW[k], 1)
    assert '\x00' not in new
    rem = [l for l in new.split('\n') if l.startswith('REMAINING = ')]
    assert len(rem) == 1 and '`' not in rem[0] and '%' not in rem[0]
    # proof: only the touched old lines are gone; every added line belongs to a new text
    co, cn = collections.Counter(text.split('\n')), collections.Counter(new.split('\n'))
    gone, added = co - cn, cn - co
    newlines = set('\n'.join(NEW[k] for k in NEW).split('\n'))
    # a line edited INSIDE itself (the REMAINING line, the jobs line) keeps its unchanged prefix or suffix: pair it by that
    paired = lambda l, others: any(len(os.path.commonprefix([l, o])) >= 20 or len(os.path.commonprefix([l[::-1], o[::-1]])) >= 20 for o in others)   # noqa: E731
    oldlines = set('\n'.join(OLD[k] for k in OLD).split('\n'))
    untouched = [l for l in gone if l not in oldlines and not paired(l, [a for a in added])]
    stray = [l for l in added if l not in newlines and not paired(l, [g for g in gone])]
    assert not untouched and not stray, ([l[:80] for l in untouched[:3]], [l[:80] for l in stray[:3]])
    return new, gone, added, NEW, OLD


def main():
    text = open(S, encoding='utf-8').read()
    fl = open(D + '/record/FLEET.md', encoding='utf-8').read()
    H = '#### Heartbeat succession: fleet-watch-48 `01c4425d` replaces fleet-watch-47 `1c776122` (written '
    assert fl.count(H) == 1
    PARTB = fl[fl.index(H) + len(H):].split(')')[0]
    led = [json.loads(l) for l in open(D + '/record/ledger-fleet.jsonl') if l.strip()]
    idx = [i + 1 for i, l in enumerate(led) if l['id'] == 'fleet-watch' and l['device'] == '01c4425d' and l['status'] == 'HEARTBEAT_CREATED']
    assert len(idx) == 1 and idx[0] == len(led), (idx, len(led))
    for attempt in range(6):
        T = now()
        new, gone, added, NEW, OLD = build(text, T, PARTB, str(idx[0]))
        if '--write' not in sys.argv:
            break
        open('/tmp/RECOVERY-STATE.md.bak-hb48-%d' % int(time.time()), 'w', encoding='utf-8').write(text)   # scratch only
        open(S, 'w', encoding='utf-8').write(new)
        assert open(S, encoding='utf-8').read() == new, 'read-back'
        mt = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(os.stat(S).st_mtime))
        if mt == T:
            break
    print('lines %d -> %d | old lines replaced %d | new lines %d | Part B %s | ledger %d' % (
        text.count('\n'), new.count('\n'), sum(gone.values()), sum(added.values()), PARTB, idx[0]))
    print('item 8 head:', NEW['8'][:150].replace('\n', ' '))
    print('item 10:', NEW['10'][:110].replace('\n', ' '))
    print('jobs line:', NEW['5'][:200].replace('\n', ' '))
    print('REMAINING head:', NEW['rh'])
    print('REMAINING (i):', NEW['ri'][:400])
    if '--write' in sys.argv:
        assert mt == T, ('the state time must equal the real write time', T, mt)
        print('backup /tmp/RECOVERY-STATE.md.bak-hb48-%d' % int(time.time()))
        print('written at', T)
    else:
        print('DRY RUN - pass --write to apply (times shown are the dry run\'s)')


if __name__ == '__main__':
    main()
