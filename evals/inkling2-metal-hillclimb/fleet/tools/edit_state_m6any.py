#!/usr/bin/python3
"""edit_state_m6any.py [--write] - record the operator word of 2026-12-14T12:26Z ("Just target whatever m6 is available") in RECOVERY-STATE.md.

Three anchored edits by string replace on the CURRENT text: the operator-words section (before the 2026-12-11 answers),
section 5 (before the Round 37 paragraph) and one sentence of the REMAINING line (no backticks, no percent sign).
"""
import collections
import datetime
import shutil
import sys

S = '/Users/jdumay/skippy-fleet-hillclimb/RECOVERY-STATE.md'
A_OP = 'OPERATOR ANSWERS of 2026-12-11 (read 05:13Z;'
A5 = 'ROUND 37 (M6B-NS) AND TWO JOBS IN FLIGHT (written 2026-12-14T11:35:06Z).'
A_REM = '(iii) ROUND c8 - the next hypothesis, ONE, with its bound from the tables'


def main():
    t = open(S).read()
    now = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    assert t.count(A_OP) == 1 and t.count(A5) == 1 and t.count(A_REM) == 1 and 'Just target whatever m6 is available' not in t
    assert sum(1 for l in t.split('\n') if l.startswith('REMAINING = ')) == 1
    para_op = ('OPERATOR WORD of 2026-12-14T12:26Z (read in the turn after the c7 close-out report): **"Just target whatever m6 is available"** - THE WORD FOR M6 '
               'TARGETING, acted on and not asked again: the campaign\'s M6 specs list BOTH M6 nodes in `target.nodes` (`tools/m6_target.py`: `macmini-2x4jx1`, the M6 b, '
               'and `macmini-gq7vhw`, the M6 a - Mac mini Mac18,5, 24 GB, node_hw M6-24GB), because `target.nodes` is an any-of list in the scheduler source '
               '(`pilot/api/src/core/scheduler.ts` line 157; read in the checkout, INFERRED to be the deployed behaviour): the job is dispatched to whichever M6 node is '
               'free first. The standing rule "the M6 a is not used for measurement" is thereby SUPERSEDED for targeting; what stays: the co-tenant of the M6 a (a resident '
               'colima VM of another workstream) is never touched, a busy node is the reading\'s own V3/V4 business, every job carries its own old-d0 arm (a node\'s numbers '
               'are self-contained; decisions never cross nodes), the numeric M6 target stays the operator\'s, nothing goes to PR #404 without a word. Read at 12:29Z '
               '(MEASURED, read-only): both M6 nodes BUSY - the M6 b with this campaign\'s round 37 job `job_zfy3pf72mpxth77` (running since 11:46:18Z, pinned when it was '
               'submitted at 11:29:08Z - left as registered), the M6 a with a CI job `job_0s88m1ynbm6qfry` (since 11:45:50Z, not touched). NO job submitted with this word: '
               'the next M6 round is registered in Part A only AFTER the round 37 verdict and its spec targets both nodes. Records: Part B, the ledger (id m6bns), section 5, '
               'REMAINING, gbrain (written %s).' % now)
    para5 = ('M6 TARGETING - ANY M6 NODE (operator word 2026-12-14T12:26Z "Just target whatever m6 is available"; written %s). From here an M6 spec lists BOTH M6 nodes in '
             '`target.nodes`: `macmini-2x4jx1` (M6 b) and `macmini-gq7vhw` (M6 a), node_hw M6-24GB - `tools/m6_target.py` prints the list (`tools/m6_target.py <lab view json>` '
             'reads what runs on each; `--selftest` 4 checks). `target.nodes` is an any-of list in the scheduler source (`pilot/api/src/core/scheduler.ts` line 157; INFERRED '
             'to be the deployed behaviour). RULES: (g) the in-flight round 37 job `job_zfy3pf72mpxth77` is NOT changed (pinned to the M6 b when submitted); (h) the next M6 '
             'round is registered in Part A only AFTER the round 37 verdict (its kept arm depends on it), and its spec takes `target_nodes()` from `tools/m6_target.py`; '
             '(i) the M6 a co-tenant is never touched - no job, no VM, no row of another workstream; (j) a node\'s numbers are read from that job\'s own old-d0 arm - never '
             'compared across nodes as a decision.' % now)
    rem_new = ('(iv) M6 TARGETING from the operator word of 12:26Z (Just target whatever m6 is available): the next M6 spec lists BOTH M6 nodes (tools/m6_target.py: '
               'macmini-2x4jx1 the M6 b and macmini-gq7vhw the M6 a, node_hw M6-24GB; target.nodes is an any-of list in the scheduler source, line 157) and is registered in '
               'Part A only AFTER the round 37 verdict; the M6 a co-tenant is never touched; at 12:29Z both M6 nodes were busy (the M6 b with round 37, the M6 a with a CI job); '
               + A_REM)
    assert '`' not in rem_new and '%' not in rem_new
    new = t.replace(A_OP, para_op + '\n\n' + A_OP).replace(A5, para5 + '\n\n' + A5).replace(A_REM, rem_new)
    L, L0 = new.split('\n'), t.split('\n')
    assert len(L) == len(L0) + 4
    added = collections.Counter(L) - collections.Counter(L0)
    gone = collections.Counter(L0) - collections.Counter(L)
    old_rem = [l for l in L0 if l.startswith('REMAINING = ')][0]
    new_rem = [l for l in L if l.startswith('REMAINING = ')][0]
    assert added == collections.Counter({para_op: 1, para5: 1, '': 2, new_rem: 1}) and gone == collections.Counter({old_rem: 1})
    assert sum(1 for l in L if l.startswith('REMAINING = ')) == 1 and new.endswith('\n') == t.endswith('\n')
    i5 = [i for i, l in enumerate(L) if l.startswith(A5)][0]
    assert L[i5 - 2] == para5 and L[i5 - 1] == '' and L[i5 - 4].startswith('ROUND 34 c7 ON THE M3 ULTRA')
    print('dry run: operator word before line %d; section 5 paragraph before the Round 37 paragraph (line %d); REMAINING %d -> %d chars; lines %d -> %d'
          % ([i for i, l in enumerate(L) if l.startswith(A_OP)][0] + 1, i5 + 1, len(old_rem), len(new_rem), len(L0), len(L)))
    if '--write' in sys.argv:
        bak = '/tmp/RECOVERY-STATE.md.bak-m6any-%d' % int(datetime.datetime.now().timestamp())
        shutil.copy2(S, bak)
        open(S, 'w').write(new)
        assert open(S).read() == new
        print('WROTE %s (backup %s) at %s' % (S, bak, datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')))


if __name__ == '__main__':
    main()
