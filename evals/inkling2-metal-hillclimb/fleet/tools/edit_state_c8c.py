#!/usr/bin/python3
"""Round c8: Part A recorded and the patch written (pass of 14:15Z). Two anchored edits on RECOVERY-STATE.md:
  1. REMAINING (ii): a PROGRESS text inserted before 'NEXT STEPS NOW (this list replaces the one of 13:55Z'.
  2. Section 5: a new paragraph inserted on its own line before the 14:12Z paragraph.
Proof: Counter over lines - exactly the REMAINING line changes, one line is inserted. Usage: edit_state_c8c.py [--write]
"""
import sys, collections, shutil, subprocess

P = '/Users/jdumay/skippy-fleet-hillclimb/RECOVERY-STATE.md'
W = '--write' in sys.argv
NOW = subprocess.run(['date', '-u', '+%Y-%m-%dT%H:%M:%SZ'], capture_output=True, text=True).stdout.strip()

A1 = 'NEXT STEPS NOW (this list replaces the one of 13:55Z'
assert '`' not in A1 and '%' not in A1
N1 = (
    'PROGRESS 14:21Z: PART A OF ROUND c8 IS RECORDED (record/FLEET.md, Part A, heading "Round 34, climb round c8 - the layout class", '
    'written 2026-12-14T14:18:11Z by tools/record_part_a.py from recovery-src/part-a-c8.md: the hypothesis A1 plus A2, the bound '
    '199 x 1.23 us = +1.04 pct INFERRED conservative, the kernel-path risk, the proof definition, the rule as written, and the '
    'clause that a result between the two limits is NEUTRAL). THE PATCH IS WRITTEN AND NOT YET BUILT: '
    'recovery-src/climb-c8/dspark-c8-layout.patch (tools/mk_c8_patch.py, the kept tree builder copy under recovery-src/climb-c8/a and b), '
    '7 hunks, 40 lines added, 6 removed, sha256 07a4212f9ddc25d8, a builder-only change of src/models/inkling2.cpp, dry-run applied '
    'to the kept tree with patch -p1: rc 0. The switch is INKLING2_C8_LAYOUT (the builder own naming, as INKLING2_MOE_SOA); OFF the '
    'graph is the old one node for node. mix() takes a fourth argument channel_major (the attention site passes it true when the '
    'switch is set and the query has more than one row; the FFN and output sites pass false); the slice of line 492 is a view of the '
    'channel-major result in that case; a copy is built only where the view is not contiguous. THE PROOF LINE is C8PROOF a1=<n> '
    'a2=<m> n_tokens=1, printed on stderr once per decode graph build at the end of build_output, then the counters restart; expected '
    'a1=79 a2=120 at n_tokens 1. REMAINING OF THE LIST BELOW: step 2 (the gate BUILD on the gate host - find how gate-c7 built its '
    'llama-server from the kept tree and its patches; then the gate run, counts only: the C8PROOF line and the ids line '
    '280359ac9279c7e0 in every arm) and step 3 (the maker tools/make_m3uns_c8.py modelled on tools/make_m3uns_c7.py with the c8 arms '
    'setting INKLING2_C8_LAYOUT, the EXPECT row in tools/submit_m3uns.py BEFORE the submit, the reader tools/m3uns_c8.py with its '
    'selftest modelled on tools/m3uns_c7.py, ONE submit on macstudio-4f19n3, then the job id, the reading tool and the rules written '
    'into this file at once). Step 1 of the list is DONE. '
) + A1

A2 = '\nROUND c8 GROUNDWORK - SITE B DROPPED BY AN ASSERT, SITE A SPLIT IN TWO, NOTHING REGISTERED (written '
assert A2.count('%') == 0
N2 = ('\nROUND c8 - PART A RECORDED, THE PATCH WRITTEN AND NOT BUILT, NOTHING SUBMITTED (written %s). Part A: record/FLEET.md, '
      '"Round 34, climb round c8 - the layout class", written 2026-12-14T14:18:11Z - hypothesis A1 plus A2 (199 copies of the mix '
      'slices per decode step disappear by layout: the no-op copies are not built, the strided slices are served by a channel-major '
      'mix result from the same two matmul operands in the other order), bound +1.04 pct INFERRED conservative (+1.60 pct at 1.90 us), '
      'two proof counts, the kernel-path risk stated (the swapped matmul: M 2304 by N 2 to 4 against M 2 to 4 by N 2304; path not '
      'read, cost not measured), the rule as written, between the limits = NEUTRAL. Patch: recovery-src/climb-c8/dspark-c8-layout.patch '
      '(builder only, ONE switch INKLING2_C8_LAYOUT, proof line C8PROOF a1=<n> a2=<m> n_tokens=1; 7 hunks; dry-run on the kept tree rc 0). '
      'Next: the gate build and the gate run on the gate host (counts only), the maker, the EXPECT row, the reader, ONE submit. '
      'No spec, no submit, no job in flight.\n') + A2[1:]

text = open(P).read(); old = text
for anchor, new in ((A1, N1), (A2, N2)):
    assert old.count(anchor) == 1, ('anchor count', anchor[:40], old.count(anchor))
    old = old.replace(anchor, new)
assert old.count('\n') == text.count('\n') + 1
a = collections.Counter(text.split('\n')); b = collections.Counter(old.split('\n'))
gone = [l for l in a if a[l] > b[l]]; added = [l for l in b if b[l] > a[l]]
assert len(gone) == 1 and gone[0].startswith('REMAINING = NO JOB OF THIS CAMPAIGN') and len(added) == 2, (len(gone), len(added))
assert sum(1 for l in old.split('\n') if l.startswith('REMAINING = ')) == 1
print('dry run OK: REMAINING changed, 1 paragraph inserted, lines', old.count('\n') + 1, 'at', NOW)
if W:
    shutil.copy2(P, '/tmp/RECOVERY-STATE.md.bak-c8c'); open(P, 'w').write(old)
    assert open(P).read() == old; print('WRITTEN at', NOW)
