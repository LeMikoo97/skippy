#!/usr/bin/python3
"""Round c8 groundwork, pass of 14:00Z: site B dropped by an assert, site A split in two.

Anchored string replacements on the CURRENT text of RECOVERY-STATE.md:
  1. REMAINING (ii): a FINDINGS text inserted before 'NEXT STEPS NOW: (1) fix the reducer self-test;'
     and a new next-step list; the older list is kept after 'THE OLDER LIST FOLLOWS:'.
  2. Section 5: a new paragraph inserted before the 13:56Z paragraph.
Proof: collections.Counter over the lines before and after - only the two anchored lines change
(the section 5 paragraph is inserted into the same line as its successor, the file stays one line
longer... no: both are in-line edits, so the line count does not change).
Usage: edit_state_c8b.py [--write]
"""
import sys, collections, shutil, subprocess, time

P = '/Users/jdumay/skippy-fleet-hillclimb/RECOVERY-STATE.md'
W = '--write' in sys.argv
NOW = subprocess.run(['date', '-u', '+%Y-%m-%dT%H:%M:%SZ'], capture_output=True, text=True).stdout.strip()
HM = NOW[11:16] + 'Z'

A1 = 'NEXT STEPS NOW: (1) fix the reducer self-test;'
assert A1.count('%') == 0 and '`' not in A1
F = (
    'FINDINGS 14:09Z (a correction and a cut; source read on the kept tree, counts MEASURED in the census log): '
    '(1) CORRECTION - the 64 transposed 4K copies ARE one of the builder five explicit conts: line 412 of the dynamic '
    'lag-tap loop, window = cont(transpose(view_3d(x, n_seq_tokens, n_channels, n_seqs, x->nb[1], x->nb[2], lag offset))), '
    '16 layers x 4 lags = 64 per step (the census log holds 384 nodes named node_NNN (view) (transposed) (cont) with '
    'src nb 16,4,16384,16384 over 6 computes); the note of 13:56Z saying the creator was not among the five was WRONG. '
    '(2) SITE B IS DROPPED from the layout class: no view can replace that copy, because the kept tree Metal MUL asserts '
    'ggml_is_contiguous_rows on BOTH sources (ggml-metal-ops.cpp lines 4978-4979) and the lag slice of the conv input '
    'has a channel stride of 4 floats, so it has no contiguous row; the only layout alternative makes the conv input '
    'channel-major, which moves the copy onto the ssm_conv input (64 copies of 4 KB become 16 of 16 KB per step: '
    '+0.30 pct INFERRED conservative, below the bar alone; the ssm_conv kernel stride handling NOT read). '
    '(3) SITE A IS SPLIT: A1 = the 79 no-op copies (the view is already contiguous at n_queries 1): skip the cont when '
    'ggml_is_contiguous(view) is true - the builder own idiom at its line 360 (one token needs no copy of the queries); '
    'no kernel changes and the readers get the same bytes; +0.42 pct INFERRED conservative. A2 = the 120 strided copies '
    '(n_queries 2 to 4) by the swapped mix matmul; +0.63 pct INFERRED conservative; the RISK is now specific: both '
    'matmuls have f32 sources (scores comes from a matmul) and the kept tree Metal mul_mat has three entries - FWHT '
    '(ggml-metal-common.cpp line 28), MMA (line 145: needs src1 rows inside the mma row range) and the general path; '
    'the current shape is M 1 to 4 by N 2304, the swapped shape is M 2304 by N 1 to 4; WHICH path each takes is NOT '
    'read and the cost is NOT measured (the c7 lesson applies). '
    '(4) THE CANDIDATE IS NOW A1 plus A2 = 199 copies per step = +1.04 pct INFERRED conservative (+1.60 pct at 1.90 us), '
    'AT the bar with no margin, with TWO proof counts (no-op copies elided per run, strided copies elided per run). '
    'NEXT STEPS NOW (this list replaces the one of 13:55Z, which follows as THE OLDER LIST; its steps 2 and 3 are DONE): '
    '(1) Part A BEFORE the spec: hypothesis A1 plus A2, the bound, the two proof definitions, the kernel-path risk, '
    'the rule as written; (2) the patch behind ONE switch (one environment variable read in the builder; its name is '
    'chosen in the build pass), the two proof lines, the gate on the gate host (counts only; ids line 280359ac9279c7e0 '
    'in every arm); (3) the reader with its selftest, the EXPECT row, ONE submit on macstudio-4f19n3, the job id, the '
    'reading tool and the rules written into this file at once; the reducer self-test (4 failing checks) is fixed in '
    'the build pass - its real-log counts are cross-checked against the listing. THE OLDER LIST FOLLOWS: (1) fix the reducer self-test;'
)
assert F.count('%') == 0 and '`' not in F
NEW1 = F

A2 = '\nROUND c8 CENSUS DONE ON THE GATE HOST, THE DESIGN NAMED - NOTHING REGISTERED (written 2026-12-14T13:56:07ZZ).'
assert A2.count('%') == 0 and '`' not in A2
NEW2 = (
    'ROUND c8 GROUNDWORK - SITE B DROPPED BY AN ASSERT, SITE A SPLIT IN TWO, NOTHING REGISTERED (written %s). '
    'Source read on the kept tree (sync-main/.deps/llama.cpp): the 64 transposed 4K copies per decode step are the '
    'builder line 412 cont of the dynamic lag-tap loop, 16 layers x 4 lags (the 13:56Z note that its creator was not '
    'among the five explicit conts is corrected); the Metal MUL asserts ggml_is_contiguous_rows on both sources '
    '(ggml-metal-ops.cpp lines 4978-4979), so no view can replace that copy: SITE B DROPPED. SITE A = A1 the 79 no-op '
    'copies (a conditional cont, the builder own idiom at its line 360; no kernel change) plus A2 the 120 strided copies '
    '(the swapped mix matmul; its kernel path in the kept tree NOT read, its cost NOT measured: the c7 lesson); bound '
    '199 x 1.23 us = +1.04 pct INFERRED conservative (+1.60 pct at 1.90 us), at the bar with no margin; two proof '
    'counts. Next: Part A, then the patch behind ONE switch, the gate (counts only), the reader, ONE submit. '
    'No spec, no submit, no job in flight. ' % HM
) + '\nROUND c8 CENSUS DONE ON THE GATE HOST, THE DESIGN NAMED - NOTHING REGISTERED (written 2026-12-14T13:56:07Z).'

text = open(P).read()
old = text
for anchor, new in ((A1, NEW1), (A2, NEW2)):
    assert old.count(anchor) == 1, ('anchor count', anchor[:40], old.count(anchor))
    old = old.replace(anchor, ('\n' + new) if anchor is A2 else new)
print('newlines text', text.count('\n'), 'old', old.count('\n'), 'F newlines', F.count('\n'), 'NEW2 newlines', NEW2.count('\n'), 'A2 newlines', A2.count('\n'))
assert old.count('\n') == text.count('\n') + 1, 'line count must grow by one'
assert old.count('13:56:07ZZ') == 0
a = collections.Counter(text.split('\n')); b = collections.Counter(old.split('\n'))
gone = [l for l in a if a[l] > b[l]]; added = [l for l in b if b[l] > a[l]]
assert len(gone) == 2 and len(added) == 3, (len(gone), len(added))
assert all(x.startswith('REMAINING = NO JOB OF THIS CAMPAIGN') for x in gone if 'REMAINING = ' in x)
assert sum(1 for l in old.split('\n') if l.startswith('REMAINING = ')) == 1
print('dry run OK: 2 lines changed, 1 line inserted (and the double Z of the 13:56Z heading fixed), line count', old.count('\n') + 1, 'now', NOW)
if W:
    shutil.copy2(P, '/tmp/RECOVERY-STATE.md.bak-c8b')
    open(P, 'w').write(old)
    t2 = open(P).read()
    assert t2 == old and t2.endswith(text[-40:])
    print('WRITTEN at', NOW, 'lines', t2.count('\n') + 1)
