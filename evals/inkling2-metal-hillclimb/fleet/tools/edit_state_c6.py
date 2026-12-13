#!/usr/bin/python3
"""edit_state_c6.py - register c6 in state item 10 (a bullet above c5b) and correct the 'rank-3 lm_head' shorthand.

Dry run by default; --write applies (backup to /tmp).
"""
import sys
import time

P = 'RECOVERY-STATE.md'
text = open(P, encoding='utf-8').read()

# (1) section 5's NEXT sentence
OLD_S5 = ('NEXT: c6 - the c3 rank-3 bound, the `q6_K` lm_head `MUL_MAT` (0.477 ms per token),\n'
          'which is ALREADY at ~776 GB/s, so c6\'s hypothesis must be about bytes moved or about overlapping that read, not kernel efficiency; it is NOT yet\n'
          'registered, and no spec exists.')
NEW_S5 = ('NEXT: c6 - REGISTERED IN PART A at 2026-12-13T21:18Z (`record/FLEET.md`, the entry immediately above Round 36; source\n'
          '`recovery-src/round34-c6-partA.md`): the DISPATCH CLASS - the per-token command/node count of the `other` class (c2 measured 11.971 ms per\n'
          'compute, 219.22 MB at 18.35 GB/s, 1112 commands and 5652 nodes, encode 6.032 ms, headroom 11.701 ms), NOT the lm_head, whose route is closed\n'
          'by arithmetic (775.6 GB/s = 95.6 pct of the node\'s measured 811.44 GB/s ceiling; the whole row is 1.92 pct of T, and the c3 table ranks it 6th,\n'
          'not 3rd - the shorthand corrected). No patch, no spec, no submit yet.')

# (2) the c5b RESULT paragraph's NEXT sentence
OLD_R = ('NEXT: c6, the c3 rank-3 bound (`q6_K` lm_head `MUL_MAT`, 0.477 ms\n'
         '      per token, already ~776 GB/s) - registered only when its own hypothesis is written in Part A before its spec; nothing is submitted.')
NEW_R = ('NEXT: c6, REGISTERED IN PART A 2026-12-13T21:18Z (source `recovery-src/round34-c6-partA.md`) as the DISPATCH\n'
         '      CLASS - the per-command latency of the `other` class (219.22 MB at 18.35 GB/s against an 811.44 GB/s ceiling = 11.701 ms of headroom,\n'
         '      1112 commands and 5652 nodes per compute) - and NOT the lm_head, whose route is closed by arithmetic (775.6 GB/s = 95.6 pct of the ceiling;\n'
         '      the whole row 1.92 pct of T; c3 rank 6, not rank 3). No patch, no spec, no submit yet.')

# (3) a c6 bullet above the c5b bullet in item 10
OLD_B = ('    - c5b - REGISTERED IN PART A 2026-12-13T19:28Z (record/FLEET.md, the entry immediately above Round 36; source')
NEW_B = ('    - c6 - REGISTERED IN PART A 2026-12-13T21:18Z (record/FLEET.md, the entry immediately above Round 36; source\n'
         '      `recovery-src/round34-c6-partA.md`), before any spec and before any submit: the DISPATCH CLASS. Why not the lm_head: the c3 table\'s\n'
         '      `node_11470` (`MUL_MAT q6_K 201024,1,1,1`, rank **6**, 1 launch per token, 489.89 us, 0.477 ms corrected, 379.945 MB) runs at **775.6\n'
         '      GB/s** against this node\'s measured **811.44 GB/s** streaming ceiling (`fleet-r20-m3ultra.json`, membench pass 1; pass 2 812.36) - 95.6\n'
         '      pct, so perfect kernel work is worth 0.08 pct of T; the state\'s "rank-3 lm_head next" shorthand was wrong on the rank and is corrected\n'
         '      here. Where the time is (c2 class table, MEASURED, T 24.734 / E 29.439 / K 11.656): `other` 11.971 ms (40.7 pct of E, 219.22 MB, 1112\n'
         '      commands, 5652 nodes, encode 6.032 ms, **18.35 GB/s**, floor 0.270, **headroom 11.701**), `matmul` 11.881 (16231.59 MB at an effective\n'
         '      1366.2 GB/s - at or over the ceiling, headroom 0.000), `recurrent` 3.018 (19.29 MB at 6.4 GB/s, headroom 2.994), `attention` 1.793\n'
         '      (138.51 MB at 77.25 GB/s, headroom 1.622), `kv_write` 0.776 (headroom 0.775). Hypothesis (INFERRED): the `other` class is per-command\n'
         '      latency, not bytes - fusing the remaining elementwise chains of the single-token path and collapsing the noop VIEW/RESHAPE/PERMUTE\n'
         '      chains so the encoder never walks them lifts the depth-0 mean by >= +1.0 pct; bound a 10 pct cut of the class = 1.197 ms = +4.8 pct of T,\n'
         '      a 25 pct cut = 2.99 ms = +12.1 pct; the same kind of change the ONE kept round (the fourteen-patch c1 stack with `fusion3d`,\n'
         '      `fusionstats`, `chunking`) produced its +10.189 pct with. Candidate = the c1 tree + this round\'s one patch; arms `old-d7` / `new-c6-d7`\n'
         '      / `new-c6-d0` / `old-d0`, 6 repetitions, the climb\'s decision rule unchanged (KEPT / REVERT / NEUTRAL, ids `280359ac9279c7e0` in every\n'
         '      arm). Caveats written before the result: (i) the class is an aggregate and its c3 per-op rows inside are small noops, so NEUTRAL is a\n'
         '      real possibility and closes this class too; (ii) with E > T the GPU is the limit, so a CPU-only (encode) saving need not show; (iii) the\n'
         '      patch must print its own command/node reduction once per run so an arm that did not fire is visible, and it is proven on the local gate\n'
         '      host first (a gate\'s tokens/s never count); (iv) a NEUTRAL or REVERT closes the per-op AND class-level paths at this bar and the climb\n'
         '      comes to its registered stop condition - the remaining pots are `matmul` at the ceiling and `recurrent`/`attention` at 6.4 / 77 GB/s,\n'
         '      whose only lever is fewer bytes (a model-file precision change), which the registration does not authorize. NO patch, NO spec, NO submit\n'
         '      yet; NEXT = the patch, the local gate, the maker/spec/EXPECT row, ONE submit. Records: trail row 21, ledger 214.\n'
         '    - c5b - REGISTERED IN PART A 2026-12-13T19:28Z (record/FLEET.md, the entry immediately above Round 36; source')

for name, old in (('section-5 NEXT', OLD_S5), ('c5b RESULT NEXT', OLD_R), ('c6 bullet anchor', OLD_B)):
    assert text.count(old) == 1, '%s anchor count %d' % (name, text.count(old))
assert 'climb round c6' not in text, 'c6 already in the state file'

new = text.replace(OLD_S5, NEW_S5, 1).replace(OLD_R, NEW_R, 1).replace(OLD_B, NEW_B, 1)
print('lines', text.count('\n') + 1, '->', new.count('\n') + 1)
if '--write' in sys.argv:
    bak = '/tmp/RECOVERY-STATE.md.bak-c6-%d' % int(time.time())
    open(bak, 'w', encoding='utf-8').write(text)
    open(P, 'w', encoding='utf-8').write(new)
    print('backup', bak)
    print('written at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
else:
    print('DRY RUN - pass --write to apply')
