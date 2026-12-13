#!/usr/bin/python3
"""edit_state_c5bmeasured.py - write the c5b RESULT into the state file (section 5 paragraph + jobs line, item 10).

Dry run by default; --write applies (backup to /tmp).
"""
import sys
import time

P = 'RECOVERY-STATE.md'
text = open(P, encoding='utf-8').read()

# --- section 5: the in-flight paragraph -> the ended-and-decided paragraph
i = text.index('IN FLIGHT (read 2026-12-13T19:30:15Z): climb round c5b')
j = text.index("c5's job stays INVALID AS REGISTERED with its ONE rerun UNSPENT.\n", i) + len(
    "c5's job stays INVALID AS REGISTERED with its ONE rerun UNSPENT.\n")
NEW = """NOTHING IN FLIGHT (read 2026-12-13T20:16:44Z): climb round c5b - the `FLASH_ATTN_EXT` vec-kernel decode-configuration sweep at depth 0 on
`macstudio-4f19n3` - `job_cc3nmk01cea1gjc` (name `skippy-inkling2-m3uns-c5b-m3ultra-8e12995bd9f6`, bundle `8e12995bd9f6` = c5's byte for byte,
rev `c1d8ffcd`, candidate tree `dbabaffccd08`) SUCCEEDED 2026-12-13T20:16:44Z after 46.6 minutes (no queue wait; 36262-byte log) and is
MEASURED - NO CANDIDATE, the FA vec decode-configuration family is CLOSED: V1 ok, V2 ok (the job's own lines carry family=9 dtype=2 dk=dv=128,
13 `KNOBPROOF tag=<run>` lines, the plain arm `src=table cfg=1,4` at decode keys `(1,0)` and `(2,0)`, each knob arm its own `src=knob` cfg at
`(0,0)`, `(1,0)`, `(2,0)`), V3 reported. MEASURED: plain arm 6 runs [40.04, 40.08, 39.98, 40.06, 39.97, 40.32] mean 40.076 tok/s, spread 0.879 pct,
T 24.953 ms (+0.889 pct drift vs c1 24.733); ne1 (1,1) 39.679 = -0.991 pct; ne2 (1,2) 39.465 = -1.525 pct; control ne4 (1,4) 40.234 = +0.395 pct,
inside the +-1.0 pct band and inside the plain arm's own spread; bar +1.0 pct -> neither arm clears it. The settle hit its CAP at 2412 s with a
1-min load of 1.89 (disclosed 20:15Z before the read; V3 as written only requires the settle and load to be REPORTED), and the load at the end of
the timed phase was 1.02 (5- and 15-min: 1.43, 1.69), every thermal clause "No ...". TWO READER FAULTS disclosed BEFORE the write and fixed in
`tools/m3uns_fasweep.py` (it accepted only the `GATE_LINE`/bare proof prefixes while the dump writes `KNOBPROOF tag=<run>`, and it read one pick
per line while the dump puts a run's six keys on one line joined by ` ; `; new self-test case 7 builds the real format; 7 cases pass). Records:
result file `record/results/m3uns-c5b-m3ultra-8e12995bd9f6.json` written ONCE 2026-12-13T20:33:26Z, MLflow run `446c6ce22df5439e814e2795c649555a`
(logged once, 25 metrics; a first invocation planned 0 runs because the exporter lacked the `m3uns-fasweep` branch - no run was created), Part B
2026-12-13T20:34:41Z, trail row 20, ledger 212, gbrain #1552. NEXT: c6 - the c3 rank-3 bound, the `q6_K` lm_head `MUL_MAT` (0.477 ms per token),
which is ALREADY at ~776 GB/s, so c6's hypothesis must be about bytes moved or about overlapping that read, not kernel efficiency; it is NOT yet
registered, and no spec exists. `tools/m3uns_fasweep.py` now reads both c5 and c5b by round label.
"""

# --- the jobs line
OLD_L = ('- 85 jobs, 84 succeeded, 0 failed, 0 running, 1 queued (c5b `job_cc3nmk01cea1gjc` queued since 2026-12-13T19:30:05Z; c5 '
         '`job_0f2wvzv9bzhr3e6` ended 2026-12-13T17:04:00Z, INVALID as registered; c4 ended MEASURED 2026-12-13T15:39:30Z), 0 UNKNOWN '
         '(read 2026-12-13T19:30Z).')
NEW_L = ('- 85 jobs, 85 succeeded, 0 failed, 0 running, 0 queued (c5b `job_cc3nmk01cea1gjc` ended 2026-12-13T20:16:44Z, MEASURED - no '
         'candidate; c5 `job_0f2wvzv9bzhr3e6` ended 2026-12-13T17:04:00Z, INVALID as registered; c4 ended MEASURED 2026-12-13T15:39:30Z), '
         '0 UNKNOWN (read 2026-12-13T20:36Z).')

# --- item 10: the OPEN sentence names c5b as submitted
OLD_O = ('OPEN in the climb: c5b SUBMITTED ONCE 2026-12-13T19:30:05Z as `job_cc3nmk01cea1gjc` (the operator\'s word "Rerun it" chose option\n'
         '     (a): c5 NOT MEASURED under its registration, table as evidence only, and the same question re-registered with the proof dump widened to\n'
         '     `FA_VEC_PICK`; same bundle, same arms, same bar; QUEUED at the 19:30Z read), c5 INVALID as registered with its one rerun unspent, c4\n'
         '     measured and its family closed,\n'
         '   c3 measured, c2 measured.')
NEW_O = ('OPEN in the climb: c5b MEASURED - NO CANDIDATE at 2026-12-13T20:16:44Z (`job_cc3nmk01cea1gjc`, the FA vec decode-configuration family\n'
         '     CLOSED; two reader faults disclosed before the write and fixed), c5 INVALID as registered with its one rerun unspent, c4\n'
         '     measured and its family closed,\n'
         '   c3 measured, c2 measured.')

# --- the c5b bullet's tail -> keep it, then the RESULT paragraph
OLD_T = ('Records: trail row 19, ledger 210, gbrain #1550. c5\'s job stays\n'
         '      INVALID with its ONE rerun UNSPENT (a rerun of ITS immutable spec would fail V2 identically). Standing 40.432 at depth 0, target 55.044.\n')
NEW_T = OLD_T + (
    '      RESULT (read 2026-12-13T20:16:44Z, written 2026-12-13T20:36Z): the job SUCCEEDED and the round is MEASURED - NO CANDIDATE, so the FA vec\n'
    '      decode-configuration family is CLOSED. V1 ok; V2 ok - the job\'s own `KNOBPROOF tag=<run>` lines now carry the proof, family=9 dtype=2\n'
    '      dk=dv=128 measured on THIS device (the first round in which that is the job\'s own line and not a gate on another GPU family), the plain\n'
    '      arm `src=table cfg=1,4` at decode keys (1,0) and (2,0), each knob arm its own `src=knob` cfg at (0,0), (1,0), (2,0) - so no arm can be a\n'
    '      fallback; V3 reported (settle cap 2412 s at load 1.89, disclosed before the read). MEASURED: plain 6 runs mean 40.076 tok/s, spread 0.879\n'
    '      pct, T 24.953 ms (+0.889 pct drift vs c1); ne1 -0.991 pct, ne2 -1.525 pct, control ne4 +0.395 pct inside +-1.0. Neither arm clears the\n'
    '      +1.0 pct bar: the pooled table row {1,4} is the fastest legal decode configuration here, consistent with the table bypassing to {1,1} only\n'
    '      in KV bucket 0 (INFERRED from the proof lines and the deltas). TWO READER FAULTS disclosed BEFORE the write: `tools/m3uns_fasweep.py`\n'
    '      accepted only the `GATE_LINE`/bare prefixes (the dump writes `KNOBPROOF tag=<run>`) and read one pick per line (the dump puts six per line\n'
    '      joined by ` ; `); both fixed and guarded by a new self-test case 7, 7 cases pass. Result file written ONCE 20:33:26Z, MLflow\n'
    '      446c6ce22df5439e814e2795c649555a (a first invocation planned 0 runs for want of the exporter\'s `m3uns-fasweep` branch - no run created,\n'
    '      disclosed), Part B 20:34:41Z, trail row 20, ledger 212, gbrain #1552. NEXT: c6, the c3 rank-3 bound (`q6_K` lm_head `MUL_MAT`, 0.477 ms\n'
    '      per token, already ~776 GB/s) - registered only when its own hypothesis is written in Part A before its spec; nothing is submitted.\n')

for name, old in (('jobs line', OLD_L), ('item-10 OPEN', OLD_O), ('c5b bullet tail', OLD_T)):
    assert text.count(old) == 1, '%s anchor count %d' % (name, text.count(old))

new = text[:i] + NEW + text[j:]
new = new.replace(OLD_L, NEW_L, 1).replace(OLD_O, NEW_O, 1).replace(OLD_T, NEW_T, 1)
print('lines', text.count('\n') + 1, '->', new.count('\n') + 1)

if '--write' in sys.argv:
    bak = '/tmp/RECOVERY-STATE.md.bak-c5bm-%d' % int(time.time())
    open(bak, 'w', encoding='utf-8').write(text)
    open(P, 'w', encoding='utf-8').write(new)
    print('backup', bak)
    print('written at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
else:
    print('DRY RUN - pass --write to apply')
