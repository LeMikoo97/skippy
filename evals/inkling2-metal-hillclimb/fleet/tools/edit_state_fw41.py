#!/usr/bin/python3
"""edit_state_fw41.py - record fleet-watch-41 (6d2f44da) in item 8 and the section-5 heartbeat sentence.

Dry run by default; --write applies (backup to /tmp).
"""
import sys
import time

P = 'RECOVERY-STATE.md'
text = open(P, encoding='utf-8').read()

OLD8 = ('8. Heartbeat: NONE - the last one was DELETED (no lab job in flight and nothing the operator ordered is due, so no successor was created;\n'
        '   operator directive 2026-12-10 20:05Z "Stop checking if there\'s nothing going on."). `926bfe48` fleet-watch-40 (created 2026-12-13T16:30:38Z,\n'
        '   verified 16:30:53Z, cron */15 UTC, maxRuns 14, three of its fourteen runs used: 16:45Z, 17:00Z and the 17:15Z pass that read round 34 c5) was\n'
        '   DELETED at 2026-12-13T17:18:00Z with `paseo heartbeat delete 926bfe48` (returned `deleted`), and `~/.paseo/schedules/926bfe48.json` was confirmed\n'
        '   GONE at that check. It was kept while the c5 job was in flight and deleted as the last step of the pass that closed that job out - no successor\n'
        '   was written, so fleet-watch-41 does not exist. The next pass of this campaign is opened by the operator\'s word on the c5 decision (item 10), and\n'
        '   a schedule is created then only if a lab job goes to the lab. ')

NEW8 = ('8. Heartbeat: `6d2f44da` fleet-watch-41 ACTIVE (created 2026-12-13T19:31:53Z through the paseo CLI, `paseo heartbeat create --cron "*/15 * * * *"\n'
        '   --timezone UTC --name "<name>" --max-runs 14 --expires-in 6h --json "$(cat <file>)"`, the prompt READ from the file, nothing typed; verified\n'
        '   2026-12-13T19:31:56Z; cron */15 UTC; maxRuns 14; runs 0; first fire 19:45Z; expiring 2026-12-14T01:31:53Z = 6.000 h after creation; target agent\n'
        '   7e5e6443-9613-475f-9c82-2a5b40706a9f). It exists because a lab job is in flight: round 34 c5b `job_cc3nmk01cea1gjc` submitted\n'
        '   2026-12-13T19:30:05Z and RUNNING at 19:30:07Z. NO PREDECESSOR and nothing deleted this pass: the series restarted after `926bfe48` fleet-watch-40\n'
        '   was DELETED at 2026-12-13T17:18:00Z with no successor (operator directive 2026-12-10 20:05Z "Stop checking if there\'s nothing going on."), and\n'
        '   fleet-watch-41 did not exist before this creation. Its prompt is a NEW file - `recovery-src/heartbeat-fleet-watch-41-prompt.txt`, 9462 chars,\n'
        '   sha256 c557b4baf714a46083f9f9f2813ea15f8a2006350d17065ec44980c7b84f5d51 - the fleet-watch-40 prompt with the in-flight paragraph rewritten for\n'
        '   c5 INVALID (evidence only) and c5b submitted, step (2) status-only, step (3) the c5b close-out naming `tools/m3uns_fasweep.py 5b` and noting\n'
        '   that THIS time the ONE `jy rerun` CAN close the proof gap (the spec carries the widened dump), step (5) naming successor fleet-watch-42. It\n'
        '   DEFERS TO THIS STATE FILE. `tools/verify_hb.py 6d2f44da <file> 7e5e6443-...` printed VERIFIED (id, active, cadence */15 UTC, maxRuns 14, runs 0,\n'
        '   target agent, the 6.000 h expiry, next fire 19:45Z; ONE non-equal opcode = the stored prompt equals the file minus its trailing newline).\n'
        '   DELETED SCHEDULE, kept verbatim: ')

OLD_S5 = ('NO HEARTBEAT EXISTS (read 2026-12-13T17:18Z): `926bfe48` fleet-watch-40 was DELETED at 2026-12-13T17:18:00Z as the last step of the pass that closed round 34 c5 out, with no successor created - no lab job of this campaign is in flight and nothing the operator ordered is due (operator directive "Stop checking if there\'s nothing going on."; item 8 holds the entry). The next schedule is created only when a lab job goes to the lab again. ')

NEW_S5 = ('HEARTBEAT `6d2f44da` fleet-watch-41 ACTIVE (created 2026-12-13T19:31:53Z, verified 19:31:56Z, cron */15 UTC, maxRuns 14, runs 0, first fire 19:45Z, expiring 2026-12-14T01:31:53Z) - created because the c5b job is in flight; no predecessor exists (the series restarted after `926bfe48` fleet-watch-40 was DELETED at 2026-12-13T17:18:00Z), its successor is named fleet-watch-42 (item 8 holds the entry). ')

assert text.count(OLD8) == 1, 'OLD8 anchor count %d' % text.count(OLD8)
assert text.count(OLD_S5) == 1, 'OLD_S5 anchor count %d' % text.count(OLD_S5)
assert text.count('6d2f44da') == 0, 'fw41 id already present'

new = text.replace(OLD8, NEW8, 1).replace(OLD_S5, NEW_S5, 1)
print('lines', text.count('\n') + 1, '->', new.count('\n') + 1)

if '--write' in sys.argv:
    bak = '/tmp/RECOVERY-STATE.md.bak-fw41-%d' % int(time.time())
    open(bak, 'w', encoding='utf-8').write(text)
    open(P, 'w', encoding='utf-8').write(new)
    print('backup', bak)
    print('written at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
else:
    print('DRY RUN - pass --write to apply')
