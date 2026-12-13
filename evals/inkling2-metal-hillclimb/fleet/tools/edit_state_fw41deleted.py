#!/usr/bin/python3
"""edit_state_fw41deleted.py - item 8: fleet-watch-41 6d2f44da deleted at its real time; keeps fw41's entry verbatim.

Dry run by default; --write applies (backup to /tmp).
"""
import sys
import time

P = 'RECOVERY-STATE.md'
text = open(P, encoding='utf-8').read()

OLD = ("8. Heartbeat: `6d2f44da` fleet-watch-41 ACTIVE (created 2026-12-13T19:31:53Z through the paseo CLI, `paseo heartbeat create --cron \"*/15 * * * *\"\n"
       "   --timezone UTC --name \"<name>\" --max-runs 14 --expires-in 6h --json \"$(cat <file>)\"`, the prompt READ from the file, nothing typed; verified\n"
       "   2026-12-13T19:31:56Z; cron */15 UTC; maxRuns 14; runs 0; first fire 19:45Z; expiring 2026-12-14T01:31:53Z = 6.000 h after creation; target agent\n"
       "   7e5e6443-9613-475f-9c82-2a5b40706a9f). It exists because a lab job is in flight: round 34 c5b `job_cc3nmk01cea1gjc` submitted\n"
       "   2026-12-13T19:30:05Z and RUNNING at 19:30:07Z. NO PREDECESSOR and nothing deleted this pass: the series restarted after `926bfe48` fleet-watch-40\n"
       "   was DELETED at 2026-12-13T17:18:00Z with no successor (operator directive 2026-12-10 20:05Z \"Stop checking if there's nothing going on.\"), and\n"
       "   fleet-watch-41 did not exist before this creation. Its prompt is a NEW file - `recovery-src/heartbeat-fleet-watch-41-prompt.txt`, 9462 chars,\n")

NEW = ("8. Heartbeat: NONE - the last one was DELETED (no lab job in flight and nothing the operator ordered is due, so no successor was created; operator\n"
       "   directive 2026-12-10 20:05Z \"Stop checking if there's nothing going on.\"). `6d2f44da` fleet-watch-41 (created 2026-12-13T19:31:53Z, verified\n"
       "   19:31:56Z, cron */15 UTC, maxRuns 14, four of its fourteen runs used: 19:45Z, 20:00Z, the 20:15Z pass that disclosed the settle cap, and the\n"
       "   20:30Z pass that read c5b) was DELETED at 2026-12-13T20:36:49Z with `paseo heartbeat delete 6d2f44da` (returned `deleted`), and\n"
       "   `~/.paseo/schedules/6d2f44da.json` was confirmed GONE at that check. It was kept while the c5b job was in flight and deleted as the last step of\n"
       "   the pass that closed that job out; no successor was written, so fleet-watch-42 does not exist. The next schedule is created only when a lab job\n"
       "   goes to the lab again. ENTRY OF THE DELETED SCHEDULE, kept verbatim:\n"
       "   `6d2f44da` fleet-watch-41 was created 2026-12-13T19:31:53Z through the paseo CLI, `paseo heartbeat create --cron \"*/15 * * * *\"\n"
       "   --timezone UTC --name \"<name>\" --max-runs 14 --expires-in 6h --json \"$(cat <file>)\"`, the prompt READ from the file, nothing typed; verified\n"
       "   2026-12-13T19:31:56Z; cron */15 UTC; maxRuns 14; runs 0; first fire 19:45Z; expiring 2026-12-14T01:31:53Z = 6.000 h after creation; target agent\n"
       "   7e5e6443-9613-475f-9c82-2a5b40706a9f. It existed because a lab job was in flight: round 34 c5b `job_cc3nmk01cea1gjc` submitted\n"
       "   2026-12-13T19:30:05Z and RUNNING at 19:30:07Z. NO PREDECESSOR: the series restarted after `926bfe48` fleet-watch-40 was DELETED at\n"
       "   2026-12-13T17:18:00Z with no successor, and fleet-watch-41 did not exist before this creation. Its prompt is a NEW file -\n"
       "   `recovery-src/heartbeat-fleet-watch-41-prompt.txt`, 9462 chars,\n")

assert text.count(OLD) == 1, 'item-8 anchor count %d' % text.count(OLD)
assert text.count('6d2f44da.json') == 0, 'deletion already recorded'
new = text.replace(OLD, NEW, 1)
print('lines', text.count('\n') + 1, '->', new.count('\n') + 1)
if '--write' in sys.argv:
    bak = '/tmp/RECOVERY-STATE.md.bak-fw41del-%d' % int(time.time())
    open(bak, 'w', encoding='utf-8').write(text)
    open(P, 'w', encoding='utf-8').write(new)
    print('backup', bak)
    print('written at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
else:
    print('DRY RUN - pass --write to apply')
