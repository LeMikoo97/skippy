#!/usr/bin/python3
"""edit_state_fw42.py - item 8: fleet-watch-42 4b48c602 active on the operator's word; section-5 heartbeat sentence; item 10: the word recorded.

Dry run by default; --write applies (backup to /tmp).
"""
import sys
import time

P = 'RECOVERY-STATE.md'
text = open(P, encoding='utf-8').read()

# (1) item 8: prepend the new entry, keep the deleted-fw41 entry verbatim below it
OLD8 = ("8. Heartbeat: NONE - the last one was DELETED (no lab job in flight and nothing the operator ordered is due, so no successor was created; operator\n"
        "   directive 2026-12-10 20:05Z \"Stop checking if there's nothing going on.\"). `6d2f44da` fleet-watch-41 (created 2026-12-13T19:31:53Z, verified\n")
NEW8 = ("8. Heartbeat: `4b48c602` fleet-watch-42 ACTIVE (created 2026-12-13T21:46:11Z through the paseo CLI, `paseo heartbeat create --cron \"*/15 * * * *\"\n"
        "   --timezone UTC --name \"<name>\" --max-runs 14 --expires-in 6h --json \"$(cat <file>)\"`, the prompt READ from the file, nothing typed; verified\n"
        "   2026-12-13T21:46Z; cron */15 UTC; maxRuns 14; runs 0; first fire 22:00Z; expiring 2026-12-14T03:46:11Z = 6.000 h after creation; target agent\n"
        "   7e5e6443-9613-475f-9c82-2a5b40706a9f). IT EXISTS ON THE OPERATOR'S WORD of 2026-12-13T21:45Z \"can you setup the hillclimb again, stop asking\n"
        "   me.\" - which SUPERSEDES, for this climb, the earlier rule that a schedule exists only while a lab job is in flight: this schedule is KEPT while the\n"
        "   climb is active (a lab job in flight, or the next round being built and submitted, or a round's close-out pending) and is deleted only when the\n"
        "   climb reaches its registered stop condition or the operator says stop - then the real deletion time is recorded here. The same word carries a\n"
        "   second instruction, recorded in item 10 and in the schedule's own prompt: the climb's OWN mechanics (which round, the tools, the gate, the spec,\n"
        "   the submit, the schedule, the record) are DECIDED, ACTED ON and REPORTED - never asked of the operator; a question goes to them only for what the\n"
        "   registration does not authorize (a model-file precision change, a protocol change, merging into PR #404, the M1 Ultra node rule, the M6 target)\n"
        "   and for the four flags already listed. NO PREDECESSOR to delete: `6d2f44da` fleet-watch-41 was already DELETED at 2026-12-13T20:36:49Z with no\n"
        "   successor, so the series restarted here. Its prompt is a NEW file - `recovery-src/heartbeat-fleet-watch-42-prompt.txt`, 10928 chars, sha256\n"
        "   6c0dfaec86f8eaf5b9fcbfe8b355ca57649ed9058736b4084bb4599063708371 - the fw41 prompt with the summary rewritten for a campaign whose c5b is measured\n"
        "   (no candidate, the FA vec decode family closed) and whose c6 is REGISTERED and being built (the dispatch class: `other` 11.971 ms per compute,\n"
        "   219.22 MB at 18.35 GB/s, 1112 commands, 5652 nodes, headroom 11.701 ms), step (2) rewritten to carry the c6 patch / gate / maker / EXPECT row /\n"
        "   ONE submit / reading tool, step (3) the c6 close-out with the climb's KEPT/REVERT/NEUTRAL rule, step (4) the next round or the climb's report, step\n"
        "   (5) this new keep-while-active rule with successor fleet-watch-43, and step (7) carrying \"stop asking me\". It DEFERS TO THIS STATE FILE.\n"
        "   `tools/verify_hb.py 4b48c602 <file> 7e5e6443-...` printed VERIFIED (id, active, cadence */15 UTC, maxRuns 14, runs 0, target agent, the 6.000 h\n"
        "   expiry, next fire 22:00Z; ONE non-equal opcode = the stored prompt equals the file minus its trailing newline). ENTRY OF THE DELETED SCHEDULE,\n"
        "   kept verbatim:\n"
        "   `6d2f44da` fleet-watch-41 was created 2026-12-13T19:31:53Z through the paseo CLI, `paseo heartbeat create --cron \"*/15 * * * *\"\n")

assert text.count(OLD8) == 1, 'item-8 anchor %d' % text.count(OLD8)
assert '4b48c602' not in text, 'fw42 already recorded'

# (2) the section-5 heartbeat sentence
OLD_S5 = ('HEARTBEAT: NONE (read 2026-12-13T20:36:49Z) - `6d2f44da` fleet-watch-41 was DELETED at that time as the last step of the pass that read round 34 c5b, with no successor created: no lab job of this campaign is in flight (85 jobs, 85 succeeded) and nothing the operator ordered is due. Its four used runs, the settle-cap disclosure and its verbatim entry are in item 8. The next schedule is created only when a lab job goes to the lab again. ')
NEW_S5 = ('HEARTBEAT `4b48c602` fleet-watch-42 ACTIVE (created 2026-12-13T21:46:11Z, verified 21:46Z, cron */15 UTC, maxRuns 14, runs 0, first fire 22:00Z, expiring 2026-12-14T03:46:11Z) - created on the operator\'s word "can you setup the hillclimb again, stop asking me." and KEPT while the climb is active (c6 is registered and being built), which supersedes the in-flight-only rule for this climb; its successor is named fleet-watch-43 (item 8 holds the entry and the word). ')

assert text.count(OLD_S5) == 1, 'section-5 heartbeat sentence anchor %d' % text.count(OLD_S5)

# (3) item 10: the word, recorded where the climb reads its instructions
OLD_C6 = ('    - c6 - REGISTERED IN PART A 2026-12-13T21:18Z (record/FLEET.md, the entry immediately above Round 36; source\n'
          '      `recovery-src/round34-c6-partA.md`), before any spec and before any submit: the DISPATCH CLASS.')
NEW_C6 = ('    - OPERATOR WORD 2026-12-13T21:45Z, IN FORCE: "can you setup the hillclimb again, stop asking me." -> (a) the heartbeat is\n'
          '      `4b48c602` fleet-watch-42, active and KEPT while the climb is active (item 8); (b) the climb\'s own mechanics are decided, acted on and\n'
          '      reported, never asked: round choice, tools, gate, spec, submit, schedule, record. Ask only for what the registration does not authorize\n'
          '      (a model-file precision change, a protocol change, merging into PR #404, the M1 Ultra node rule, the M6 target) and the four flags.\n'
          '    - c6 - REGISTERED IN PART A 2026-12-13T21:18Z (record/FLEET.md, the entry immediately above Round 36; source\n'
          '      `recovery-src/round34-c6-partA.md`), before any spec and before any submit: the DISPATCH CLASS.')
assert text.count(OLD_C6) == 1, 'c6 bullet anchor %d' % text.count(OLD_C6)

new = text.replace(OLD8, NEW8, 1).replace(OLD_S5, NEW_S5, 1).replace(OLD_C6, NEW_C6, 1)
print('lines', text.count('\n') + 1, '->', new.count('\n') + 1)
if '--write' in sys.argv:
    bak = '/tmp/RECOVERY-STATE.md.bak-fw42-%d' % int(time.time())
    open(bak, 'w', encoding='utf-8').write(text)
    open(P, 'w', encoding='utf-8').write(new)
    print('backup', bak)
    print('written at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
else:
    print('DRY RUN - pass --write to apply')
