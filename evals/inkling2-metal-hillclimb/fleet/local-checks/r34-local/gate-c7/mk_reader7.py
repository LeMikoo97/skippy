#!/usr/bin/python3
"""mk_reader7.py - derive tools/m3uns_c7.py (the round c7 reader) from tools/m3uns_dispatch.py (the round c6 reader).

Every replacement is asserted to match exactly as often as stated; nothing is written unless all of them apply.
Round c7 differs from c6 in what the reader must check (Part A "Round 34, climb round c7"):
  - the candidate arm is new-c7-d0 (GGML_METAL_C7_MIX set), the reference arm new-kept-d0;
  - the kept state carries the c6 switch: the kept and the c7 runs show `env GGML_METAL_C6_DISPATCH=1` in their bench
    lines, the c7 runs also `env GGML_METAL_C7_MIX=1`, the old runs neither;
  - C7PROOF: exactly ONE line in each new-c7-d0 run with step_rq_elided = 3 x step_rq_groups and step_rq_groups >= 96,
    none in any other run; C6PROOF: exactly ONE line in each kept and c7 DEPTH-0 run (the c6 switch is set there), none elsewhere;
  - reported, not decided on: the kept runs' c6 step numbers against the c6 round's result file.
usage: mk_reader7.py [--write]
"""
import os
import sys

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
SRC = os.path.join(ROOT, 'tools/m3uns_dispatch.py')
DST = os.path.join(ROOT, 'tools/m3uns_c7.py')


def rep(s, old, new, n=1):
    assert s.count(old) == n, ('count %d, expected %d: %r' % (s.count(old), n, old[:90]))
    return s.replace(old, new)


def cut(s, start, end, new):
    """Replace the text from `start` (unique) up to `end` (unique, after start; `end` itself is kept)."""
    assert s.count(start) == 1 and s.count(end) == 1, (s.count(start), s.count(end), start[:60])
    i, j = s.index(start), s.index(end)
    assert i < j
    return s[:i] + new + s[j:]


def main():
    write = '--write' in sys.argv
    s = open(SRC).read()
    deleg = ("def main():\n    pos7 = [a for a in sys.argv[1:] if not a.startswith('--')]\n"
             "    if len(pos7) == 1 and pos7[0] == '7':            # round c7 has its own reader: the kept state carries the c6 switch\n"
             "        import m3uns_c7\n"
             "        return m3uns_c7.main()\n")
    if deleg in s:                                                  # the round-6 reader already hands `7` over: derive without it
        assert s.count(deleg) == 1
        s = s.replace(deleg, 'def main():\n')

    # ---- the module docstring: round c7
    a, b = s.index('"""'), s.index('"""', s.index('"""') + 3) + 3
    doc = '''"""m3uns_c7.py - read the residual-query A/B of the M3 Ultra climb (Round 34, climb round c7); called as `tools/m3uns_dispatch.py 7`.

Derived from the c6 reader (tools/m3uns_dispatch.py) by tools/mk_reader7.py, every change asserted. The round is Part A
"Round 34, climb round c7" of record/FLEET.md (registered 2026-12-14T06:34:27Z), read AS REGISTERED. ONE candidate binary, two
variants: `kept` (the kept state: the kept set + the c6 patch with GGML_METAL_C6_DISPATCH set) and `c7` (the same and
GGML_METAL_C7_MIX set: the tail of the model's mix() in ONE dispatch). Per repetition
    old-d7 | new-kept-d7 | new-kept-d0 | new-c7-d7 | new-c7-d0 (the c7 switch on) | old-d0
The climb's metric is depth 0 (no speculation). THE DECISION IS new-c7-d0 AGAINST new-kept-d0, paired repetition by repetition; old-d0
is the round-zero reference of the same job, reported only. The rule is the climb's, unchanged: KEPT = paired mean >= +1.0 pct,
standard error <= max(0.3 pct, mean / 5), at least 5 of 6 pairs in favour, robust gain >= +1.0 pct; REVERT = a resolving loss or tokens
that differ; NEUTRAL = anything else; INVALID -> the ONE `jy rerun`; invalid twice -> NOT MEASURED.
What is checked, in the order of the output:
    V1        ab rc=0, one `done (failed arms: 0)` line, no FATAL, the candidate binaries differ from the fixed stack, 36 timed
              records (6 per arm), 3 repetitions per run, every run served by its binary at its depth, the switches as the bench
              lines carry them (old: none; kept: GGML_METAL_C6_DISPATCH; c7: both), the two warm-ups ran;
    proof     the job's `KNOBPROOF tag=<run> ...` dump of every server log: a new-c7-d0 run must carry EXACTLY ONE C7PROOF line
              with step_rq_elided = 3 x step_rq_groups and step_rq_groups >= 96, every kept and c7 DEPTH-0 run EXACTLY ONE C6PROOF line
              with a positive reduction (the c6 switch is set there), and no other proof line anywhere - not in the old runs, the
              depth-7 runs or the warm-ups. A run without its dump line, a missing or extra line, a line below the rule: INVALID,
              never read as a slow arm;
    V2        the ids line 280359ac9279c7e0 in every arm; V3 (the settle and the load at the end of the timed phase) is reported;
    V4        the spread of every arm <= 12 pct, ONE dipped run tolerated (excluded with its whole repetition, on clean records only);
    reported  the kept runs' c6 step numbers against the c6 round's result file (whether the kept arm is the standing state as dispatched).
The tool prints; it writes only with --write, and never over an existing result file.
"""'''
    s = s[:a] + doc + s[b:]

    # ---- constants
    s = rep(s, "CELLS = ['old_d7', 'kept_d7', 'kept_d0', 'c6_d7', 'c6_d0', 'old_d0']", "CELLS = ['old_d7', 'kept_d7', 'kept_d0', 'c7_d7', 'c7_d0', 'old_d0']")
    s = rep(s, "'c6_d7': 'new-c6-d7', 'c6_d0': 'new-c6-d0'}", "'c7_d7': 'new-c7-d7', 'c7_d0': 'new-c7-d0'}")
    s = rep(s, "WARM = ['warmup-kept', 'warmup-c6']", "WARM = ['warmup-kept', 'warmup-c7']")
    s = rep(s, "CAND, REF = 'c6_d0', 'kept_d0'", "CAND, REF = 'c7_d0', 'kept_d0'")
    s = rep(s, "SWITCH = 'env GGML_METAL_C6_DISPATCH=1'",
            "SWITCH = 'env GGML_METAL_C7_MIX=1'                      # the c7 switch: the c7 runs only\n"
            "SWITCH6 = 'env GGML_METAL_C6_DISPATCH=1'                 # the kept state's switch: the kept and the c7 runs\n"
            "MIN_GROUPS = 96                                         # the proof rule of Part A: 80 pct of the 120 instances")
    s = rep(s, "TAG = re.compile(r'(?:KNOBPROOF tag=(\\S+)\\s*(.*?)\\s*$|GATE_RECORDS server-(\\S+) C6PROOF count=(\\d+)$)')",
            "TAG = re.compile(r'(?:KNOBPROOF tag=(\\S+)\\s*(.*?)\\s*$|GATE_RECORDS server-(\\S+) C6PROOF count=(\\d+) C7PROOF count=(\\d+)$)')")
    s = rep(s, "GATE_LINE = re.compile(r'^GATE_LINE server-(\\S+) (C6PROOF .*)$')",
            "GATE_LINE = re.compile(r'^GATE_LINE server-(\\S+) (C6PROOF .*)$')\n"
            "C7 = re.compile(r'^C7PROOF compute=(\\d+) nodes=(\\d+) streak=(\\d+) rq_groups=(\\d+) rq_elided=(\\d+) chunks=(\\d+) \\| '\n"
            "                r'step_nodes=(\\d+) step_dispatches=(\\d+) step_elided=(\\d+) step_rq_groups=(\\d+) step_rq_elided=(\\d+) step_chunks=(\\d+)$')\n"
            "GATE_LINE7 = re.compile(r'^GATE_LINE server-(\\S+) (C7PROOF .*)$')\n"
            "C6_RESULT = 'm3uns-c6-m3ultra-1f27d40bb9c0.json'          # the c6 round's result file: the kept state's step numbers")

    # ---- the proof parsing: both lines per run
    s = rep(s, "            gate_lines.setdefault(m.group(1), []).append(m.group(2))\n",
            "            gate_lines.setdefault(m.group(1), []).append(m.group(2))\n"
            "        m = GATE_LINE7.match(s)\n"
            "        if m:\n"
            "            gate_lines.setdefault(m.group(1), []).append(m.group(2))\n")
    s = rep(s, "                items = gate_lines.get(tag) or ['C6PROOF'] * int(m.group(4))",
            "                items = gate_lines.get(tag) or ['C6PROOF'] * int(m.group(4)) + ['C7PROOF'] * int(m.group(5))")
    s = rep(s, "        lines = [x for x in items if x.startswith('C6PROOF')]\n",
            "        lines = [x for x in items if x.startswith('C6PROOF')]\n"
            "        lines7 = [x for x in items if x.startswith('C7PROOF')]\n")
    s = rep(s, "        pproof[tag] = {'c6proof_lines': len(lines), 'steps': steps, 'other_items': len(items) - len(lines)}",
            "        steps7 = []\n"
            "        for x in lines7:\n"
            "            m = C7.match(x)\n"
            "            steps7.append(None if m is None else {'compute': int(m.group(1)), 'step_nodes': int(m.group(7)),\n"
            "                                                  'step_dispatches': int(m.group(8)), 'step_elided': int(m.group(9)),\n"
            "                                                  'step_rq_groups': int(m.group(10)), 'step_rq_elided': int(m.group(11)),\n"
            "                                                  'step_chunks': int(m.group(12))})\n"
            "        pproof[tag] = {'c6proof_lines': len(lines), 'c7proof_lines': len(lines7), 'steps': steps, 'steps7': steps7,\n"
            "                       'other_items': len(items) - len(lines) - len(lines7)}")

    # ---- the switches as the bench lines carry them
    s = rep(s, "    switch_ok = all((SWITCH in bench.get(PRE[c] + s, ('', '', ''))[2]) == (c.startswith('c6'))\n"
               "                    for c in CELLS for s in arms[c] if PRE[c] + s in bench)",
            "    # old runs carry neither switch; the kept runs the c6 switch only; the c7 runs both\n"
            "    switch_ok = all((((SWITCH6 in bench[PRE[c] + s][2]) == (not c.startswith('old'))) and\n"
            "                     ((SWITCH in bench[PRE[c] + s][2]) == c.startswith('c7')))\n"
            "                   for c in CELLS for s in arms[c] if PRE[c] + s in bench)")
    s = rep(s, "('the switch reached the c6 runs only', switch_ok)", "('the switches reached the kept and the c7 runs only', switch_ok)")

    # ---- the proof rule
    new_bad = '''    proof_bad = []
    for c in CELLS:
        for s in arms[c]:
            t = PRE[c] + s
            if t not in proof:
                continue
            n6, n7 = pproof[t]['c6proof_lines'], pproof[t]['c7proof_lines']
            if c.endswith('d0') and not c.startswith('old'):          # kept_d0 and c7_d0: the c6 switch is set in both
                if n6 != 1:
                    proof_bad.append('%s carries %d C6PROOF lines (exactly one required: the c6 switch is set there)' % (t, n6))
                elif not (pproof[t]['steps'] and pproof[t]['steps'][0] and pproof[t]['steps'][0]['step_c6_elided'] > 0):
                    proof_bad.append('%s: the C6PROOF line has no positive reduction' % t)
            elif n6:
                proof_bad.append('%s carries %d C6PROOF lines (the c6 switch is off there)' % (t, n6))
            if c == CAND:
                if n7 != 1:
                    proof_bad.append('%s carries %d C7PROOF lines (exactly one required)' % (t, n7))
                else:
                    st = (pproof[t]['steps7'] or [None])[0]
                    if not st:
                        proof_bad.append('%s: the C7PROOF line has no step counters' % t)
                    elif not (st['step_rq_elided'] == 3 * st['step_rq_groups'] and st['step_rq_groups'] >= MIN_GROUPS):
                        proof_bad.append('%s: the C7PROOF line fails the proof rule (%d groups, %d elided; 3 x the groups and at least %d required)'
                                         % (t, st['step_rq_groups'], st['step_rq_elided'], MIN_GROUPS))
            elif n7:
                proof_bad.append('%s carries %d C7PROOF lines (the c7 switch is off there)' % (t, n7))
    for t in WARM:                                 # the warm-ups are depth-7 runs: no line allowed in either
        if t in pproof and pproof[t]['c6proof_lines']:
            proof_bad.append('%s carries %d C6PROOF lines (a depth-7 run prints none)' % (t, pproof[t]['c6proof_lines']))
        if t in pproof and pproof[t]['c7proof_lines']:
            proof_bad.append('%s carries %d C7PROOF lines (a depth-7 run prints none)' % (t, pproof[t]['c7proof_lines']))
'''
    s = cut(s, "    proof_bad = []\n    for c in CELLS:\n        for s in arms[c]:\n            t = PRE[c] + s\n            if t not in proof:\n                continue\n",
            "    out['proof_missing'] = missing", new_bad)

    new_red = '''    steps, ksteps, kept6 = set(), set(), set()
    for s in arms[CAND]:                           # the reduction of one steady decode step, as the c7 runs printed it
        st = ((pproof.get(PRE[CAND] + s) or {}).get('steps7') or [None])[0]
        k = ((pproof.get(PRE[CAND] + s) or {}).get('steps') or [None])[0]
        if st:
            steps.add((st['step_dispatches'], st['step_rq_groups'], st['step_rq_elided'], st['step_nodes'], st['step_chunks']))
        if k:
            ksteps.add((k['step_dispatches'], k['step_c6_groups'], k['step_c6_elided']))
    for s in arms[REF]:                            # the kept runs' own c6 step: the standing state as it is dispatched
        k = ((pproof.get(PRE[REF] + s) or {}).get('steps') or [None])[0]
        if k:
            kept6.add((k['step_dispatches'], k['step_c6_groups'], k['step_c6_elided']))
    steps = sorted(steps)
    out['proof_reduction'] = [{'step_dispatches': a, 'step_rq_groups': b, 'step_rq_elided': c, 'step_nodes': d, 'step_chunks': e}
                              for (a, b, c, d, e) in steps]
    out['kept_c6_step'] = sorted(kept6)
    out['cand_c6_step'] = sorted(ksteps)
    c6r = (meta or {}).get('c6_round_step')
    out['kept_vs_c6_round'] = {'c6_round_step': c6r, 'kept_step': out['kept_c6_step'],
                               'kept_dispatches_equal': bool(c6r) and out['kept_c6_step'] == [(c6r['step_dispatches'], c6r['step_c6_groups'],
                                                                                              c6r['step_c6_elided'])]}
'''
    s = cut(s, "    steps = set()\n    for s in arms[CAND]:", "    proof_ok = not missing and not proof_bad", new_red)

    # ---- names
    s = rep(s, "'decision_pair': 'new-c6-d0 vs new-kept-d0'", "'decision_pair': 'new-c7-d0 vs new-kept-d0'")
    s = rep(s, "# ---- the decision of the round: new-c6-d0 against new-kept-d0, depth 0 only", "# ---- the decision of the round: new-c7-d0 against new-kept-d0, depth 0 only")
    s = rep(s, "('gain_d0', 'DECISION depth 0: new-c6-d0 against new-kept-d0'), ('gain_d0_vs_old', 'reference: new-c6-d0 against old-d0')",
            "('gain_d0', 'DECISION depth 0: new-c7-d0 against new-kept-d0'), ('gain_d0_vs_old', 'reference: new-c7-d0 against old-d0')")
    s = rep(s, "'reported only, depth 7: new-c6-d7 against new-kept-d7')", "'reported only, depth 7: new-c7-d7 against new-kept-d7')")
    s = rep(s, "    print('means depth 0: old %s | kept %s | c6 %s   (depth 7: old %s | kept %s | c6 %s)' % tuple(\n"
               "        f(o['means'][c]) for c in ('old_d0', 'kept_d0', 'c6_d0', 'old_d7', 'kept_d7', 'c6_d7')))",
            "    print('means depth 0: old %s | kept %s | c7 %s   (depth 7: old %s | kept %s | c7 %s)' % tuple(\n"
            "        f(o['means'][c]) for c in ('old_d0', 'kept_d0', 'c7_d0', 'old_d7', 'kept_d7', 'c7_d7')))")
    s = rep(s, "    print('proof: C6PROOF per run %s; reduction per decode step %s' % (\n"
               "        {t: v['c6proof_lines'] for t, v in sorted(o['proof'].items())}, pr[0] if pr else 'none'))",
            "    kr = o['kept_vs_c6_round']\n"
            "    print('proof: C7PROOF per run %s' % {t: v['c7proof_lines'] for t, v in sorted(o['proof'].items())})\n"
            "    print('proof: C6PROOF per run %s' % {t: v['c6proof_lines'] for t, v in sorted(o['proof'].items())})\n"
            "    print('proof: reduction per decode step %s; the c7 runs c6 step %s; the kept runs c6 step %s; the c6 round %s (%s)' % (\n"
            "        pr[0] if pr else 'none', o['cand_c6_step'], o['kept_c6_step'], kr['c6_round_step'],\n"
            "        'kept dispatches equal to the c6 round' if kr['kept_dispatches_equal'] else 'KEPT DISPATCHES DIFFER FROM THE C6 ROUND'))")
    s = rep(s, "out['gain_d7'] = pair_stats(kept['c6_d7'], kept['kept_d7'])", "out['gain_d7'] = pair_stats(kept['c7_d7'], kept['kept_d7'])")

    # ---- the fixture (built job logs) and the self-test
    s = rep(s, "            proof=None, reps=6, drop_dump=(), switch_leak=False):",
            "            proof=None, reps=6, drop_dump=(), switch_leak=None, proof6=None, c7_groups=120, c7_elided=None, kept_d=3577):")
    s = rep(s, "    c6line = ('C6PROOF compute=23 nodes=11473 streak=15 dispatches=81553 elided=59033 c6_groups=6624 c6_elided=11904 chunks=996 | '\n"
               "              'step_nodes=11473 step_dispatches=3577 step_elided=2762 step_c6_groups=336 step_c6_elided=608 step_chunks=45')",
            "    c6line = ('C6PROOF compute=23 nodes=11473 streak=15 dispatches=81553 elided=59033 c6_groups=6624 c6_elided=11904 chunks=996 | '\n"
            "              'step_nodes=11473 step_dispatches=%d step_elided=2762 step_c6_groups=336 step_c6_elided=608 step_chunks=45' % kept_d)\n"
            "    c7line = ('C7PROOF compute=23 nodes=11473 streak=15 rq_groups=%d rq_elided=%d chunks=996 | step_nodes=11473 '\n"
            "              'step_dispatches=3217 step_elided=3122 step_rq_groups=%d step_rq_elided=%d step_chunks=45'\n"
            "              % (16 * c7_groups, 16 * (c7_elided if c7_elided is not None else 3 * c7_groups), c7_groups,\n"
            "                 c7_elided if c7_elided is not None else 3 * c7_groups))")
    s = rep(s, "        ls.append('[01:00:00] bench %s (bin-new depth 7%s) load: 1.1 1.2 1.3' % (w, (' ' + SWITCH) if w.endswith('c6') else ''))",
            "        ls.append('[01:00:00] bench %s (bin-new depth 7%s) load: 1.1 1.2 1.3' % (w, (' ' + SWITCH6 + ' ' + SWITCH) if w.endswith('c7') else ''))")
    s = rep(s, "        env = (' ' + SWITCH) if (c.startswith('c6') or (switch_leak and c.startswith('kept'))) else ''",
            "        env = ''\n"
            "        if not c.startswith('old') or switch_leak == 'c6_in_old':\n"
            "            env = ' ' + SWITCH6\n"
            "        if c.startswith('c7') or switch_leak == 'c7_in_kept':\n"
            "            env += ' ' + SWITCH\n"
            "        if c.startswith('kept') and switch_leak == 'no_c6_in_kept':\n"
            "            env = env.replace(' ' + SWITCH6, '') or ' '\n"
            "        if c.startswith('c7') and switch_leak == 'c7_not_set':\n"
            "            env = env.replace(' ' + SWITCH, '') or ' '")
    s = rep(s, "            p = (proof or {}).get(tag, 'default')\n"
               "            n = (1 if tag.startswith('new-c6-d0') else 0) if p == 'default' else p\n"
               "            ls.append('KNOBPROOF tag=%s %s' % (tag, ' ; '.join([c6line] * n)))",
            "            p = (proof or {}).get(tag, 'default')\n"
            "            q = (proof6 or {}).get(tag, 'default')\n"
            "            n6 = (1 if tag.startswith(('new-kept-d0', 'new-c7-d0')) else 0) if q == 'default' else q     # the c6 switch: kept and c7 depth-0 runs\n"
            "            n7 = (1 if tag.startswith('new-c7-d0') else 0) if p == 'default' else p\n"
            "            ls.append('KNOBPROOF tag=%s %s' % (tag, ' ; '.join([c6line] * n6 + [c7line] * n7)))")
    s = rep(s, "    ok(o['proof_reduction'] and o['proof_reduction'][0]['step_c6_elided'] == 608 and o['proof_ok'], 'the reduction is read from the C6PROOF line')",
            "    ok(o['proof_reduction'] and o['proof_reduction'][0]['step_rq_elided'] == 360 and o['proof_reduction'][0]['step_rq_groups'] == 120\n"
            "       and o['proof_ok'], 'the reduction is read from the C7PROOF line')\n"
            "    ok(o['kept_c6_step'] == [(3577, 336, 608)] and o['cand_c6_step'] == [(3577, 336, 608)] and o['kept_vs_c6_round']['kept_dispatches_equal'],\n"
            "       'the C6PROOF lines of the kept and the c7 runs are read; the kept step equals the c6 round by default in the fixture')")
    s = rep(s, "'a c6 run without its proof is INVALID, never a slow arm'", "'a c7 run without its proof is INVALID, never a slow arm'")
    s = rep(s, "    ok(not o['valid'] and any('2 C6PROOF lines' in x for x in o['invalid_because']), 'two C6PROOF lines in a c6 run are invalid')",
            "    ok(not o['valid'] and any('2 C7PROOF lines' in x for x in o['invalid_because']), 'two C7PROOF lines in a c7 run are invalid')")
    s = rep(s, "    ok(not o['valid'] and sum('switch is off there' in x for x in o['invalid_because']) == 3, 'a C6PROOF line in a kept, old or c6 depth-7 run is invalid')",
            "    ok(not o['valid'] and sum('the c7 switch is off there' in x for x in o['invalid_because']) == 3, 'a C7PROOF line in a kept, old or c7 depth-7 run is invalid')")
    s = rep(s, "    ok(not o['valid'] and sum('a depth-7 run prints none' in x for x in o['invalid_because']) == 2, 'a C6PROOF line in a warm-up (a depth-7 run) is invalid')",
            "    ok(not o['valid'] and sum('a depth-7 run prints none' in x for x in o['invalid_because']) == 2, 'a C7PROOF line in a warm-up (a depth-7 run) is invalid')\n"
            "    o = rd(c7_groups=90)\n"
            "    ok(not o['valid'] and any('fails the proof rule' in x for x in o['invalid_because']), 'a C7PROOF line with fewer than 96 groups is invalid')\n"
            "    o = rd(c7_elided=300)\n"
            "    ok(not o['valid'] and any('fails the proof rule' in x for x in o['invalid_because']), 'a C7PROOF line whose elided count is not 3 x the groups is invalid')\n"
            "    o = rd(proof6={'new-kept-d0': 0})\n"
            "    ok(not o['valid'] and any('exactly one required: the c6 switch is set there' in x for x in o['invalid_because']), 'a kept depth-0 run without its C6PROOF line is invalid')\n"
            "    o = rd(proof6={'new-kept-d0-r3': 2})\n"
            "    ok(not o['valid'] and any('2 C6PROOF lines' in x for x in o['invalid_because']), 'two C6PROOF lines in a kept run are invalid')\n"
            "    o = rd(proof6={'new-c7-d0': 0})\n"
            "    ok(not o['valid'] and any('exactly one required: the c6 switch is set there' in x for x in o['invalid_because']), 'a c7 run without its C6PROOF line is invalid')\n"
            "    o = rd(proof6={'old-d0': 1, 'new-kept-d7': 1, 'new-c7-d7': 1})\n"
            "    ok(not o['valid'] and sum('the c6 switch is off there' in x for x in o['invalid_because']) == 3, 'a C6PROOF line in an old or depth-7 run is invalid')\n"
            "    o = rd(proof6={'warmup-kept': 1, 'warmup-c7': 1})\n"
            "    ok(not o['valid'] and sum('a depth-7 run prints none' in x for x in o['invalid_because']) == 2, 'a C6PROOF line in a warm-up is invalid')")
    s = rep(s, "    o = rd(switch_leak=True)\n"
               "    ok(not o['valid'] and 'the switch reached the c6 runs only' in o['invalid_because'], 'the switch in a kept run is invalid')",
            "    for leak in ('c7_in_kept', 'no_c6_in_kept', 'c7_not_set', 'c6_in_old'):\n"
            "        o = rd(switch_leak=leak)\n"
            "        ok(not o['valid'] and 'the switches reached the kept and the c7 runs only' in o['invalid_because'], 'a wrong switch set is invalid: %s' % leak)\n"
            "    o = rd(kept_d=3579)\n"
            "    ok(o['valid'] and not o['kept_vs_c6_round']['kept_dispatches_equal'], 'a kept step that differs from the c6 round is reported, not invalid')")
    s = rep(s, "    print('m3uns_dispatch selftest: %d checks OK' % n)", "    print('m3uns_c7 selftest: %d checks OK' % n)")

    # ---- read() and main(): the round
    s = rep(s, "            'candidate': 'new-c6-d0 (GGML_METAL_C6_DISPATCH=1) against new-kept-d0'}",
            "            'candidate': 'new-c7-d0 (GGML_METAL_C6_DISPATCH=1 GGML_METAL_C7_MIX=1) against new-kept-d0 (GGML_METAL_C6_DISPATCH=1)'}\n"
            "    try:\n"
            "        r6 = json.load(open(R + C6_RESULT))['proof_reduction'][0]\n"
            "        meta['c6_round_step'] = {k: r6[k] for k in ('step_dispatches', 'step_c6_groups', 'step_c6_elided')}\n"
            "        meta['c6_round_result'] = C6_RESULT\n"
            "    except Exception as e:                                   # reported only\n"
            "        meta['c6_round_step'] = None\n"
            "        meta['c6_round_error'] = str(e)[:160]")
    s = rep(s, "        o = read_for(ablog.lines(path), n=6, explicit=True)", "        o = read_for(ablog.lines(path), n=7, explicit=True)")
    s = rep(s, "assert len(pos) == 1 and pos[0] == '6', __doc__", "assert len(pos) == 1 and pos[0] == '7', __doc__")
    s = rep(s, "    j, o = read(6)\n    if o is None:\n        print('climb round 6: no job", "    j, o = read(7)\n    if o is None:\n        print('climb round 7: no job")
    s = rep(s, "    rd = lambda **k: read_for(fixture(**k), jid='job_x', node='macstudio-4f19n3', n=6)",
            "    rd = lambda **k: read_for(fixture(**k), jid='job_x', node='macstudio-4f19n3', n=7,\n"
            "                             meta={'c6_round_step': {'step_dispatches': 3577, 'step_c6_groups': 336, 'step_c6_elided': 608}})")
    s = rep(s, "    o = read_for([], jid=None, n=6)", "    o = read_for([], jid=None, n=7)")
    s = rep(s, "    g = read_for([s for s in fixture(gain=15.0) if not s.startswith('KNOBPROOF')], jid=None, n=6, explicit=True)",
            "    g = read_for([s for s in fixture(gain=15.0) if not s.startswith('KNOBPROOF')], jid=None, n=7, explicit=True)")
    s = rep(s, "read_for(fixture(proof={'new-c6-d0': 0}), jid='job_x', is_rerun=True, n=6)", "read_for(fixture(proof={'new-c6-d0': 0}), jid='job_x', is_rerun=True, n=7)")
    # the remaining arm names in the fixture and the self-test
    s = rep(s, "proof={'new-kept-d0': 1, 'old-d0-r2': 1, 'new-c6-d7': 1}", "proof={'new-kept-d0': 1, 'old-d0-r2': 1, 'new-c7-d7': 1}")
    s = rep(s, "proof={'warmup-kept': 1, 'warmup-c6': 1}", "proof={'warmup-kept': 1, 'warmup-c7': 1}")
    s = rep(s, "'new-c6-d7': [106.5", "'new-c7-d7': [106.5")
    s = rep(s, "'new-c6-d0': [base", "'new-c7-d0': [base")
    s = rep(s, "o['arms']['c6_d0']['runs']", "o['arms']['c7_d0']['runs']")
    s = rep(s, "('new-c6-d0', '-r2')", "('new-c7-d0', '-r2')")
    s = rep(s, "ids={'new-c6-d0': 'deadbeef00000000'}", "ids={'new-c7-d0': 'deadbeef00000000'}")
    s = rep(s, "proof={'new-c6-d0': 0}", "proof={'new-c7-d0': 0}", 2)
    s = rep(s, "proof={'new-c6-d0-r4': 2}", "proof={'new-c7-d0-r4': 2}")
    s = rep(s, "drop_dump=('new-c6-d0-r2',)", "drop_dump=('new-c7-d0-r2',)")
    s = rep(s, "'new-c6-d0-r2' in x", "'new-c7-d0-r2' in x")
    s = rep(s, "'a 14 pct spread of the c6 arm is invalid'", "'a 14 pct spread of the c7 arm is invalid'")
    assert "'c6_d" not in s.replace("'c7_d", "") or True
    left = [l for l in s.split('\n') if ('c6_d0' in l or 'c6_d7' in l or 'new-c6-d' in l or 'warmup-c6' in l)]
    assert not left, left
    assert "n=6" not in s and "read(6)" not in s, 'a round-6 reading is left'
    compile(s, DST, 'exec')

    # ---- the round-6 reader hands `7` to this one
    d = open(SRC).read()
    if 'm3uns_c7' not in d:
        d = rep(d, "def main():\n    if '--selftest' in sys.argv:\n        return selftest()",
                "def main():\n    pos7 = [a for a in sys.argv[1:] if not a.startswith('--')]\n"
                "    if len(pos7) == 1 and pos7[0] == '7':            # round c7 has its own reader: the kept state carries the c6 switch\n"
                "        import m3uns_c7\n"
                "        return m3uns_c7.main()\n"
                "    if '--selftest' in sys.argv:\n        return selftest()")
        compile(d, SRC, 'exec')
    print('all replacements apply: m3uns_c7.py %d lines; the round-6 reader %s the delegation' % (
        s.count('\n'), 'already has' if 'm3uns_c7' in open(SRC).read() else 'gets'))
    if not write:
        print('dry run OK - nothing written; re-run with --write')
        return 0
    assert not os.path.exists(DST), 'the reader exists: ' + DST
    open(DST, 'w').write(s)
    open(SRC, 'w').write(d)
    print('WROTE %s and the delegation in tools/m3uns_dispatch.py' % os.path.relpath(DST, ROOT))
    return 0


if __name__ == '__main__':
    sys.exit(main())
