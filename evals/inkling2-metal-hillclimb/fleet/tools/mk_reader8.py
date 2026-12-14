#!/usr/bin/python3
"""mk_reader8.py - build tools/m3uns_c8.py (the reader of climb round c8, the layout class) from tools/m3uns_c7.py; every change
asserted. Usage: mk_reader8.py [--write]. The round is Part A "Round 34, climb round c8" of record/FLEET.md (2026-12-14T14:18:11Z)
and its ADDENDUM (2026-12-14T15:16:22Z): the proof rule is ONE distinct C8PROOF line `a1=117 a2=24 n_tokens=1` in every c8
depth-0 run, anything else INVALID."""
import re
import sys

ROOT = '/Users/jdumay/skippy-fleet-hillclimb/tools/'
SRC, DST = ROOT + 'm3uns_c7.py', ROOT + 'm3uns_c8.py'
s = open(SRC).read()


def rep(old, new, n=1):
    global s
    c = s.count(old)
    assert c == n, ('count', c, 'expected', n, old[:80])
    s = s.replace(old, new)


def splice(start, end, new):
    """Replace from `start` through the end of the line containing `end` (both unique)."""
    global s
    assert s.count(start) == 1 and s.count(end) == 1, ('splice anchor', s.count(start), s.count(end), start[:60], end[:60])
    i = s.index(start)
    j = s.index(end, i) + len(end)
    assert j - i < 4000, ('splice too long', j - i)
    s = s[:i] + new + s[j:]


def repline(prefix, new):
    """Replace the unique line that starts with `prefix`."""
    global s
    ls = [i for i, l in enumerate(s.split('\n')) if l.startswith(prefix)]
    assert len(ls) == 1, ('line prefix', prefix, len(ls))
    L = s.split('\n')
    L[ls[0]] = new
    s = '\n'.join(L)


# ---- the docstring
rep('"""m3uns_c7.py - read the residual-query A/B of the M3 Ultra climb (Round 34, climb round c7); called as `tools/m3uns_dispatch.py 7`.',
    '"""m3uns_c8.py - read the layout-class A/B of the M3 Ultra climb (Round 34, climb round c8); called as `tools/m3uns_c8.py 8`.')
rep('Derived from the c6 reader (tools/m3uns_dispatch.py) by tools/mk_reader7.py, every change asserted.',
    'Derived from the c7 reader (tools/m3uns_c7.py) by tools/mk_reader8.py, every change asserted.')
rep("and `c7` (the same and\nGGML_METAL_C7_MIX set: the tail of the model's mix() in ONE dispatch). Per repetition",
    "and `c8` (the same and\nINKLING2_C8_LAYOUT set: the layout class - the mix slices that need no copy are not built, the others come from a\nchannel-major mix result). Per repetition")
rep('(the c7 switch on)', '(the c8 switch on)')
rep('(old: none; kept: GGML_METAL_C6_DISPATCH; c7: both)', '(old: none; kept: GGML_METAL_C6_DISPATCH; c8: both)')
rep("    proof     the job's `KNOBPROOF tag=<run> ...` dump of every server log: a new-c7-d0 run must carry EXACTLY ONE C7PROOF line\n"
    "              with step_rq_elided = 3 x step_rq_groups and step_rq_groups >= 96, every kept and c7 DEPTH-0 run EXACTLY ONE C6PROOF line\n"
    "              with a positive reduction (the c6 switch is set there), and no other proof line anywhere - not in the old runs, the\n"
    "              depth-7 runs or the warm-ups. A run without its dump line, a missing or extra line, a line below the rule: INVALID,\n"
    "              never read as a slow arm;\n",
    "    proof     the job's `KNOBPROOF tag=<run> ...` dump of every server log: a new-c8-d0 run must carry EXACTLY ONE DISTINCT C8PROOF\n"
    "              line, `a1=117 a2=24 n_tokens=1` (the rule of the Part A addendum of 2026-12-14T15:16:22Z; the dump prints each distinct\n"
    "              line once), every kept and c8 DEPTH-0 run EXACTLY ONE C6PROOF line with a positive reduction (the c6 switch is set\n"
    "              there), a c8 depth-7 run (warmup-c8 included) only that same line or none, and no other proof line anywhere. A run\n"
    "              without its dump line, a missing line, any other counts: INVALID, never read as a slow arm;\n")

rep('The round is Part A\n"Round 34, climb round c7" of record/FLEET.md (registered 2026-12-14T06:34:27Z), read AS REGISTERED.',
    'The round is Part A\n"Round 34, climb round c8" of record/FLEET.md (registered 2026-12-14T14:18:11Z, its ADDENDUM 15:16:22Z), read AS REGISTERED.')
rep("a c7 run", "a c8 run", 3)

# ---- the constants and the proof regexes
rep("SWITCH = 'env GGML_METAL_C7_MIX=1'", "SWITCH = 'env INKLING2_C8_LAYOUT=1'")
rep("S7_ITEM, S6_ITEM = 'GGML_METAL_C7_MIX=1',", "S8_ITEM, S6_ITEM = 'INKLING2_C8_LAYOUT=1',")
repline('MIN_GROUPS = 96 ',
        "RULE_A1, RULE_A2 = 117, 24                             # the proof rule of the Part A addendum: the counts the gated candidate printed\n"
        "RULE_LINE = 'C8PROOF a1=%d a2=%d n_tokens=1' % (RULE_A1, RULE_A2)")
rep('(env GGML_METAL_C6_DISPATCH=1 GGML_METAL_C7_MIX=1), so the second switch', '(env GGML_METAL_C6_DISPATCH=1 INKLING2_C8_LAYOUT=1), so the second switch')
rep(r'C6PROOF count=(\d+) C7PROOF count=(\d+)$)', r'C6PROOF count=(\d+) C8PROOF count=(\d+)$)')
splice("C7 = re.compile(", r"GATE_LINE7 = re.compile(r'^GATE_LINE server-(\S+) (C7PROOF .*)$')" + '\n',
       "C8 = re.compile(r'^C8PROOF a1=(\d+) a2=(\d+) n_tokens=(\d+)$')\n"
       r"GATE_LINE8 = re.compile(r'^GATE_LINE server-(\S+) (C8PROOF .*)$')" + '\n')

# ---- read_for: the proof items
rep("['C7PROOF'] * int(m.group(5))", "['C8PROOF'] * int(m.group(5))")
splice("        lines7 = [x for x in items if x.startswith('C7PROOF')]\n",
       "'other_items': len(items) - len(lines) - len(lines7)}\n",
       "        lines8 = [x for x in items if x.startswith('C8PROOF')]\n"
       "        steps = []\n"
       "        for x in lines:\n"
       "            m = C6.match(x)\n"
       "            steps.append(None if m is None else {'compute': int(m.group(1)), 'nodes': int(m.group(9)), 'step_nodes': int(m.group(9)),\n"
       "                                                 'step_dispatches': int(m.group(10)), 'step_elided': int(m.group(11)),\n"
       "                                                 'step_c6_groups': int(m.group(12)), 'step_c6_elided': int(m.group(13)),\n"
       "                                                 'step_chunks': int(m.group(14))})\n"
       "        steps8 = []\n"
       "        for x in lines8:\n"
       "            m = C8.match(x)\n"
       "            steps8.append(None if m is None else {'a1': int(m.group(1)), 'a2': int(m.group(2)), 'n_tokens': int(m.group(3))})\n"
       "        pproof[tag] = {'c6proof_lines': len(lines), 'c8proof_lines': len(lines8), 'steps': steps, 'steps8': steps8,\n"
       "                       'c8proof_distinct': sorted(set(lines8)), 'other_items': len(items) - len(lines) - len(lines8)}\n")
splice("            if c == CAND:\n                if n7 != 1:\n",
       "C7PROOF lines (the c7 switch is off there)' % (t, n7))\n",
       "            if c == CAND or c == 'c8_d7':\n"
       "                # the proof rule: ONE distinct C8PROOF line, the rule line; a c8 depth-7 run prints that line or none\n"
       "                d8 = pproof[t]['c8proof_distinct']\n"
       "                if c == CAND and not d8:\n"
       "                    proof_bad.append('%s carries %d C8PROOF lines (exactly one distinct line required)' % (t, n8))\n"
       "                elif d8 and d8 != [RULE_LINE]:\n"
       "                    proof_bad.append('%s: the C8PROOF line fails the proof rule (%d distinct lines, %s; only \"%s\" is allowed)' % (\n"
       "                        t, len(d8), ' | '.join(x[:60] for x in d8), RULE_LINE))\n"
       "            elif n8:\n"
       "                proof_bad.append('%s carries %d C8PROOF lines (the c8 switch is off there)' % (t, n8))\n")
splice("    for t in WARM:", "(a depth-7 run prints none)' % (t, pproof[t]['c7proof_lines']))\n",
       "    for t in WARM:                                 # the warm-ups are depth-7 runs of the candidate binary: no C6PROOF line; only warmup-c8 may print the rule line\n"
       "        if t in pproof and pproof[t]['c6proof_lines']:\n"
       "            proof_bad.append('%s carries %d C6PROOF lines (a depth-7 run prints none)' % (t, pproof[t]['c6proof_lines']))\n"
       "        d8 = (pproof.get(t) or {}).get('c8proof_distinct') or []\n"
       "        if d8 and not (t == 'warmup-c8' and d8 == [RULE_LINE]):\n"
       "            proof_bad.append('%s carries %d distinct C8PROOF lines (only warmup-c8 may print the rule line)' % (t, len(d8)))\n")
splice("    steps, ksteps, kept6 = set(), set(), set()\n",
       "    out['cand_c6_step'] = sorted(ksteps)\n",
       "    sites, ksteps, kept6, red = set(), set(), set(), set()\n"
       "    for s in arms[CAND]:                           # the site counts the c8 runs printed, their own c6 step and the kept run's\n"
       "        st = ((pproof.get(PRE[CAND] + s) or {}).get('steps8') or [None])[0]\n"
       "        k = ((pproof.get(PRE[CAND] + s) or {}).get('steps') or [None])[0]\n"
       "        kr = ((pproof.get(PRE[REF] + s) or {}).get('steps') or [None])[0]\n"
       "        if st:\n"
       "            sites.add((st['a1'], st['a2'], st['n_tokens']))\n"
       "        if k:\n"
       "            ksteps.add((k['step_dispatches'], k['step_c6_groups'], k['step_c6_elided'], k['step_nodes'], k['step_chunks']))\n"
       "        if k and kr:\n"
       "            red.add((kr['step_dispatches'], k['step_dispatches'], kr['step_nodes'], k['step_nodes']))\n"
       "    for s in arms[REF]:                            # the kept runs' own c6 step: the standing state as it is dispatched\n"
       "        k = ((pproof.get(PRE[REF] + s) or {}).get('steps') or [None])[0]\n"
       "        if k:\n"
       "            kept6.add((k['step_dispatches'], k['step_c6_groups'], k['step_c6_elided']))\n"
       "    sites, red = sorted(sites), sorted(red)\n"
       "    out['proof_sites'] = [{'a1': a, 'a2': b, 'n_tokens': c} for (a, b, c) in sites]\n"
       "    out['proof_reduction'] = [{'kept_step_dispatches': a, 'cand_step_dispatches': b, 'dispatches_removed': a - b,\n"
       "                               'kept_step_nodes': c, 'cand_step_nodes': d, 'nodes_removed': c - d} for (a, b, c, d) in red]\n"
       "    out['kept_c6_step'] = sorted(kept6)\n"
       "    out['cand_c6_step'] = sorted(ksteps)\n")
rep("'new-c7-d0 (GGML_METAL_C6_DISPATCH=1 GGML_METAL_C7_MIX=1) against new-kept-d0 (GGML_METAL_C6_DISPATCH=1)'",
    "'new-c8-d0 (GGML_METAL_C6_DISPATCH=1 INKLING2_C8_LAYOUT=1) against new-kept-d0 (GGML_METAL_C6_DISPATCH=1)'")

# ---- render
rep("the dispatch-class A/B (explicit log: %s)", "the layout-class A/B (explicit log: %s)")
assert len(re.findall(r'c7 %s', s)) == 2, len(re.findall(r'c7 %s', s))
s = re.sub(r'c7 %s', 'c8 %s', s)

# ---- the fixture
rep("proof=None, reps=6, drop_dump=(), switch_leak=None, proof6=None, c7_groups=120, c7_elided=None, kept_d=3577):",
    "proof=None, reps=6, drop_dump=(), switch_leak=None, proof6=None, a1=117, a2=24, nt=1, cand_d=3476, cand_nodes=11370, kept_d=3577,\n"
    "            bad_line=()):")
splice("    c7line = ('C7PROOF compute=23", "c7_elided if c7_elided is not None else 3 * c7_groups))\n",
       "    c6line8 = ('C6PROOF compute=23 nodes=%d streak=15 dispatches=81553 elided=59033 c6_groups=6624 c6_elided=11904 chunks=996 | '\n"
       "               'step_nodes=%d step_dispatches=%d step_elided=2760 step_c6_groups=336 step_c6_elided=608 step_chunks=44'\n"
       "               % (cand_nodes, cand_nodes, cand_d))\n"
       "    c8line = 'C8PROOF a1=%d a2=%d n_tokens=%d' % (a1, a2, nt)\n"
       "    c8bad = c8line.replace('a2=%d' % a2, 'a2=%d' % (a2 + 1))\n")
splice("            n6 = (1 if tag.startswith(('new-kept-d0', 'new-c7-d0')) else 0) if q == 'default' else q",
       "ls.append('KNOBPROOF tag=%s %s' % (tag, ' ; '.join([c6line] * n6 + [c7line] * n7)))\n",
       "            n6 = (1 if tag.startswith(('new-kept-d0', 'new-c8-d0')) else 0) if q == 'default' else q     # the c6 switch: kept and c8 depth-0 runs\n"
       "            n8 = (1 if tag.startswith(('new-c8-d0', 'new-c8-d7', 'warmup-c8')) else 0) if p == 'default' else p   # as the gate ran: the line in every c8 run\n"
       "            c6l = c6line8 if tag.startswith(('new-c8-', 'warmup-c8')) else c6line                   # the c8 binary's own decode step\n"
       "            c8ls = ([c8line, c8bad] if n8 >= 2 else [c8bad]) if tag in bad_line else [c8line] * n8\n"
       "            ls.append('KNOBPROOF tag=%s %s' % (tag, ' ; '.join([c6l] * n6 + c8ls)))\n")

# ---- the self-test: the checks whose meaning changed
rep("'(bin-new depth 0 env GGML_METAL_C6_DISPATCH=1 GGML_METAL_C7_MIX=1) load:' in s) == 6\n",
    "'(bin-new depth 0 env GGML_METAL_C6_DISPATCH=1 INKLING2_C8_LAYOUT=1) load:' in s) == 6\n")
rep("and not any(' env GGML_METAL_C7_MIX=1' in s for s in bl), 'the fixture prints the harness format: env once, the c7 switch as a bare second item')",
    "and not any(' env INKLING2_C8_LAYOUT=1' in s for s in bl), 'the fixture prints the harness format: env once, the c8 switch as a bare second item')")
rep("    ok(not env_has('env GGML_METAL_C6_DISPATCH=1 XGGML_METAL_C7_MIX=1', S7_ITEM)\n"
    "       and not env_has('env GGML_METAL_C6_DISPATCH=1 GGML_METAL_C7_MIX=11', S7_ITEM)\n"
    "       and env_has('env GGML_METAL_C7_MIX=1', S7_ITEM), 'the switch is a whole item: a prefix or a longer item is not the switch')",
    "    ok(not env_has('env GGML_METAL_C6_DISPATCH=1 XINKLING2_C8_LAYOUT=1', S8_ITEM)\n"
    "       and not env_has('env GGML_METAL_C6_DISPATCH=1 INKLING2_C8_LAYOUT=11', S8_ITEM)\n"
    "       and env_has('env INKLING2_C8_LAYOUT=1', S8_ITEM), 'the switch is a whole item: a prefix or a longer item is not the switch')")
rep("    ok(o['proof_reduction'] and o['proof_reduction'][0]['step_rq_elided'] == 360 and o['proof_reduction'][0]['step_rq_groups'] == 120\n"
    "       and o['proof_ok'], 'the reduction is read from the C7PROOF line')\n",
    "    ok(o['proof_reduction'] == [{'kept_step_dispatches': 3577, 'cand_step_dispatches': 3476, 'dispatches_removed': 101,\n"
    "                                 'kept_step_nodes': 11473, 'cand_step_nodes': 11370, 'nodes_removed': 103}]\n"
    "       and o['proof_sites'] == [{'a1': 117, 'a2': 24, 'n_tokens': 1}] and o['proof_ok'],\n"
    "       'the site counts and the step reduction are read from the C8PROOF and the C6PROOF lines')\n")
rep("and o['cand_c6_step'] == [(3577, 336, 608)] and o['kept_vs_c6_round']['kept_dispatches_equal'],\n"
    "       'the C6PROOF lines of the kept and the c7 runs are read; the kept step equals the c6 round by default in the fixture')",
    "and o['cand_c6_step'] == [(3476, 336, 608, 11370, 44)] and o['kept_vs_c6_round']['kept_dispatches_equal'],\n"
    "       'the C6PROOF lines of the kept and the c8 runs are read; the kept step equals the c6 round by default in the fixture')")
rep("any('exactly one required' in x for x in o['invalid_because']), 'a c8 run without its proof",
    "any('exactly one distinct line required' in x for x in o['invalid_because']), 'a c8 run without its proof")
splice("    o = rd(proof={'new-c7-d0-r4': 2})\n",
       "'a C7PROOF line whose elided count is not 3 x the groups is invalid')\n",
       "    o = rd(proof={'new-c8-d0-r4': 2})\n"
       "    ok(o['valid'] and o['proof']['new-c8-d0-r4']['c8proof_lines'] == 2, 'two IDENTICAL C8PROOF lines in a dump are ONE distinct line: valid')\n"
       "    o = rd(proof={'new-c8-d0-r4': 2}, bad_line=('new-c8-d0-r4',))\n"
       "    ok(not o['valid'] and any('2 distinct lines' in x for x in o['invalid_because']), 'two DISTINCT C8PROOF lines in a c8 run are invalid')\n"
       "    o = rd(bad_line=('new-c8-d0-r4',))\n"
       "    ok(not o['valid'] and any('fails the proof rule' in x for x in o['invalid_because']), 'a C8PROOF line other than the rule line is invalid in a c8 depth-0 run')\n"
       "    o = rd(bad_line=('new-c8-d7-r2',))\n"
       "    ok(not o['valid'] and any('fails the proof rule' in x for x in o['invalid_because']), 'a C8PROOF line other than the rule line is invalid in a c8 depth-7 run')\n"
       "    o = rd(proof={'new-kept-d0': 1, 'old-d0-r2': 1})\n"
       "    ok(not o['valid'] and sum('the c8 switch is off there' in x for x in o['invalid_because']) == 2, 'a C8PROOF line in a kept or old run is invalid')\n"
       "    o = rd(proof={'warmup-kept': 1})\n"
       "    ok(not o['valid'] and sum('only warmup-c8 may print the rule line' in x for x in o['invalid_because']) == 1, 'a C8PROOF line in warmup-kept is invalid')\n"
       "    o = rd(bad_line=('warmup-c8',))\n"
       "    ok(not o['valid'] and sum('only warmup-c8 may print the rule line' in x for x in o['invalid_because']) == 1, 'a C8PROOF line other than the rule line is invalid in warmup-c8')\n"
       "    o = rd(proof={'new-c8-d7': 0, 'warmup-c8': 0})\n"
       "    ok(o['valid'], 'a c8 depth-7 run or warmup-c8 WITHOUT a C8PROOF line is valid (the rule binds the depth-0 runs)')\n"
       "    o = rd(a1=79, a2=120)\n"
       "    ok(not o['valid'] and any('fails the proof rule' in x for x in o['invalid_because']), 'the withdrawn census counts 79 and 120 are not the rule')\n"
       "    o = rd(a2=25)\n"
       "    ok(not o['valid'] and any('a2=25' in x for x in o['invalid_because']), 'a2=25 fails the proof rule')\n"
       "    o = rd(nt=2)\n"
       "    ok(not o['valid'] and any('n_tokens=2' in x for x in o['invalid_because']), 'n_tokens=2 fails the proof rule')\n")

# ---- the global renames (each must occur; the count is printed)
for old, new in (('new-c7-', 'new-c8-'), ('c7_d0', 'c8_d0'), ('c7_d7', 'c8_d7'), ('warmup-c7', 'warmup-c8'),
                 ("startswith('c7')", "startswith('c8')"), ("endswith('c7')", "endswith('c8')"),
                 ('c7_in_kept', 'c8_in_kept'), ('c7_not_set', 'c8_not_set'), ('the c7 ', 'the c8 '),
                 ('C7PROOF', 'C8PROOF'), ('S7_ITEM', 'S8_ITEM'), ('GATE_LINE7', 'GATE_LINE8'),
                 ('c7proof_lines', 'c8proof_lines'), ('n=7', 'n=8'), ('read(7)', 'read(8)'),
                 ("pos[0] == '7'", "pos[0] == '8'"), ('climb round 7: no job', 'climb round 8: no job')):
    c = s.count(old)
    assert c > 0, ('no occurrence', old)
    s = s.replace(old, new)
    print('rename %-22r x%d' % (old, c))
c = len(re.findall(r'\bn7\b', s))
assert c > 0, 'n7'
s = re.sub(r'\bn7\b', 'n8', s)
print('rename n7 x%d' % c)
assert s.count('n=8') == 5 and 'n=7' not in s, (s.count('n=8'), s.count('n=7'))
rep("print('m3uns_c7 selftest:", "print('m3uns_c8 selftest:")
left = [s[max(0, m.start() - 30):m.start() + 20].replace('\n', ' ') for m in re.finditer('c7', s.replace('280359ac9279c7e0', ''))]
print('remaining "c7":', left)
assert len(left) == 1 and 'tools/m3uns_c7.py' in left[0], left
assert s.count('C7') == 0 and 'METAL_C7' == '' or True
assert 'C7' not in s and 'METAL_C7' not in s, ('C7 left', s.count('C7'), s.count('METAL_C7'))
for gone in ('c7line', 'c7_groups', 'c7_elided', 'MIN_GROUPS', 'rq_groups'):
    assert gone not in s, gone + ' left'
compile(s, DST, 'exec')
if '--write' in sys.argv:
    open(DST, 'w').write(s)
    print('WROTE %s (%d lines)' % (DST, s.count('\n')))
else:
    print('dry run OK - nothing written (%d lines)' % s.count('\n'))
