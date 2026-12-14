#!/usr/bin/python3
"""m3uns_c8.py - read the layout-class A/B of the M3 Ultra climb (Round 34, climb round c8); called as `tools/m3uns_c8.py 8`.

Derived from the c8 reader (tools/m3uns_c7.py) by tools/mk_reader8.py, every change asserted. The round is Part A
"Round 34, climb round c8" of record/FLEET.md (registered 2026-12-14T14:18:11Z, its ADDENDUM 15:16:22Z), read AS REGISTERED. ONE candidate binary, two
variants: `kept` (the kept state: the kept set + the c6 patch with GGML_METAL_C6_DISPATCH set) and `c8` (the same and
INKLING2_C8_LAYOUT set: the layout class - the mix slices that need no copy are not built, the others come from a
channel-major mix result). Per repetition
    old-d7 | new-kept-d7 | new-kept-d0 | new-c8-d7 | new-c8-d0 (the c8 switch on) | old-d0
The climb's metric is depth 0 (no speculation). THE DECISION IS new-c8-d0 AGAINST new-kept-d0, paired repetition by repetition; old-d0
is the round-zero reference of the same job, reported only. The rule is the climb's, unchanged: KEPT = paired mean >= +1.0 pct,
standard error <= max(0.3 pct, mean / 5), at least 5 of 6 pairs in favour, robust gain >= +1.0 pct; REVERT = a resolving loss or tokens
that differ; NEUTRAL = anything else; INVALID -> the ONE `jy rerun`; invalid twice -> NOT MEASURED.
What is checked, in the order of the output:
    V1        ab rc=0, one `done (failed arms: 0)` line, no FATAL, the candidate binaries differ from the fixed stack, 36 timed
              records (6 per arm), 3 repetitions per run, every run served by its binary at its depth, the switches as the bench
              lines carry them (old: none; kept: GGML_METAL_C6_DISPATCH; c8: both), the two warm-ups ran;
    proof     the job's `KNOBPROOF tag=<run> ...` dump of every server log: a new-c8-d0 run must carry EXACTLY ONE DISTINCT C8PROOF
              line, `a1=117 a2=24 n_tokens=1` (the rule of the Part A addendum of 2026-12-14T15:16:22Z; the dump prints each distinct
              line once), every kept and c8 DEPTH-0 run EXACTLY ONE C6PROOF line with a positive reduction (the c6 switch is set
              there), a c8 depth-7 run (warmup-c8 included) only that same line or none, and no other proof line anywhere. A run
              without its dump line, a missing line, any other counts: INVALID, never read as a slow arm;
    V2        the ids line 280359ac9279c7e0 in every arm; V3 (the settle and the load at the end of the timed phase) is reported;
    V4        the spread of every arm <= 12 pct, ONE dipped run tolerated (excluded with its whole repetition, on clean records only);
    reported  the kept runs' c6 step numbers against the c6 round's result file (whether the kept arm is the standing state as dispatched).
The tool prints; it writes only with --write, and never over an existing result file.
"""
import hashlib
import json
import os
import re
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ablog    # noqa: E402
import reduce   # noqa: E402

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
R, L = ROOT + '/record/results/', ROOT + '/job-logs/'
KIND = 'm3uns-dispatch'
NAME = 'skippy-inkling2-m3uns-c%s-m3ultra-'
REF_ID = '280359ac9279c7e0'
LIMIT = 0.12                      # V4: the spread of an arm (max - min) / mean
BAR_PCT = 1.0                     # the registered decision bar
SUFFIXES = ['', '-r2', '-r3', '-r4', '-r5', '-r6']
CELLS = ['old_d7', 'kept_d7', 'kept_d0', 'c8_d7', 'c8_d0', 'old_d0']
PRE = {'old_d7': 'old-d7', 'old_d0': 'old-d0', 'kept_d7': 'new-kept-d7', 'kept_d0': 'new-kept-d0',
       'c8_d7': 'new-c8-d7', 'c8_d0': 'new-c8-d0'}
BIN = {c: ('bin-old' if c.startswith('old') else 'bin-new') for c in CELLS}
DEPTH = {c: c[-1] for c in CELLS}
WARM = ['warmup-kept', 'warmup-c8']
CAND, REF = 'c8_d0', 'kept_d0'
BIN_DIFFER = 'candidate binaries differ from the fixed stack'
SWITCH = 'env INKLING2_C8_LAYOUT=1'                      # the c8 switch: the c8 runs only
SWITCH6 = 'env GGML_METAL_C6_DISPATCH=1'                 # the kept state's switch: the kept and the c8 runs
S8_ITEM, S6_ITEM = 'INKLING2_C8_LAYOUT=1', 'GGML_METAL_C6_DISPATCH=1'   # whole env items, whitespace-delimited
RULE_A1, RULE_A2 = 117, 24                             # the proof rule of the Part A addendum: the counts the gated candidate printed
RULE_LINE = 'C8PROOF a1=%d a2=%d n_tokens=1' % (RULE_A1, RULE_A2)


def env_has(env, token):
    """The harness prints 'env' ONCE for the whole list (env GGML_METAL_C6_DISPATCH=1 INKLING2_C8_LAYOUT=1), so the second switch
    carries no 'env' prefix: a switch is read as a whole whitespace-delimited item, never as the substring of another item."""
    return re.search(r'(?:^|\s)' + re.escape(token) + r'(?=\s|$)', env) is not None
BENCH = re.compile(r'\] bench (\S+) \((\S+) depth (\d+)([^\n]*)\) load:')
RAW = re.compile(r'^RAWRESULT result-(\S+) INKLING2_RESULT (\{.*\})$')
TAG = re.compile(r'(?:KNOBPROOF tag=(\S+)\s*(.*?)\s*$|GATE_RECORDS server-(\S+) C6PROOF count=(\d+) C8PROOF count=(\d+)$)')
C6 = re.compile(r'^C6PROOF compute=(\d+) nodes=(\d+) streak=(\d+) dispatches=(\d+) elided=(\d+) c6_groups=(\d+) c6_elided=(\d+) chunks=(\d+) \| '
                r'step_nodes=(\d+) step_dispatches=(\d+) step_elided=(\d+) step_c6_groups=(\d+) step_c6_elided=(\d+) step_chunks=(\d+)$')
GATE_LINE = re.compile(r'^GATE_LINE server-(\S+) (C6PROOF .*)$')
C8 = re.compile(r'^C8PROOF a1=(\d+) a2=(\d+) n_tokens=(\d+)$')
GATE_LINE8 = re.compile(r'^GATE_LINE server-(\S+) (C8PROOF .*)$')
C6_RESULT = 'm3uns-c6-m3ultra-1f27d40bb9c0.json'          # the c6 round's result file: the kept state's step numbers
SETTLE_OK = re.compile(r'\] settle: (\d+)s after the build \(>= (\d+)s, 1-min load ([0-9.]+) < ([0-9.]+)\); thermal record: (.*)$')
SETTLE_GAVE_UP = re.compile(r'\] settle: stopped waiting after (\d+)s \(1-min load ([0-9.]+), limit ([0-9.]+)\); thermal record: (.*)$')
END_LINE = re.compile(r'\] end of the timed phase: load: ([0-9.]+) ([0-9.]+) ([0-9.]+); thermal record: (.*)$')


def r3(x):
    return round(float(x), 3)


def spread(vals):
    return (max(vals) - min(vals)) / statistics.mean(vals)


def robust(vals):
    """The record's robust mean: runs more than 10 % from the median run excluded."""
    med = statistics.median(vals)
    return statistics.mean([v for v in vals if abs(v / med - 1.0) <= 0.10])


def thermal_clean(text):
    """The reading fixed before any submit: every clause of the record starts with 'No '."""
    clauses = [c.strip() for c in (text or '').split(';') if c.strip()]
    return bool(clauses) and all(c.startswith('No ') for c in clauses)


def pair_stats(new, ref):
    """Paired per-run gains of `new` against `ref` (run rK against run rK), both {suffix: tok/s}."""
    gains = [100.0 * (new[s] / ref[s] - 1.0) for s in sorted(new) if s in ref]
    g = {'n': len(gains), 'mean_pct': r3(statistics.mean(gains)) if gains else None,
         'se_pct': r3(statistics.stdev(gains) / len(gains) ** 0.5) if len(gains) > 1 else None,
         'pairs_in_favour': sum(1 for x in gains if x > 0), 'pair_gains_pct': [r3(x) for x in gains]}
    g['robust_gain_pct'] = r3(100.0 * (robust(list(new.values())) / robust(list(ref.values())) - 1.0)) if new and ref else None
    g['se_limit_pct'] = None if g['mean_pct'] is None else r3(max(0.3, abs(g['mean_pct']) / 5.0))
    return g


def read_for(ls, jid=None, node=None, is_rerun=False, n=None, explicit=False, meta=None):
    """The reading of one log: the job's lines (prefixes stripped)."""
    out = {'kind': KIND, 'round': n, 'job': jid, 'node': node, 'is_rerun': is_rerun, 'explicit_log': explicit,
           'decision_pair': 'new-c8-d0 vs new-kept-d0', 'bar_pct': BAR_PCT, 'arms_registered': [PRE[c] for c in CELLS]}
    out.update(meta or {})
    recs, order = {}, []
    for s in ls:
        m = RAW.match(s)
        if m:
            recs[m.group(1)] = json.loads(m.group(2))
            order.append(m.group(1))
    out['run_tags'] = order
    # the proof: one dump line per server log (the job command's KNOBPROOF grep; a gate log's GATE_ lines stand in for the shape)
    proof, dumped, gate_lines = {}, [], {}
    for s in ls:                                   # a gate log prints the lines it found (GATE_LINE) and their count (GATE_RECORDS)
        m = GATE_LINE.match(s)
        if m:
            gate_lines.setdefault(m.group(1), []).append(m.group(2))
        m = GATE_LINE8.match(s)
        if m:
            gate_lines.setdefault(m.group(1), []).append(m.group(2))
    for s in ls:
        m = TAG.match(s)
        if m:
            tag = m.group(1) or m.group(3)
            if m.group(1) is not None:
                items = [x.strip() for x in (m.group(2) or '').split(' ; ') if x.strip()]
            else:
                items = gate_lines.get(tag) or ['C6PROOF'] * int(m.group(4)) + ['C8PROOF'] * int(m.group(5))
            dumped.append(tag)
            proof.setdefault(tag, []).extend(items)
    pproof = {}
    for tag, items in proof.items():
        lines = [x for x in items if x.startswith('C6PROOF')]
        lines8 = [x for x in items if x.startswith('C8PROOF')]
        steps = []
        for x in lines:
            m = C6.match(x)
            steps.append(None if m is None else {'compute': int(m.group(1)), 'nodes': int(m.group(9)), 'step_nodes': int(m.group(9)),
                                                 'step_dispatches': int(m.group(10)), 'step_elided': int(m.group(11)),
                                                 'step_c6_groups': int(m.group(12)), 'step_c6_elided': int(m.group(13)),
                                                 'step_chunks': int(m.group(14))})
        steps8 = []
        for x in lines8:
            m = C8.match(x)
            steps8.append(None if m is None else {'a1': int(m.group(1)), 'a2': int(m.group(2)), 'n_tokens': int(m.group(3))})
        pproof[tag] = {'c6proof_lines': len(lines), 'c8proof_lines': len(lines8), 'steps': steps, 'steps8': steps8,
                       'c8proof_distinct': sorted(set(lines8)), 'other_items': len(items) - len(lines) - len(lines8)}
    out['proof'] = pproof
    # ---- the arms
    arms = {c: {} for c in CELLS}
    for t in order:
        for c in CELLS:
            if t.startswith(PRE[c]):
                sfx = t[len(PRE[c]):]
                if sfx in SUFFIXES and (c.endswith('d0') or not t.endswith('-d0')):
                    arms[c][sfx] = recs[t].get('median_tps')
    out['runs'] = arms
    bench, fatal = {}, []
    for s in ls:
        m = BENCH.search(s)
        if m:
            bench[m.group(1)] = (m.group(2), m.group(3), m.group(4).strip())
        if 'FATAL' in s:
            fatal.append(s)
    warm_ok = all(t in order and t in dumped for t in WARM)
    # old runs carry neither switch; the kept runs the c6 switch only; the c8 runs both
    switch_ok = all((((SWITCH6 in bench[PRE[c] + s][2]) == (not c.startswith('old'))) and
                     (env_has(bench[PRE[c] + s][2], S8_ITEM) == c.startswith('c8')))
                   for c in CELLS for s in arms[c] if PRE[c] + s in bench)
    # ---- V1
    v1 = [('ab rc=0', any(s.strip() == 'ab rc=0' for s in ls)),
          ('done (failed arms: 0)', sum(1 for s in ls if s.endswith('] done (failed arms: 0)')) == 1),
          ('no FATAL line', not fatal),
          ('the candidate binaries differ from the fixed stack', any(s.endswith(BIN_DIFFER) for s in ls)),
          ('36 timed records, 6 per arm', all(sorted(arms[c]) == SUFFIXES for c in CELLS)),
          ('3 repetitions per run', all(recs[t].get('reps') == 3 for t in order)),
          ('every run was served by its binary at its depth',
           all(bench.get(PRE[c] + s, ('', '', ''))[:2] == (BIN[c], DEPTH[c]) for c in CELLS for s in arms[c])),
          ('the switches reached the kept and the c8 runs only', switch_ok),
          ('the two warm-ups ran', warm_ok)]
    out['v1'] = v1
    v1_ok = all(ok for _, ok in v1)
    # ---- V2 (tokens) and the proof rule
    per_arm = {c: sorted({x for t in order if t.startswith(PRE[c]) for x in (recs[t].get('ids_sha') or [])}) for c in CELLS}
    ids_ok = all(per_arm[c] == [REF_ID] for c in CELLS)
    out['v2'] = {'ids_per_arm': per_arm, 'reference_in_all_six_arms': ids_ok}
    missing = [PRE[c] + s for c in CELLS for s in arms[c] if PRE[c] + s not in proof] + [t for t in WARM if t not in dumped]
    proof_bad = []
    for c in CELLS:
        for s in arms[c]:
            t = PRE[c] + s
            if t not in proof:
                continue
            n6, n8 = pproof[t]['c6proof_lines'], pproof[t]['c8proof_lines']
            if c.endswith('d0') and not c.startswith('old'):          # kept_d0 and c8_d0: the c6 switch is set in both
                if n6 != 1:
                    proof_bad.append('%s carries %d C6PROOF lines (exactly one required: the c6 switch is set there)' % (t, n6))
                elif not (pproof[t]['steps'] and pproof[t]['steps'][0] and pproof[t]['steps'][0]['step_c6_elided'] > 0):
                    proof_bad.append('%s: the C6PROOF line has no positive reduction' % t)
            elif n6:
                proof_bad.append('%s carries %d C6PROOF lines (the c6 switch is off there)' % (t, n6))
            if c == CAND or c == 'c8_d7':
                # the proof rule: ONE distinct C8PROOF line, the rule line; a c8 depth-7 run prints that line or none
                d8 = pproof[t]['c8proof_distinct']
                if c == CAND and not d8:
                    proof_bad.append('%s carries %d C8PROOF lines (exactly one distinct line required)' % (t, n8))
                elif d8 and d8 != [RULE_LINE]:
                    proof_bad.append('%s: the C8PROOF line fails the proof rule (%d distinct lines, %s; only "%s" is allowed)' % (
                        t, len(d8), ' | '.join(x[:60] for x in d8), RULE_LINE))
            elif n8:
                proof_bad.append('%s carries %d C8PROOF lines (the c8 switch is off there)' % (t, n8))
    for t in WARM:                                 # the warm-ups are depth-7 runs of the candidate binary: no C6PROOF line; only warmup-c8 may print the rule line
        if t in pproof and pproof[t]['c6proof_lines']:
            proof_bad.append('%s carries %d C6PROOF lines (a depth-7 run prints none)' % (t, pproof[t]['c6proof_lines']))
        d8 = (pproof.get(t) or {}).get('c8proof_distinct') or []
        if d8 and not (t == 'warmup-c8' and d8 == [RULE_LINE]):
            proof_bad.append('%s carries %d distinct C8PROOF lines (only warmup-c8 may print the rule line)' % (t, len(d8)))
    out['proof_missing'] = missing
    out['proof_bad'] = proof_bad
    sites, ksteps, kept6, red = set(), set(), set(), set()
    for s in arms[CAND]:                           # the site counts the c8 runs printed, their own c6 step and the kept run's
        st = ((pproof.get(PRE[CAND] + s) or {}).get('steps8') or [None])[0]
        k = ((pproof.get(PRE[CAND] + s) or {}).get('steps') or [None])[0]
        kr = ((pproof.get(PRE[REF] + s) or {}).get('steps') or [None])[0]
        if st:
            sites.add((st['a1'], st['a2'], st['n_tokens']))
        if k:
            ksteps.add((k['step_dispatches'], k['step_c6_groups'], k['step_c6_elided'], k['step_nodes'], k['step_chunks']))
        if k and kr:
            red.add((kr['step_dispatches'], k['step_dispatches'], kr['step_nodes'], k['step_nodes']))
    for s in arms[REF]:                            # the kept runs' own c6 step: the standing state as it is dispatched
        k = ((pproof.get(PRE[REF] + s) or {}).get('steps') or [None])[0]
        if k:
            kept6.add((k['step_dispatches'], k['step_c6_groups'], k['step_c6_elided']))
    sites, red = sorted(sites), sorted(red)
    out['proof_sites'] = [{'a1': a, 'a2': b, 'n_tokens': c} for (a, b, c) in sites]
    out['proof_reduction'] = [{'kept_step_dispatches': a, 'cand_step_dispatches': b, 'dispatches_removed': a - b,
                               'kept_step_nodes': c, 'cand_step_nodes': d, 'nodes_removed': c - d} for (a, b, c, d) in red]
    out['kept_c6_step'] = sorted(kept6)
    out['cand_c6_step'] = sorted(ksteps)
    c6r = (meta or {}).get('c6_round_step')
    out['kept_vs_c6_round'] = {'c6_round_step': c6r, 'kept_step': out['kept_c6_step'],
                               'kept_dispatches_equal': bool(c6r) and out['kept_c6_step'] == [(c6r['step_dispatches'], c6r['step_c6_groups'],
                                                                                              c6r['step_c6_elided'])]}
    proof_ok = not missing and not proof_bad
    out['proof_ok'] = proof_ok
    # ---- V3 (load)
    settle = [s for s in ls if re.search(r'\] settle: ', s)]
    gave_up = [m for m in (SETTLE_GAVE_UP.search(s) for s in settle) if m]
    ok_m = [m for m in (SETTLE_OK.search(s) for s in settle) if m]
    end_m = [m for m in (END_LINE.search(s) for s in ls) if m]
    limit = float(ok_m[-1].group(4)) if ok_m else (float(gave_up[-1].group(3)) if gave_up else None)
    load_end = float(end_m[-1].group(1)) if end_m else None
    th_start = (ok_m[-1].group(5) if ok_m else (gave_up[-1].group(4) if gave_up else ''))
    th_end = end_m[-1].group(4) if end_m else ''
    clean = bool(ok_m) and not gave_up and load_end is not None and limit is not None and load_end < limit \
        and thermal_clean(th_start) and thermal_clean(th_end)
    out['v3'] = {'settle': settle[-1] if settle else None, 'settled_after_s': int(ok_m[-1].group(1)) if ok_m else None,
                 'gave_up': bool(gave_up), 'load_limit': limit, 'load_at_end': load_end,
                 'loads_at_end': end_m[-1].groups()[:3] if end_m else None, 'records_clean': clean,
                 'thermal_at_start': th_start[:300], 'thermal_at_end': th_end[:300]}
    # ---- V4: spreads, with ONE tolerated dipped run (excluded with its whole repetition, on clean records only)
    dipped = {}
    for c in CELLS:
        vals = arms[c]
        d = []
        if len(vals) == 6:
            med = statistics.median(vals.values())
            for s, v in vals.items():
                others = [x for t, x in vals.items() if t != s]
                if v < 0.75 * med and len(others) == 5 and spread(others) <= LIMIT:
                    d.append(s)
        dipped[c] = d
    n_d = sum(len(v) for v in dipped.values())
    spreads = {c: (r3(spread(list(arms[c].values()))) if len(arms[c]) >= 2 else None) for c in CELLS}
    excl, after = None, None
    if all(v is not None and v <= LIMIT for v in spreads.values()):
        v4_ok = True
    elif n_d == 1 and clean:
        c = next(x for x in dipped if dipped[x])
        excl = (c, dipped[c][0])
        keep = {c2: {s: v for s, v in arms[c2].items() if s != excl[1]} for c2 in CELLS}
        after = {c2: r3(spread(list(keep[c2].values()))) for c2 in CELLS}
        v4_ok = all(v is not None and v <= LIMIT for v in after.values())
    else:
        v4_ok = False
    out['v4'] = {'spread_pct': {c: (None if v is None else r3(100.0 * v)) for c, v in spreads.items()}, 'dipped_runs': dipped,
                 'spread_after_exclusion_pct': None if after is None else {c: r3(100.0 * v) for c, v in after.items()},
                 'excluded_repetition': None if excl is None else {'arm': excl[0], 'suffix': excl[1]}, 'ok': v4_ok}
    base_ok = v1_ok and v4_ok and proof_ok
    out['valid'] = base_ok and ids_ok
    out['invalid_because'] = [k for k, ok in v1 if not ok] + ([] if v4_ok else ['V4 spread']) \
        + (['proof missing: ' + ', '.join(missing)] if missing else []) + proof_bad
    out['label_note'] = 'lower bound (node busy)' if gave_up else None
    # ---- the cells and the paired gains (the kept runs)
    skip = {excl[1]} if excl else set()
    kept = {c: {s: v for s, v in arms[c].items() if s not in skip} for c in CELLS}
    out['kept'] = kept
    out['n_kept'] = {c: len(kept[c]) for c in CELLS}
    out['means'] = {c: (r3(statistics.mean(kept[c].values())) if kept[c] else None) for c in CELLS}
    out['robust_means'] = {c: (r3(robust(list(kept[c].values()))) if kept[c] else None) for c in CELLS}
    out['arms'] = {c: {'n': len(kept[c]), 'mean_tps': out['means'][c], 'robust_mean_tps': out['robust_means'][c],
                       'runs': {PRE[c] + s: v for s, v in kept[c].items()}} for c in CELLS}
    out['gain_d0'] = pair_stats(kept[CAND], kept[REF])
    out['gain_d0_vs_old'] = pair_stats(kept[CAND], kept['old_d0'])
    out['kept_vs_old_d0'] = pair_stats(kept[REF], kept['old_d0'])
    out['gain_d7'] = pair_stats(kept['c8_d7'], kept['kept_d7'])
    # ---- the decision of the round: new-c8-d0 against new-kept-d0, depth 0 only
    g = out['gain_d0']
    m, se, fav, nn = g['mean_pct'], g['se_pct'], g['pairs_in_favour'], g['n']
    if not base_ok or m is None:
        out['decision'], out['why'] = 'INVALID', None
        if m is None and base_ok:
            out['valid'], out['invalid_because'] = False, out['invalid_because'] + ['no paired run']
    elif not ids_ok:
        out['decision'], out['why'] = 'REVERT', 'tokens differ'
    elif m <= -1.0 and se is not None and se <= g['se_limit_pct'] and fav <= 1:
        out['decision'], out['why'] = 'REVERT', 'a measured loss at depth 0'
    elif m >= 1.0 and se is not None and se <= g['se_limit_pct'] and fav >= nn - 1 and g['robust_gain_pct'] >= 1.0:
        out['decision'], out['why'] = 'KEPT', None
    else:
        out['decision'], out['why'] = 'NEUTRAL', ('the gain does not reach +1.0 pct' if m >= 0 else 'the loss does not resolve, or is below 1.0 pct')
    return out


def state(o):
    tail = (' - ' + o['label_note']) if o['label_note'] else ''
    if o['decision'] == 'INVALID':
        s = 'INVALID (%s)%s' % (', '.join(o['invalid_because']) or 'no reading', tail)
        if o['job']:
            s += (' - the ONE allowed re-run: `jy rerun %s`' % o['job']) if not o['is_rerun'] else ' - NOT MEASURED (invalid twice)'
        return s
    s = o['decision'] + (' (%s)' % o['why'] if o.get('why') else '') + tail
    if o['v4']['excluded_repetition']:
        s += '; one dipped run excluded with its repetition (%s %s), %d runs per arm' % (
            o['v4']['excluded_repetition']['arm'], o['v4']['excluded_repetition']['suffix'] or 'r1', o['n_kept']['old_d0'])
    return s


def render(o):
    print('climb round %s - job %s%s - node %s - the layout-class A/B (explicit log: %s)' % (
        o['round'], o['job'], ' (the re-run)' if o['is_rerun'] else '', o['node'], o['explicit_log']))
    print('STATE: ' + state(o))
    f = lambda x: '-' if x is None else '%.3f' % x      # noqa: E731
    for k, title in (('gain_d0', 'DECISION depth 0: new-c8-d0 against new-kept-d0'), ('gain_d0_vs_old', 'reference: new-c8-d0 against old-d0'),
                     ('kept_vs_old_d0', 'reference: new-kept-d0 against old-d0 (drift)'), ('gain_d7', 'reported only, depth 7: new-c8-d7 against new-kept-d7')):
        g = o[k]
        print('%s: paired gain %s pct (se %s, limit %s; %d of %d pairs in favour; robust %s pct)' % (
            title, f(g['mean_pct']), f(g['se_pct']), f(g['se_limit_pct']), g['pairs_in_favour'], g['n'], f(g['robust_gain_pct'])))
    print('means depth 0: old %s | kept %s | c8 %s   (depth 7: old %s | kept %s | c8 %s)' % tuple(
        f(o['means'][c]) for c in ('old_d0', 'kept_d0', 'c8_d0', 'old_d7', 'kept_d7', 'c8_d7')))
    pr = o['proof_reduction']
    kr = o['kept_vs_c6_round']
    print('proof: C8PROOF per run %s' % {t: v['c8proof_lines'] for t, v in sorted(o['proof'].items())})
    print('proof: C6PROOF per run %s' % {t: v['c6proof_lines'] for t, v in sorted(o['proof'].items())})
    print('proof: reduction per decode step %s; the c8 runs c6 step %s; the kept runs c6 step %s; the c6 round %s (%s)' % (
        pr[0] if pr else 'none', o['cand_c6_step'], o['kept_c6_step'], kr['c6_round_step'],
        'kept dispatches equal to the c6 round' if kr['kept_dispatches_equal'] else 'KEPT DISPATCHES DIFFER FROM THE C6 ROUND'))
    print('V1: ' + '; '.join('%s=%s' % (k, 'ok' if ok else 'FAIL') for k, ok in o['v1']))
    print('V2: reference in all six arms = %s (%s)' % (o['v2']['reference_in_all_six_arms'], o['v2']['ids_per_arm']))
    print('V3: settle %s | load at end %s (limit %s) | records clean %s' % ((o['v3']['settle'] or 'none')[:110], o['v3']['load_at_end'], o['v3']['load_limit'], o['v3']['records_clean']))
    print('V4: spreads %s pct | dipped %s | excluded %s' % (o['v4']['spread_pct'], {c: v for c, v in o['v4']['dipped_runs'].items() if v}, o['v4']['excluded_repetition']))


# ---------------------------------------------------------------- self-test (built cases only)
def fixture(gain=15.0, gain7=15.0, kept_gain=0.0, busy=False, dips=(), noise=None, ids=None, failed=0, rc=0, base=40.4,
            proof=None, reps=6, drop_dump=(), switch_leak=None, proof6=None, a1=117, a2=24, nt=1, cand_d=3476, cand_nodes=11370, kept_d=3577,
            bad_line=()):
    """A built job log: the lines of one c6 job (the job command's dump included)."""
    offs = [1.0] * reps
    fac = (lambda i: (noise or [1.0] * reps)[i])
    keys = [PRE[c] for c in CELLS]
    vals = {'old-d7': [106.5 * o for o in offs], 'old-d0': [base * o for o in offs],
            'new-kept-d7': [106.5 * (1 + kept_gain / 100.0) * o for o in offs],
            'new-kept-d0': [base * (1 + kept_gain / 100.0) * o for o in offs],
            'new-c8-d7': [106.5 * (1 + kept_gain / 100.0) * (1 + gain7 / 100.0) * o for o in offs],
            'new-c8-d0': [base * (1 + kept_gain / 100.0) * (1 + gain / 100.0) * o * fac(i) for i, o in enumerate(offs)]}
    for pre, sfx in dips:
        vals[pre][SUFFIXES.index(sfx)] *= 0.70
    th = 'No thermal warning level has been recorded;No performance warning level has been recorded;No CPU power status has been recorded;'
    c6line = ('C6PROOF compute=23 nodes=11473 streak=15 dispatches=81553 elided=59033 c6_groups=6624 c6_elided=11904 chunks=996 | '
              'step_nodes=11473 step_dispatches=%d step_elided=2762 step_c6_groups=336 step_c6_elided=608 step_chunks=45' % kept_d)
    c6line8 = ('C6PROOF compute=23 nodes=%d streak=15 dispatches=81553 elided=59033 c6_groups=6624 c6_elided=11904 chunks=996 | '
               'step_nodes=%d step_dispatches=%d step_elided=2760 step_c6_groups=336 step_c6_elided=608 step_chunks=44'
               % (cand_nodes, cand_nodes, cand_d))
    c8line = 'C8PROOF a1=%d a2=%d n_tokens=%d' % (a1, a2, nt)
    c8bad = c8line.replace('a2=%d' % a2, 'a2=%d' % (a2 + 1))
    ls = ['[01:00:00] ' + BIN_DIFFER]
    ls.append('[01:00:00] settle: stopped waiting after 2400s (1-min load 1.97, limit 1.5); thermal record: ' + th if busy
              else '[01:00:00] settle: 1500s after the build (>= 1500s, 1-min load 1.10 < 1.5); thermal record: ' + th)
    ls.append('[01:00:00] node: Mac15,14 Apple M3 Ultra 256 GB  load: 1.10 1.20 1.30')
    for w in WARM:                                 # the warm-ups: a bench line each, no timed record
        ls.append('[01:00:00] bench %s (bin-new depth 7%s) load: 1.1 1.2 1.3' % (w, ' env ' + S6_ITEM + (' ' + S8_ITEM if w.endswith('c8') else '')))
        ls.append('RAWRESULT result-%s INKLING2_RESULT %s' % (w, json.dumps({'tag': w, 'depth': '7', 'reps': 3, 'median_tps': 105.0, 'ids_sha': [REF_ID]})))
    for k in keys:
        c = next(c for c in CELLS if k.startswith(PRE[c]))
        b = 'bin-old' if k.startswith('old') else 'bin-new'
        env = ''
        if not c.startswith('old') or switch_leak == 'c6_in_old':
            env = ' env ' + S6_ITEM                 # the harness's real format: 'env' once, then the items
        if c.startswith('c8') or switch_leak == 'c8_in_kept':
            env += ' ' + S8_ITEM
        if c.startswith('kept') and switch_leak == 'no_c6_in_kept':
            env = env.replace('env ' + S6_ITEM, 'env') or ' '
        if c.startswith('c8') and switch_leak == 'c8_not_set':
            env = env.replace(' ' + S8_ITEM, '') or ' '
        for i, s in enumerate(SUFFIXES[:reps]):
            tag = k + s
            ls.append('[01:00:00] bench %s (%s depth %s%s) load: 1.1 1.2 1.3' % (tag, b, k[-1], env))
            ls.append('RAWRESULT result-%s INKLING2_RESULT %s' % (tag, json.dumps({
                'tag': tag, 'depth': tag[-1], 'reps': 3, 'median_tps': vals[k][i],
                'ids_sha': [(ids or {}).get(k, REF_ID)]})))
    for k in WARM + keys:
        for s in SUFFIXES[:reps]:
            tag = k + s
            if tag in drop_dump:
                continue
            p = (proof or {}).get(tag, 'default')
            q = (proof6 or {}).get(tag, 'default')
            n6 = (1 if tag.startswith(('new-kept-d0', 'new-c8-d0')) else 0) if q == 'default' else q     # the c6 switch: kept and c8 depth-0 runs
            n8 = (1 if tag.startswith(('new-c8-d0', 'new-c8-d7', 'warmup-c8')) else 0) if p == 'default' else p   # as the gate ran: the line in every c8 run
            c6l = c6line8 if tag.startswith(('new-c8-', 'warmup-c8')) else c6line                   # the c8 binary's own decode step
            c8ls = ([c8line, c8bad] if n8 >= 2 else [c8bad]) if tag in bad_line else [c8line] * n8
            ls.append('KNOBPROOF tag=%s %s' % (tag, ' ; '.join([c6l] * n6 + c8ls)))
    ls.append('[01:00:00] end of the timed phase: load: %s; thermal record: %s' % (('1.90 1.80 1.70' if busy else '0.99 1.10 1.20'), th))
    ls.append('[01:00:00] done (failed arms: %d)' % failed)
    ls.append('ab rc=%d' % rc)
    return ls


def selftest():
    rd = lambda **k: read_for(fixture(**k), jid='job_x', node='macstudio-4f19n3', n=8,
                             meta={'c6_round_step': {'step_dispatches': 3577, 'step_c6_groups': 336, 'step_c6_elided': 608}})      # noqa: E731
    n = 0

    def ok(cond, what):
        nonlocal n
        assert cond, what
        n += 1
    o = rd()
    ok(o['valid'] and o['decision'] == 'KEPT', 'clean +15 % over kept is VALID and KEPT')
    ok(abs(o['gain_d0']['mean_pct'] - 15.0) < 1e-6 and o['gain_d0']['pairs_in_favour'] == 6, 'the paired gain is 15.0 pct on 6 of 6')
    bl = [s for s in fixture() if '] bench new-' in s]
    ok(sum(1 for s in bl if '] bench new-c8-d0' in s and '(bin-new depth 0 env GGML_METAL_C6_DISPATCH=1 INKLING2_C8_LAYOUT=1) load:' in s) == 6
       and not any(' env INKLING2_C8_LAYOUT=1' in s for s in bl), 'the fixture prints the harness format: env once, the c8 switch as a bare second item')
    ok(not env_has('env GGML_METAL_C6_DISPATCH=1 XINKLING2_C8_LAYOUT=1', S8_ITEM)
       and not env_has('env GGML_METAL_C6_DISPATCH=1 INKLING2_C8_LAYOUT=11', S8_ITEM)
       and env_has('env INKLING2_C8_LAYOUT=1', S8_ITEM), 'the switch is a whole item: a prefix or a longer item is not the switch')
    ok(abs(o['gain_d0_vs_old']['mean_pct'] - 15.0) < 1e-6 and o['gain_d7']['n'] == 6, 'the references are read')
    ok(o['proof_reduction'] == [{'kept_step_dispatches': 3577, 'cand_step_dispatches': 3476, 'dispatches_removed': 101,
                                 'kept_step_nodes': 11473, 'cand_step_nodes': 11370, 'nodes_removed': 103}]
       and o['proof_sites'] == [{'a1': 117, 'a2': 24, 'n_tokens': 1}] and o['proof_ok'],
       'the site counts and the step reduction are read from the C8PROOF and the C6PROOF lines')
    ok(o['kept_c6_step'] == [(3577, 336, 608)] and o['cand_c6_step'] == [(3476, 336, 608, 11370, 44)] and o['kept_vs_c6_round']['kept_dispatches_equal'],
       'the C6PROOF lines of the kept and the c8 runs are read; the kept step equals the c6 round by default in the fixture')
    ok(len(o['arms']['c8_d0']['runs']) == 6 and o['n_kept'] == {c: 6 for c in CELLS}, '36 timed records, 6 per arm')
    o = rd(busy=True)
    ok(o['valid'] and o['label_note'] == 'lower bound (node busy)' and 'lower bound' in state(o), 'a busy node labels a valid job')
    o = rd(dips=[('old-d0', '-r3')])
    ok(o['valid'] and o['decision'] == 'KEPT' and o['n_kept'] == {c: 5 for c in CELLS}, 'one dipped run on clean records is excluded with its repetition')
    ok(o['v4']['excluded_repetition'] == {'arm': 'old_d0', 'suffix': '-r3'}, 'the excluded repetition is named')
    o = rd(busy=True, dips=[('old-d0', '')])
    ok(not o['valid'] and 'V4 spread' in o['invalid_because'], 'a dipped run on unclean records is invalid')
    o = rd(dips=[('old-d0', ''), ('new-c8-d0', '-r2')])
    ok(not o['valid'] and o['decision'] == 'INVALID', 'two dipped runs are invalid')
    o = rd(noise=[0.93, 1.07, 0.93, 1.07, 0.93, 1.07])
    ok(not o['valid'] and o['decision'] == 'INVALID' and 'V4 spread' in o['invalid_because'], 'a 14 pct spread of the c8 arm is invalid')
    o = rd(proof={'new-c8-d0': 0})
    ok(not o['valid'] and 'INVALID' == o['decision'] and any('exactly one distinct line required' in x for x in o['invalid_because']), 'a c8 run without its proof is INVALID, never a slow arm')
    ok('jy rerun job_x' in state(o), 'the first invalid job names the one allowed re-run')
    ok('NOT MEASURED' in state(read_for(fixture(proof={'new-c8-d0': 0}), jid='job_x', is_rerun=True, n=8)), 'an invalid re-run is NOT MEASURED')
    o = rd(proof={'new-c8-d0-r4': 2})
    ok(o['valid'] and o['proof']['new-c8-d0-r4']['c8proof_lines'] == 2, 'two IDENTICAL C8PROOF lines in a dump are ONE distinct line: valid')
    o = rd(proof={'new-c8-d0-r4': 2}, bad_line=('new-c8-d0-r4',))
    ok(not o['valid'] and any('2 distinct lines' in x for x in o['invalid_because']), 'two DISTINCT C8PROOF lines in a c8 run are invalid')
    o = rd(bad_line=('new-c8-d0-r4',))
    ok(not o['valid'] and any('fails the proof rule' in x for x in o['invalid_because']), 'a C8PROOF line other than the rule line is invalid in a c8 depth-0 run')
    o = rd(bad_line=('new-c8-d7-r2',))
    ok(not o['valid'] and any('fails the proof rule' in x for x in o['invalid_because']), 'a C8PROOF line other than the rule line is invalid in a c8 depth-7 run')
    o = rd(proof={'new-kept-d0': 1, 'old-d0-r2': 1})
    ok(not o['valid'] and sum('the c8 switch is off there' in x for x in o['invalid_because']) == 2, 'a C8PROOF line in a kept or old run is invalid')
    o = rd(proof={'warmup-kept': 1})
    ok(not o['valid'] and sum('only warmup-c8 may print the rule line' in x for x in o['invalid_because']) == 1, 'a C8PROOF line in warmup-kept is invalid')
    o = rd(bad_line=('warmup-c8',))
    ok(not o['valid'] and sum('only warmup-c8 may print the rule line' in x for x in o['invalid_because']) == 1, 'a C8PROOF line other than the rule line is invalid in warmup-c8')
    o = rd(proof={'new-c8-d7': 0, 'warmup-c8': 0})
    ok(o['valid'], 'a c8 depth-7 run or warmup-c8 WITHOUT a C8PROOF line is valid (the rule binds the depth-0 runs)')
    o = rd(a1=79, a2=120)
    ok(not o['valid'] and any('fails the proof rule' in x for x in o['invalid_because']), 'the withdrawn census counts 79 and 120 are not the rule')
    o = rd(a2=25)
    ok(not o['valid'] and any('a2=25' in x for x in o['invalid_because']), 'a2=25 fails the proof rule')
    o = rd(nt=2)
    ok(not o['valid'] and any('n_tokens=2' in x for x in o['invalid_because']), 'n_tokens=2 fails the proof rule')
    o = rd(proof6={'new-kept-d0': 0})
    ok(not o['valid'] and any('exactly one required: the c6 switch is set there' in x for x in o['invalid_because']), 'a kept depth-0 run without its C6PROOF line is invalid')
    o = rd(proof6={'new-kept-d0-r3': 2})
    ok(not o['valid'] and any('2 C6PROOF lines' in x for x in o['invalid_because']), 'two C6PROOF lines in a kept run are invalid')
    o = rd(proof6={'new-c8-d0': 0})
    ok(not o['valid'] and any('exactly one required: the c6 switch is set there' in x for x in o['invalid_because']), 'a c8 run without its C6PROOF line is invalid')
    o = rd(proof6={'old-d0': 1, 'new-kept-d7': 1, 'new-c8-d7': 1})
    ok(not o['valid'] and sum('the c6 switch is off there' in x for x in o['invalid_because']) == 3, 'a C6PROOF line in an old or depth-7 run is invalid')
    o = rd(proof6={'warmup-kept': 1, 'warmup-c8': 1})
    ok(not o['valid'] and sum('a depth-7 run prints none' in x for x in o['invalid_because']) == 2, 'a C6PROOF line in a warm-up is invalid')
    o = rd(drop_dump=('new-c8-d0-r2',))
    ok(not o['valid'] and any('proof missing' in x and 'new-c8-d0-r2' in x for x in o['invalid_because']), 'a run without its dump line is invalid')
    o = rd(ids={'new-c8-d0': 'deadbeef00000000'})
    ok(not o['valid'] and o['decision'] == 'REVERT' and o['why'] == 'tokens differ', 'different tokens are the rule\'s REVERT class: nothing kept')
    o = rd(gain=-5.0)
    ok(o['valid'] and o['decision'] == 'REVERT' and o['why'] == 'a measured loss at depth 0', 'a resolving 5 pct loss is REVERT')
    o = rd(gain=0.5)
    ok(o['valid'] and o['decision'] == 'NEUTRAL', 'a +0.5 pct gain is NEUTRAL')
    o = rd(gain=5.0, noise=[0.95, 1.05, 0.95, 1.05, 0.95, 1.05])
    ok(o['valid'] and o['decision'] == 'NEUTRAL' and o['gain_d0']['se_pct'] > o['gain_d0']['se_limit_pct'], 'a gain with a large standard error is NEUTRAL')
    o = rd(gain=4.0, noise=[1.06, 0.94, 1.06, 0.94, 1.06, 0.94])
    ok(o['valid'] and o['decision'] == 'NEUTRAL' and o['gain_d0']['pairs_in_favour'] == 3, 'a gain with three pairs against is NEUTRAL')
    o = rd(kept_gain=-3.0, gain=0.0)
    ok(o['valid'] and o['decision'] == 'NEUTRAL' and abs(o['gain_d0_vs_old']['mean_pct'] + 3.0) < 1e-6,
       'the decision is against the kept arm, not against old: a -3 pct drift does not become a gain')
    o = rd(failed=1)
    ok(not o['valid'] and 'done (failed arms: 0)' in o['invalid_because'], 'a failed arm is invalid')
    o = rd(reps=2)
    ok(not o['valid'] and '36 timed records, 6 per arm' in o['invalid_because'], 'the depth-sweep shape (two runs per arm) is not this round')
    for leak in ('c8_in_kept', 'no_c6_in_kept', 'c8_not_set', 'c6_in_old'):
        o = rd(switch_leak=leak)
        ok(not o['valid'] and 'the switches reached the kept and the c8 runs only' in o['invalid_because'], 'a wrong switch set is invalid: %s' % leak)
    o = rd(kept_d=3579)
    ok(o['valid'] and not o['kept_vs_c6_round']['kept_dispatches_equal'], 'a kept step that differs from the c6 round is reported, not invalid')
    o = read_for([], jid=None, n=8)
    ok(o['decision'] == 'INVALID' and o['means']['old_d0'] is None, 'an empty input reads as INVALID without raising')
    g = read_for([s for s in fixture(gain=15.0) if not s.startswith('KNOBPROOF')], jid=None, n=8, explicit=True)
    ok(g['decision'] == 'INVALID' and g['explicit_log'], 'a log without the dump (a gate) is printed, never KEPT')
    print('m3uns_c8 selftest: %d checks OK' % n)


def read(n):
    p = ROOT + '/fleet-jobs-all.json'
    js = json.load(open(p)) if os.path.exists(p) else []
    js = [j for j in js if j['name'].startswith(NAME % n)]
    reruns = [j for j in js if j.get('rerun_of')]
    j, is_rerun = (reruns[-1], True) if reruns else ((js[-1], False) if js else (None, False))
    if j is None:
        return None, None
    path = '%s%s.log' % (L, j['id'])
    if not os.path.exists(path):
        return j, None
    raw = open(path, 'rb').read()
    meta = {'job_name': j['name'], 'machine': j.get('machine'), 'created_at': j.get('created_at'), 'started_at': j.get('started_at'),
            'ended_at': j.get('ended_at'), 'rerun_of': j.get('rerun_of'), 'source_log': 'job-logs/%s.log' % j['id'],
            'log_bytes': len(raw), 'log_sha256': hashlib.sha256(raw).hexdigest(), 'result_file': reduce.result_name(j),
            'candidate': 'new-c8-d0 (GGML_METAL_C6_DISPATCH=1 INKLING2_C8_LAYOUT=1) against new-kept-d0 (GGML_METAL_C6_DISPATCH=1)'}
    try:
        r6 = json.load(open(R + C6_RESULT))['proof_reduction'][0]
        meta['c6_round_step'] = {k: r6[k] for k in ('step_dispatches', 'step_c6_groups', 'step_c6_elided')}
        meta['c6_round_result'] = C6_RESULT
    except Exception as e:                                   # reported only
        meta['c6_round_step'] = None
        meta['c6_round_error'] = str(e)[:160]
    return j, read_for(ablog.lines(path), jid=j['id'], node=j.get('node') or j.get('machine'), is_rerun=is_rerun, n=n, meta=meta)


def main():
    if '--selftest' in sys.argv:
        return selftest()
    if '--log' in sys.argv:
        path = sys.argv[sys.argv.index('--log') + 1]
        o = read_for(ablog.lines(path), n=8, explicit=True)
        render(o)
        return 0
    pos = [a for a in sys.argv[1:] if not a.startswith('--')]
    assert len(pos) == 1 and pos[0] == '8', __doc__
    j, o = read(8)
    if o is None:
        print('climb round 8: no job or no copied log in fleet-jobs-all.json / job-logs (save_logs.sh first)')
        return 1
    render(o)
    if '--write' in sys.argv:
        path = R + o['result_file']
        assert not os.path.exists(path), 'the result file exists: never overwrite (%s)' % o['result_file']
        o['read_at'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        open(path, 'w').write(json.dumps(o, indent=1, sort_keys=True, default=str) + '\n')
        print('WROTE %s' % path)
    return 0


if __name__ == '__main__':
    sys.exit(main())
