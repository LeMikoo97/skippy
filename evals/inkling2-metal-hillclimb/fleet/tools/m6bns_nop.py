#!/usr/bin/env python3
"""Round 50 (M6B-NS c18) reader: the dispatch-cost measurement - n EMPTY dispatches per decode step (0 / 250 / 500 / 1000) on the
one candidate binary, against the kept arm at depth 0 (written 2026-12-16T22:55Z, before any spec and before any submit). A
PROFILE round: no gain is kept whatever the reading. ONE candidate binary (the bundle b93c5aca1ea2: the standing set plus
dspark-nop-dispatch.patch LAST), four environment variants of INKLING2_NEW_ENV: kept (the standing env, the switch off, n = 0)
and three arms nop250 / nop500 / nop1000 (the standing env plus GGML_METAL_NOP_DISPATCHES=<n>). The proof is the patch's own
line 'NOPDISPATCH n=<n>' - exactly one per server log of the candidate binary (kept names n=0), none in old. Built by hand from
the round-49 reader tools/m6bns_rpt.py: grammar, statistics, V1-V4 unchanged; the labels, the knobs, the proof regex, the texts
and the decision (the cost of the nop1000 arm and the least-squares slope) differ.

The rule as registered in Part A (applied as written here): dT1000 = the paired mean of (1000 / nop1000 - 1000 / kept) ms per token
over the six interleaved repetitions. CONFIRMED if dT1000 >= 3.0 ms with se <= max(0.3 ms, dT1000 / 5) and at least 5 of 6 pairs
positive; FALSIFIED if dT1000 + 2 se < 1.0 ms; else UNRESOLVED. The slope is the paired least squares of ms per token over
n = 0 / 250 / 500 / 1000 (mean, se, min, max over the repetitions), in us per dispatch, with the intercept = the step time at n = 0 (ms).

usage: tools/m6bns_nop.py 18            dry run on the job log of the round (the job read from fleet-jobs-all.json)
       tools/m6bns_nop.py 18 --write    writes record/results/<name>.json ONCE (never over) - only on a VALID reading
       tools/m6bns_nop.py --selftest    built cases
       tools/m6bns_nop.py --log <path> [--gate]   an explicit log (a gate log: --gate, shape only, never a measurement)
"""
import json
import os
import re
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m6bns_c7 as C            # noqa: E402  (the round-37 reader: the log line grammar and the statistics)

ROOT = C.ROOT
KIND = 'm6bns-nop'
NAME = 'skippy-inkling2-m6bns-c%d-m6b-'
REF_ID = C.REF_ID
LIMIT = C.LIMIT
BAR_PCT = C.BAR_PCT
SUFFIXES = C.SUFFIXES
LABELS = ['kept', 'nop250', 'nop500', 'nop1000']
N_OF = {'kept': 0, 'nop250': 250, 'nop500': 500, 'nop1000': 1000}      # the empty dispatches per step of each arm
XS = [N_OF[l] for l in LABELS]                                          # least squares over 0 / 250 / 500 / 1000
VAR = {l: 'n=%d' % N_OF[l] for l in LABELS}                             # the n the proof line must name (kept names n=0)
KNOB_ITEMS = {l: ['GGML_METAL_NOP_DISPATCHES=%d' % N_OF[l]] for l in LABELS if l != 'kept'}   # the kept arm sets no nop knob
KNOB_ITEM = {l: ' '.join(v) for l, v in KNOB_ITEMS.items()}
C6_ITEM = 'GGML_METAL_C6_DISPATCH=1'
ARMS = [l for l in LABELS if l != 'kept']
CONF_MS, FALS_MS = 3.0, 1.0                                            # the registered thresholds of dT1000 (ms per token)
PRE = {'old_d7': 'old-d7', 'old_d0': 'old-d0'}
for _l in LABELS:
    PRE[_l + '_d7'] = 'new-%s-d7' % _l
    PRE[_l + '_d0'] = 'new-%s-d0' % _l
CELLS = ['old_d7', 'kept_d7', 'kept_d0', 'old_d0'] + [l + '_d7' for l in ARMS] + [l + '_d0' for l in ARMS]
BIN = {c: ('bin-old' if c.startswith('old') else 'bin-new') for c in CELLS}
DEPTH = {c: c[-1] for c in CELLS}
WARM = ['warmup-' + l for l in LABELS]
REF = 'kept_d0'
STANDING_TPS = 33.510            # the M6 b standing number (MEASURED round 37); round 39's un-instrumented sweep-d0 read 33.580
R39_TPS = 33.580                 # MEASURED, round 39 on the M6 b: the V3 agreement window of 5 pct is taken around it
T_TOL = 0.05
BIN_DIFFER = C.BIN_DIFFER
NOP = re.compile(r'NOPDISPATCH n=(\d+)')


def shape_of(x):
    m = NOP.search(x)
    return ('n=%s' % m.group(1)) if m else None


TAG = re.compile(r'KNOBPROOF tag=(\S+)\s*(.*?)\s*$')
GATE_REC = re.compile(r'^GATE_RECORDS server-(\S+) C6PROOF count=(\d+) NOPDISPATCH count=(\d+)$')
GATE_LINE = re.compile(r'^GATE_LINE (\S+) (.*)$')
r3, spread, robust, pair_stats, env_has = C.r3, C.spread, C.robust, C.pair_stats, C.env_has
C6LINE = ('C6PROOF compute=23 nodes=11473 streak=15 dispatches=81628 elided=58958 c6_groups=6624 c6_elided=11904 chunks=996 | '
          'step_nodes=11473 step_dispatches=3579 step_elided=2760 step_c6_groups=336 step_c6_elided=608 step_chunks=45')   # the shape of a real line
RAW, BENCH = C.RAW, C.BENCH


def ms_stats(new, ref):
    """Paired per-repetition time differences 1000 / new - 1000 / ref in ms per token (run rK against run rK)."""
    d = [1000.0 / new[s] - 1000.0 / ref[s] for s in sorted(new) if s in ref and new[s] and ref[s]]
    return {'n': len(d), 'mean_ms': r3(statistics.mean(d)) if d else None,
            'se_ms': r3(statistics.stdev(d) / len(d) ** 0.5) if len(d) > 1 else None, 'pairs_positive': sum(1 for x in d if x > 0),
            'pair_ms': [r3(x) for x in d]}


def lsq(x, y):
    xm, ym = statistics.mean(x), statistics.mean(y)
    den = sum((a - xm) ** 2 for a in x)
    s = sum((a - xm) * (b - ym) for a, b in zip(x, y)) / den
    return s, ym - s * xm


def hypothesis(d):
    """The rule as written, on the nop1000 arm: d = its ms_stats against kept."""
    m, se, pos = d['mean_ms'], d['se_ms'], d['pairs_positive']
    if m is None or se is None:
        return 'UNRESOLVED', 'no paired run'
    if m >= CONF_MS and se <= max(0.3, m / 5.0) and pos >= d['n'] - 1:
        return 'CONFIRMED', '1000 empty dispatches cost %.3f ms per token (se %.3f), at least 3.0 ms' % (m, se)
    if m + 2.0 * se < FALS_MS:
        return 'FALSIFIED', 'the cost of 1000 empty dispatches resolves below 1.0 ms per token (%.3f ms, se %.3f)' % (m, se)
    return 'UNRESOLVED', 'the cost of 1000 empty dispatchs is %.3f ms per token (se %.3f), between 1.0 and 3.0 ms or unresolved' % (m, se)


def read_for(ls, jid=None, node=None, is_rerun=False, n=None, explicit=False, gate=False, meta=None):
    """The reading of one log: the job's lines (prefixes stripped) or a gate log (shape only)."""
    out = {'kind': KIND, 'round': n, 'job': jid, 'node': node, 'is_rerun': is_rerun, 'explicit_log': explicit, 'gate_log': gate,
           'decision_pair': 'each arm new-<label>-d0 against new-kept-d0; the slope over n = 0 / 250 / 500 / 1000', 'bar_pct': BAR_PCT,
           'arms_registered': [PRE[c] for c in CELLS], 'variants': VAR, 'n_of': N_OF, 'thresholds_ms': {'confirmed': CONF_MS, 'falsified_below': FALS_MS}}
    out.update(meta or {})
    recs, order = {}, []
    for s in ls:
        m = RAW.match(s)
        if m:
            recs[m.group(1)] = json.loads(m.group(2))
            order.append(m.group(1))
    out['run_tags'] = order
    # the proof: the job command's KNOBPROOF dump (one line per server log, its C6PROOF and NOPDISPATCH lines joined by ' ; ');
    # a gate log's GATE_RECORDS / GATE_LINE lines stand in for the shape
    proof, dumped, gate_lines, gate_counts = {}, [], {}, {}
    for s in ls:
        m = GATE_REC.match(s)
        if m:
            gate_counts[m.group(1)] = (int(m.group(2)), int(m.group(3)))
        m = GATE_LINE.match(s)
        if m:
            gt = m.group(1)[len('server-'):] if m.group(1).startswith('server-') else m.group(1)
            gate_lines.setdefault(gt, []).append(m.group(2))
    for s in ls:
        m = TAG.match(s)
        if m:
            items = [x.strip() for x in (m.group(2) or '').split(' ; ') if x.strip()]
            dumped.append(m.group(1))
            proof.setdefault(m.group(1), []).extend(items)
    for tag, (n6, nq) in gate_counts.items():
        items = [x for x in gate_lines.get(tag, []) if x.startswith('C6PROOF') or 'NOPDISPATCH' in x]
        items += ['C6PROOF'] * max(0, n6 - sum(1 for x in items if x.startswith('C6PROOF')))
        if not any('NOPDISPATCH' in x for x in items) and nq:
            items.append('NOPDISPATCH n=?')
        dumped.append(tag)
        proof.setdefault(tag, []).extend(items)
    pproof = {}
    for tag, items in proof.items():
        lines = [x for x in items if x.startswith('C6PROOF')]
        qlines = [x for x in items if 'NOPDISPATCH' in x]
        steps = []
        for x in lines:
            m = C.C6.match(x)
            steps.append(None if m is None else {'compute': int(m.group(1)), 'nodes': int(m.group(9)), 'step_dispatches': int(m.group(10)),
                                                 'step_c6_groups': int(m.group(12)), 'step_c6_elided': int(m.group(13))})
        variants = [shape_of(x) for x in qlines]
        pproof[tag] = {'c6proof_lines': len(lines), 'shape_lines': len(qlines), 'shapes': variants, 'steps': steps}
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
    reps = 1 if gate else 3
    nrep = 1 if gate else 6
    want = sorted(SUFFIXES[:nrep])
    warm_ok = all(t in order and t in dumped for t in WARM)
    sw = []
    for c in CELLS:
        for s in arms[c]:
            t = PRE[c] + s
            if t not in bench:
                sw.append('%s: no bench line' % t)
                continue
            env = bench[t][2]
            lab = c[:-3]
            has6 = env_has(env, C6_ITEM)
            want6 = not c.startswith('old')
            kns = KNOB_ITEMS.get(lab) or []
            hask = all(env_has(env, k) for k in kns) if kns else any(env_has(env, k) for ks in KNOB_ITEMS.values() for k in ks)
            if has6 != want6:
                sw.append('%s: the c6 switch is %s there' % (t, 'off' if want6 else 'on'))
            if kns:
                if not hask:
                    sw.append('%s: the knob %s is not in its env' % (t, ' '.join(kns)))
            elif lab == 'kept' and hask:
                sw.append('%s: a variant knob is set in the kept arm' % t)
    switch_ok = not sw
    v1 = [('ab rc=0' if not gate else 'harness rc=0', any(s.strip() == 'ab rc=0' for s in ls) or (gate and any('harness rc=0' in s for s in ls))),
          ('done (failed arms: 0)', sum(1 for s in ls if s.endswith('] done (failed arms: 0)')) == 1),
          ('no FATAL line', not fatal),
          ('the candidate binaries differ from the fixed stack', any(s.endswith(BIN_DIFFER) for s in ls) or gate),
          ('%d timed records, %d per arm' % (len(CELLS) * nrep, nrep), all(sorted(arms[c]) == want for c in CELLS)),
          ('%d repetitions per run' % reps, all(recs[t].get('reps') == reps for t in order)),
          ('every run was served by its binary at its depth',
           all(bench.get(PRE[c] + s, ('', '', ''))[:2] == (BIN[c], DEPTH[c]) for c in CELLS for s in arms[c])),
          ('the switches reached the right runs only', switch_ok),
          ('the four warm-ups ran', warm_ok)]
    out['v1'] = v1
    out['switch_problems'] = sw
    v1_ok = all(ok for _, ok in v1)
    # ---- V2 (tokens)
    per_arm = {c: sorted({x for t in order if t.startswith(PRE[c]) for x in (recs[t].get('ids_sha') or [])}) for c in CELLS}
    ids_ok = all(per_arm[c] == [REF_ID] for c in CELLS)
    out['v2'] = {'ids_per_arm': per_arm, 'reference_in_all_arms': ids_ok}
    missing = [PRE[c] + s for c in CELLS for s in arms[c] if PRE[c] + s not in proof] + [t for t in WARM if t not in dumped]
    proof_bad = []
    for c in CELLS:
        for s in arms[c]:
            t = PRE[c] + s
            if t not in pproof:
                continue
            p = pproof[t]
            n6, vs = p['c6proof_lines'], p['shapes']
            lab = c[:-3]
            if c.endswith('d0') and not c.startswith('old'):
                if n6 != 1:
                    proof_bad.append('%s carries %d C6PROOF lines (exactly one required: the c6 switch is set there)' % (t, n6))
                elif not gate and not (p['steps'] and p['steps'][0] and p['steps'][0]['step_c6_elided'] > 0):
                    proof_bad.append('%s: the C6PROOF line has no positive reduction' % t)
            elif n6:
                proof_bad.append('%s carries %d C6PROOF lines (the c6 switch is off there, or a depth-7 run)' % (t, n6))
            # the NOPDISPATCH line: printed once per process of the candidate binary, kept included (n = 0); the old binary prints none
            if c.startswith('old'):
                if vs:
                    proof_bad.append('%s carries a NOPDISPATCH line (the old binary is the base tree)' % t)
            elif len(vs) != 1:
                proof_bad.append('%s carries %d NOPDISPATCH lines (exactly one required)' % (t, len(vs)))
            elif vs[0] != VAR[lab] and not (gate and '?' in vs[0]):
                proof_bad.append('%s: the dispatch proof names %s, the arm is %s' % (t, vs[0], VAR[lab]))
    for l in LABELS:
        t = 'warmup-' + l
        if t in pproof and pproof[t]['shapes'] != [VAR[l]]:
            proof_bad.append('%s: the dispatch proof is %s, the warm-up arm is %s' % (t, pproof[t]['shapes'], VAR[l]))
    out['proof_missing'] = missing
    out['proof_bad'] = proof_bad
    proof_ok = not missing and not proof_bad
    out['proof_ok'] = proof_ok
    # ---- the records (load, thermal)
    settle = [s for s in ls if re.search(r'\] settle: ', s)]
    gave_up = [m for m in (C.SETTLE_GAVE_UP.search(s) for s in settle) if m]
    ok_m = [m for m in (C.SETTLE_OK.search(s) for s in settle) if m]
    end_m = [m for m in (C.END_LINE.search(s) for s in ls) if m]
    limit = float(ok_m[-1].group(4)) if ok_m else (float(gave_up[-1].group(3)) if gave_up else None)
    load_end = float(end_m[-1].group(1)) if end_m else None
    th_start = (ok_m[-1].group(5) if ok_m else (gave_up[-1].group(4) if gave_up else ''))
    th_end = end_m[-1].group(4) if end_m else ''
    clean = (bool(ok_m) and not gave_up and load_end is not None and limit is not None and load_end < limit
             and C.thermal_clean(th_start) and C.thermal_clean(th_end)) or gate
    out['records'] = {'settle': settle[-1] if settle else None, 'gave_up': bool(gave_up), 'load_limit': limit, 'load_at_end': load_end,
                      'thermal_at_start': th_start[:300], 'thermal_at_end': th_end[:300], 'records_clean': clean}
    # ---- V4: spreads, with ONE tolerated dipped run (excluded with its whole repetition, on clean records only)
    dipped = {}
    for c in CELLS:
        vals = arms[c]
        d = []
        if len(vals) >= 3:
            med = statistics.median(vals.values())
            for s, v in vals.items():
                others = [x for t, x in vals.items() if t != s]
                if v < 0.75 * med and len(others) == len(vals) - 1 and spread(others) <= LIMIT:
                    d.append(s)
        dipped[c] = d
    n_d = sum(len(v) for v in dipped.values())
    spreads = {c: (r3(spread(list(arms[c].values()))) if len(arms[c]) >= 2 else None) for c in CELLS}
    excl, after = None, None
    if gate and all(v is None for v in spreads.values()):
        v4_ok = True                                  # a gate log has one run per arm: no spread to judge (shape only)
    elif all(v is not None and v <= LIMIT for v in spreads.values()):
        v4_ok = True
    elif n_d == 1 and clean and nrep > 1:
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
    out['valid'] = v1_ok and v4_ok and proof_ok and ids_ok
    out['invalid_because'] = [k for k, ok in v1 if not ok] + ([] if v4_ok else ['V4 spread']) \
        + (['proof missing: ' + ', '.join(missing)] if missing else []) + proof_bad + ([] if ids_ok else ['tokens differ'])
    out['label_note'] = 'lower bound (node busy)' if gave_up else None
    # ---- the cells and the paired gains
    skip = {excl[1]} if excl else set()
    kept = {c: {s: v for s, v in arms[c].items() if s not in skip} for c in CELLS}
    out['kept'] = kept
    out['means'] = {c: (r3(statistics.mean(kept[c].values())) if kept[c] else None) for c in CELLS}
    out['robust_means'] = {c: (r3(robust(list(kept[c].values()))) if kept[c] else None) for c in CELLS}
    out['arms'] = {c: {'n': len(kept[c]), 'mean_tps': out['means'][c], 'robust_mean_tps': out['robust_means'][c],
                       'runs': {PRE[c] + s: v for s, v in kept[c].items()}} for c in CELLS}
    out['kept_vs_old_d0'] = pair_stats(kept[REF], kept['old_d0'])
    # ---- V3: the kept arm against the standing configuration on the same node (within 5 pct on the M6 b; reported only elsewhere)
    km = out['means'][REF]
    t_vs = None if km is None else km / R39_TPS - 1.0
    out['v3'] = {'kept_mean_tps': km, 'r39_kept_mean_tps': R39_TPS, 'standing_tps': STANDING_TPS, 'diff_pct': None if t_vs is None else r3(100.0 * t_vs),
                 'agreement_required': node in ('macmini-2x4jx1', 'macmini-gq7vhw') and node == 'macmini-2x4jx1',
                 'ok': True if (node != 'macmini-2x4jx1' or gate) else (t_vs is not None and abs(t_vs) <= T_TOL)}
    if not out['v3']['ok']:
        out['valid'] = False
        out['invalid_because'].append('V3: the kept arm differs from the standing configuration by more than 5 pct')
    # ---- the cost of the dispatches: each arm against new-kept-d0 at depth 0 (ms per token, paired), then the slope
    out['arms_decision'] = {}
    cost = {}
    for l in ARMS:
        g = pair_stats(kept[l + '_d0'], kept[REF])
        d = ms_stats(kept[l + '_d0'], kept[REF])
        cost[l] = d
        out['arms_decision'][l] = {'variant': VAR[l], 'gain_d0': g, 'gain_d0_vs_old': pair_stats(kept[l + '_d0'], kept['old_d0']),
                                   'gain_d7_reported_only': pair_stats(kept[l + '_d7'], kept['kept_d7']),
                                   'cost_d0': dict(d, per_dispatch_us=(None if d['mean_ms'] is None else r3(1000.0 * d['mean_ms'] / N_OF[l]))),
                                   'decision': ('INVALID' if not out['valid'] else 'MEASURED'), 'why': None}
    common = sorted(set.intersection(*[set(kept[l + '_d0']) for l in LABELS]))
    slopes, icpts = [], []
    for s in common:
        sl, ic = lsq(XS, [1000.0 / kept[l + '_d0'][s] for l in LABELS])
        slopes.append(1000.0 * sl)
        icpts.append(ic)
    slope = {'n': len(slopes), 'mean_us_per_dispatch': r3(statistics.mean(slopes)) if slopes else None,
             'se_us_per_dispatch': r3(statistics.stdev(slopes) / len(slopes) ** 0.5) if len(slopes) > 1 else None,
             'min_us': r3(min(slopes)) if slopes else None, 'max_us': r3(max(slopes)) if slopes else None,
             'intercept_ms': {'mean': r3(statistics.mean(icpts)) if icpts else None, 'se': r3(statistics.stdev(icpts) / len(icpts) ** 0.5) if len(icpts) > 1 else None},
             'pair_us': [r3(x) for x in slopes], 'x': XS,
             'means_ms_per_token': {l: (None if out['means'][l + '_d0'] is None else r3(1000.0 / out['means'][l + '_d0'])) for l in LABELS}}
    out['cost'] = {'dT_ms': cost, 'dT1000_ms': cost['nop1000'], 'slope': slope, 'dispatches_per_step': 3577}
    if not out['valid']:
        out['decision'], out['hypothesis'], out['kept_arm'] = 'INVALID', 'UNRESOLVED', None
        out['why'] = None
    else:
        out['decision'], out['kept_arm'] = 'MEASURED', None
        out['hypothesis'], out['why'] = hypothesis(cost['nop1000'])
        out['why'] += '; the slope is %s us per dispatch (se %s)' % (slope['mean_us_per_dispatch'], slope['se_us_per_dispatch'])
    return out


def state(o):
    tail = (' - ' + o['label_note']) if o['label_note'] else ''
    if o['decision'] == 'INVALID':
        s = 'INVALID (%s)%s' % (', '.join(o['invalid_because']) or 'no reading', tail)
        if o['job']:
            s += (' - the ONE allowed re-run: `jy rerun %s`' % o['job']) if not o['is_rerun'] else ' - NOT MEASURED (invalid twice)'
        return s
    s = 'MEASURED - hypothesis %s (%s)%s' % (o['hypothesis'], o['why'], tail)
    if o['v4']['excluded_repetition']:
        s += '; one dipped run excluded with its repetition (%s %s)' % (o['v4']['excluded_repetition']['arm'], o['v4']['excluded_repetition']['suffix'] or 'r1')
    return s


def render(o):
    print('climb round %s - job %s%s - node %s - the dispatch-cost measurement: n empty dispatches per decode step, against the kept arm at depth 0 (explicit log: %s%s)' % (
        o['round'], o['job'], ' (the re-run)' if o['is_rerun'] else '', o['node'], o['explicit_log'], '; GATE LOG, shape only' if o['gate_log'] else ''))
    print('STATE: ' + state(o))
    f = lambda x: '-' if x is None else '%.3f' % x      # noqa: E731
    print('means depth 0: old %s | kept %s | %s' % (f(o['means']['old_d0']), f(o['means']['kept_d0']),
          ' | '.join('%s %s' % (l, f(o['means'][l + '_d0'])) for l in ARMS)))
    print('means depth 7 (reported only): old %s | kept %s | %s' % (f(o['means']['old_d7']), f(o['means']['kept_d7']),
          ' | '.join('%s %s' % (l, f(o['means'][l + '_d7'])) for l in ARMS)))
    g = o['kept_vs_old_d0']
    print('reference: kept against old-d0 (drift): paired gain %s pct (se %s)' % (f(g['mean_pct']), f(g['se_pct'])))
    for l in ARMS:
        a = o['arms_decision'][l]
        g = a['gain_d0']
        d = a['cost_d0']
        print('ARM %-7s (%-7s): %s - paired gain vs kept %s pct (se %s; %d of %d pairs in favour; robust %s pct) | dT %s ms per token (se %s; %d of %d pairs positive) = %s us per dispatch | vs old %s pct | d7 reported %s pct' % (
            l, a['variant'], a['decision'], f(g['mean_pct']), f(g['se_pct']), g['pairs_in_favour'], g['n'], f(g['robust_gain_pct']),
            f(d['mean_ms']), f(d['se_ms']), d['pairs_positive'], d['n'], f(d['per_dispatch_us']), f(a['gain_d0_vs_old']['mean_pct']), f(a['gain_d7_reported_only']['mean_pct'])))
    sl = o['cost']['slope']
    print('SLOPE: %s us per dispatch (se %s; min %s, max %s over %d repetitions; the line at n = 0: %s ms per step, se %s) - the lower bound of every fusion candidate' % (
        f(sl['mean_us_per_dispatch']), f(sl['se_us_per_dispatch']), f(sl['min_us']), f(sl['max_us']), sl['n'], f(sl['intercept_ms']['mean']), f(sl['intercept_ms']['se'])))
    print('HYPOTHESIS: %s - %s' % (o['hypothesis'], o.get('why') or ''))
    print('proof: C6PROOF per run %s' % {t: v['c6proof_lines'] for t, v in sorted(o['proof'].items())})
    print('proof: NOPDISPATCH n per run %s' % {t: v['shapes'] for t, v in sorted(o['proof'].items())})
    print('V1: ' + '; '.join('%s=%s' % (k, 'ok' if ok else 'FAIL') for k, ok in o['v1']) + ('' if not o['switch_problems'] else ' | ' + ' ; '.join(o['switch_problems'][:6])))
    print('V2: reference in all arms = %s' % o['v2']['reference_in_all_arms'])
    print('V3: kept mean %s against round 39 (%s tok/s): %s pct (window 5 pct on the M6 b; reported only elsewhere) = %s' % (
        f(o['v3']['kept_mean_tps']), R39_TPS, f(o['v3']['diff_pct']), o['v3']['ok']))
    print('records: settle %s | load at end %s (limit %s) | clean %s' % ((o['records']['settle'] or 'none')[:100], o['records']['load_at_end'], o['records']['load_limit'], o['records']['records_clean']))
    print('V4: spreads %s pct | dipped %s | excluded %s' % (o['v4']['spread_pct'], {c: v for c, v in o['v4']['dipped_runs'].items() if v}, o['v4']['excluded_repetition']))


# ---------------------------------------------------------------- the result file (written ONCE)
def write42(n, o, j):
    import hashlib
    import m6bns_profile as P
    name = P.reduce.result_name(j)
    path = os.path.join(P.R, name)
    assert not os.path.exists(path), 'the result file exists: %s' % path
    o = dict(o)
    o['result_file'] = name
    o['job_name'] = j.get('name')
    o['created_at'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    try:
        raw = open(o['source_log'], 'rb').read() if o.get('source_log') else b''
        o['log_sha256'] = hashlib.sha256(raw).hexdigest()
        o['log_bytes'] = len(raw)
    except OSError:
        pass
    o['candidate'] = ('Round 50 (M6B-NS c18): the dispatch-cost measurement - n empty dispatches per decode step (0 / 250 / 500 / 1000) against the kept arm at depth 0 on %s - %s; hypothesis %s. %s'
                      % (o.get('node'), o['decision'], o['hypothesis'], o.get('why') or ''))
    with open(path, 'w') as fh:
        json.dump(o, fh, indent=1, sort_keys=True)
    return name


# ---------------------------------------------------------------- self-test
def synth(gains=None, base=33.5, proof=True, variant_ok=True, reps=3, nrep=6, rc=0, failed=0, ids=REF_ID, c6_in_old=False, nop_in_old=False, knob_env=True):
    """A job-shaped log: the lines the harness, the job command and the bench print. gains: tok/s pct per label against kept."""
    gains = gains or {}
    ls = ['[out] preparing', 'candidate binaries differ from the fixed stack']
    tags = []
    for i in range(1, nrep + 1):
        r = '' if i == 1 else '-r%d' % i
        tags.append(('old-d7%s' % r, 'old', 7, 0.0, '', None))
        for l in LABELS:
            tags.append(('new-%s-d7%s' % (l, r), 'new', 7, gains.get(l, 0.0), l, 7))
            tags.append(('new-%s-d0%s' % (l, r), 'new', 0, gains.get(l, 0.0), l, 0))
        tags.append(('old-d0%s' % r, 'old', 0, 0.0, '', None))
    for t, b, d, g, lab, _ in tags:
        env = ''
        if b == 'new':
            env = ' env ' + C6_ITEM + (' ' + KNOB_ITEM[lab] if lab in KNOB_ITEMS and knob_env else '')
        elif c6_in_old:
            env = ' env ' + C6_ITEM
        ls.append('[out] [10:00:00] bench %s (bin-%s depth %d%s) load: 1.0 1.0 1.0' % (t, b, d, env))
        v = base * (1.0 + g / 100.0) * (1.0 if d == 0 else 0.9)
        ls.append('[out] RAWRESULT result-%s INKLING2_RESULT %s' % (t, json.dumps({'median_tps': round(v, 3), 'ids_sha': [ids], 'reps': reps, 'depth': d, 'tag': t})))
        items = []
        if b == 'new':
            if d == 0:
                items.append(C6LINE)
            var = VAR.get(lab) if variant_ok else 'n=7'
            if proof:
                items.append('NOPDISPATCH %s' % var)
        elif d == 0:
            if c6_in_old:
                items.append(C6LINE)
            if nop_in_old:
                items.append('NOPDISPATCH n=0')
        ls.append('[out] KNOBPROOF tag=%s %s' % (t, ' ; '.join(items)))      # the job command dumps every server log, empty or not
    for l in LABELS:
        t = 'warmup-' + l
        ls.append('[out] [10:00:00] bench %s (bin-new depth 7 env %s%s) load: 1.0 1.0 1.0' % (t, C6_ITEM, (' ' + KNOB_ITEM[l]) if l in KNOB_ITEMS and knob_env else ''))
        ls.append('[out] RAWRESULT result-%s INKLING2_RESULT %s' % (t, json.dumps({'median_tps': base * 0.9, 'ids_sha': [ids], 'reps': reps, 'depth': 7, 'tag': t})))
        ls.append('[out] KNOBPROOF tag=%s %s' % (t, ('NOPDISPATCH %s' % VAR[l]) if proof else ''))
    ls.append('[out] [10:30:00] settle: 1513s after the build (>= 1500s, 1-min load 0.92 < 1.5); thermal record: No thermal warning level has been recorded')
    ls.append('[out] [10:30:00] end of the timed phase: load: 1.2 1.1 1.0; thermal record: No thermal warning level has been recorded')
    ls.append('[out] ab rc=%d' % rc)
    ls.append('[out] [10:30:01] done (failed arms: %d)' % failed)
    return ls


def gains_for(us_per_dispatch, base=33.5):
    """The tok/s gains (pct against kept) of arms whose step time grows by us_per_dispatch x n microseconds."""
    t0 = 1000.0 / base
    return {l: 100.0 * (t0 / (t0 + us_per_dispatch * N_OF[l] / 1000.0) - 1.0) for l in ARMS}


def stripped(ls):
    return [re.sub(r'^\[out\] ', '', s) for s in ls]


def selftest():
    checks = []

    def ck(name, cond):
        checks.append((name, bool(cond)))

    node = 'macmini-2x4jx1'
    # 1: 3.3 us per dispatch -> VALID, MEASURED, CONFIRMED, slope about 3.3 us
    o = read_for(stripped(synth(gains_for(3.3))), jid='job_x', node=node, n=18, explicit=True, meta={'source_log': None})
    ck('valid on a clean log', o['valid'])
    ck('MEASURED, nothing kept', o['decision'] == 'MEASURED' and o['kept_arm'] is None)
    ck('CONFIRMED at 3.3 us per dispatch', o['hypothesis'] == 'CONFIRMED')
    ck('dT1000 about 3.3 ms', abs(o['cost']['dT1000_ms']['mean_ms'] - 3.3) < 0.01)
    ck('slope about 3.3 us per dispatch', abs(o['cost']['slope']['mean_us_per_dispatch'] - 3.3) < 0.01 and o['cost']['slope']['n'] == 6)
    ck('60 timed records plus the four warm-ups', len(o['run_tags']) == 60 + 4 and o['v1'][4][0].startswith('60'))
    ck('proof ok', o['proof_ok'] and not o['proof_missing'])
    ck('V3 ok on the M6 b at the round-39 level', o['v3']['ok'])
    ck('every arm is MEASURED', all(o['arms_decision'][l]['decision'] == 'MEASURED' for l in ARMS))
    # 2: no cost at all -> FALSIFIED
    o = read_for(stripped(synth()), jid='job_x', node=node, n=18, explicit=True)
    ck('FALSIFIED when the dispatches cost nothing', o['valid'] and o['decision'] == 'MEASURED' and o['hypothesis'] == 'FALSIFIED')
    # 3: 2.0 us per dispatch (2.0 ms per token at n = 1000) -> UNRESOLVED
    o = read_for(stripped(synth(gains_for(2.0))), jid='job_x', node=node, n=18, explicit=True)
    ck('UNRESOLVED between 1.0 and 3.0 ms', o['valid'] and o['hypothesis'] == 'UNRESOLVED' and abs(o['cost']['dT1000_ms']['mean_ms'] - 2.0) < 0.01)
    # 4: a missing proof -> INVALID
    o = read_for(stripped(synth(gains_for(3.3), proof=False)), jid='job_x', node=node, n=18, explicit=True)
    ck('INVALID without the dispatch proof', not o['valid'] and 'INVALID' == o['decision'] and any('NOPDISPATCH lines' in x for x in o['invalid_because']))
    # 5: the proof naming another n -> INVALID
    o = read_for(stripped(synth(gains_for(3.3), variant_ok=False)), jid='job_x', node=node, n=18, explicit=True)
    ck('INVALID when the proof names another n', not o['valid'] and any('names n=7' in x for x in o['invalid_because']))
    # 6: the knob missing from the arm's env -> INVALID (V1 switch)
    o = read_for(stripped(synth(gains_for(3.3), knob_env=False)), jid='job_x', node=node, n=18, explicit=True)
    ck('INVALID when the knob is not in the env', not o['valid'] and any('not in its env' in x for x in o['switch_problems']))
    # 7: tokens differ -> INVALID
    o = read_for(stripped(synth(gains_for(3.3), ids='deadbeef')), jid='job_x', node=node, n=18, explicit=True)
    ck('tokens differ -> INVALID reading', not o['valid'] and any('tokens differ' in x for x in o['invalid_because']))
    # 8: a failed harness -> INVALID
    o = read_for(stripped(synth(gains_for(3.3), rc=1, failed=1)), jid='job_x', node=node, n=18, explicit=True)
    ck('INVALID on rc=1 / failed arms', not o['valid'])
    # 9: a c6 line in an old run -> INVALID
    o = read_for(stripped(synth(gains_for(3.3), c6_in_old=True)), jid='job_x', node=node, n=18, explicit=True)
    ck('INVALID when old-d0 carries a C6PROOF line', not o['valid'] and any('old-d0' in x and 'C6PROOF' in x for x in o['proof_bad']))
    # 10: a NOPDISPATCH line in an old run -> INVALID
    o = read_for(stripped(synth(gains_for(3.3), nop_in_old=True)), jid='job_x', node=node, n=18, explicit=True)
    ck('INVALID when old-d0 carries a NOPDISPATCH line', not o['valid'] and any('old-d0' in x and 'NOPDISPATCH' in x for x in o['proof_bad']))
    # 11: the M6 a reports V3 only
    o = read_for(stripped(synth(gains_for(3.3), base=33.0)), jid='job_x', node='macmini-gq7vhw', n=18, explicit=True)
    ck('V3 reported only on the M6 a', o['valid'] and o['v3']['ok'] and not o['v3']['agreement_required'])
    # 12: on the M6 b a kept arm 8 pct off round 39 -> INVALID
    o = read_for(stripped(synth(gains_for(3.3), base=36.5)), jid='job_x', node=node, n=18, explicit=True)
    ck('V3 fails 8 pct off on the M6 b', not o['valid'] and any(x.startswith('V3') for x in o['invalid_because']))
    # 13: a re-run that is invalid again says NOT MEASURED
    o = read_for(stripped(synth(gains_for(3.3), proof=False)), jid='job_x', node=node, n=18, explicit=True, is_rerun=True)
    ck('NOT MEASURED (invalid twice)', 'NOT MEASURED' in state(o))
    bad = [k for k, ok in checks if not ok]
    for o in (read_for(stripped(synth(gains_for(3.3))), jid='job_x', node=node, n=18, explicit=True),):
        render(o)
    print('m6bns_nop selftest: %d checks, %d failed%s' % (len(checks), len(bad), (' (' + '; '.join(bad) + ')') if bad else ''))
    return 1 if bad else 0


def read(n):
    import m6bns_profile as P
    import ablog
    j, is_rerun = P.job_of(n)
    assert j, 'climb round c%s: no job in fleet-jobs-all.json' % n
    path = '%s%s.log' % (P.L, j['id'])
    ls = ablog.lines(path)
    o = read_for(ls, jid=j['id'], node=j.get('node') or j.get('machine'), is_rerun=is_rerun, n=n, meta={'source_log': path})
    return o, j


def main():
    a = sys.argv[1:]
    if not a or a[0] == '--selftest':
        sys.exit(selftest())
    if a[0] == '--log':
        gate = '--gate' in a
        p = a[a.index('--log') + 1]
        ls = [s.rstrip('\n') for s in open(p, errors='replace')]
        o = read_for(ls, jid=None, node=None, n=18, explicit=True, gate=gate)
        render(o)
        return
    n = int(a[0])
    o, j = read(n)
    render(o)
    if '--write' in a:
        assert o['valid'] and not o['gate_log'], 'an INVALID reading writes nothing'
        print('written: record/results/%s' % write42(n, o, j))


if __name__ == '__main__':
    main()
