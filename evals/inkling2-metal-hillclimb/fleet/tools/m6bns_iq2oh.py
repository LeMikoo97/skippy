#!/usr/bin/env python3
"""Round 46 (M6B-NS c14) reader: the iq2_xxs MoE gate/up GEMV owner/helper arms (the six table and mask modes built for the MoE path by the bundle 043788d69b66) against the kept arm at depth 0 (written by
recovery-src/drafts/r46/make-reader.py from the round-45 reader tools/m6bns_iq2mode.py (the original: recovery-src/drafts/r45/make-reader.py), before any spec and before any submit). ONE binary (the standing bundle 41ad949f4e90: the kept
set plus its patches), environment-only: kept (the knob unset: cg_oh on the M6) and two bit-identical modes of GGML_METAL_IQ2XXS_MV never
measured on an M6 node (f16t_oh, f16c_oh, mk_oh, mkc_oh, f4t_oh and g64_oh were withdrawn after the local gates: not instantiated in the standing bundle; ru, ru_oh, r8, v1, off, cg_bal were measured in round 41).

usage: tools/m6bns_iq2oh.py 14            dry run on the job log of the round (the job read from fleet-jobs-all.json)
       tools/m6bns_iq2oh.py 14 --write    writes record/results/<name>.json ONCE (never over) - only on a VALID reading
       tools/m6bns_iq2oh.py --selftest   built cases
       tools/m6bns_iq2mode.py --log <path> [--gate]   an explicit log (a gate log: --gate, shape only, never a measurement)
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
KIND = 'm6bns-iq2mode'
NAME = 'skippy-inkling2-m6bns-c%d-m6b-'
REF_ID = C.REF_ID
LIMIT = C.LIMIT
BAR_PCT = C.BAR_PCT
SUFFIXES = C.SUFFIXES
LABELS = ['kept', 'f16t', 'f16c', 'mk', 'mkc', 'f4t', 'g64']
VAR = {'kept': 'cg_oh', 'f16t': 'f16t_oh', 'f16c': 'f16c_oh', 'mk': 'mk_oh', 'mkc': 'mkc_oh', 'f4t': 'f4t_oh', 'g64': 'g64_oh'}   # the proof line prints the knob value as given
KNOB_ITEM = {l: 'GGML_METAL_IQ2XXS_MV=%s' % v for l, v in VAR.items() if l != 'kept'}      # the kept arm sets no knob
C6_ITEM = 'GGML_METAL_C6_DISPATCH=1'
ARMS = [l for l in LABELS if l != 'kept']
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
IQ2 = re.compile(r'IQ2XXS_MV_TUNING variant=(\S+) smem=(\d+) selected=(\d)')
TAG = re.compile(r'KNOBPROOF tag=(\S+)\s*(.*?)\s*$')
GATE_REC = re.compile(r'^GATE_RECORDS server-(\S+) C6PROOF count=(\d+) IQ2XXS_MV_TUNING count=(\d+)$')
GATE_LINE = re.compile(r'^GATE_LINE (\S+) (.*)$')
r3, spread, robust, pair_stats, env_has = C.r3, C.spread, C.robust, C.pair_stats, C.env_has
C6LINE = ('C6PROOF compute=23 nodes=11473 streak=15 dispatches=81628 elided=58958 c6_groups=6624 c6_elided=11904 chunks=996 | '
          'step_nodes=11473 step_dispatches=3579 step_elided=2760 step_c6_groups=336 step_c6_elided=608 step_chunks=45')   # the shape of a real line
RAW, BENCH = C.RAW, C.BENCH


def verdict(g):
    """The rule as written, for one arm against the kept arm: paired mean >= +1.0 pct, se <= max(0.3 pct, mean / 5),
    at least 5 of 6 pairs in favour, robust gain >= +1.0 pct -> KEPT; a measured loss (mean <= -1.0 pct, se within limit, at most
    one pair in favour) -> REVERT; else NEUTRAL."""
    m, se, fav, nn = g['mean_pct'], g['se_pct'], g['pairs_in_favour'], g['n']
    if m is None or se is None:
        return 'NEUTRAL', 'no paired run'
    if m >= BAR_PCT and se <= g['se_limit_pct'] and fav >= nn - 1 and g['robust_gain_pct'] >= BAR_PCT:
        return 'KEPT', None
    if m <= -BAR_PCT and se <= g['se_limit_pct'] and fav <= 1:
        return 'REVERT', 'a measured loss at depth 0'
    return 'NEUTRAL', ('the gain does not reach +1.0 pct' if m >= 0 else 'the loss does not resolve, or is below 1.0 pct')


def read_for(ls, jid=None, node=None, is_rerun=False, n=None, explicit=False, gate=False, meta=None):
    """The reading of one log: the job's lines (prefixes stripped) or a gate log (shape only)."""
    out = {'kind': KIND, 'round': 46, 'candidate_c': n, 'job': jid, 'node': node, 'is_rerun': is_rerun, 'explicit_log': explicit, 'gate_log': gate,
           'decision_pair': 'each arm new-<label>-d0 against new-kept-d0', 'bar_pct': BAR_PCT, 'arms_registered': [PRE[c] for c in CELLS],
           'variants': VAR}
    out.update(meta or {})
    recs, order = {}, []
    for s in ls:
        m = RAW.match(s)
        if m:
            recs[m.group(1)] = json.loads(m.group(2))
            order.append(m.group(1))
    out['run_tags'] = order
    # the proof: the job command's KNOBPROOF dump (one line per server log, its C6PROOF and IQ2XXS_MV_TUNING lines joined by ' ; ');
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
        items = [x for x in gate_lines.get(tag, []) if x.startswith('C6PROOF') or 'IQ2XXS_MV_TUNING' in x]
        items += ['C6PROOF'] * max(0, n6 - sum(1 for x in items if x.startswith('C6PROOF')))
        if not any('IQ2XXS_MV_TUNING' in x for x in items) and nq:
            items.append('IQ2XXS_MV_TUNING variant=? smem=0 selected=1')
        dumped.append(tag)
        proof.setdefault(tag, []).extend(items)
    pproof = {}
    for tag, items in proof.items():
        lines = [x for x in items if x.startswith('C6PROOF')]
        qlines = [x for x in items if 'IQ2XXS_MV_TUNING' in x]
        steps = []
        for x in lines:
            m = C.C6.match(x)
            steps.append(None if m is None else {'compute': int(m.group(1)), 'nodes': int(m.group(9)), 'step_dispatches': int(m.group(10)),
                                                 'step_c6_groups': int(m.group(12)), 'step_c6_elided': int(m.group(13))})
        variants = [(IQ2.search(x).group(1) if IQ2.search(x) else None) for x in qlines]
        pproof[tag] = {'c6proof_lines': len(lines), 'iq2_lines': len(qlines), 'iq2_variants': variants,
                       'iq2_selected': [(IQ2.search(x).group(3) if IQ2.search(x) else None) for x in qlines], 'steps': steps}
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
            kn = KNOB_ITEM.get(lab)
            hask = env_has(env, kn) if kn else any(env_has(env, v) for v in KNOB_ITEM.values())
            if has6 != want6:
                sw.append('%s: the c6 switch is %s there' % (t, 'off' if want6 else 'on'))
            if kn:
                if not hask:
                    sw.append('%s: the knob %s is not in its env' % (t, kn))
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
          ('the three warm-ups ran', warm_ok)]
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
            n6, vs = p['c6proof_lines'], p['iq2_variants']
            lab = c[:-3]
            if c.endswith('d0') and not c.startswith('old'):
                if n6 != 1:
                    proof_bad.append('%s carries %d C6PROOF lines (exactly one required: the c6 switch is set there)' % (t, n6))
                elif not gate and not (p['steps'] and p['steps'][0] and p['steps'][0]['step_c6_elided'] > 0):
                    proof_bad.append('%s: the C6PROOF line has no positive reduction' % t)
                if len(vs) != 1:
                    proof_bad.append('%s carries %d IQ2XXS_MV_TUNING lines (exactly one required)' % (t, len(vs)))
                elif vs[0] != VAR[lab] and not (gate and vs[0] == '?'):
                    proof_bad.append('%s: the kernel proof names variant %s, the arm is %s' % (t, vs[0], VAR[lab]))
                elif not gate and p['iq2_selected'][0] != '1':
                    proof_bad.append('%s: the kernel proof line says selected=%s (the variant did not fit the shape)' % (t, p['iq2_selected'][0]))
            elif n6:
                proof_bad.append('%s carries %d C6PROOF lines (the c6 switch is off there, or a depth-7 run)' % (t, n6))
            if vs and c.startswith('old'):
                proof_bad.append('%s carries an IQ2XXS_MV_TUNING line (the old binary prints none)' % t)
            if vs and c.endswith('d7') and not gate and vs[0] != VAR.get(lab):
                proof_bad.append('%s: the kernel proof names variant %s at depth 7, the arm is %s' % (t, vs[0], VAR.get(lab)))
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
    # ---- the decision of the round: every arm against new-kept-d0 at depth 0
    out['arms_decision'] = {}
    for l in ARMS:
        g = pair_stats(kept[l + '_d0'], kept[REF])
        if not out['valid']:
            d, why = 'INVALID', None
        elif not ids_ok:
            d, why = 'REVERT', 'tokens differ'
        else:
            d, why = verdict(g)
        out['arms_decision'][l] = {'variant': VAR[l], 'gain_d0': g, 'gain_d0_vs_old': pair_stats(kept[l + '_d0'], kept['old_d0']),
                                   'gain_d7_reported_only': pair_stats(kept[l + '_d7'], kept['kept_d7']), 'decision': d, 'why': why}
    passing = [l for l in ARMS if out['arms_decision'][l]['decision'] == 'KEPT']
    if not out['valid']:
        out['decision'], out['kept_arm'] = 'INVALID', None
    elif passing:
        best = max(passing, key=lambda l: out['means'][l + '_d0'])
        out['decision'], out['kept_arm'] = 'KEPT', best
        out['why'] = 'the %s arm (%s) passes the bar with the best depth-0 mean' % (best, VAR[best])
    else:
        out['decision'], out['kept_arm'] = 'FALSIFIED', None
        out['why'] = 'no variant arm passes the bar against the kept arm (cg_oh)'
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
        s += '; one dipped run excluded with its repetition (%s %s)' % (o['v4']['excluded_repetition']['arm'], o['v4']['excluded_repetition']['suffix'] or 'r1')
    return s


def render(o):
    print('climb round %s - job %s%s - node %s - the iq2_xxs MoE gate/up GEMV selector-mode arms (explicit log: %s%s)' % (
        o['round'], o['job'], ' (the re-run)' if o['is_rerun'] else '', o['node'], o['explicit_log'], '; GATE LOG, shape only' if o['gate_log'] else ''))
    print('STATE: ' + state(o))
    f = lambda x: '-' if x is None else '%.3f' % x      # noqa: E731
    print('means depth 0: old %s | kept (cg_oh) %s | %s' % (f(o['means']['old_d0']), f(o['means']['kept_d0']),
          ' | '.join('%s %s' % (l, f(o['means'][l + '_d0'])) for l in ARMS)))
    print('means depth 7 (reported only): old %s | kept %s | %s' % (f(o['means']['old_d7']), f(o['means']['kept_d7']),
          ' | '.join('%s %s' % (l, f(o['means'][l + '_d7'])) for l in ARMS)))
    g = o['kept_vs_old_d0']
    print('reference: kept against old-d0 (drift): paired gain %s pct (se %s)' % (f(g['mean_pct']), f(g['se_pct'])))
    for l in ARMS:
        a = o['arms_decision'][l]
        g = a['gain_d0']
        print('ARM %-5s (%-6s): %s - paired gain vs kept %s pct (se %s, limit %s; %d of %d pairs in favour; robust %s pct)%s | vs old %s pct | d7 reported %s pct' % (
            l, a['variant'], a['decision'], f(g['mean_pct']), f(g['se_pct']), f(g['se_limit_pct']), g['pairs_in_favour'], g['n'], f(g['robust_gain_pct']),
            (' (' + a['why'] + ')') if a.get('why') else '', f(a['gain_d0_vs_old']['mean_pct']), f(a['gain_d7_reported_only']['mean_pct'])))
    print('proof: C6PROOF per run %s' % {t: v['c6proof_lines'] for t, v in sorted(o['proof'].items())})
    print('proof: IQ2XXS_MV_TUNING variant per run %s' % {t: v['iq2_variants'] for t, v in sorted(o['proof'].items())})
    print('V1: ' + '; '.join('%s=%s' % (k, 'ok' if ok else 'FAIL') for k, ok in o['v1']) + ('' if not o['switch_problems'] else ' | ' + ' ; '.join(o['switch_problems'][:6])))
    print('V2: reference in all arms = %s' % o['v2']['reference_in_all_arms'])
    print('V3: kept mean %s against round 39 (%s tok/s): %s pct (window 5 pct on the M6 b; reported only elsewhere) = %s' % (
        f(o['v3']['kept_mean_tps']), R39_TPS, f(o['v3']['diff_pct']), o['v3']['ok']))
    print('records: settle %s | load at end %s (limit %s) | clean %s' % ((o['records']['settle'] or 'none')[:100], o['records']['load_at_end'], o['records']['load_limit'], o['records']['records_clean']))
    print('V4: spreads %s pct | dipped %s | excluded %s' % (o['v4']['spread_pct'], {c: v for c, v in o['v4']['dipped_runs'].items() if v}, o['v4']['excluded_repetition']))


# ---------------------------------------------------------------- the result file (written ONCE)
def write45(n, o, j):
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
    o['candidate'] = ('Round 46 (M6B-NS c14): the iq2_xxs MoE gate/up GEMV owner/helper arms against the kept arm at depth 0 on %s - %s. %s'
                      % (o.get('node'), o['decision'], o.get('why') or ''))
    with open(path, 'w') as fh:
        json.dump(o, fh, indent=1, sort_keys=True)
    return name


# ---------------------------------------------------------------- self-test
def synth(gains=None, base=33.5, proof=True, variant_ok=True, reps=3, nrep=6, rc=0, failed=0, ids=REF_ID, c6_in_old=False, knob_env=True, selected='1', iq2_in_old=False):
    """A job-shaped log: the lines the harness, the job command and the bench print."""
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
            env = ' env ' + C6_ITEM + (' ' + KNOB_ITEM[lab] if lab in KNOB_ITEM and knob_env else '')
        elif c6_in_old:
            env = ' env ' + C6_ITEM
        ls.append('[out] [10:00:00] bench %s (bin-%s depth %d%s) load: 1.0 1.0 1.0' % (t, b, d, env))
        v = base * (1.0 + g / 100.0) * (1.0 if d == 0 else 0.9)
        ls.append('[out] RAWRESULT result-%s INKLING2_RESULT %s' % (t, json.dumps({'median_tps': round(v, 3), 'ids_sha': [ids], 'reps': reps, 'depth': d, 'tag': t})))
        items = []
        if b == 'new':
            if d == 0:
                items.append(C6LINE)
            var = VAR.get(lab) if variant_ok else 'zzz'
            if proof and lab:
                items.append('IQ2XXS_MV_TUNING variant=%s smem=8960 selected=%s' % (var, selected))
        elif c6_in_old and d == 0:
            items.append(C6LINE)
        if iq2_in_old and b == 'old':
            items.append('IQ2XXS_MV_TUNING variant=cg_oh smem=8960 selected=1')
        ls.append('[out] KNOBPROOF tag=%s %s' % (t, ' ; '.join(items)))      # the job command dumps every server log, empty or not
    for l in LABELS:
        t = 'warmup-' + l
        ls.append('[out] [10:00:00] bench %s (bin-new depth 7 env %s%s) load: 1.0 1.0 1.0' % (t, C6_ITEM, (' ' + KNOB_ITEM[l]) if l in KNOB_ITEM and knob_env else ''))
        ls.append('[out] RAWRESULT result-%s INKLING2_RESULT %s' % (t, json.dumps({'median_tps': base * 0.9, 'ids_sha': [ids], 'reps': reps, 'depth': 7, 'tag': t})))
        ls.append('[out] KNOBPROOF tag=%s IQ2XXS_MV_TUNING variant=%s smem=8960 selected=1' % (t, VAR[l]))
    ls.append('[out] [10:30:00] settle: 1513s after the build (>= 1500s, 1-min load 0.92 < 1.5); thermal record: No thermal warning level has been recorded')
    ls.append('[out] [10:30:00] end of the timed phase: load: 1.2 1.1 1.0; thermal record: No thermal warning level has been recorded')
    ls.append('[out] ab rc=%d' % rc)
    ls.append('[out] [10:30:01] done (failed arms: %d)' % failed)
    return ls


def stripped(ls):
    return [re.sub(r'^\[out\] ', '', s) for s in ls]


def selftest():
    checks = []

    def ck(name, cond):
        checks.append((name, bool(cond)))

    node = 'macmini-2x4jx1'
    # 1: a passing arm and nothing else -> KEPT f4c, the others NEUTRAL
    o = read_for(stripped(synth({'g64': 3.0})), jid='job_x', node=node, n=14, explicit=True, meta={'source_log': None})
    ck('valid on a clean log', o['valid'])
    ck('KEPT f4c', o['decision'] == 'KEPT' and o['kept_arm'] == 'g64')
    ck('the other arms NEUTRAL', all(o['arms_decision'][l]['decision'] == 'NEUTRAL' for l in ARMS if l != 'g64'))
    ck('f4c gain about 3 pct', abs(o['arms_decision']['g64']['gain_d0']['mean_pct'] - 3.0) < 0.01)
    ck('%d timed records plus the %d warm-ups' % (12 * (len(LABELS) + 1), len(LABELS)), len(o['run_tags']) == 12 * (len(LABELS) + 1) + len(LABELS) and o['v1'][4][0].startswith(str(12 * (len(LABELS) + 1))))
    ck('proof ok', o['proof_ok'] and not o['proof_missing'])
    ck('V3 ok on the M6 b at the round-39 level', o['v3']['ok'])
    # 2: no arm passes -> FALSIFIED
    o = read_for(stripped(synth()), jid='job_x', node=node, n=14, explicit=True)
    ck('FALSIFIED when no arm passes', o['valid'] and o['decision'] == 'FALSIFIED' and o['kept_arm'] is None)
    # 3: a loss resolves to REVERT
    o = read_for(stripped(synth({'mk': -4.0})), jid='job_x', node=node, n=14, explicit=True)
    ck('REVERT on a measured loss', o['arms_decision']['mk']['decision'] == 'REVERT' and o['decision'] == 'FALSIFIED')
    # 4: a missing proof -> INVALID
    o = read_for(stripped(synth({'g64': 3.0}, proof=False)), jid='job_x', node=node, n=14, explicit=True)
    ck('INVALID without the kernel proof', not o['valid'] and 'INVALID' == o['decision'] and any('IQ2XXS_MV_TUNING lines' in x for x in o['invalid_because']))
    # 5: the proof naming another variant -> INVALID
    o = read_for(stripped(synth({'g64': 3.0}, variant_ok=False)), jid='job_x', node=node, n=14, explicit=True)
    ck('INVALID when the proof names another variant', not o['valid'] and any('names variant' in x for x in o['invalid_because']))
    # 6: the knob missing from the arm's env -> INVALID (V1 switch)
    o = read_for(stripped(synth({'g64': 3.0}, knob_env=False)), jid='job_x', node=node, n=14, explicit=True)
    ck('INVALID when the knob is not in the env', not o['valid'] and any('not in its env' in x for x in o['switch_problems']))
    # 7: tokens differ -> REVERT per arm, no keep
    o = read_for(stripped(synth({'g64': 3.0}, ids='deadbeef')), jid='job_x', node=node, n=14, explicit=True)
    ck('tokens differ -> INVALID reading', not o['valid'] and any('tokens differ' in x for x in o['invalid_because']))
    # 8: a failed harness -> INVALID
    o = read_for(stripped(synth({'g64': 3.0}, rc=1, failed=1)), jid='job_x', node=node, n=14, explicit=True)
    ck('INVALID on rc=1 / failed arms', not o['valid'])
    # 9: a c6 line in an old run -> INVALID
    o = read_for(stripped(synth({'g64': 3.0}, c6_in_old=True)), jid='job_x', node=node, n=14, explicit=True)
    ck('INVALID when old-d0 carries a C6PROOF line', not o['valid'] and any('old-d0' in x and 'C6PROOF' in x for x in o['proof_bad']))
    # 10: two arms pass -> the best mean
    o = read_for(stripped(synth({'g64': 3.0, 'mk': 2.0})), jid='job_x', node=node, n=14, explicit=True)
    ck('two passing arms -> the best mean', o['decision'] == 'KEPT' and o['kept_arm'] == 'g64' and o['arms_decision']['mk']['decision'] == 'KEPT')
    # 11: the M6 a reports V3 only
    o = read_for(stripped(synth({'g64': 3.0}, base=33.0)), jid='job_x', node='macmini-gq7vhw', n=14, explicit=True)
    ck('V3 reported only on the M6 a', o['valid'] and o['v3']['ok'] and not o['v3']['agreement_required'])
    # 12: on the M6 b a kept arm 8 pct off round 39 -> INVALID
    o = read_for(stripped(synth({'g64': 3.0}, base=36.5)), jid='job_x', node=node, n=14, explicit=True)
    ck('V3 fails 8 pct off on the M6 b', not o['valid'] and any(x.startswith('V3') for x in o['invalid_because']))
    # 13: a re-run that is invalid again says NOT MEASURED
    o = read_for(stripped(synth({'g64': 3.0}, proof=False)), jid='job_x', node=node, n=14, explicit=True, is_rerun=True)
    ck('NOT MEASURED (invalid twice)', 'NOT MEASURED' in state(o))
    # 14: a proof line with selected=0 -> INVALID
    o = read_for(stripped(synth({'f16t': 3.0}, selected='0')), jid='job_x', node=node, n=14, explicit=True)
    ck('INVALID when the proof line says selected=0', not o['valid'] and any('selected=0' in x for x in o['proof_bad']))
    # 15: an IQ2XXS_MV_TUNING line in an old run -> INVALID
    o = read_for(stripped(synth({'f16t': 3.0}, iq2_in_old=True)), jid='job_x', node=node, n=14, explicit=True)
    ck('INVALID when old-d0 carries an IQ2XXS_MV_TUNING line', not o['valid'] and any('old-d0' in x and 'IQ2XXS_MV_TUNING line' in x for x in o['proof_bad']))
    bad = [k for k, ok in checks if not ok]
    for o in (read_for(stripped(synth({'g64': 3.0})), jid='job_x', node=node, n=14, explicit=True),):
        render(o)
    print('m6bns_iq2oh selftest: %d checks, %d failed%s' % (len(checks), len(bad), (' (' + '; '.join(bad) + ')') if bad else ''))
    return 1 if bad else 0


def read(n):
    import m6bns_profile as P
    import ablog
    j, is_rerun = P.job_of(n)
    assert j, 'climb round %s: no job in fleet-jobs-all.json' % n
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
        o = read_for(ls, jid=None, node=None, n=14, explicit=True, gate=gate)
        render(o)
        return
    n = int(a[0])
    o, j = read(n)
    render(o)
    if '--write' in a:
        assert o['valid'] and not o['gate_log'], 'an INVALID reading writes nothing'
        print('written: record/results/%s' % write45(n, o, j))


if __name__ == '__main__':
    main()
