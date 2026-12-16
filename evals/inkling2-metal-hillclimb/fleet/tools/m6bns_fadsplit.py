"""Round 47 (M6B-NS c15) reader: the FLASH_ATTN_EXT decode kernel per-thread split arms against the kept arm at depth 0 (written %s,
before any spec and before any submit). ONE binary (the bundle b4545b536a96 = 41ad949f4e90 + dspark-favec-decode-split.patch LAST, a
SELF-CONTAINED patch against the pinned tuning file: it adds the includes, the pick logging FA_VEC_PICK and the switch
GGML_METAL_FA_VEC_CFG=<Q>,<NE> acting on the DECODE key only - q4_0, head 128, KV bucket 2, batch bucket 0; NO table row), five
environment cells of INKLING2_NEW_ENV: old (the fixed stack), kept (the kept env, the switch unset) and three arms adding
GGML_METAL_FA_VEC_CFG=1,2 (d12), =1,4 (d14) or =2,4 (d24) to the kept env. The proof, per server log: the C6PROOF line; for an arm
exactly one 'FA_VEC_CFG q=<n> ne=<n> ne11=<n>' naming its split and exactly one decode-key 'FA_VEC_PICK ... kvb=2 qb=0 q=<n> ne=<n>
src=switch' naming the same split; for kept NO FA_VEC_CFG line and exactly one decode-key FA_VEC_PICK (never src=switch); for old no
FA_VEC_CFG line (no pick line required: the fixed stack prints none); no FA_VEC_SWITCH_INVALID anywhere. An arm whose split equals the
kept pick is an A A control (reported as such; decided by the rule as written). Part A amended 2026-12-16T08:06:05Z (V4 as amended here).

usage: tools/m6bns_fadsplit.py 15            dry run on the job log of the round (the argument is the candidate's c-number: m6bns-c15)
       tools/m6bns_fadsplit.py 15 --write    writes record/results/<name>.json ONCE (never over) - only on a VALID reading
       tools/m6bns_fadsplit.py --selftest    built cases
       tools/m6bns_fadsplit.py --log <path> [--gate]   an explicit log (a gate log: --gate, shape only, never a measurement)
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
KIND = 'm6bns-fadsplit'
NAME = 'skippy-inkling2-m6bns-c%d-m6b-'
REF_ID = C.REF_ID
LIMIT = C.LIMIT
BAR_PCT = C.BAR_PCT
SUFFIXES = C.SUFFIXES
LABELS = ['kept', 'd12', 'd14', 'd24']
VAR = {'kept': None, 'd12': 'q=1 ne=2', 'd14': 'q=1 ne=4', 'd24': 'q=2 ne=4'}   # the split the FA_VEC_CFG line and the decode-key src=switch pick must name
KEPT_ITEMS = ['GGML_METAL_MUL_MV_SMALL_K=128', 'GGML_METAL_MUL_MV_NSG=1']      # the round-42 kept env: in EVERY new run, kept included
KNOB_ITEMS = {'d12': KEPT_ITEMS + ['GGML_METAL_FA_VEC_CFG=1,2'], 'd14': KEPT_ITEMS + ['GGML_METAL_FA_VEC_CFG=1,4'], 'd24': KEPT_ITEMS + ['GGML_METAL_FA_VEC_CFG=2,4']}   # an arm adds its switch to the kept env
KNOB_ITEM = {l: ' '.join(v) for l, v in KNOB_ITEMS.items()}
FA_ITEMS = sorted({k for v in KNOB_ITEMS.values() for k in v if k.startswith('GGML_METAL_FA_VEC_')})   # the keys that must be absent from kept and old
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
FA = re.compile(r'^FA_VEC_CFG q=(\d+) ne=(\d+) ne11=(\d+)$')            # the switch's proof line
PICK = re.compile(r'^FA_VEC_PICK fam=(\d+) type=(\S+) dk=(\d+) dv=(\d+) kvb=(\d+) qb=(\d+) q=(\d+) ne=(\d+) src=(\w+)$')


def shape_of(x):
    m = FA.match(x)
    return ('q=%s ne=%s' % (m.group(1), m.group(2))) if m else None


def pick_shape_of(x):
    """'q=<n> ne=<n> src=<s>' of a DECODE-KEY pick (kvb=2 qb=0); None for any other pick line."""
    m = PICK.match(x)
    if not m or m.group(5) != '2' or m.group(6) != '0':
        return None
    return 'q=%s ne=%s src=%s' % (m.group(7), m.group(8), m.group(9))


TAG = re.compile(r'KNOBPROOF tag=(\S+)\s*(.*?)\s*$')
GATE_REC = re.compile(r'^GATE_RECORDS server-(\S+) C6PROOF count=(\d+) FA_VEC_CFG count=(\d+) FA_VEC_PICK count=(\d+)$')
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
    out = {'kind': KIND, 'round': 47, 'candidate_c': n, 'job': jid, 'node': node, 'is_rerun': is_rerun, 'explicit_log': explicit, 'gate_log': gate,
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
    # the proof: the job command's KNOBPROOF dump (one line per server log, its C6PROOF, FA_VEC_CFG and FA_VEC_PICK lines joined by ' ; ');
    # a gate log's GATE_RECORDS / GATE_LINE lines stand in for the shape
    proof, dumped, gate_lines, gate_counts = {}, [], {}, {}
    for s in ls:
        m = GATE_REC.match(s)
        if m:
            gate_counts[m.group(1)] = (int(m.group(2)), int(m.group(3)), int(m.group(4)))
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
    for tag, (n6, nq, nfa) in gate_counts.items():
        items = [x for x in gate_lines.get(tag, []) if x.startswith('C6PROOF') or x.startswith('FA_VEC_CFG') or x.startswith('FA_VEC_PICK')]
        items += ['C6PROOF'] * max(0, n6 - sum(1 for x in items if x.startswith('C6PROOF')))
        if not any(x.startswith('FA_VEC_CFG') for x in items) and nq:
            items.append('FA_VEC_CFG q=? ne=? ne11=0')
        if not any(x.startswith('FA_VEC_PICK') for x in items) and nfa:
            items.append('FA_VEC_PICK fam=0 type=? dk=0 dv=0 kvb=2 qb=0 q=? ne=? src=?')
        dumped.append(tag)
        proof.setdefault(tag, []).extend(items)
    pproof = {}
    for tag, items in proof.items():
        lines = [x for x in items if x.startswith('C6PROOF')]
        qlines = [x for x in items if x.startswith('FA_VEC_CFG')]
        picks = [x for x in items if x.startswith('FA_VEC_PICK')]
        bads = [x for x in items if 'FA_VEC_SWITCH_INVALID' in x]
        steps = []
        for x in lines:
            m = C.C6.match(x)
            steps.append(None if m is None else {'compute': int(m.group(1)), 'nodes': int(m.group(9)), 'step_dispatches': int(m.group(10)),
                                                 'step_c6_groups': int(m.group(12)), 'step_c6_elided': int(m.group(13))})
        variants = [shape_of(x) for x in qlines]
        dpicks = [d for d in (pick_shape_of(x) for x in picks) if d]
        pproof[tag] = {'c6proof_lines': len(lines), 'shape_lines': len(qlines), 'shapes': variants, 'pick_lines': len(picks),
                       'decode_picks': dpicks, 'invalid_lines': bads, 'steps': steps}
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
            hask = all(env_has(env, k) for k in kns) if kns else False
            hasfa = any(env_has(env, k) for k in FA_ITEMS)
            if has6 != want6:
                sw.append('%s: the c6 switch is %s there' % (t, 'off' if want6 else 'on'))
            if want6 and not all(env_has(env, k) for k in KEPT_ITEMS):
                sw.append('%s: the round-42 kept env is not in its env' % t)
            if kns:
                if not hask:
                    sw.append('%s: the knob %s is not in its env' % (t, ' '.join(kns)))
            elif lab == 'kept' and hasfa:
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
            n6, vs, dp, bads = p['c6proof_lines'], p['shapes'], p['decode_picks'], p['invalid_lines']
            lab = c[:-3]
            if c.endswith('d0') and not c.startswith('old'):
                if n6 != 1:
                    proof_bad.append('%s carries %d C6PROOF lines (exactly one required: the c6 switch is set there)' % (t, n6))
                elif not gate and not (p['steps'] and p['steps'][0] and p['steps'][0]['step_c6_elided'] > 0):
                    proof_bad.append('%s: the C6PROOF line has no positive reduction' % t)
            elif n6:
                proof_bad.append('%s carries %d C6PROOF lines (the c6 switch is off there, or a depth-7 run)' % (t, n6))
            if bads:
                proof_bad.append('%s: FA_VEC_SWITCH_INVALID in its proof: %s' % (t, bads[0][:80]))
            if not c.endswith('d0') and not c.startswith('old'):
                pass          # a depth-7 run never looks up the decode key (qb=0): MEASURED in the local gate (FA_VEC_CFG count=0 in every d7 log); the switch proof is required in the depth-0 runs only (Part A, second amendment)
            elif lab != 'kept' and not c.startswith('old'):
                if len(vs) != 1:
                    proof_bad.append('%s carries %d FA_VEC_CFG lines (exactly one required)' % (t, len(vs)))
                elif vs[0] != VAR[lab] and not (gate and '?' in vs[0]):
                    proof_bad.append('%s: the switch proof names the split %s, the arm is %s' % (t, vs[0], VAR[lab]))
                if len(dp) != 1:
                    proof_bad.append('%s carries %d decode-key FA_VEC_PICK lines (kvb=2 qb=0; exactly one required)' % (t, len(dp)))
                elif dp[0] != VAR[lab] + ' src=switch' and not (gate and '?' in dp[0]):
                    proof_bad.append('%s: the decode-key pick names %s, the arm is %s src=switch' % (t, dp[0], VAR[lab]))
            elif lab == 'kept':
                if vs:
                    proof_bad.append('%s: the kept arm carries %d FA_VEC_CFG lines (the switch must be unset)' % (t, len(vs)))
                if len(dp) != 1:
                    proof_bad.append('%s: the kept arm carries %d decode-key FA_VEC_PICK lines (exactly one required)' % (t, len(dp)))
                elif dp[0].endswith('src=switch'):
                    proof_bad.append('%s: a src=switch pick in the kept arm (%s)' % (t, dp[0]))
            elif vs:
                proof_bad.append('%s carries a FA_VEC_CFG line (the fixed stack prints none)' % t)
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
    kdp = pproof.get(PRE[REF], {}).get('decode_picks', [])
    out['kept_decode_pick'] = kdp[0] if kdp else None
    out['aa_control_arms'] = [l for l in ARMS if out['kept_decode_pick'] and out['kept_decode_pick'].split(' src=')[0] == VAR[l]]   # an arm whose split equals the kept pick: an A A control, decided by the rule as written
    passing = [l for l in ARMS if out['arms_decision'][l]['decision'] == 'KEPT']
    if not out['valid']:
        out['decision'], out['kept_arm'] = 'INVALID', None
    elif passing:
        best = max(passing, key=lambda l: out['means'][l + '_d0'])
        out['decision'], out['kept_arm'] = 'KEPT', best
        out['why'] = 'the %s arm (%s) passes the bar with the best depth-0 mean' % (best, VAR[best])
    else:
        out['decision'], out['kept_arm'] = 'FALSIFIED', None
        out['why'] = 'no per-thread split arm passes the bar against the kept arm at the decode shape'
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
    print('climb round %s - job %s%s - node %s - the FLASH_ATTN_EXT per-thread split arms (explicit log: %s%s)' % (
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
        print('ARM %-4s (%-10s): %s - paired gain vs kept %s pct (se %s, limit %s; %d of %d pairs in favour; robust %s pct)%s | vs old %s pct | d7 reported %s pct' % (
            l, a['variant'], a['decision'], f(g['mean_pct']), f(g['se_pct']), f(g['se_limit_pct']), g['pairs_in_favour'], g['n'], f(g['robust_gain_pct']),
            (' (' + a['why'] + ')') if a.get('why') else '', f(a['gain_d0_vs_old']['mean_pct']), f(a['gain_d7_reported_only']['mean_pct'])))
    print('proof: C6PROOF per run %s' % {t: v['c6proof_lines'] for t, v in sorted(o['proof'].items())})
    print('proof: FA_VEC_CFG split per run %s' % {t: v['shapes'] for t, v in sorted(o['proof'].items())})
    print('proof: decode-key pick per run %s' % {t: v['decode_picks'] for t, v in sorted(o['proof'].items())})
    print('kept decode-key pick %s | A A control arms %s' % (o['kept_decode_pick'], o['aa_control_arms']))
    print('V1: ' + '; '.join('%s=%s' % (k, 'ok' if ok else 'FAIL') for k, ok in o['v1']) + ('' if not o['switch_problems'] else ' | ' + ' ; '.join(o['switch_problems'][:6])))
    print('V2: reference in all arms = %s' % o['v2']['reference_in_all_arms'])
    print('V3: kept mean %s against round 39 (%s tok/s): %s pct (window 5 pct on the M6 b; reported only elsewhere) = %s' % (
        f(o['v3']['kept_mean_tps']), R39_TPS, f(o['v3']['diff_pct']), o['v3']['ok']))
    print('records: settle %s | load at end %s (limit %s) | clean %s' % ((o['records']['settle'] or 'none')[:100], o['records']['load_at_end'], o['records']['load_limit'], o['records']['records_clean']))
    print('V4: spreads %s pct | dipped %s | excluded %s' % (o['v4']['spread_pct'], {c: v for c, v in o['v4']['dipped_runs'].items() if v}, o['v4']['excluded_repetition']))


# ---------------------------------------------------------------- the result file (written ONCE)
def write47(n, o, j):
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
    o['candidate'] = ('Round 47 (M6B-NS c15): the FLASH_ATTN_EXT per-thread split arms (d12, d14, d24 against kept; the decode-key switch) at depth 0 on %s - %s. %s'
                      % (o.get('node'), o['decision'], o.get('why') or ''))
    with open(path, 'w') as fh:
        json.dump(o, fh, indent=1, sort_keys=True)
    return name


# ---------------------------------------------------------------- self-test
def synth(gains=None, base=33.5, proof=True, variant_ok=True, reps=3, nrep=6, rc=0, failed=0, ids=REF_ID, c6_in_old=False, knob_env=True, kept_env=True, kept_knob=False, kept_src='default', kept_split='1 ne=1'):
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
            env = ' env ' + C6_ITEM + ((' ' + ' '.join(KEPT_ITEMS)) if kept_env else '') + (
                (' ' + KNOB_ITEMS[lab][-1]) if lab in KNOB_ITEMS and knob_env else ((' ' + FA_ITEMS[0]) if (lab == 'kept' and kept_knob) else ''))
        elif c6_in_old:
            env = ' env ' + C6_ITEM
        ls.append('[out] [10:00:00] bench %s (bin-%s depth %d%s) load: 1.0 1.0 1.0' % (t, b, d, env))
        v = base * (1.0 + g / 100.0) * (1.0 if d == 0 else 0.9)
        ls.append('[out] RAWRESULT result-%s INKLING2_RESULT %s' % (t, json.dumps({'median_tps': round(v, 3), 'ids_sha': [ids], 'reps': reps, 'depth': d, 'tag': t})))
        items = []
        if b == 'new':
            if d == 0:
                items.append(C6LINE)
            var = (VAR.get(lab) if variant_ok else 'q=9 ne=9') or ('q=1 ne=%s' % kept_split.split(' ne=')[1])
            if proof and lab:
                if lab != 'kept':
                    items.append('FA_VEC_CFG %s ne11=4096' % var)
                items.append('FA_VEC_PICK fam=11 type=q4_0 dk=128 dv=128 kvb=2 qb=0 %s src=%s' % (var, 'switch' if lab != 'kept' else kept_src))
                items.append('FA_VEC_PICK fam=11 type=q4_0 dk=128 dv=128 kvb=1 qb=4 q=1 ne=4 src=default')   # another lookup key: never the decode key
        elif c6_in_old and d == 0:
            items.append(C6LINE)
        ls.append('[out] KNOBPROOF tag=%s %s' % (t, ' ; '.join(items)))      # the job command dumps every server log, empty or not
    for l in LABELS:
        t = 'warmup-' + l
        ls.append('[out] [10:00:00] bench %s (bin-new depth 7 env %s%s) load: 1.0 1.0 1.0' % (
            t, C6_ITEM, ((' ' + ' '.join(KEPT_ITEMS)) if kept_env else '') + ((' ' + KNOB_ITEMS[l][-1]) if l in KNOB_ITEMS and knob_env else '')))
        ls.append('[out] RAWRESULT result-%s INKLING2_RESULT %s' % (t, json.dumps({'median_tps': base * 0.9, 'ids_sha': [ids], 'reps': reps, 'depth': 7, 'tag': t})))
        ls.append('[out] KNOBPROOF tag=%s %s' % (t, (('FA_VEC_CFG %s ne11=4096 ; ' % VAR[l]) if l != 'kept' else '') + 'FA_VEC_PICK fam=11 type=q4_0 dk=128 dv=128 kvb=2 qb=0 %s src=%s' % (VAR[l] if l != 'kept' else kept_split, 'switch' if l != 'kept' else kept_src)))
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
    # 1: a passing arm and nothing else -> KEPT d12, the others NEUTRAL
    o = read_for(stripped(synth({'d12': 3.0})), jid='job_x', node=node, n=15, explicit=True, meta={'source_log': None})
    ck('valid on a clean log', o['valid'])
    ck('KEPT d12', o['decision'] == 'KEPT' and o['kept_arm'] == 'd12')
    ck('the other arms NEUTRAL', all(o['arms_decision'][l]['decision'] == 'NEUTRAL' for l in ARMS if l != 'd12'))
    ck('d12 gain about 3 pct', abs(o['arms_decision']['d12']['gain_d0']['mean_pct'] - 3.0) < 0.01)
    ck('60 timed records plus the four warm-ups', len(o['run_tags']) == 60 + 4 and o['v1'][4][0].startswith('60'))
    ck('proof ok', o['proof_ok'] and not o['proof_missing'])
    ck('V3 ok on the M6 b at the round-39 level', o['v3']['ok'])
    ck('the kept decode pick read (q=1 ne=1 src=default), no A A control arm', o['kept_decode_pick'] == 'q=1 ne=1 src=default' and o['aa_control_arms'] == [])
    # 2: no arm passes -> FALSIFIED
    o = read_for(stripped(synth()), jid='job_x', node=node, n=15, explicit=True)
    ck('FALSIFIED when no arm passes', o['valid'] and o['decision'] == 'FALSIFIED' and o['kept_arm'] is None)
    # 3: a loss resolves to REVERT
    o = read_for(stripped(synth({'d24': -4.0})), jid='job_x', node=node, n=15, explicit=True)
    ck('REVERT on a measured loss', o['arms_decision']['d24']['decision'] == 'REVERT' and o['decision'] == 'FALSIFIED')
    # 4: a missing proof -> INVALID
    o = read_for(stripped(synth({'d12': 3.0}, proof=False)), jid='job_x', node=node, n=15, explicit=True)
    ck('INVALID without the switch proof', not o['valid'] and 'INVALID' == o['decision'] and any('FA_VEC_CFG lines' in x for x in o['invalid_because']))
    # 5: the proof naming another split -> INVALID
    o = read_for(stripped(synth({'d12': 3.0}, variant_ok=False)), jid='job_x', node=node, n=15, explicit=True)
    ck('INVALID when the proof names another split', not o['valid'] and any('names the split' in x for x in o['invalid_because']))
    # 6: the switch missing from the arm's env -> INVALID (V1 switch)
    o = read_for(stripped(synth({'d12': 3.0}, knob_env=False)), jid='job_x', node=node, n=15, explicit=True)
    ck('INVALID when the switch is not in the env', not o['valid'] and any('not in its env' in x for x in o['switch_problems']))
    # 7: tokens differ -> no keep
    o = read_for(stripped(synth({'d12': 3.0}, ids='deadbeef')), jid='job_x', node=node, n=15, explicit=True)
    ck('tokens differ -> INVALID reading', not o['valid'] and any('tokens differ' in x for x in o['invalid_because']))
    # 8: a failed harness -> INVALID
    o = read_for(stripped(synth({'d12': 3.0}, rc=1, failed=1)), jid='job_x', node=node, n=15, explicit=True)
    ck('INVALID on rc=1 / failed arms', not o['valid'])
    # 9: a c6 line in an old run -> INVALID
    o = read_for(stripped(synth({'d12': 3.0}, c6_in_old=True)), jid='job_x', node=node, n=15, explicit=True)
    ck('INVALID when old-d0 carries a C6PROOF line', not o['valid'] and any('old-d0' in x and 'C6PROOF' in x for x in o['proof_bad']))
    # 10: two arms pass -> the best mean
    o = read_for(stripped(synth({'d12': 3.0, 'd24': 2.0})), jid='job_x', node=node, n=15, explicit=True)
    ck('two passing arms -> the best mean', o['decision'] == 'KEPT' and o['kept_arm'] == 'd12' and o['arms_decision']['d24']['decision'] == 'KEPT')
    # 11: the M6 a reports V3 only
    o = read_for(stripped(synth({'d12': 3.0}, base=33.0)), jid='job_x', node='macmini-gq7vhw', n=15, explicit=True)
    ck('V3 reported only on the M6 a', o['valid'] and o['v3']['ok'] and not o['v3']['agreement_required'])
    # 12: on the M6 b a kept arm 8 pct off round 39 -> INVALID
    o = read_for(stripped(synth({'d12': 3.0}, base=36.5)), jid='job_x', node=node, n=15, explicit=True)
    ck('V3 fails 8 pct off on the M6 b', not o['valid'] and any(x.startswith('V3') for x in o['invalid_because']))
    # 13: a re-run that is invalid again says NOT MEASURED
    o = read_for(stripped(synth({'d12': 3.0}, proof=False)), jid='job_x', node=node, n=15, explicit=True, is_rerun=True)
    ck('NOT MEASURED (invalid twice)', 'NOT MEASURED' in state(o))
    # 14: the kept arm without the round-42 kept env -> INVALID (V1 switch)
    o = read_for(stripped(synth({'d12': 3.0}, kept_env=False)), jid='job_x', node=node, n=15, explicit=True)
    ck('INVALID when kept lacks the round-42 kept env', not o['valid'] and any('round-42 kept env' in x for x in o['switch_problems']))
    # 15: the switch set in the kept arm -> INVALID (V1 switch)
    o = read_for(stripped(synth({'d12': 3.0}, kept_knob=True)), jid='job_x', node=node, n=15, explicit=True)
    ck('INVALID when the switch is set in kept', not o['valid'] and any('variant knob is set in the kept arm' in x for x in o['switch_problems']))
    # 16: a kept decode pick with src=switch -> INVALID
    o = read_for(stripped(synth({'d12': 3.0}, kept_src='switch')), jid='job_x', node=node, n=15, explicit=True)
    ck('INVALID when the kept pick says src=switch', not o['valid'] and any('src=switch pick in the kept arm' in x for x in o['proof_bad']))
    # 17: the kept pick equal to an arm's split (as the local gate read: q=1 ne=4) -> VALID, d14 reported as the A A control
    o = read_for(stripped(synth({'d12': 3.0}, kept_split='1 ne=4')), jid='job_x', node=node, n=15, explicit=True)
    ck('valid with the kept pick q=1 ne=4; d14 is the A A control', o['valid'] and o['decision'] == 'KEPT' and o['kept_arm'] == 'd12' and o['aa_control_arms'] == ['d14'] and o['arms_decision']['d14']['decision'] == 'NEUTRAL')
    # 18: a decode-key pick missing from an arm -> INVALID
    ls = [x.replace(' ; FA_VEC_PICK fam=11 type=q4_0 dk=128 dv=128 kvb=2 qb=0 q=1 ne=2 src=switch', '') if x.startswith('KNOBPROOF tag=new-d12-d0 ') else x for x in stripped(synth({'d12': 3.0}))]
    o = read_for(ls, jid='job_x', node=node, n=15, explicit=True)
    ck('INVALID when an arm has no decode-key pick', not o['valid'] and any('decode-key FA_VEC_PICK lines' in x for x in o['proof_bad']))
    # 19: an FA_VEC_CFG line in kept -> INVALID
    ls = [x.replace('KNOBPROOF tag=new-kept-d0 ', 'KNOBPROOF tag=new-kept-d0 FA_VEC_CFG q=1 ne=4 ne11=4096 ; ') if x.startswith('KNOBPROOF tag=new-kept-d0 ') else x for x in stripped(synth({'d12': 3.0}))]
    o = read_for(ls, jid='job_x', node=node, n=15, explicit=True)
    ck('INVALID when kept carries a FA_VEC_CFG line', not o['valid'] and any('FA_VEC_CFG lines (the switch must be unset)' in x for x in o['proof_bad']))
    bad = [k for k, ok in checks if not ok]
    for o in (read_for(stripped(synth({'d12': 3.0})), jid='job_x', node=node, n=15, explicit=True),):
        render(o)
    print('m6bns_fadsplit selftest: %d checks, %d failed%s' % (len(checks), len(bad), (' (' + '; '.join(bad) + ')') if bad else ''))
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
        o = read_for(ls, jid=None, node=None, n=15, explicit=True, gate=gate)
        render(o)
        return
    n = int(a[0])
    o, j = read(n)
    render(o)
    if '--write' in a:
        assert o['valid'] and not o['gate_log'], 'an INVALID reading writes nothing'
        print('written: record/results/%s' % write47(n, o, j))


if __name__ == '__main__':
    main()
