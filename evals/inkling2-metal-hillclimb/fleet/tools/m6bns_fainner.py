#!/usr/bin/env python3
"""m6bns_fainner.py - read the A/B of round 52 c20 ON THE M6 NODES (M6B-NS); called as `tools/m6bns_fainner.py 20`.

Round 52 (M6B-NS c20), Part A of record/FLEET.md (registered 2026-12-17T04:22:10Z), read AS REGISTERED. ONE candidate binary, three
variants at depth 0: `kept` (the kept state: the kept set + the c6 patch with GGML_METAL_C6_DISPATCH set - the standing env; the selector
GGML_METAL_FA_VEC_INNER is unset, so the FLASH_ATTN_EXT vec kernel runs its inner products in f32 - the standing arithmetic), `qk` (the
kept env plus GGML_METAL_FA_VEC_INNER=qk: the QK dot in half) and `hv` (the kept env plus GGML_METAL_FA_VEC_INNER=hv: the QK dot and the
V product in half; the accumulators, the reductions and the softmax stay float in both).
Per repetition: old-d7 | new-kept-d7 | new-kept-d0 | new-qk-d7 | new-qk-d0 | new-hv-d7 | new-hv-d0 | old-d0.
The climb's metric is depth 0 (no speculation). THE DECISION: for each candidate arm the paired gain of new-<arm>-d0 against new-kept-d0,
repetition by repetition; the candidate is the arm with the larger paired mean. KEPT if the candidate has paired mean >= +1.0 pct,
standard error <= max(0.3 pct, mean / 5), at least 5 of 6 pairs in favour and robust gain >= +1.0 pct; else REVERT (nothing kept).
On an M6 node the verdict is RECORDED ONLY.

Validity (as registered, as in round 51):
  V1        ab rc=0; done (failed arms: 0); no FATAL; the new binary differs from the old one; 48 timed records plus the three
            warm-ups; every run served by its binary at its depth with the reference ids; the switches in the right runs (the bench
            lines carry them: old: none; kept: GGML_METAL_C6_DISPATCH; qk / hv: the c6 switch and GGML_METAL_FA_VEC_INNER=<arm>);
  proof     the job's `KNOBPROOF tag=<run> ...` dump of every server log: exactly one FA_VEC_INNER line per server log of the
            candidate binary naming the variant of its arm (kept: f32; qk: qk; hv: hv) with selected=1, none in old; every kept
            and candidate DEPTH-0 run EXACTLY ONE C6PROOF line with a positive reduction; the warm-ups carry their line;
  V2        the reference tokens in every arm; V3: the kept arm within 5 pct of the round-50 kept number on the M6 b (reported only on
            the M6 a; round 51 ran on the M6 a and gives no M6 b number); V4: spreads, ONE tolerated dipped run (excluded with its whole
            repetition on clean records only).
  INVALID -> the ONE `jy rerun <job>`; invalid twice -> NOT MEASURED.
Built from tools/m6bns_fainner.py by recovery-src/mk-reader-c20.py (asserted replacements); the log grammar and the statistics are those of
tools/m6bns_c7.py. `--selftest` runs the checks; `--write` writes record/results/<job name>.json ONCE."""

import json
import os
import re
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m6bns_c7 as C            # noqa: E402  (the round-37 reader: the log line grammar and the statistics)

ROOT = C.ROOT
KIND = 'm6bns-fainner'
NAME = 'skippy-inkling2-m6bns-c%d-m6b-'
REF_ID = C.REF_ID
LIMIT = C.LIMIT
BAR_PCT = C.BAR_PCT
SUFFIXES = C.SUFFIXES
LABELS = ['kept', 'qk', 'hv']
VAR_OF = {'kept': 'f32', 'qk': 'qk', 'hv': 'hv'}                 # the variant the selector line of each arm must name
VAR = {l: 'variant=%s' % VAR_OF[l] for l in LABELS}
KNOB_ITEMS = {l: ['GGML_METAL_FA_VEC_INNER=' + l] for l in LABELS if l != 'kept'}   # the kept arm sets no selector knob
KNOB_ITEM = {l: ' '.join(v) for l, v in KNOB_ITEMS.items()}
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
STANDING_TPS = 33.510            # the M6 b standing number (MEASURED round 37)
R50_KEPT_TPS = 33.598            # MEASURED, round 50 on the M6 b (the kept arm of job_qq24xrkybyf2v0n): the V3 agreement window of 5 pct is taken around it
T_TOL = 0.05
BIN_DIFFER = C.BIN_DIFFER
NOP = re.compile(r'FA_VEC_INNER variant=(\S+) selected=1')


def shape_of(x):
    m = NOP.search(x)
    return ('variant=%s' % m.group(1)) if m else None


TAG = re.compile(r'KNOBPROOF tag=(\S+)\s*(.*?)\s*$')
GATE_REC = re.compile(r'^GATE_RECORDS server-(\S+) C6PROOF count=(\d+) FA_VEC_INNER count=(\d+)$')
GATE_LINE = re.compile(r'^GATE_LINE (\S+) (.*)$')
r3, spread, robust, pair_stats, env_has = C.r3, C.spread, C.robust, C.pair_stats, C.env_has
C6LINE = ('C6PROOF compute=23 nodes=11473 streak=15 dispatches=81628 elided=58958 c6_groups=6624 c6_elided=11904 chunks=996 | '
          'step_nodes=11473 step_dispatches=3579 step_elided=2760 step_c6_groups=336 step_c6_elided=608 step_chunks=45')   # the shape of a real line
RAW, BENCH = C.RAW, C.BENCH


def decide(ad):
    """The rule as written: the candidate is the candidate arm with the larger paired mean against kept-d0. KEPT if it has paired mean >= +1.0 pct,
    standard error <= max(0.3 pct, mean / 5), at least 5 of 6 pairs in favour and robust gain >= +1.0 pct; else REVERT."""
    cands = [l for l in ARMS if ad[l]['gain_d0']['mean_pct'] is not None]
    if not cands:
        return 'UNRESOLVED', None, 'no paired run'
    c = max(cands, key=lambda l: ad[l]['gain_d0']['mean_pct'])
    g = ad[c]['gain_d0']
    m, se, pos, rb = g['mean_pct'], g['se_pct'], g['pairs_in_favour'], g['robust_gain_pct']
    ok = m >= BAR_PCT and se is not None and se <= g['se_limit_pct'] and pos >= g['n'] - 1 and rb >= BAR_PCT
    why = '%s against kept-d0: paired gain %.3f pct (se %.3f; %d of %d pairs in favour; robust %.3f pct)' % (c, m, se, pos, g['n'], rb)
    if ok:
        return 'CONFIRMED', c, why + ' - passes the +1.0 pct bar as written: KEPT (RECORDED ONLY)'
    return 'FALSIFIED', None, why + ' - fails the +1.0 pct bar as written: REVERT, nothing kept'


def read_for(ls, jid=None, node=None, is_rerun=False, n=None, explicit=False, gate=False, meta=None):
    """The reading of one log: the job's lines (prefixes stripped) or a gate log (shape only)."""
    out = {'kind': KIND, 'round': n, 'job': jid, 'node': node, 'is_rerun': is_rerun, 'explicit_log': explicit, 'gate_log': gate,
           'decision_pair': 'each candidate arm new-<arm>-d0 against new-kept-d0; the candidate = the larger paired mean', 'bar_pct': BAR_PCT,
           'arms_registered': [PRE[c] for c in CELLS], 'variants': VAR, 'variant_of': VAR_OF, 'v3_reference_tps': R50_KEPT_TPS}
    out.update(meta or {})
    recs, order = {}, []
    for s in ls:
        m = RAW.match(s)
        if m:
            recs[m.group(1)] = json.loads(m.group(2))
            order.append(m.group(1))
    out['run_tags'] = order
    # the proof: the job command's KNOBPROOF dump (one line per server log, its C6PROOF and FA_VEC_INNER lines joined by ' ; ');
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
        items = [x for x in gate_lines.get(tag, []) if x.startswith('C6PROOF') or 'FA_VEC_INNER' in x]
        items += ['C6PROOF'] * max(0, n6 - sum(1 for x in items if x.startswith('C6PROOF')))
        if not any('FA_VEC_INNER' in x for x in items) and nq:
            items.append('FA_VEC_INNER variant=? selected=1')
        dumped.append(tag)
        proof.setdefault(tag, []).extend(items)
    pproof = {}
    for tag, items in proof.items():
        lines = [x for x in items if x.startswith('C6PROOF')]
        qlines = [x for x in items if 'FA_VEC_INNER' in x]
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
            n6, vs = p['c6proof_lines'], p['shapes']
            lab = c[:-3]
            if c.endswith('d0') and not c.startswith('old'):
                if n6 != 1:
                    proof_bad.append('%s carries %d C6PROOF lines (exactly one required: the c6 switch is set there)' % (t, n6))
                elif not gate and not (p['steps'] and p['steps'][0] and p['steps'][0]['step_c6_elided'] > 0):
                    proof_bad.append('%s: the C6PROOF line has no positive reduction' % t)
            elif n6:
                proof_bad.append('%s carries %d C6PROOF lines (the c6 switch is off there, or a depth-7 run)' % (t, n6))
            # the FA_VEC_INNER line: printed once per process of the candidate binary, kept included (f32); the old binary prints none
            if c.startswith('old'):
                if vs:
                    proof_bad.append('%s carries a FA_VEC_INNER line (the old binary is the base tree)' % t)
            elif len(vs) != 1:
                proof_bad.append('%s carries %d FA_VEC_INNER lines (exactly one required)' % (t, len(vs)))
            elif vs[0] != VAR[lab] and not (gate and '?' in vs[0]):
                proof_bad.append('%s: the selector proof names %s, the arm is %s' % (t, vs[0], VAR[lab]))
    for l in LABELS:
        t = 'warmup-' + l
        if t in pproof and pproof[t]['shapes'] != [VAR[l]]:
            proof_bad.append('%s: the selector proof is %s, the warm-up arm is %s' % (t, pproof[t]['shapes'], VAR[l]))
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
    t_vs = None if km is None else km / R50_KEPT_TPS - 1.0
    out['v3'] = {'kept_mean_tps': km, 'r50_kept_mean_tps': R50_KEPT_TPS, 'standing_tps': STANDING_TPS, 'diff_pct': None if t_vs is None else r3(100.0 * t_vs),
                 'agreement_required': node in ('macmini-2x4jx1', 'macmini-gq7vhw') and node == 'macmini-2x4jx1',
                 'ok': True if (node != 'macmini-2x4jx1' or gate) else (t_vs is not None and abs(t_vs) <= T_TOL)}
    if not out['v3']['ok']:
        out['valid'] = False
        out['invalid_because'].append('V3: the kept arm differs from the standing configuration by more than 5 pct')
    # ---- the decision: each candidate arm against new-kept-d0 at depth 0 (paired), the rule as registered
    out['arms_decision'] = {}
    for l in ARMS:
        g = pair_stats(kept[l + '_d0'], kept[REF])
        out['arms_decision'][l] = {'variant': VAR[l], 'gain_d0': g, 'gain_d0_vs_old': pair_stats(kept[l + '_d0'], kept['old_d0']),
                                   'gain_d7_reported_only': pair_stats(kept[l + '_d7'], kept['kept_d7']),
                                   'decision': ('INVALID' if not out['valid'] else 'MEASURED'), 'why': None}
    if not out['valid']:
        out['decision'], out['hypothesis'], out['kept_arm'] = 'INVALID', 'UNRESOLVED', None
        out['why'] = None
    else:
        out['hypothesis'], out['kept_arm'], out['why'] = decide(out['arms_decision'])
        out['decision'] = 'KEPT' if out['kept_arm'] else 'REVERT'
    return out


def state(o):
    tail = (' - ' + o['label_note']) if o['label_note'] else ''
    if o['decision'] == 'INVALID':
        s = 'INVALID (%s)%s' % (', '.join(o['invalid_because']) or 'no reading', tail)
        if o['job']:
            s += (' - the ONE allowed re-run: `jy rerun %s`' % o['job']) if not o['is_rerun'] else ' - NOT MEASURED (invalid twice)'
        return s
    s = '%s - hypothesis %s (%s)%s' % (o['decision'], o['hypothesis'], o['why'], tail)
    if o['v4']['excluded_repetition']:
        s += '; one dipped run excluded with its repetition (%s %s)' % (o['v4']['excluded_repetition']['arm'], o['v4']['excluded_repetition']['suffix'] or 'r1')
    return s


def render(o):
    print('climb round %s - job %s%s - node %s - the FLASH_ATTN_EXT vec kernel with its inner products in half (qk / hv) against the kept arm at depth 0 (explicit log: %s%s)' % (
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
        print('ARM %-4s (%-13s): %s - paired gain vs kept %s pct (se %s; %d of %d pairs in favour; robust %s pct) | vs old %s pct | depth 7 reported only %s pct' % (
            l, a['variant'], a['decision'], f(g['mean_pct']), f(g['se_pct']), g['pairs_in_favour'], g['n'], f(g['robust_gain_pct']), f(a['gain_d0_vs_old']['mean_pct']), f(a['gain_d7_reported_only']['mean_pct'])))
    c = o['kept_arm']
    print('CANDIDATE: %s - decision %s, hypothesis %s' % (c or 'none', o['decision'], o['hypothesis']))
    print('HYPOTHESIS: %s - %s' % (o['hypothesis'], o.get('why') or ''))
    print('proof: C6PROOF per run %s' % {t: v['c6proof_lines'] for t, v in sorted(o['proof'].items())})
    print('proof: FA_VEC_INNER variant per run %s' % {t: v['shapes'] for t, v in sorted(o['proof'].items())})
    print('V1: ' + '; '.join('%s=%s' % (k, 'ok' if ok else 'FAIL') for k, ok in o['v1']) + ('' if not o['switch_problems'] else ' | ' + ' ; '.join(o['switch_problems'][:6])))
    print('V2: reference in all arms = %s' % o['v2']['reference_in_all_arms'])
    print('V3: kept mean %s against the round-50 kept number (%s tok/s): %s pct (window 5 pct on the M6 b; reported only elsewhere) = %s' % (
        f(o['v3']['kept_mean_tps']), R50_KEPT_TPS, f(o['v3']['diff_pct']), o['v3']['ok']))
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
    o['candidate'] = ('Round 52 (M6B-NS c20): the FLASH_ATTN_EXT vec kernel with its inner products in half (qk / hv = GGML_METAL_FA_VEC_INNER=qk / hv) against the kept arm at depth 0 on %s - %s; hypothesis %s. %s'
                      % (o.get('node'), o['decision'], o['hypothesis'], o.get('why') or ''))
    with open(path, 'w') as fh:
        json.dump(o, fh, indent=1, sort_keys=True)
    return name


# ---------------------------------------------------------------- self-test
def synth(gains=None, base=33.5, proof=True, variant_ok=True, reps=3, nrep=6, rc=0, failed=0, ids=REF_ID, c6_in_old=False, fa_in_old=False, knob_env=True):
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
            var = VAR.get(lab) if variant_ok else 'variant=xx'
            if proof:
                items.append('FA_VEC_INNER %s selected=1' % var)
        elif d == 0:
            if c6_in_old:
                items.append(C6LINE)
            if fa_in_old:
                items.append('FA_VEC_INNER variant=f32 selected=1')
        ls.append('[out] KNOBPROOF tag=%s %s' % (t, ' ; '.join(items)))      # the job command dumps every server log, empty or not
    for l in LABELS:
        t = 'warmup-' + l
        ls.append('[out] [10:00:00] bench %s (bin-new depth 7 env %s%s) load: 1.0 1.0 1.0' % (t, C6_ITEM, (' ' + KNOB_ITEM[l]) if l in KNOB_ITEMS and knob_env else ''))
        ls.append('[out] RAWRESULT result-%s INKLING2_RESULT %s' % (t, json.dumps({'median_tps': base * 0.9, 'ids_sha': [ids], 'reps': reps, 'depth': 7, 'tag': t})))
        ls.append('[out] KNOBPROOF tag=%s %s' % (t, ('FA_VEC_INNER %s selected=1' % VAR[l]) if proof else ''))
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
    G = {'qk': 1.5, 'hv': 0.8}
    # 1: qk +1.5 pct, hv +0.8 pct -> VALID, KEPT qk, CONFIRMED
    o = read_for(stripped(synth(G)), jid='job_x', node=node, n=20, explicit=True, meta={'source_log': None})
    ck('valid on a clean log', o['valid'])
    ck('KEPT qk, the larger paired mean', o['decision'] == 'KEPT' and o['kept_arm'] == 'qk' and o['hypothesis'] == 'CONFIRMED')
    ck('the gains are read as given', abs(o['arms_decision']['qk']['gain_d0']['mean_pct'] - 1.5) < 0.05 and abs(o['arms_decision']['hv']['gain_d0']['mean_pct'] - 0.8) < 0.05)
    ck('48 timed records plus the three warm-ups', len(o['run_tags']) == 48 + 3)
    ck('proof ok', o['proof_ok'] and not o['proof_missing'])
    ck('V3 ok on the M6 b at the round-50 level', o['v3']['ok'])
    ck('every arm is MEASURED', all(o['arms_decision'][l]['decision'] == 'MEASURED' for l in ARMS))
    # 2: no gain at all -> REVERT, FALSIFIED
    o = read_for(stripped(synth()), jid='job_x', node=node, n=20, explicit=True)
    ck('REVERT when neither arm gains', o['valid'] and o['decision'] == 'REVERT' and o['hypothesis'] == 'FALSIFIED' and o['kept_arm'] is None)
    # 3: +0.9 pct (below the bar) -> REVERT
    o = read_for(stripped(synth({'qk': 0.9, 'hv': 0.4})), jid='job_x', node=node, n=20, explicit=True)
    ck('REVERT at +0.9 pct', o['valid'] and o['decision'] == 'REVERT' and o['kept_arm'] is None)
    # 4: hv the better arm -> KEPT hv
    o = read_for(stripped(synth({'qk': 0.3, 'hv': 2.0})), jid='job_x', node=node, n=20, explicit=True)
    ck('KEPT hv when it is the larger mean', o['decision'] == 'KEPT' and o['kept_arm'] == 'hv')
    # 5: a missing proof -> INVALID
    o = read_for(stripped(synth(G, proof=False)), jid='job_x', node=node, n=20, explicit=True)
    ck('INVALID without the selector proof', not o['valid'] and 'INVALID' == o['decision'] and any('FA_VEC_INNER lines' in x for x in o['invalid_because']))
    # 6: the proof naming another variant -> INVALID
    o = read_for(stripped(synth(G, variant_ok=False)), jid='job_x', node=node, n=20, explicit=True)
    ck('INVALID when the proof names another variant', not o['valid'] and any('names variant=xx' in x for x in o['invalid_because']))
    # 7: the knob missing from the arm's env -> INVALID (V1 switch)
    o = read_for(stripped(synth(G, knob_env=False)), jid='job_x', node=node, n=20, explicit=True)
    ck('INVALID when the knob is not in the env', not o['valid'] and any('not in its env' in x for x in o['switch_problems']))
    # 8: tokens differ -> INVALID
    o = read_for(stripped(synth(G, ids='deadbeef')), jid='job_x', node=node, n=20, explicit=True)
    ck('tokens differ -> INVALID reading', not o['valid'] and any('tokens differ' in x for x in o['invalid_because']))
    # 9: a failed harness -> INVALID
    o = read_for(stripped(synth(G, rc=1, failed=1)), jid='job_x', node=node, n=20, explicit=True)
    ck('INVALID on rc=1 / failed arms', not o['valid'])
    # 10: a c6 line in an old run -> INVALID
    o = read_for(stripped(synth(G, c6_in_old=True)), jid='job_x', node=node, n=20, explicit=True)
    ck('INVALID when old-d0 carries a C6PROOF line', not o['valid'] and any('old-d0' in x and 'C6PROOF' in x for x in o['proof_bad']))
    # 11: an FA_VEC_INNER line in an old run -> INVALID
    o = read_for(stripped(synth(G, fa_in_old=True)), jid='job_x', node=node, n=20, explicit=True)
    ck('INVALID when old-d0 carries an FA_VEC_INNER line', not o['valid'] and any('old-d0' in x and 'FA_VEC_INNER' in x for x in o['proof_bad']))
    # 12: the M6 a reports V3 only
    o = read_for(stripped(synth(G, base=33.0)), jid='job_x', node='macmini-gq7vhw', n=20, explicit=True)
    ck('V3 reported only on the M6 a', o['valid'] and o['v3']['ok'] and not o['v3']['agreement_required'])
    # 13: on the M6 b a kept arm 8 pct off the round-50 number -> INVALID
    o = read_for(stripped(synth(G, base=36.5)), jid='job_x', node=node, n=20, explicit=True)
    ck('V3 fails 8 pct off on the M6 b', not o['valid'] and any(x.startswith('V3') for x in o['invalid_because']))
    # 14: a re-run that is invalid again says NOT MEASURED
    o = read_for(stripped(synth(G, proof=False)), jid='job_x', node=node, n=20, explicit=True, is_rerun=True)
    ck('NOT MEASURED (invalid twice)', 'NOT MEASURED' in state(o))
    bad = [k for k, ok in checks if not ok]
    for o in (read_for(stripped(synth(G)), jid='job_x', node=node, n=20, explicit=True),):
        render(o)
    print('m6bns_fainner selftest: %d checks, %d failed%s' % (len(checks), len(bad), (' (' + '; '.join(bad) + ')') if bad else ''))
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
        o = read_for(ls, jid=None, node=None, n=20, explicit=True, gate=gate)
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
