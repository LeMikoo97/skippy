#!/usr/bin/python3
"""m6bns_profile.py - read a depth-0 PROFILE job of the M6 no-speculation climb (fleet record: Round 39, M6B-NS; ported from
tools/m6bns_profile.py by asserted replacements: the job name pattern, the kind, C per node, the standing field).

usage: m6bns_profile.py <round> [--write]   the job 'skippy-inkling2-m6bns-c<round>-m6b-<bundle>' (its re-run when one exists);
                                               --write also puts record/results/<result file>.json (never over an existing file)
       m6bns_profile.py --log <path>         an explicit log (a local gate's, for the shape): printed, never written, never a measurement
       m6bns_profile.py --selftest           built cases (and the local gate log when it exists); the real record is not read

The round is Part A "Round 39 - the M6 no-speculation climb (M6B-NS), round c2" of record/FLEET.md, read as registered. It is a PROFILE: no A/B arm, no
baseline arm, no verdict; the standing number does not move. Runs of the job (the candidate binary throughout):
    warmup-sweep (depth 7) | the settle | 6 x sweep-d0[-r2..-r6] (un-instrumented: T = 1000 / mean tok_s, ms per token)
    | sweep-x-cls-d0[-r2] (SKIPPY_OPPROFILE=1 GGML_METAL_OP_PROFILE=1: OPPROFILE per op class, one dump per compute)
    | sweep-x-pipe-d0[-r2] (SKIPPY_PIPELAT=1: one OPPIPE line per compute).
Readings:
    T      the un-instrumented token time, ms per token (1000 / the mean of the plain runs' median tok/s);
    E      the serialized GPU execute time per compute: per op class the exec growth over the last w computes divided by the
           computes advanced (the dump is cumulative), summed over the classes, the mean of the cls runs;
    K      the encode time per compute, the same way (host encode, largely overlapped with GPU time);
    pipe   per compute: wake (the host's graph-compute call: encode, GPU, wait) + the NEXT compute's since_wake (host time
           outside computes) = one token's wall time.
Hypothesis (registered; INFERRED): E >= 60 % of T holds; E < 40 % falsifies it (host time dominates); between = mixed.
Bounds (registered; INFERRED; C = the round-20 membench p50 of the job node: 160.31 GB/s on the M6 b, 162.19 on the M6 a): floor_i = bytes_i / C,
    headroom_i = exec_i - floor_i, T_min = max(0, T - E) + sum(floor_i), tok_s_max = 1000 / T_min; a candidate on class i is
    bounded by f x exec_i per token, a host-side candidate by f x max(0, T - E).
Validity (registered): V1 ab rc=0, done (failed arms: 0), no FATAL; V2 the reference ids in every run (6 + 2 + 2 + the warm-up),
    3 repetitions per run, every run served by the candidate binary at its depth, RECORDS for both instrumented arms (OPPROFILE
    > 0 in each cls run, OPPIPE > 0 in each pipe run), a CLASS summary with a target context, the KNOBPROOF cg_oh line of every
    plain run; V3 (the settle) is reported. INVALID -> the ONE `jy rerun`; invalid twice -> NOT MEASURED.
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
GATE_LOG = ROOT + '/r34-local/gate/correctness.log'
REF_ID = '280359ac9279c7e0'
NAME = 'skippy-inkling2-m6bns-c%d-m6b-'
DEAD = ('failed', 'cancelled', 'canceled', 'error', 'timeout', 'lost', 'dead')     # the end states save_logs.sh copies
KIND = 'm6bns-profile'
SUFFIXES = ['', '-r2', '-r3', '-r4', '-r5', '-r6']
PLAIN = ['sweep-d0' + s for s in SUFFIXES]
CLS = ['sweep-x-cls-d0', 'sweep-x-cls-d0-r2']
PIPE = ['sweep-x-pipe-d0', 'sweep-x-pipe-d0-r2']
WARMUP = 'warmup-sweep'
RUNS = [WARMUP, 'sweep-d0', 'sweep-x-cls-d0', 'sweep-x-pipe-d0', 'sweep-x-cls-d0-r2', 'sweep-x-pipe-d0-r2'] + PLAIN[1:]
WINDOWS = (8, 32, 64)       # computes per reading window; the longest available one is the reading, the others show its stability
C_BY_NODE = {'macmini-2x4jx1': 160.31, 'macmini-gq7vhw': 162.19, 'macstudio-4f19n3': 811.0}   # round 20: membench p50 (fleet-r20-m6b.json, -m6a.json, -m3ultra.json)
STANDING_M6B = 33.510         # the M6 b standing number (round 37); a profile round keeps it
C_GBPS = None                 # set per job node in profile_for
FRACTIONS = (0.1, 0.25, 0.5, 1.0)
RAW = re.compile(r'^RAWRESULT result-(\S+) INKLING2_RESULT (\{.*\})$')
BENCH = re.compile(r'\] bench (\S+) \((\S+) depth (\d+)(?: env (.*?))?\) load')
RECORDS = re.compile(r'^RECORDS (server-(\S+)) (.+?) count=(\d+)$')
BEGIN = re.compile(r'^RECORDS_BEGIN (server-(\S+)) (.+)$')
END = re.compile(r'^RECORDS_END (server-(\S+)) (.+)$')
FIELD = re.compile(r'OPPROFILE ctx=(\d+) computes=(\d+) class=(\w+) commands=(\d+) nodes=(\d+) '
                   r'bytes=(\d+) exec_ms=([\d.]+) exec_ms_per_compute=([\d.]+) encode_ms=([\d.]+) gbs=([\d.]+)')
OPPIPE = re.compile(r'^OPPIPE ctx=(\d+) compute=(\d+) n_cb=(-?\d+) nodes=(-?\d+) since_wake=(-?[\d.]+)(.*)$')
WAKE = re.compile(r'\| wake=([\d.]+)\s*$')
KNOB = re.compile(r'^KNOBPROOF tag=(\S+)\s*(.*?)\s*$')
AB_RC = re.compile(r'^ab rc=(\d+)$')
SETTLE_OK = re.compile(r'\] settle: (\d+)s after the build \(>= (\d+)s, 1-min load ([0-9.]+) < ([0-9.]+)\); thermal record: (.*)$')
SETTLE_GAVE_UP = re.compile(r'\] settle: stopped waiting after (\d+)s \(1-min load ([0-9.]+), limit ([0-9.]+)\); thermal record: (.*)$')
END_LINE = re.compile(r'\] end of the timed phase: load: ([0-9.]+) ([0-9.]+) ([0-9.]+); thermal record: (.*)$')


def r1(x):
    return round(float(x), 1)


def r2(x):
    return round(float(x), 2)


def r3(x):
    return round(float(x), 3)


def r4(x):
    return round(float(x), 4)


def spread(vals):
    return (max(vals) - min(vals)) / statistics.mean(vals)


def thermal_clean(text):
    """The reading fixed before any submit: every clause of the record starts with 'No '."""
    clauses = [c.strip() for c in (text or '').split(';') if c.strip()]
    return bool(clauses) and all(c.startswith('No ') for c in clauses)


# ---------------------------------------------------------------- the log's blocks
def records_and_blocks(ls):
    """The RECORDS counts {(run, pattern): n} and the tails {(run, pattern): [lines]} between RECORDS_BEGIN / RECORDS_END."""
    rec, blk, cur = {}, {}, None
    for s in ls:
        m = RECORDS.match(s)
        if m:
            rec[(m.group(2), m.group(3).strip())] = int(m.group(4))
            continue
        m = BEGIN.match(s)
        if m:
            cur = (m.group(2), m.group(3).strip())
            blk.setdefault(cur, [])
            continue
        m = END.match(s)
        if m:
            cur = None if (m.group(2), m.group(3).strip()) == cur else cur
            continue
        if cur is not None:
            blk[cur].append(s)
    return rec, blk


def json_blocks(ls, name):
    """Every <name>_BEGIN ... <name>_END block parsed as JSON (None for one that does not parse)."""
    out, i = [], 0
    while i < len(ls):
        if ls[i] == name + '_BEGIN':
            j = next((k for k in range(i + 1, len(ls)) if ls[k] == name + '_END'), None)
            if j is None:
                break
            try:
                out.append(json.loads('\n'.join(ls[i + 1:j])))
            except ValueError:
                out.append(None)
            i = j
        i += 1
    return out


def opprofile_records(lines):
    """(ctx, computes, class, commands, nodes, bytes, exec_ms, exec_ms_per_compute, encode_ms, gbs) per OPPROFILE line."""
    out = []
    for s in lines:
        m = FIELD.search(s)
        if m:
            g = m.groups()
            out.append((int(g[0]), int(g[1]), g[2], int(g[3]), int(g[4]), int(g[5]), float(g[6]), float(g[7]), float(g[8]), float(g[9])))
    return out


def oppipe_records(lines):
    out = []
    for s in lines:
        m = OPPIPE.match(s)
        if m:
            w = WAKE.search(m.group(6))
            out.append({'ctx': int(m.group(1)), 'compute': int(m.group(2)), 'n_cb': int(m.group(3)), 'nodes': int(m.group(4)),
                        'since_wake': float(m.group(5)), 'wake': float(w.group(1)) if w else None,
                        'detail': m.group(6).count(' | b')})
    return out


# ---------------------------------------------------------------- the readings
def class_windows(recs, sizes=WINDOWS, factor=3.0):
    """The target context (the larger node count per compute): per class the per-compute values over a window of computes.

    The dump is cumulative from process start, so a class's cost per compute is its growth between two snapshots divided by the
    computes advanced (the census driver's method). The reading window is the DECODE TAIL: the computes after the last one whose
    total execute time exceeds `factor` x the median of the last 32 computes (a prompt chunk; the decode steps are the steady
    ones that follow it). The fixed windows (8, 32, ...) show the tail's stability when the records are long enough.
    Returns None without records."""
    series = {}
    for r in recs:
        series.setdefault((r[0], r[2]), {})[r[1]] = r          # (ctx, class) -> {computes: record}
    if not series:
        return None
    nodes = {}
    for (ctx, _), by in series.items():
        e = by[max(by)]
        nodes[ctx] = max(nodes.get(ctx, 0.0), e[4] / float(max(1, e[1])))
    target = max(nodes, key=lambda c: nodes[c])
    ctx_series = [by for (ctx, _), by in series.items() if ctx == target]
    comps = sorted({c for by in ctx_series for c in by})
    out = {'target_ctx': target, 'nodes_per_compute': {str(c): r1(v) for c, v in sorted(nodes.items())},
           'per_class': {}, 'E': {}, 'K': {}, 'computes_total': (comps[-1] if comps else None), 'records': len(recs)}
    if len(comps) < 2:
        return out
    tot = {c: sum(by[max(x for x in by if x <= c)][6] for by in ctx_series if any(x <= c for x in by)) for c in comps}
    step = {c: tot[c] - tot[p] for p, c in zip(comps, comps[1:])}
    med = statistics.median([step[c] for c in sorted(step)[-32:]])
    big = [c for c in sorted(step) if step[c] > factor * med]
    base = max(big) if big else comps[0]
    out['tail'] = {'computes': comps[-1] - base, 'after_compute': base, 'last_big_compute': (max(big) if big else None),
                   'big_computes_in_tail': [c for c in big if c > comps[-1] - 96][-12:], 'median_step_ms': r3(med),
                   'first_steps_ms': [r3(step[c]) for c in sorted(step)[-70:-62]]}
    wins = [('tail', comps[-1] - base)] + [('w%d' % w, w) for w in sizes]
    for w, span in wins:
        if span <= 0:
            continue
        rows, tot_e, tot_k, whole = {}, 0.0, 0.0, {}
        for cls_by in ctx_series:
            cs = sorted(cls_by)
            b = cs[-1]
            if b != comps[-1]:
                continue               # this class's last dump is not the others': the window is not read for it
            prior = [c for c in cs if c <= b - span]
            if not prior:
                continue
            a = prior[-1]
            ea, eb = cls_by[a], cls_by[b]
            n = eb[1] - ea[1]
            if n <= 0:
                continue
            d_exec, d_bytes = eb[6] - ea[6], eb[5] - ea[5]
            cls = ea[2]
            rows[cls] = {'computes_advanced': n, 'from_compute': a, 'to_compute': b,
                         'exec_ms_per_compute': r4(d_exec / n), 'bytes_per_compute_MB': r2(d_bytes / n / 1e6),
                         'gbs': (r1(d_bytes / (d_exec * 1e6)) if d_exec > 0 else None),
                         'nodes_per_compute': r1((eb[4] - ea[4]) / float(n)), 'commands_per_compute': r1((eb[3] - ea[3]) / float(n)),
                         'encode_ms_per_compute': r4((eb[8] - ea[8]) / float(n))}
            tot_e += d_exec / n
            tot_k += (eb[8] - ea[8]) / float(n)
            whole[cls] = {'exec_ms_per_compute_cumulative': r4(eb[7]), 'commands_total': eb[3]}
        if rows:
            out['per_class'][w], out['E'][w], out['K'][w] = rows, r3(tot_e), r3(tot_k)
            if w == 'tail':
                out['cumulative'] = whole
    return out


def pipe_steps(recs, window):
    """The target context's steps: wall_n = wake_n + since_wake_(n+1); the last `window` steps, steps far off the median left out."""
    by = {}
    for r in recs:
        by.setdefault(r['ctx'], []).append(r)
    if not by:
        return None
    target = max(by, key=lambda c: statistics.median([x['nodes'] for x in by[c]]))
    s = sorted(by[target], key=lambda r: r['compute'])
    steps = []
    for a, b in zip(s, s[1:]):
        if b['compute'] == a['compute'] + 1 and a['wake'] is not None and b['since_wake'] >= 0:
            steps.append({'compute': a['compute'], 'wake': a['wake'], 'since_wake': b['since_wake']})
    if not steps:
        return {'target_ctx': target, 'records': len(recs), 'computes': len(s), 'steps': 0}
    tail = steps[-window:]
    walls = [x['wake'] + x['since_wake'] for x in tail]
    med = statistics.median(walls)
    kept = [x for x in tail if x['wake'] + x['since_wake'] <= 3.0 * med]
    return {'target_ctx': target, 'records': len(recs), 'computes': len(s), 'nodes': s[-1]['nodes'], 'n_cb': s[-1]['n_cb'],
            'detail_segments': sum(x['detail'] for x in s),
            'first_compute': tail[0]['compute'], 'last_compute': tail[-1]['compute'], 'steps': len(tail), 'steps_kept': len(kept),
            'wake_ms': r3(statistics.mean(x['wake'] for x in kept)), 'wake_ms_median': r3(statistics.median(x['wake'] for x in kept)),
            'since_wake_ms': r3(statistics.mean(x['since_wake'] for x in kept)),
            'wall_ms': r3(statistics.mean(x['wake'] + x['since_wake'] for x in kept)),
            'wall_ms_median': r3(statistics.median(x['wake'] + x['since_wake'] for x in kept)),
            'wall_ms_max': r3(max(walls)), 'off_median_steps': len(tail) - len(kept)}


def bounds(T, classes, E):
    """The registered arithmetic on the per-compute class table {class: {exec_ms_per_compute, bytes_per_compute_MB, gbs}}."""
    if not T or not classes:
        return None
    if not C_GBPS:
        return {'C_GBps': None, 'note': 'no membench p50 for this node: floors and the T_min bound are not computed'}
    floors = {c: r3(v['bytes_per_compute_MB'] / C_GBPS) for c, v in classes.items()}
    heads = {c: r3(max(0.0, v['exec_ms_per_compute'] - v['bytes_per_compute_MB'] / C_GBPS)) for c, v in classes.items()}
    host = max(0.0, T - E)
    t_min = host + sum(floors.values())
    over = [c for c, v in classes.items() if v['gbs'] is not None and v['gbs'] > C_GBPS]

    def gain(cut):
        return r3(100.0 * (T / (T - cut) - 1.0)) if cut < T else None

    cand = {'host': {str(f): gain(f * host) for f in FRACTIONS}}
    for c, v in classes.items():
        cand[c] = {str(f): gain(f * v['exec_ms_per_compute']) for f in FRACTIONS}
    return {'C_GBps': C_GBPS, 'floor_ms': floors, 'headroom_ms': heads, 'host_ms': r3(host), 'T_min_ms': r3(t_min),
            'tok_s_max': r3(1000.0 / t_min) if t_min > 0 else None, 'classes_over_bandwidth': over,
            'tok_s_gain_bound_pct': cand,
            'note': ('the byte count of %s is above C: it is an upper bound for that class, so its floor is not a floor' % ', '.join(over))
            if over else 'no class reads above C'}


def profile_for(ls, jid=None, node=None, is_rerun=False, n=None, explicit=False):
    """The reading of one job log (its lines, prefixes stripped)."""
    out = {'round': n, 'kind': KIND, 'job': jid, 'node': node, 'is_rerun': is_rerun, 'explicit_log': explicit}
    raw, bench, fatal, rc, done = {}, {}, [], [], []
    for s in ls:
        m = RAW.match(s)
        if m:
            try:
                raw[m.group(1)] = json.loads(m.group(2))
            except ValueError:
                pass
            continue
        m = BENCH.search(s)
        if m:
            bench.setdefault(m.group(1), []).append((m.group(2), m.group(3)))
            continue
        if 'FATAL' in s:
            fatal.append(s[:200])
        m = AB_RC.match(s)
        if m:
            rc.append(int(m.group(1)))
        if 'done (failed arms: ' in s:
            done.append(s)
    obj, _, _ = ablog.result_json(ls)
    obj = obj or {}
    want = PLAIN + CLS + PIPE + [WARMUP]
    ids = {t: sorted({x for x in (raw.get(t) or {}).get('ids_sha') or []}) for t in want}
    ids_ok = all(t in raw and ids[t] == [REF_ID] for t in want)

    def reps(ok):
        return [t for t in want if t in raw and str((raw[t] or {}).get('reps')) != '3'] if ok else []

    rec, blk = records_and_blocks(ls)
    cls_blk = {t: blk.get((t, 'OPPROFILE ctx='), []) for t in CLS}
    pipe_blk = {t: blk.get((t, 'OPPIPE'), []) for t in PIPE}
    classes = [c for c in json_blocks(ls, 'CLASS') if isinstance(c, dict)]
    cls_of = {os.path.basename(str(c.get('log', ''))).replace('server-', '').replace('.log', ''): c for c in classes}
    knob = {}
    for s in ls:
        m = KNOB.match(s)
        if m:
            knob[m.group(1)] = m.group(2)
    # ---- V1
    v1 = [('ab rc=0', bool(rc) and rc[-1] == 0),
          ('done (failed arms: 0)', bool(done) and done[-1].rstrip().endswith('done (failed arms: 0)')),
          ('no FATAL line', not fatal)]
    out['v1'] = v1
    # ---- V2
    v2 = [('the reference ids in every run (6 + 2 + 2 + the warm-up)', ids_ok),
          ('3 repetitions per run', not reps(True)),
          ('every run served by the candidate binary at its depth',
           all(bench.get(t) == [('bin-new', '7' if t == WARMUP else '0')] for t in want)),
          ('RECORDS: OPPROFILE > 0 in each cls run',
           all(rec.get((t, 'OPPROFILE ctx='), 0) > 0 and opprofile_records(cls_blk[t]) for t in CLS)),
          ('RECORDS: OPPIPE > 0 in each pipe run', all(rec.get((t, 'OPPIPE'), 0) > 0 and oppipe_records(pipe_blk[t]) for t in PIPE)),
          ('a CLASS summary with a target context per cls run',
           all(isinstance(cls_of.get(t), dict) and 'target' in (cls_of[t].get('contexts') or {}) for t in CLS)),
          ('the KNOBPROOF cg_oh line of every plain run', all('cg_oh' in knob.get(t, '') for t in PLAIN))]
    out['v2'] = {'checks': v2, 'ids_per_run': ids, 'runs_present': sorted(t for t in want if t in raw),
                  'records': {'%s %s' % k: v for k, v in sorted(rec.items())},
                  'records_blocks': {'%s %s' % k: len(v) for k, v in sorted(blk.items())},
                  'class_blocks': len(classes), 'timeline_blocks': len(json_blocks(ls, 'TIMELINE')),
                  'knobproof': {t: knob[t][:160] for t in sorted(knob)}}
    # ---- V3 (reported)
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
    out['v3'] = {'settle': settle[-1][:400] if settle else None, 'settled_after_s': int(ok_m[-1].group(1)) if ok_m else None,
                 'gave_up': bool(gave_up), 'load_limit': limit, 'load_at_end': load_end, 'records_clean': clean,
                 'thermal_at_start': th_start[:300], 'thermal_at_end': th_end[:300],
                 'label_note': 'lower bound (node busy)' if gave_up else None}
    out['valid'] = all(ok for _, ok in v1) and all(ok for _, ok in v2)
    out['invalid_because'] = ['V1 ' + k for k, ok in v1 if not ok] + ['V2 ' + k for k, ok in v2 if not ok]
    # ---- T (un-instrumented) and the instrumented runs
    plain = {t: raw[t]['median_tps'] for t in PLAIN if t in raw and raw[t].get('median_tps')}
    inst = {t: raw[t]['median_tps'] for t in CLS + PIPE if t in raw and raw[t].get('median_tps')}
    out['tok_s'] = {'uninstrumented_runs': {t: r3(v) for t, v in plain.items()},
                    'uninstrumented_mean': r3(statistics.mean(plain.values())) if plain else None,
                    'uninstrumented_spread_pct': r3(100.0 * spread(list(plain.values()))) if len(plain) >= 2 else None,
                    'instrumented_runs': {t: r3(v) for t, v in inst.items()},
                    'warmup_tps': r3(raw[WARMUP]['median_tps']) if (raw.get(WARMUP) or {}).get('median_tps') else None}
    T = (1000.0 / statistics.mean(plain.values())) if plain else None
    out['T_ms_per_token'] = r3(T) if T else None
    # ---- E, K and the class table (the cls runs)
    wins = {t: class_windows(opprofile_records(cls_blk[t])) for t in CLS}
    have = [w for w in ('tail', 'w64', 'w32', 'w8') if all(wins[t] and wins[t]['E'].get(w) is not None for t in CLS)]
    w = have[0] if have else None
    out['class_runs'] = wins
    out['window_computes'] = w
    names = sorted({c for t in CLS if wins[t] and w for c in wins[t]['per_class'][w]})
    table = {}
    for c in names:
        rows = [wins[t]['per_class'][w][c] for t in CLS if c in wins[t]['per_class'][w]]
        table[c] = {k: (r3(statistics.mean(r[k] for r in rows)) if rows and all(r[k] is not None for r in rows) else None)
                    for k in ('exec_ms_per_compute', 'bytes_per_compute_MB', 'gbs', 'nodes_per_compute', 'commands_per_compute',
                              'encode_ms_per_compute')}
    E = r3(statistics.mean(wins[t]['E'][w] for t in CLS)) if w else None
    K = r3(statistics.mean(wins[t]['K'][w] for t in CLS)) if w else None
    if table and E:
        for c in table:
            table[c]['share_pct'] = r3(100.0 * table[c]['exec_ms_per_compute'] / E)
    out['class_table'] = table
    out['E_ms'] = E
    out['K_ms'] = K
    # the collector's own window-8 summary, next to the same window recomputed from the raw records
    out['class_summary'] = {t: {'window': cls_of[t].get('window'), 'target': (cls_of[t].get('contexts') or {}).get('target'),
                                'fusion_last': cls_of[t].get('fusion_last')} for t in CLS if t in cls_of}
    xok = []
    for t in CLS:
        tgt = (cls_of.get(t) or {}).get('contexts', {}).get('target') if isinstance(cls_of.get(t), dict) else None
        mine = wins[t]['per_class'].get('w8') if wins[t] else None
        xok.append(bool(tgt) and bool(mine) and all(
            c in tgt and abs(tgt[c]['exec_ms_per_compute'] - mine[c]['exec_ms_per_compute']) <= 1e-6
            and abs(tgt[c]['bytes_per_compute_MB'] - mine[c]['bytes_per_compute_MB']) <= 1e-6 for c in mine)
            and abs(tgt.get('_sum_serialized_ms_per_compute', -1.0) - round(sum(v['exec_ms_per_compute'] for v in mine.values()), 3)) <= 2e-3)
    out['class_summary_agrees_with_records'] = all(xok) if any(xok) else None
    # ---- the pipe timeline
    span = (min(wins[t]['tail']['computes'] for t in CLS) if w == 'tail' else w) or 64     # the pipe timeline over as many steps
    pipes = {t: pipe_steps(oppipe_records(pipe_blk[t]), span) for t in PIPE}
    out['pipe_runs'] = pipes
    good = [p for p in pipes.values() if p and p.get('steps_kept')]
    out['pipe'] = ({k: r3(statistics.mean(p[k] for p in good)) for k in ('wake_ms', 'since_wake_ms', 'wall_ms', 'wall_ms_median')}
                   if good else None)
    # ---- the hypothesis and the bounds
    ratio = (E / T) if (E and T) else None
    out['E_over_T'] = r4(ratio) if ratio is not None else None
    out['hypothesis'] = (None if ratio is None else 'holds (E >= 60 % of T)' if ratio >= 0.60
                         else 'falsified (E < 40 % of T)' if ratio < 0.40 else 'mixed (40-60 %)')
    global C_GBPS
    C_GBPS = C_BY_NODE.get(next((k for k in C_BY_NODE if isinstance(node, str) and k in node), ''), None)
    out['bounds'] = bounds(T, table, E) if (T and E) else None
    out['C_GBps'] = C_GBPS
    out['standing_tps_m6b_nospec'] = STANDING_M6B if (isinstance(node, str) and 'macmini-2x4jx1' in node) else None   # a profile round keeps it; the M6 a has no standing number
    out['node'] = obj.get('node') if isinstance(obj.get('node'), dict) else None
    return out


def state(o):
    tail = (' - ' + o['v3']['label_note']) if o['v3']['label_note'] else ''
    head = 'MEASURED' if o['valid'] else 'INVALID (%s)' % ', '.join(o['invalid_because'])
    if o['explicit_log']:
        return head + ' - an explicit log is never a measurement' + tail
    if o['valid']:
        return head + tail
    return head + tail + ((' - the ONE allowed re-run: `jy rerun %s`' % o['job']) if o['job'] and not o['is_rerun']
                          else ' - NOT MEASURED (invalid twice)')


def f3(x):
    return '-' if x is None else '%.3f' % x


def render(o):
    print('climb round %s - job %s%s - node %s - the depth-0 PROFILE job (no verdict; the standing number stays %s)' % (
        o['round'], o['job'], ' (the re-run)' if o['is_rerun'] else '', o['node'], o['standing_tps_m6b_nospec']))
    print('STATE: ' + state(o))
    t = o['tok_s']
    print('T: %s tok/s over %d un-instrumented runs -> %s ms per token (spread %s %%)' % (
        f3(t['uninstrumented_mean']), len(t['uninstrumented_runs']), f3(o['T_ms_per_token']), f3(t['uninstrumented_spread_pct'])))
    print('instrumented runs (tok/s): %s' % t['instrumented_runs'])
    print('E: %s ms of GPU execute per compute (window %s computes, the mean of %d cls runs) = %s of T -> hypothesis: %s' % (
        f3(o['E_ms']), o['window_computes'], len(CLS), f3(o['E_over_T']), o['hypothesis']))
    print('K: %s ms of encode per compute (host, largely overlapped)' % f3(o['K_ms']))
    if o['class_table']:
        b = o['bounds'] or {'floor_ms': {}, 'headroom_ms': {}}
        print('class table, per compute (the mean of the cls runs; MEASURED under instrumentation):')
        print('  %-10s %9s %12s %8s %9s %9s %9s %7s %9s %10s' % (
            'class', 'exec ms', 'bytes MB', 'GB/s', 'nodes', 'commands', 'encode', 'share %', 'floor ms', 'headroom ms'))
        for c in sorted(o['class_table'], key=lambda k: -(o['class_table'][k]['exec_ms_per_compute'] or 0)):
            v = o['class_table'][c]
            print('  %-10s %9s %12s %8s %9s %9s %9s %7s %9s %10s%s' % (
                c, f3(v['exec_ms_per_compute']), f3(v['bytes_per_compute_MB']), f3(v['gbs']), f3(v['nodes_per_compute']),
                f3(v['commands_per_compute']), f3(v['encode_ms_per_compute']), f3(v['share_pct']),
                f3(b['floor_ms'].get(c)), f3(b['headroom_ms'].get(c)),
                '  (bytes over C)' if c in b.get('classes_over_bandwidth', []) else ''))
        for t in CLS:
            q = o['class_runs'][t] or {}
            print('  %s: the decode tail is %s computes after compute %s (median step %s ms; the last big compute %s)' % (
                t, (q.get('tail') or {}).get('computes'), (q.get('tail') or {}).get('after_compute'),
                (q.get('tail') or {}).get('median_step_ms'), (q.get('tail') or {}).get('last_big_compute')))
        for wt in ['tail'] + ['w%d' % x for x in WINDOWS]:
            es = [o['class_runs'][t]['E'].get(wt) if o['class_runs'][t] else None for t in CLS]
            if any(x is not None for x in es):
                print('  E by window (%s): %s ms (per cls run)' % (wt, [f3(x) for x in es]))
        print("  the collector's window-8 summary agrees with the raw records: %s" % o['class_summary_agrees_with_records'])
    if o['pipe']:
        p = o['pipe']
        print('pipe, per compute (the mean of the pipe runs): wake %s ms (the compute call) + since_wake %s ms (host time outside '
              'computes) = wall %s ms; median wall %s ms' % (f3(p['wake_ms']), f3(p['since_wake_ms']), f3(p['wall_ms']), f3(p['wall_ms_median'])))
        for t in PIPE:
            q = o['pipe_runs'][t]
            print('  %s: %s' % (t, {k: q[k] for k in ('computes', 'steps', 'steps_kept', 'wake_ms_median', 'wall_ms_median', 'wall_ms_max', 'off_median_steps', 'detail_segments')} if q else None))
    else:
        print('pipe: no step read')
    if o['bounds']:
        b = o['bounds']
        print('bounds (INFERRED, C = %d GB/s): host part %s ms + floors %s ms = T_min %s ms -> tok/s_max %s; %s' % (
            b['C_GBps'], f3(b['host_ms']), f3(sum(b['floor_ms'].values())), f3(b['T_min_ms']), f3(b['tok_s_max']), b['note']))
        print('candidate bounds, tok/s gain %% for a cut of 10 / 25 / 50 / 100 %% of: %s' % json.dumps(b['tok_s_gain_bound_pct'], sort_keys=True))
    print('V1: ' + '; '.join('%s=%s' % (k, 'ok' if ok else 'FAIL') for k, ok in o['v1']))
    print('V2: ' + '; '.join('%s=%s' % (k, 'ok' if ok else 'FAIL') for k, ok in o['v2']['checks']))
    print('V3: %s' % (o['v3']['settle'] or 'no settle line')[:230])


# ---------------------------------------------------------------- the record
def job_of(n):
    p = ROOT + '/fleet-jobs-all.json'
    js = json.load(open(p)) if os.path.exists(p) else []
    js = [j for j in js if j['name'].startswith(NAME % n)]
    # a job that ended in a failure is no measurement: it is never the job a round is read from while a job of the
    # name did not fail (round 42: three jobs share the name, two FAILED at the build, the re-run among them)
    live = [j for j in js if j.get('status') not in DEAD]
    if live:
        js = live
    reruns = [j for j in js if j.get('rerun_of')]
    if reruns:
        return reruns[-1], True
    return (js[0], False) if js else (None, False)


def read(n):
    j, is_rerun = job_of(n)
    if j is None:
        return None, None
    ls = ablog.lines('%s%s.log' % (L, j['id']))
    return profile_for(ls, jid=j['id'], node=j.get('node') or j.get('machine'), is_rerun=is_rerun, n=n), j


def write(n, o, j):
    assert not o['explicit_log'] and o['job'], 'only a job is written'
    name = reduce.result_name(j)
    path = R + name
    assert not os.path.exists(path), 'the result file exists: never overwrite (%s)' % name
    rawb = open('%s%s.log' % (L, j['id']), 'rb').read()
    o = dict(o)
    o.update({'job': j['id'], 'job_name': j['name'], 'machine': j.get('machine'), 'created_at': j.get('created_at'),
              'started_at': j.get('started_at'), 'ended_at': j.get('ended_at'), 'rerun_of': j.get('rerun_of'),
              'source_log': 'job-logs/%s.log' % j['id'], 'log_bytes': len(rawb), 'log_sha256': hashlib.sha256(rawb).hexdigest(),
              'result_file': name, 'candidate': 'the kept set of round 34 c1 (c1d8ffcd + the fourteen Metal-side patches), instrumented',
              'label': 'measured' if o['valid'] else 'for the record only (invalid)',
              'rebuilt': 'from the job log copied from the lab control plane; written %s' % time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
    new = json.dumps(o, indent=1, sort_keys=True) + '\n'
    with open(path, 'w') as f:
        f.write(new)
    assert open(path).read() == new, 'read-back'
    return name


# ---------------------------------------------------------------- self-test (built cases; the real record is not read)
def fixture(T_ms=None, rc=0, failed=0, fatal=False, gate=GATE_LOG):
    """A built job log: the local gate's log (the real shape, no prefixes) with the job's prefixes, the six plain runs and the
    KNOBPROOF lines of the job command; T_ms (optional) sets the plain runs' token time."""
    src = ablog.lines(gate)
    base = next(json.loads(RAW.match(s).group(2)) for s in src if RAW.match(s) and RAW.match(s).group(1) == 'sweep-d0')
    tps = (1000.0 / T_ms) if T_ms else base['median_tps']
    out = []
    for s in src:
        m = RAW.match(s)
        if m:
            tag, ob = m.group(1), json.loads(m.group(2))
            if tag in ('sweep-d0', 'sweep-x-cls-d0', 'sweep-x-pipe-d0'):
                for k, sf in enumerate(SUFFIXES if tag == 'sweep-d0' else ['', '-r2']):
                    o2 = dict(ob)
                    o2['tag'], o2['reps'], o2['median_tps'] = tag + sf, 3, (tps if tag == 'sweep-d0' else ob['median_tps']) * (1.0 + 0.003 * k)
                    out.append('[out] RAWRESULT result-%s INKLING2_RESULT %s' % (tag + sf, json.dumps(o2)))
                    if k and tag == 'sweep-d0':          # the gate's log carries one bench line per run: the built plain runs get theirs
                        out.append('[out] [15:03:00] bench %s (bin-new depth 0) load: 1.0 1.0 1.0' % (tag + sf))
                continue
            ob['reps'] = 3
            out.append('[out] RAWRESULT result-%s INKLING2_RESULT %s' % (tag, json.dumps(ob)))
            continue
        if s.rstrip().endswith('done (failed arms: 0)'):
            out.append('[out] ' + s.replace('done (failed arms: 0)', 'done (failed arms: %d)' % failed))
            continue
        out.append('[out] ' + s)
    if fatal:
        out.insert(len(out) // 2, '[out] [15:03:00] FATAL: built case')
    for t in RUNS:
        out.append('[out] KNOBPROOF tag=%s IQ2XXS_MV_TUNING variant=cg_oh smem=2176 selected=1 ; MUL_MV_ID_TUNING '
                   'base=kernel_mul_mv_id_iq2_xxs_f32_v2cg_oh nsg=2 nr0=4 smem=2176 ' % t)
    out.append('[out] ab rc=%d' % rc)
    return out


def drop(ls, *needles):
    return [s for s in ls if not any(n in s for n in needles)]


def selftest():
    def run(lines, **k):
        """The built job log as tools/ablog.py hands a copied lab log to the reader: prefixes stripped."""
        return profile_for([ablog.PREFIX.sub('', x) for x in lines], **k)

    assert os.path.exists(GATE_LOG), 'the local gate log is missing: %s' % GATE_LOG
    n = 0

    def ok(cond, what):
        nonlocal n
        assert cond, what
        n += 1

    o = run(fixture(), jid='job_x', node='macstudio-4f19n3', n=2)
    ok(o['valid'] and not o['invalid_because'], 'the built job is VALID: ' + str(o['invalid_because']))
    ok(sorted(o['tok_s']['uninstrumented_runs']) == PLAIN and sorted(o['tok_s']['instrumented_runs']) == sorted(CLS + PIPE), 'the runs are read')
    tps = [v * (1.0 + 0.003 * k) for k, v in zip(range(6), [o['tok_s']['uninstrumented_runs']['sweep-d0']] * 6)]
    ok(abs(o['T_ms_per_token'] - 1000.0 / statistics.mean(tps)) < 2e-3, 'T is 1000 / the mean of the six plain runs')
    ok(o['window_computes'] == 'tail' and [o['class_runs'][t]['tail']['computes'] for t in CLS] == [63, 63]
       and [o['class_runs'][t]['tail']['last_big_compute'] for t in CLS] == [7, 7], 'the gate shape (70 computes: 7 prompt chunks, 63 decode steps) reads a 63-compute decode tail')
    ok('w8' in o['class_runs'][CLS[0]]['E'] and 'w32' in o['class_runs'][CLS[0]]['E'] and 'w64' in o['class_runs'][CLS[0]]['E'], 'the fixed windows that fit are read')
    ok(o['class_runs'][CLS[0]]['E']['tail'] < o['class_runs'][CLS[0]]['E']['w64'] - 10.0, 'a fixed 64-compute window that spans a prompt chunk reads far above the decode tail')
    ok(o['E_ms'] and o['K_ms'] and o['class_table'] and set(o['class_table']) == {'attention', 'matmul', 'recurrent', 'kv_write', 'other'},
       'E, K and the five classes are read')
    ok(o['class_summary_agrees_with_records'] is True, "the collector's window-8 summary equals the recomputed one")
    ok(abs(sum(v['share_pct'] for v in o['class_table'].values()) - 100.0) < 0.2, 'the shares sum to 100 %')
    ok(o['pipe'] and all(o['pipe_runs'][t]['steps_kept'] > 0 for t in PIPE), 'the pipe steps are read in both pipe runs')
    ratio = o['E_ms'] / o['T_ms_per_token']
    ok((o['hypothesis'] or '').startswith('holds') == (ratio >= 0.60), 'the hypothesis label follows the ratio')
    b = o['bounds']
    ok(abs(b['T_min_ms'] - (b['host_ms'] + sum(b['floor_ms'].values()))) < 1e-6 and abs(b['tok_s_max'] - 1000.0 / b['T_min_ms']) < 1e-2,
       'T_min and tok/s_max follow the registered arithmetic')
    ok(abs(b['floor_ms']['matmul'] - r3(o['class_table']['matmul']['bytes_per_compute_MB'] / 811.0)) < 1e-9, 'a floor is bytes / C')
    ok(o['standing_tps_m6b_nospec'] is None and o['C_GBps'] == 811.0, 'a non-M6 node: no M6 standing number, its own C')
    ok(profile_for(fixture(), jid='job_x', node='macmini-2x4jx1', n=2)['standing_tps_m6b_nospec'] == 33.510, 'the M6 b keeps its standing number')
    ok(len(json.dumps(o, sort_keys=True)) > 1000, 'the reading is one JSON document (the result file)')
    labels = set()
    for T_ms in (30.0, 45.0, 70.0):
        q = run(fixture(T_ms), jid='job_x', node='n', n=2)
        labels.add((q['hypothesis'] or '').split(' ')[0])
        ok(q['valid'], 'a built job at T = %s ms is valid' % T_ms)
    ok(labels == {'holds', 'mixed', 'falsified'}, 'the three ratios give the three labels: %s' % sorted(labels))
    q = run(fixture(rc=1), jid='job_x', node='n', n=2)
    ok(not q['valid'] and 'V1 ab rc=0' in q['invalid_because'] and 'jy rerun job_x' in state(q), 'a non-zero rc is invalid and names the re-run')
    ok('NOT MEASURED' in state(run(fixture(rc=1), jid='job_x', node='n', is_rerun=True, n=2)), 'an invalid re-run is NOT MEASURED')
    q = run(fixture(failed=1), jid='job_x', node='n', n=2)
    ok(not q['valid'] and 'V1 done (failed arms: 0)' in q['invalid_because'], 'a failed arm is invalid')
    q = run(fixture(fatal=True), jid='job_x', node='n', n=2)
    ok(not q['valid'] and 'V1 no FATAL line' in q['invalid_because'], 'a FATAL line is invalid')
    fx, clean = fixture(), fixture()
    i = next(k for k, s in enumerate(fx) if s.startswith('[out] RAWRESULT result-sweep-d0-r3 '))
    fx[i] = fx[i].replace('"280359ac9279c7e0"', '"deadbeef00000000"')
    q = run(fx, jid='job_x', node='n', n=2)
    ok(not q['valid'] and q['invalid_because'] == ['V2 the reference ids in every run (6 + 2 + 2 + the warm-up)'], 'a run with other tokens is invalid')
    fx = clean
    q = run(drop(fx, 'KNOBPROOF'), jid='job_x', node='n', n=2)
    ok(not q['valid'] and q['invalid_because'] == ['V2 the KNOBPROOF cg_oh line of every plain run'], 'a missing KNOBPROOF line is invalid')
    q = run(drop(fx, 'CLASS_BEGIN', 'CLASS_END'), jid='job_x', node='n', n=2)
    ok(not q['valid'] and 'V2 a CLASS summary with a target context per cls run' in q['invalid_because'], 'a missing CLASS summary is invalid')
    def cut(lines, start, stop):
        a = next(k for k, x in enumerate(lines) if x.startswith(start))
        b = next(k for k, x in enumerate(lines) if x.startswith(stop))
        return lines[:a] + lines[b + 1:]


    q = run(cut(fx, '[out] RECORDS_BEGIN server-sweep-x-cls-d0 OPPROFILE ctx=', '[out] RECORDS_END server-sweep-x-cls-d0 OPPROFILE ctx='),
            jid='job_x', node='n', n=2)
    ok(not q['valid'] and 'V2 RECORDS: OPPROFILE > 0 in each cls run' in q['invalid_because'] and q['E_ms'] is None,
       'a cls run whose record block is empty is invalid although its count line says otherwise')
    q = run(drop(fx, 'OPPIPE ctx='), jid='job_x', node='n', n=2)
    ok(not q['valid'] and 'V2 RECORDS: OPPIPE > 0 in each pipe run' in q['invalid_because'] and q['pipe'] is None, 'no OPPIPE records is invalid')
    q = run([s.replace('bin-new depth 0) load', 'bin-old depth 0) load') if 'bench sweep-d0-r2 ' in s else s for s in fx], jid='job_x', node='n', n=2)
    ok(not q['valid'] and 'V2 every run served by the candidate binary at its depth' in q['invalid_because'], 'a run on the other binary is invalid')
    q = run([], jid=None, node=None, n=2)
    ok(not q['valid'] and q['T_ms_per_token'] is None and q['E_ms'] is None and q['bounds'] is None and q['pipe'] is None, 'an empty input reads without raising')
    q = run(['[out] RECORDS_BEGIN server-sweep-x-cls-d0 OPPROFILE ctx=', '[out] RECORDS_END server-sweep-x-pipe-d0 OPPIPE'], jid=None, node=None, n=2)
    ok(not q['valid'], 'a broken block does not raise')
    # the local gate log itself: the shape without prefixes, one repetition - printed by --log, never a measurement
    g = profile_for(ablog.lines(GATE_LOG), jid=None, node='local gate (M5 Max)', n=2, explicit=True)
    ok(not g['valid'] and 'an explicit log is never a measurement' in state(g), 'the gate log is never a measurement')
    ok(g['class_summary_agrees_with_records'] is True and g['E_ms'] and g['pipe'], 'the gate log reads: E %s ms, wall %s ms' % (g['E_ms'], g['pipe']['wall_ms']))
    ok(abs(g['class_runs']['sweep-x-cls-d0-r2']['E']['w8'] - 20.206) < 2e-3, 'the gate log window-8 E equals the collector summary of the gate (20.206 ms)')
    # built series: a cumulative one (10 ms and 811 MB per compute); the decode tail and the fixed windows that fit
    line = 'OPPROFILE ctx=1 computes=%d class=matmul commands=%d nodes=%d bytes=%d exec_ms=%.3f exec_ms_per_compute=%.4f encode_ms=%.3f gbs=1.0'

    def cum(c):
        return line % (c, c, 10 * c, 811000000 * c, 10.0 * c, 10.0, 2.0 * c)

    w = class_windows(opprofile_records([cum(c) for c in (1, 2, 3, 4)]))
    ok(w['E'] == {'tail': 10.0} and w['K'] == {'tail': 2.0} and w['tail']['computes'] == 3 and 'w8' not in w['E']
       and w['cumulative'] == {'matmul': {'exec_ms_per_compute_cumulative': 10.0, 'commands_total': 4}},
       'four computes: the decode tail (3) is read, no fixed window fits')
    w = class_windows(opprofile_records([cum(c) for c in range(1, 26)]))
    ok(w['E'] == {'tail': 10.0, 'w8': 10.0} and w['K'] == {'tail': 2.0, 'w8': 2.0} and 'w32' not in w['E']
       and w['per_class']['tail']['matmul']['gbs'] == 81.1 and w['per_class']['tail']['matmul']['bytes_per_compute_MB'] == 811.0
       and w['per_class']['tail']['matmul']['nodes_per_compute'] == 10.0 and w['per_class']['tail']['matmul']['commands_per_compute'] == 1.0,
       'a built series reads 10 ms per compute at 81.1 GB/s')
    ser = [line % (c, c, 10 * c, 811000000 * c, (900.0 if c == 1 else 900.0 + 10.0 * (c - 1)), 10.0, 2.0 * c) for c in range(1, 27)]
    w = class_windows(opprofile_records(ser))
    ok(w['tail']['computes'] == 25 and w['tail']['last_big_compute'] is None and w['E']['tail'] == 10.0,
       'a costly FIRST compute has no step of its own: the tail is everything after it')
    ser = [line % (c, c, 10 * c, 811000000 * c, (10.0 * min(c, 12) + (900.0 if c >= 13 else 0.0) + (10.0 * max(0, c - 13))), 10.0, 2.0 * c) for c in range(1, 27)]
    w = class_windows(opprofile_records(ser))
    ok(w['tail']['computes'] == 13 and w['tail']['last_big_compute'] == 13 and w['tail']['after_compute'] == 13
       and w['E'] == {'tail': 10.0, 'w8': 10.0} and w['per_class']['tail']['matmul']['computes_advanced'] == 13,
       'a 900 ms compute in the middle (a prompt chunk) is left out of the decode tail')
    ok(class_windows(opprofile_records([])) is None, 'no records: None')
    global C_GBPS
    C_GBPS = 811.0   # the direct bounds() calls below use the M3 Ultra's measured C (the fixture values are multiples of 811)
    bb = bounds(25.0, {'matmul': {'exec_ms_per_compute': 10.0, 'bytes_per_compute_MB': 8110.0, 'gbs': 811.0}}, 10.0)
    ok(bb['floor_ms'] == {'matmul': 10.0} and bb['headroom_ms'] == {'matmul': 0.0} and bb['T_min_ms'] == 25.0 and bb['tok_s_max'] == 40.0
       and bb['classes_over_bandwidth'] == [] and bb['tok_s_gain_bound_pct']['matmul'] == {'0.1': 4.167, '0.25': 11.111, '0.5': 25.0, '1.0': 66.667},
       'a class at the bandwidth bound has no headroom; a 10 % cut of it is bounded by +4.167 %')
    bb = bounds(25.0, {'matmul': {'exec_ms_per_compute': 10.0, 'bytes_per_compute_MB': 16230.0, 'gbs': 1623.0}}, 30.0)
    ok(bb['host_ms'] == 0.0 and bb['classes_over_bandwidth'] == ['matmul'] and 'upper bound' in bb['note'] and bb['tok_s_gain_bound_pct']['host'] == {'0.1': 0.0, '0.25': 0.0, '0.5': 0.0, '1.0': 0.0},
       'bytes over C are flagged; E above T leaves no host part')
    print('m3uns_profile selftest: %d checks OK' % n)


def main():
    if '--selftest' in sys.argv:
        return selftest()
    if '--log' in sys.argv:
        p = sys.argv[sys.argv.index('--log') + 1]
        render(profile_for(ablog.lines(p), jid=None, node=os.path.basename(p), n=None, explicit=True))
        return 0
    pos = [a for a in sys.argv[1:] if not a.startswith('--')]
    assert len(pos) == 1 and pos[0].isdigit(), __doc__
    n = int(pos[0])
    o, j = read(n)
    if o is None:
        print('climb round %d: no job in fleet-jobs-all.json' % n)
        return 1
    render(o)
    if '--write' in sys.argv:
        print('written: record/results/%s' % write(n, o, j))
    return 0


if __name__ == '__main__':
    sys.exit(main())
