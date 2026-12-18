#!/usr/bin/python3
"""fk_step_budget.py - read the fused-kernel climb's round-1 job (CAMPAIGN.md): the depth-0 STEP BUDGET on the M6.

usage: fk_step_budget.py [--write]        the job 'skippy-inkling2-fk-r1-m6-<bundle>' of fleet-jobs-all.json (its re-run when one exists);
                                          --write also puts record/results/<result file>.json (never over an existing file)
       fk_step_budget.py --log <path>     an explicit log (a local smoke's, for the shape): printed, never written, never a measurement
       fk_step_budget.py --selftest       built cases; the real record is not read

The job (tools/submit_fk1.py; bundle = the standing 58f0be0e2673 + dspark-opkind.patch + the harness record block) runs the
candidate binary throughout: warmup-sweep (depth 7) | the settle | 6 x sweep-d0[-r2..-r6] (un-instrumented: T = 1000 / mean tok/s)
| sweep-x-cls-d0[-r2] (SKIPPY_OPPROFILE=1 GGML_METAL_OP_PROFILE=1: the class table, one dump per compute)
| sweep-x-kind-d0[-r2] (SKIPPY_OPPROFILE=8 GGML_METAL_OP_PROFILE=2: one command buffer per fusion pattern, the per-kernel-kind
table, cumulative OPPROFILE_KIND lines every 8 computes: a single op by op, an unfused pattern of two or more nodes as "u:<head op>",
a fused kernel as "f:<pattern>"). The reading is the difference of two dumps of the decode tail (windows that hold a prompt chunk,
whose serialized GPU time per compute is far above the median, are left out): per kind commands, dispatches, nodes, bytes
(reads incl. the selected experts' rows of a MUL_MAT_ID, plus the write), GPU us and GB/s per step.
Proof (V2): the reference ids in every run (the instrumentation changes no output), every run on the candidate binary, RECORDS
OPPROFILE_KIND > 0 with at least 3 dumps in each kind run, OPPROFILE > 0 in each cls run, the KNOBPROOF MUL_MV_TUNING line (one distinct kept tune) of every plain
run (this bundle prints no IQ2XXS selector line: 0 in the c20 job log as well), and the C6PROOF step_dispatches equal to the kind table's dispatches per step (+-1 %). INVALID -> the ONE `jy rerun`.
Instrumentation overhead: the instrumented runs' own tok/s against the un-instrumented T, per command buffer.
Ceiling: floor_k = bytes_k / C (C = 160.31 GB/s on the M6 b, 162.19 on the M6 a; the membench p50), host = max(0, T - E_kind),
T_min = host + sum(floor_k), tok_s_max = 1000 / T_min; the target step 20.09 ms (+60 % = 49.77 tok/s) needs a cut of T - 20.09 ms,
and the kinds by headroom (us_k - floor_k) say which ones could pay it. LOCAL numbers are never a measurement.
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
NAME = 'skippy-inkling2-fk-r1-m6-'
KIND = 'fk-step-budget'
DEAD = ('failed', 'cancelled', 'canceled', 'error', 'timeout', 'lost', 'dead')
REF_ID = '280359ac9279c7e0'
SUFFIXES = ['', '-r2', '-r3', '-r4', '-r5', '-r6']
PLAIN = ['sweep-d0' + s for s in SUFFIXES]
CLS = ['sweep-x-cls-d0', 'sweep-x-cls-d0-r2']
KINDS = ['sweep-x-kind-d0', 'sweep-x-kind-d0-r2']
WARMUP = 'warmup-sweep'
RUNS = [WARMUP] + PLAIN + CLS + KINDS
C_BY_NODE = {'macmini-2x4jx1': 160.31, 'macmini-gq7vhw': 162.19}      # round 20: membench p50
BASELINE_TPS, TARGET_TPS = 31.106, 49.77
STANDING_M6B = 33.510
WINDOWS = (4, 8, 16)              # dumps per reading window (8 computes per dump); the longest clean one is the reading
BIG = 1.5                         # a window whose GPU time per compute exceeds BIG x the median holds a prompt chunk
RAW = re.compile(r'^RAWRESULT result-(\S+) INKLING2_RESULT (\{.*\})$')
BENCH = re.compile(r'\] bench (\S+) \((\S+) depth (\d+)(?: env (.*?))?\) load')
RECORDS = re.compile(r'^RECORDS (server-(\S+)) (.+?) count=(\d+)$')
BEGIN = re.compile(r'^RECORDS_BEGIN (server-(\S+)) (.+)$')
END = re.compile(r'^RECORDS_END (server-(\S+)) (.+)$')
KLINE = re.compile(r'^OPPROFILE_KIND ctx=(\d+) computes=(\d+) kind=(\S+) commands=(\d+) dispatches=(\d+) nodes=(\d+) '
                   r'bytes=(\d+) exec_ms=([\d.]+) encode_ms=([\d.]+) gbs=([\d.]+) mixed=(\d+)$')
FIELD = re.compile(r'OPPROFILE ctx=(\d+) computes=(\d+) class=(\w+) commands=(\d+) nodes=(\d+) '
                   r'bytes=(\d+) exec_ms=([\d.]+) exec_ms_per_compute=([\d.]+) encode_ms=([\d.]+) gbs=([\d.]+)')
KNOB = re.compile(r'^KNOBPROOF tag=(\S+)\s*(.*?)\s*$')
C6 = re.compile(r'step_nodes=(\d+) step_dispatches=(\d+) step_elided=(\d+)')
AB_RC = re.compile(r'^ab rc=(\d+)$')
SETTLE = re.compile(r'\] settle: (.*)$')
END_LINE = re.compile(r'\] end of the timed phase: load: ([0-9.]+) ([0-9.]+) ([0-9.]+); thermal record: (.*)$')


def r1(x):
    return round(float(x), 1)


def r2(x):
    return round(float(x), 2)


def r3(x):
    return round(float(x), 3)


def f3(x):
    return '-' if x is None else '%.3f' % x


# ---------------------------------------------------------------- the log's blocks
def records_and_blocks(ls):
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


def kind_records(lines):
    """{(ctx, computes): {kind: {cmd, disp, nodes, bytes, exec_ms, enc_ms, mixed}}} per cumulative dump."""
    out = {}
    for s in lines:
        m = KLINE.match(s)
        if m:
            g = m.groups()
            out.setdefault((int(g[0]), int(g[1])), {})[g[2]] = {
                'cmd': int(g[3]), 'disp': int(g[4]), 'nodes': int(g[5]), 'bytes': int(g[6]), 'exec_ms': float(g[7]),
                'enc_ms': float(g[8]), 'mixed': int(g[10])}
    return out


def class_records(lines):
    """{(ctx, computes): {class: {cmd, nodes, bytes, exec_ms, enc_ms}}} per cumulative dump."""
    out = {}
    for s in lines:
        m = FIELD.search(s)
        if m:
            g = m.groups()
            out.setdefault((int(g[0]), int(g[1])), {})[g[2]] = {
                'cmd': int(g[3]), 'nodes': int(g[4]), 'bytes': int(g[5]), 'exec_ms': float(g[6]), 'enc_ms': float(g[8])}
    return out


def windows(dumps, sizes=WINDOWS, big=BIG):
    """The target context's decode windows: per window (the last w dumps) the computes it spans and the dumps' GPU time per compute.

    A dump's GPU time per compute is the growth of the summed exec between it and the previous dump over the computes advanced.
    The reading window is the longest of `sizes` whose every dump is clean (per-compute GPU time <= big x the median of the
    last 8 dumps). Returns None without at least two dumps."""
    series = {}
    for (ctx, c), by in dumps.items():
        series.setdefault(ctx, {})[c] = by
    if not series:
        return None
    nodes = {}
    for ctx, by in series.items():
        e = by[max(by)]
        nodes[ctx] = sum(v['nodes'] for v in e.values()) / float(max(1, max(by)))
    target = max(nodes, key=lambda c: nodes[c])
    by = series[target]
    comps = sorted(by)
    if len(comps) < 2:
        return {'target_ctx': target, 'dumps': len(comps), 'per_window': {}}
    tot = {c: sum(v['exec_ms'] for v in by[c].values()) for c in comps}
    per = {b: (tot[b] - tot[a]) / float(b - a) for a, b in zip(comps, comps[1:])}
    med = statistics.median([per[c] for c in comps[1:][-8:]])
    out = {'target_ctx': target, 'dumps': len(comps), 'computes_total': comps[-1], 'ms_per_compute_by_dump': {str(c): r3(per[c]) for c in sorted(per)},
           'median_ms_per_compute': r3(med), 'per_window': {}}
    for w in sizes:
        if len(comps) - 1 < w:
            continue
        a, b = comps[-1 - w], comps[-1]
        ws = comps[-1 - w:]
        clean = all(per[c] <= big * med for c in ws[1:])
        n = b - a
        if n <= 0:
            continue
        out['per_window']['w%d' % w] = {'from_compute': a, 'to_compute': b, 'computes': n, 'clean': clean}
    return out


def table_for(dumps, ctx, a, b, keys):
    """Per kind of the target context: the growth of every counter between the dumps at computes a and b, per compute."""
    A, B = dumps.get((ctx, a)), dumps.get((ctx, b))
    n = b - a
    if not A or not B or n <= 0:
        return None
    out = {}
    for k in B:
        if k not in A:
            continue
        r = {f: (B[k][f] - A[k][f]) / float(n) for f in keys}
        out[k] = r
    return out


def budget(T, kinds, E, C):
    """The registered arithmetic on the per-step kind table {kind: {MB_per_step, us_per_step, gbs}}."""
    if not T or not kinds:
        return None
    if not C:
        return {'C_GBps': None, 'note': 'no membench p50 for this node: floors and the T_min bound are not computed'}
    floors = {k: r3(v['MB_per_step'] / C) for k, v in kinds.items()}                 # ms per step at C
    heads = {k: r3(max(0.0, v['us_per_step'] / 1e3 - v['MB_per_step'] / C)) for k, v in kinds.items()}
    host = max(0.0, T - E)
    t_min = host + sum(floors.values())
    over = [k for k, v in kinds.items() if v['gbs'] is not None and v['gbs'] > C]
    t_target = 1000.0 / TARGET_TPS
    need = T - t_target

    def gain(cut):
        return r3(100.0 * (T / (T - cut) - 1.0)) if cut < T else None

    full = {k: gain(v['us_per_step'] / 1e3) for k, v in kinds.items()}
    order = sorted(kinds, key=lambda k: -(kinds[k]['us_per_step'] / 1e3 - kinds[k]['MB_per_step'] / C))
    cum, pay = 0.0, []
    for k in order:
        if cum >= need:
            break
        cum += max(0.0, kinds[k]['us_per_step'] / 1e3 - kinds[k]['MB_per_step'] / C)
        pay.append(k)
    return {'C_GBps': C, 'floor_ms': floors, 'headroom_ms': heads, 'host_ms': r3(host), 'T_min_ms': r3(t_min),
            'tok_s_max': r3(1000.0 / t_min) if t_min > 0 else None, 'kinds_over_bandwidth': over,
            'tok_s_gain_full_removal_pct': full,
            'target': {'tok_s': TARGET_TPS, 'step_ms': r3(t_target), 'cut_ms_needed': r3(need),
                       'kinds_by_headroom_until_the_cut': pay, 'headroom_of_those_ms': r3(cum),
                       'reaches_the_target_at_C': (1000.0 / t_min >= TARGET_TPS) if t_min > 0 else None},
            'note': ('the byte count of %s is above C: it is an upper bound, so its floor is no floor' % ', '.join(over)) if over
                    else 'no kind moves more than C'}


def read_for(ls, jid=None, node=None, is_rerun=False, explicit=False):
    out = {'kind': KIND, 'job': jid, 'node': node, 'is_rerun': is_rerun, 'explicit_log': explicit}
    raw, bench, fatal, rc, done, knob = {}, {}, [], [], [], {}
    settle, endl = [], []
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
        m = KNOB.match(s)
        if m:
            knob[m.group(1)] = m.group(2)
        m = SETTLE.search(s)
        if m:
            settle.append(m.group(1))
        m = END_LINE.search(s)
        if m:
            endl.append(m.group(0)[:400])
    ids = {t: sorted({x for x in (raw.get(t) or {}).get('ids_sha') or []}) for t in RUNS}
    ids_ok = all(t in raw and ids[t] == [REF_ID] for t in RUNS)
    reps_bad = [t for t in RUNS if t in raw and str((raw[t] or {}).get('reps')) != '3']

    rec, blk = records_and_blocks(ls)
    kdumps = {t: kind_records(blk.get((t, 'OPPROFILE_KIND'), [])) for t in KINDS}
    cdumps = {t: class_records(blk.get((t, 'OPPROFILE ctx='), [])) for t in CLS}
    kwins = {t: windows(d) for t, d in kdumps.items()}
    wins = [w for w in ('w16', 'w8', 'w4') if all(kwins[t] and (kwins[t]['per_window'].get(w) or {}).get('clean') for t in KINDS)]
    w = wins[0] if wins else None
    c6 = {}
    for t in PLAIN:
        m = C6.search(knob.get(t, ''))
        if m:
            c6[t] = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
    out['c6proof'] = {'step_nodes': {t: v[0] for t, v in c6.items()}, 'step_dispatches': {t: v[1] for t, v in c6.items()}}
    step_disp = statistics.median([v[1] for v in c6.values()]) if c6 else None
    # ---- the kind table
    table, tot = None, None
    if w:
        rows = {}
        for t in KINDS:
            win = kwins[t]['per_window'][w]
            tab = table_for(kdumps[t], kwins[t]['target_ctx'], win['from_compute'], win['to_compute'],
                            ('cmd', 'disp', 'nodes', 'bytes', 'exec_ms', 'enc_ms', 'mixed'))
            if tab:
                rows[t] = tab
        if len(rows) == len(KINDS):
            names = sorted(set(rows[KINDS[0]]) | set(rows[KINDS[1]]))
            table = {}
            for k in names:
                vals = [rows[t][k] for t in KINDS if k in rows[t]]
                MB = statistics.mean(v['bytes'] for v in vals) / 1e6
                us = statistics.mean(v['exec_ms'] for v in vals) * 1e3
                table[k] = {'cmd_per_step': r2(statistics.mean(v['cmd'] for v in vals)), 'disp_per_step': r2(statistics.mean(v['disp'] for v in vals)),
                            'nodes_per_step': r1(statistics.mean(v['nodes'] for v in vals)), 'MB_per_step': r3(MB), 'us_per_step': r1(us),
                            'gbs': r1(MB / us * 1e3) if us > 0 else None, 'mixed_per_step': r2(statistics.mean(v['mixed'] for v in vals)),
                            'encode_us_per_step': r1(statistics.mean(v['enc_ms'] for v in vals) * 1e3)}
            tot = {'cmd_per_step': r1(sum(v['cmd_per_step'] for v in table.values())), 'disp_per_step': r1(sum(v['disp_per_step'] for v in table.values())),
                   'nodes_per_step': r1(sum(v['nodes_per_step'] for v in table.values())), 'GB_per_step': r3(sum(v['MB_per_step'] for v in table.values()) / 1e3),
                   'E_ms': r3(sum(v['us_per_step'] for v in table.values()) / 1e3), 'encode_ms': r3(sum(v['encode_us_per_step'] for v in table.values()) / 1e3),
                   'kinds': len(table), 'mixed_per_step': r1(sum(v['mixed_per_step'] for v in table.values()))}
            for k in table:
                table[k]['share_pct'] = r3(100.0 * table[k]['us_per_step'] / 1e3 / tot['E_ms']) if tot['E_ms'] else None
    # ---- the class table (cross-check of the kind table's total)
    ctab = None
    cwins = {t: windows(c) for t, c in cdumps.items()}
    cw = [x for x in ('w16', 'w8', 'w4') if all(cwins[t] and (cwins[t]['per_window'].get(x) or {}).get('clean') for t in CLS)]
    cE = None
    if cw:
        es = []
        for t in CLS:
            win = cwins[t]['per_window'][cw[0]]
            tab = table_for(cdumps[t], cwins[t]['target_ctx'], win['from_compute'], win['to_compute'], ('cmd', 'nodes', 'bytes', 'exec_ms', 'enc_ms'))
            if tab:
                es.append((sum(v['exec_ms'] for v in tab.values()), tab, win))
        if len(es) == len(CLS):
            cE = r3(statistics.mean(e[0] for e in es))
            ctab = {c: {'exec_ms_per_step': r3(statistics.mean(e[1][c]['exec_ms'] for e in es if c in e[1])),
                        'MB_per_step': r3(statistics.mean(e[1][c]['bytes'] for e in es if c in e[1]) / 1e6),
                        'cmd_per_step': r1(statistics.mean(e[1][c]['cmd'] for e in es if c in e[1]))}
                    for c in sorted({c for e in es for c in e[1]})}
    # ---- validity
    v1 = [('ab rc=0', bool(rc) and rc[-1] == 0),
          ('done (failed arms: 0)', bool(done) and done[-1].rstrip().endswith('done (failed arms: 0)')),
          ('no FATAL line', not fatal)]
    v2 = [('the reference ids in every run (6 plain + 2 cls + 2 kind + the warm-up)', ids_ok),
          ('3 repetitions per run', not reps_bad),
          ('every run served by the candidate binary at its depth', all(bench.get(t) == [('bin-new', '7' if t == WARMUP else '0')] for t in RUNS)),
          ('RECORDS: OPPROFILE_KIND > 0 and >= 3 dumps in each kind run',
           all(rec.get((t, 'OPPROFILE_KIND'), 0) > 0 and kwins[t] and kwins[t]['dumps'] >= 3 for t in KINDS)),
          ('RECORDS: OPPROFILE > 0 in each cls run', all(rec.get((t, 'OPPROFILE ctx='), 0) > 0 and cdumps[t] for t in CLS)),
          ('a clean decode window of >= 4 dumps in each kind run', w is not None),
          ('the KNOBPROOF MUL_MV_TUNING line of every plain run, one distinct tune',
           all('MUL_MV_TUNING ' in knob.get(t, '') for t in PLAIN)
           and len({x for t in PLAIN for x in knob.get(t, '').split(' ; ') if x.startswith('MUL_MV_TUNING ')}) == 1),
          ('C6PROOF step_dispatches read and equal to the kind table (+-1 %)',
           step_disp is not None and tot is not None and abs(tot['disp_per_step'] - step_disp) <= 0.01 * step_disp),
          ('the instrumented runs reproduce the plain ids', ids_ok)]
    out['v1'], out['v2'] = v1, {'checks': v2, 'ids_per_run': ids, 'runs_present': sorted(t for t in RUNS if t in raw),
                                'records': {'%s %s' % k: v for k, v in sorted(rec.items())}, 'dumps_per_kind_run': {t: (kwins[t] or {}).get('dumps') for t in KINDS}}
    out['v3'] = {'settle': settle[-1][:400] if settle else None, 'end': endl[-1] if endl else None}
    out['valid'] = all(ok for _, ok in v1) and all(ok for _, ok in v2)
    out['invalid_because'] = ['V1 ' + k for k, ok in v1 if not ok] + ['V2 ' + k for k, ok in v2 if not ok]
    # ---- T and the overhead
    plain = {t: raw[t]['median_tps'] for t in PLAIN if t in raw and raw[t].get('median_tps')}
    inst = {t: raw[t]['median_tps'] for t in CLS + KINDS if t in raw and raw[t].get('median_tps')}
    T = (1000.0 / statistics.mean(plain.values())) if plain else None
    out['tok_s'] = {'uninstrumented_runs': {t: r3(v) for t, v in plain.items()},
                    'uninstrumented_mean': r3(statistics.mean(plain.values())) if plain else None,
                    'uninstrumented_spread_pct': r3(100.0 * (max(plain.values()) - min(plain.values())) / statistics.mean(plain.values())) if len(plain) >= 2 else None,
                    'instrumented_runs': {t: r3(v) for t, v in inst.items()},
                    'warmup_tps': r3(raw[WARMUP]['median_tps']) if (raw.get(WARMUP) or {}).get('median_tps') else None}
    out['T_ms_per_token'] = r3(T) if T else None
    kind_tps = [inst[t] for t in KINDS if t in inst]
    cls_tps = [inst[t] for t in CLS if t in inst]
    T_kind = 1000.0 / statistics.mean(kind_tps) if kind_tps else None
    T_cls = 1000.0 / statistics.mean(cls_tps) if cls_tps else None
    out['overhead'] = {'T_kind_ms': r3(T_kind) if T_kind else None, 'T_cls_ms': r3(T_cls) if T_cls else None,
                       'kind_ms_per_step': r3(T_kind - T) if (T_kind and T) else None,
                       'kind_pct': r3(100.0 * (T_kind / T - 1.0)) if (T_kind and T) else None,
                       'cls_ms_per_step': r3(T_cls - T) if (T_cls and T) else None,
                       'cls_pct': r3(100.0 * (T_cls / T - 1.0)) if (T_cls and T) else None,
                       'per_command_buffer_us': r3((T_kind - T) * 1e3 / tot['cmd_per_step']) if (T_kind and T and tot) else None,
                       'E_over_T': r3(tot['E_ms'] / T) if (tot and T) else None, 'class_E_ms': cE,
                       'class_E_over_T': r3(cE / T) if (cE and T) else None}
    # ---- DERIVED (not a measurement): each kind's time net of the instrumentation's own per-command-buffer cost, assumed uniform
    # (T_kind - T) / command buffers; the residual T - sum(net) is what the model leaves to the host, to gaps and to its own error.
    out['derived'] = None
    if T and table and tot and T_kind and out['overhead']['per_command_buffer_us']:
        pcb = out['overhead']['per_command_buffer_us']
        big = ('MUL_MAT', 'MUL_MAT_ID', 'FLASH_ATTN_EXT')
        net = {k: r3(max(0.0, v['us_per_step'] - pcb * v['cmd_per_step'])) for k, v in table.items()}
        e_net = r3(sum(net.values()) / 1e3)
        out['derived'] = {'note': 'DERIVED: per kind us minus (T_kind - T) / command buffers x its command buffers, the overhead assumed uniform; '
                                  'the residual is host time, GPU gaps and the error of that assumption',
                          'us_net_per_step': net, 'E_net_ms': e_net, 'residual_ms': r3(T - e_net),
                          'big_net_ms': {k: r3(net.get(k, 0) / 1e3) for k in big},
                          'glue_net_ms': r3(sum(v for k, v in net.items() if k not in big) / 1e3),
                          'gbs_net': {k: r3(table[k]['MB_per_step'] / net[k] * 1e3) if net.get(k) else None for k in big if k in table},
                          'small_dispatches': r1(tot['disp_per_step'] - sum(table[k]['disp_per_step'] for k in big if k in table)),
                          'cmd_net_lt_1us': sorted(k for k, v in net.items() if v < 1.0)}
    out['kind_window'] = w
    out['kind_windows'] = kwins
    out['class_windows'] = cwins
    out['kind_table'] = table
    out['totals'] = tot
    out['class_table'] = ctab
    C = C_BY_NODE.get(next((k for k in C_BY_NODE if isinstance(node, str) and k in node), ''), None)
    out['C_GBps'] = C
    out['bounds'] = budget(T, table, tot['E_ms'] if tot else None, C) if (T and table and tot) else None
    out['standing_tps_m6b'] = STANDING_M6B if (isinstance(node, str) and 'macmini-2x4jx1' in node) else None
    out['baseline_tps_m6b'] = BASELINE_TPS
    out['delta_from_baseline_pct'] = r3(100.0 * (statistics.mean(plain.values()) / BASELINE_TPS - 1.0)) if plain and isinstance(node, str) and 'macmini-2x4jx1' in node else None
    return out


def state(o):
    if o['explicit_log']:
        return 'an explicit log is never a measurement'
    if o['valid']:
        return 'MEASURED'
    s = 'INVALID (%s)' % ', '.join(o['invalid_because'])
    return s + ((' - the ONE allowed re-run: `jy rerun %s`' % o['job']) if o['job'] and not o['is_rerun'] else ' - NOT MEASURED (invalid twice)')


def render(o):
    print('fused-kernel climb round 1 - job %s%s - node %s - the depth-0 STEP BUDGET (a profile: no verdict; the standing number stays %s)' % (
        o['job'], ' (the re-run)' if o['is_rerun'] else '', o['node'], o['standing_tps_m6b']))
    print('STATE: ' + state(o))
    t, ov = o['tok_s'], o['overhead']
    print('T: %s tok/s over %d un-instrumented runs -> %s ms per token (spread %s %%; baseline 31.106 = %s %%)' % (
        f3(t['uninstrumented_mean']), len(t['uninstrumented_runs']), f3(o['T_ms_per_token']), f3(t['uninstrumented_spread_pct']), f3(o['delta_from_baseline_pct'])))
    print('instrumented runs (tok/s): %s' % t['instrumented_runs'])
    print('overhead: kind arm %s ms per token (%s ms, %s %% over T; %s us per command buffer), class arm %s ms (%s %%); serialized GPU time per step: kind %s ms = %s of T, class %s ms = %s of T' % (
        f3(ov['T_kind_ms']), f3(ov['kind_ms_per_step']), f3(ov['kind_pct']), f3(ov['per_command_buffer_us']), f3(ov['T_cls_ms']), f3(ov['cls_pct']),
        f3((o['totals'] or {}).get('E_ms')), f3(ov['E_over_T']), f3(ov['class_E_ms']), f3(ov['class_E_over_T'])))
    if o['kind_table']:
        tt, b = o['totals'], o['bounds'] or {'floor_ms': {}, 'headroom_ms': {}, 'tok_s_gain_full_removal_pct': {}}
        print('kind table, per step (window %s dumps = %s computes after compute %s, the mean of the kind runs; MEASURED under instrumentation):' % (
            o['kind_window'], o['kind_windows'][KINDS[0]]['per_window'][o['kind_window']]['computes'], o['kind_windows'][KINDS[0]]['per_window'][o['kind_window']]['from_compute']))
        print('  %-20s %7s %7s %7s %9s %9s %7s %7s %8s %9s %9s' % (
            'kind', 'cmd', 'disp', 'nodes', 'MB', 'us', 'GB/s', 'share %', 'floor ms', 'head ms', 'gain %'))
        for k in sorted(o['kind_table'], key=lambda q: -(o['kind_table'][q]['us_per_step'] or 0)):
            v = o['kind_table'][k]
            print('  %-20s %7.1f %7.1f %7.1f %9.3f %9.1f %7s %7s %8s %9s %9s%s' % (
                k, v['cmd_per_step'], v['disp_per_step'], v['nodes_per_step'], v['MB_per_step'], v['us_per_step'], f3(v['gbs']), f3(v['share_pct']),
                f3(b['floor_ms'].get(k)), f3(b['headroom_ms'].get(k)), f3(b['tok_s_gain_full_removal_pct'].get(k)),
                '  (bytes over C)' if k in b.get('kinds_over_bandwidth', []) else ''))
        print('  TOTAL %d kinds: %s command buffers, %s dispatches (C6PROOF %s), %s GB, %s ms GPU, %s mixed per step' % (
            tt['kinds'], tt['cmd_per_step'], tt['disp_per_step'], o['c6proof']['step_dispatches'].get(PLAIN[0]), tt['GB_per_step'], tt['E_ms'], tt['mixed_per_step']))
        for wt in ['w%d' % x for x in WINDOWS]:
            ws = [o['kind_windows'][t]['per_window'].get(wt) if o['kind_windows'][t] else None for t in KINDS]
            if any(ws):
                print('  window %s: %s' % (wt, ['%s computes, clean %s' % (x['computes'], x['clean']) if x else None for x in ws]))
    if o['class_table']:
        print('class table per step (the cls arm, cross-check): ' + ', '.join('%s %s ms / %s cmd' % (c, v['exec_ms_per_step'], v['cmd_per_step']) for c, v in sorted(o['class_table'].items(), key=lambda q: -q[1]['exec_ms_per_step'])))
    if o.get('derived'):
        d = o['derived']
        print('DERIVED (net of the uniform per-command-buffer overhead %s us): big kinds %s ms, all other kinds together %s ms over %s dispatches; '
              'sum %s ms, residual of T %s ms; net GB/s of the big kinds %s; kinds under 1 us: %s' % (
                  f3(ov['per_command_buffer_us']), d['big_net_ms'], d['glue_net_ms'], d['small_dispatches'], d['E_net_ms'], d['residual_ms'], d['gbs_net'],
                  ', '.join(d['cmd_net_lt_1us'][:14]) + (', ...' if len(d['cmd_net_lt_1us']) > 14 else '')))
    if o['bounds']:
        b, tg = o['bounds'], (o['bounds'] or {}).get('target')
        print('ceiling (C = %d GB/s): host %s ms + floors %s ms = T_min %s ms -> tok/s_max %s; %s' % (
            b['C_GBps'], f3(b['host_ms']), f3(sum(b['floor_ms'].values())), f3(b['T_min_ms']), f3(b['tok_s_max']), b['note']))
        if tg:
            print('target %s tok/s = a %s ms step: a cut of %s ms per step; by headroom it takes %s (%s ms of headroom); the budget %s the target' % (
                tg['tok_s'], tg['step_ms'], tg['cut_ms_needed'], tg['kinds_by_headroom_until_the_cut'], tg['headroom_of_those_ms'],
                'reaches' if tg['reaches_the_target_at_C'] else 'does NOT reach'))
    print('V1: ' + '; '.join('%s=%s' % (k, 'ok' if ok else 'FAIL') for k, ok in o['v1']))
    print('V2: ' + '; '.join('%s=%s' % (k, 'ok' if ok else 'FAIL') for k, ok in o['v2']['checks']))
    print('V3: %s' % (o['v3']['settle'] or 'no settle line')[:230])


# ---------------------------------------------------------------- the record
def job_of():
    p = ROOT + '/fleet-jobs-all.json'
    js = json.load(open(p)) if os.path.exists(p) else []
    js = [j for j in js if j['name'].startswith(NAME)]
    live = [j for j in js if j.get('status') not in DEAD]
    if live:
        js = live
    reruns = [j for j in js if j.get('rerun_of')]
    if reruns:
        return reruns[-1], True
    return (js[0], False) if js else (None, False)


def read():
    j, is_rerun = job_of()
    if j is None:
        return None, None
    ls = ablog.lines('%s%s.log' % (L, j['id']))
    return read_for(ls, jid=j['id'], node=j.get('node') or j.get('machine'), is_rerun=is_rerun), j


def write(o, j):
    assert not o['explicit_log'] and o['job'], 'only a job is written'
    name = reduce.result_name(j)
    path = R + name
    assert not os.path.exists(path), 'the result file exists: never overwrite (%s)' % name
    rawb = open('%s%s.log' % (L, j['id']), 'rb').read()
    o = dict(o)
    o.update({'job': j['id'], 'job_name': j['name'], 'machine': j.get('machine'), 'created_at': j.get('created_at'),
              'started_at': j.get('started_at'), 'ended_at': j.get('ended_at'), 'rerun_of': j.get('rerun_of'),
              'source_log': 'job-logs/%s.log' % j['id'], 'log_bytes': len(rawb), 'log_sha256': hashlib.sha256(rawb).hexdigest(),
              'result_file': name, 'candidate': 'the standing bundle 58f0be0e2673 + dspark-opkind.patch (the per-kernel-kind profile), instrumented',
              'label': 'measured' if o['valid'] else 'for the record only (invalid)',
              'rebuilt': 'from the job log copied from the lab control plane; written %s' % time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
    new = json.dumps(o, indent=1, sort_keys=True) + '\n'
    with open(path, 'w') as f:
        f.write(new)
    assert open(path).read() == new, 'read-back'
    return name


# ---------------------------------------------------------------- self-test (built cases; the real record is not read)
KLINE_FMT = 'OPPROFILE_KIND ctx=%d computes=%d kind=%s commands=%d dispatches=%d nodes=%d bytes=%d exec_ms=%.3f encode_ms=%.3f gbs=%.1f mixed=%d'
STEP = {'MUL_MAT': (785, 785, 785, 1.9e9, 8700.0), 'MUL_MAT_ID': (96, 96, 96, 0.9e9, 4400.0), 'CONT': (384, 384, 384, 1.7e7, 1900.0),
        'f:norm_mul': (154, 154, 308, 7e6, 620.0), 'u:SUB': (48, 210, 210, 1.1e8, 1200.0)}
CLASS_OF = {'MUL_MAT': 'matmul', 'MUL_MAT_ID': 'matmul', 'CONT': 'other', 'f:norm_mul': 'other', 'u:SUB': 'other'}


def built_dumps(comps, prompt_at=(), scale=1.0):
    """Cumulative dumps at the given compute counts; the totals per step are STEP's; a prompt compute costs 300 ms of serialized GPU time."""
    out, t = {}, 0.0
    prev = 0
    for c in comps:
        n = c - prev
        t = sum(v[4] for v in STEP.values()) / 1e3 * (c - len([p for p in prompt_at if p < c])) + 300.0 * len([p for p in prompt_at if p < c])
        t *= scale
        prev = c
        by = {}
        for k, (cmd, disp, nodes, b, us) in STEP.items():
            by[k] = {'cmd': cmd * c, 'disp': disp * c, 'nodes': nodes * c, 'bytes': int(b * c), 'exec_ms': t * us / sum(v[4] for v in STEP.values()),
                     'enc_ms': 1.0 * c, 'mixed': c if k == 'u:SUB' else 0}
        out[(1, c)] = by
    return out


def selftest():
    n = 0

    def ok(cond, what):
        nonlocal n
        assert cond, what
        n += 1

    comps = list(range(8, 208 + 1, 8))
    d = built_dumps(comps, prompt_at=(8, 80))
    w = windows(d)
    ok(w['target_ctx'] == 1 and w['dumps'] == 26 and w['per_window']['w16']['clean'] is False and w['per_window']['w8']['clean'] is True
       and w['per_window']['w4']['computes'] == 32, 'a prompt chunk inside the 16-dump window makes it unclean; the 8-dump window is clean')
    ok(w['ms_per_compute_by_dump']['16'] > BIG * w['median_ms_per_compute'] > 10.0 and w['ms_per_compute_by_dump']['88'] > BIG * w['median_ms_per_compute'], 'the prompt dumps are above the median')
    w1 = windows(built_dumps(comps, prompt_at=(8,)))
    ok(w1['per_window']['w16']['clean'] is True and w1['per_window']['w16']['computes'] == 128, 'one prompt at the start: the 16-dump window is clean')
    big = windows(built_dumps(comps, prompt_at=(200,)))
    ok(big['per_window']['w4']['clean'] is False and big['per_window']['w8']['clean'] is False, 'a prompt chunk in the window makes it unclean')
    tab = table_for(d, 1, 192, 208, ('cmd', 'disp', 'nodes', 'bytes', 'exec_ms', 'enc_ms', 'mixed'))
    ok(abs(tab['MUL_MAT']['exec_ms'] * 1e3 - 8700.0) < 1e-6 and tab['u:SUB']['disp'] == 210.0, 'the table differences two dumps per compute')
    ok(windows({}) is None and table_for({}, 1, 0, 8, ('cmd',)) is None, 'no records: None')
    kinds = {k: {'MB_per_step': v[3] / 1e6, 'us_per_step': v[4], 'gbs': v[3] / 1e9 / (v[4] * 1e-6)} for k, v in STEP.items()}
    E = sum(v['us_per_step'] for v in kinds.values()) / 1e3
    b = budget(29.2, kinds, E, 160.31)
    ok(abs(b['floor_ms']['MUL_MAT'] - r3(1900.0 / 160.31)) < 1e-9 and abs(b['T_min_ms'] - (b['host_ms'] + sum(b['floor_ms'].values()))) < 1e-6
       and abs(b['tok_s_max'] - 1000.0 / b['T_min_ms']) < 1e-2, 'the ceiling arithmetic')
    ok(abs(b['tok_s_gain_full_removal_pct']['MUL_MAT'] - r3(100.0 * (29.2 / (29.2 - 8.7) - 1.0))) < 1e-9, 'a full removal bound')
    ok(b['target']['reaches_the_target_at_C'] == (b['tok_s_max'] >= TARGET_TPS) and b['target']['cut_ms_needed'] == r3(29.2 - 1000.0 / TARGET_TPS), 'the target block')
    # a built job log
    def job_log(failed=0, rc=0, cut_kind=False, other_ids=False):
        out = []
        for t in RUNS:
            o = {'tag': t, 'reps': 3, 'median_tps': 33.5 if t in PLAIN else 30.9 if t in CLS else 28.5, 'ids_sha': ['deadbeef00000000' if other_ids else REF_ID]}
            out.append('RAWRESULT result-%s INKLING2_RESULT %s' % (t, json.dumps(o)))
            out.append('[15:03:00] bench %s (bin-new depth %s) load: 1.0 1.0 1.0' % (t, 7 if t == WARMUP else 0))
            if t in KINDS:
                out.append('RECORDS server-%s OPPROFILE_KIND count=%d' % (t, 0 if cut_kind else 1000))
                if not cut_kind:
                    out.append('RECORDS_BEGIN server-%s OPPROFILE_KIND ' % t)
                    for (ctx, c), by in sorted(built_dumps(comps, prompt_at=(8,)).items()):
                        for k, v in by.items():
                            out.append(KLINE_FMT % (ctx, c, k, v['cmd'], v['disp'], v['nodes'], v['bytes'], v['exec_ms'], v['enc_ms'], 0.0, v['mixed']))
                    out.append('RECORDS_END server-%s OPPROFILE_KIND ' % t)
            if t in CLS:
                out.append('RECORDS server-%s OPPROFILE ctx= count=%d' % (t, 0 if cut_kind else 1000))
                if not cut_kind:
                    out.append('RECORDS_BEGIN server-%s OPPROFILE ctx=' % t)
                    for (ctx, c), by in sorted(built_dumps(comps, prompt_at=(8,)).items()):
                        agg = {}
                        for k, v in by.items():
                            a = agg.setdefault(CLASS_OF[k], {'cmd': 0, 'nodes': 0, 'bytes': 0, 'exec_ms': 0.0, 'enc_ms': 0.0})
                            a['cmd'] += v['cmd']
                            a['nodes'] += v['nodes']
                            a['bytes'] += v['bytes']
                            a['exec_ms'] += v['exec_ms']
                            a['enc_ms'] += v['enc_ms']
                        for cls, a in sorted(agg.items()):
                            out.append('OPPROFILE ctx=%d computes=%d class=%s commands=%d nodes=%d bytes=%d exec_ms=%.3f exec_ms_per_compute=%.4f encode_ms=%.3f gbs=%.1f'
                                       % (ctx, c, cls, a['cmd'], a['nodes'], a['bytes'], a['exec_ms'], a['exec_ms'] / c, a['enc_ms'], a['bytes'] / a['exec_ms'] / 1e6))
                    out.append('RECORDS_END server-%s OPPROFILE ctx=' % t)
            if t in PLAIN:
                out.append('KNOBPROOF tag=%s C6PROOF compute=23 nodes=11473 streak=15 ; step_nodes=11473 step_dispatches=%d step_elided=2762 ; MUL_MV_TUNING small_k=64 nsg=1 nr0=2 smem=256' % (t, sum(v[1] for v in STEP.values())))
        out.append('ab rc=%d' % rc)
        out.append('done (failed arms: %d)' % failed)
        return ['[out] ' + s for s in out]

    o = read_for([ablog.PREFIX.sub('', x) for x in job_log()], jid='job_x', node='macmini-2x4jx1')
    ok(o['valid'] and not o['invalid_because'], 'the built job is VALID: ' + str(o['invalid_because']))
    ok(abs(o['T_ms_per_token'] - r3(1000.0 / 33.5)) < 1e-9 and o['totals']['disp_per_step'] == 1629.0 == sum(v[1] for v in STEP.values()), 'T and the dispatch total')
    ok(abs(o['totals']['E_ms'] - r3(E)) < 1e-6 and abs(o['kind_table']['MUL_MAT']['us_per_step'] - 8700.0) < 0.2, 'E and the per-kind us')
    ok(o['overhead']['kind_pct'] == r3(1000.0 / 28.5 / (1000.0 / 33.5) * 100.0 - 100.0) and o['delta_from_baseline_pct'] == r3(100.0 * (33.5 / 31.106 - 1.0)), 'the overhead and the baseline delta')
    ok(o['bounds']['tok_s_max'] is not None and o['kind_table']['u:SUB']['mixed_per_step'] == 1.0, 'the bounds and the mixed count')
    ok(abs(o['overhead']['class_E_ms'] - o['totals']['E_ms']) < 0.002 and o['class_table']['matmul']['cmd_per_step'] == 881.0
       and o['class_table']['other']['cmd_per_step'] == 586.0, 'the class table of the cls arm totals the kind table and carries its command counts')
    ok(not read_for([ablog.PREFIX.sub('', x) for x in job_log(cut_kind=True)], jid='job_x', node='macmini-2x4jx1')['valid'], 'no kind records is invalid')
    ok('jy rerun job_x' in state(read_for([ablog.PREFIX.sub('', x) for x in job_log(rc=1)], jid='job_x', node='macmini-2x4jx1')), 'a non-zero rc is invalid and names the re-run')
    ok(not read_for([ablog.PREFIX.sub('', x) for x in job_log(other_ids=True)], jid='job_x', node='macmini-2x4jx1')['valid'], 'other tokens are invalid')
    q = read_for([], jid=None, node=None)
    ok(not q['valid'] and q['T_ms_per_token'] is None and q['bounds'] is None and q['kind_table'] is None, 'an empty input reads without raising')
    ok('never a measurement' in state(read_for(job_log(), jid=None, node='local smoke', explicit=True)), 'an explicit log is never a measurement')
    print('fk_step_budget selftest: %d checks OK' % n)


def main():
    if '--selftest' in sys.argv:
        return selftest()
    if '--log' in sys.argv:
        p = sys.argv[sys.argv.index('--log') + 1]
        render(read_for(ablog.lines(p), jid=None, node=os.path.basename(p), explicit=True))
        return 0
    assert not [a for a in sys.argv[1:] if a != '--write'], __doc__
    o, j = read()
    if o is None:
        print('fused-kernel climb round 1: no job in fleet-jobs-all.json')
        return 1
    render(o)
    if '--write' in sys.argv:
        print('written: record/results/%s' % write(o, j))
    return 0


if __name__ == '__main__':
    sys.exit(main())
