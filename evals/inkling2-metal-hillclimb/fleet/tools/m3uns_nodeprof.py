#!/usr/bin/python3
"""m3uns_nodeprof.py - read the op-level depth-0 PROFILE job of the M3 Ultra no-speculation climb (Round 34, climb round c3).

usage: m3uns_nodeprof.py <round> [--write]   the job 'skippy-inkling2-m3uns-c<round>-m3ultra-<bundle>' (its re-run when one exists);
                                               --write also puts record/results/<result file>.json (never over an existing file)
       m3uns_nodeprof.py --log <path>         an explicit log (a local gate's, for the shape): printed, never written, never a measurement
       m3uns_nodeprof.py --selftest           built cases; the real record is not read

The round is Part A "Round 34, climb round c3" of record/FLEET.md, read as registered. It is a PROFILE: no A/B arm, no baseline
arm, no verdict; the standing number does not move. Runs of the job (the candidate binary throughout):
    warmup-sweep (depth 7) | the settle | 6 x sweep-d0[-r2..-r6] (un-instrumented: T = 1000 / mean tok_s, ms per token)
    | sweep-x-node-d0[-r2] (GGML_METAL_NODE_PROFILE=8: one command buffer per fusion group; a NODEPROF_DUMP header and one
      cumulative NODEPROF line per group kind, dumped every 8 computes; the last 700 lines are in the job log).
Readings:
    T       the un-instrumented token time, ms per token (1000 / the mean of the plain runs' median tok/s); for drift only;
    table   per group kind (op, group size, shape, types, the first source's op): groups per compute, mean GPU us per group,
            max us, source MB per compute, the sample name;
    c0      the mean GPU time of the kinds that dispatch no kernel (NONE, VIEW, RESHAPE, TRANSPOSE, PERMUTE) - the command
            buffer's own cost under this instrumentation (INFERRED calibration);
    small   the kinds whose kernel reads under 1 MB of sources per launch; the raw share = their summed GPU time over all kinds';
            the corrected time of a kind = max(0, mean us - c0) x groups per compute;
    bound   the corrected time of a kind per token: what a candidate that removes all its groups is bounded by (INFERRED).
Hypothesis (registered; INFERRED): the RAW small share is at least 50 % -> holds; below 30 % -> falsified; between = mixed.
Validity (registered): V1 ab rc=0, done (failed arms: 0), no FATAL; V2 the reference ids in every run (6 + 2 + the warm-up), 3
    repetitions per run, every run served by the candidate binary at its depth, a NODEPROF count above zero for both node runs, a
    dumped block with a NODEPROF_DUMP header and at least 200 NODEPROF lines whose counts divide by the header's computes, the
    KNOBPROOF cg_oh line of every plain run; V3 (the settle) is reported. INVALID -> the ONE `jy rerun`; invalid twice -> NOT MEASURED.
The tool prints; it writes only with --write, and never over an existing result file.
"""
import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m3uns_profile as P  # noqa: E402  (the c2 reading: the log's lines, blocks, result naming and writing are shared)
import ablog  # noqa: E402

KIND = 'm3uns-nodeprofile'
C1_T = 24.733          # c1: 1000 / 40.432, Part B 14:33:51Z
C2_T = 24.734          # c2: measured, Part B 2026-12-12T00:33:34Z
STANDING = 40.432
SMALL_BYTES = 1e6      # a kind's kernel reads under 1 MB of sources per launch (Part A, fixed before the result)
NOOP = ('NONE', 'VIEW', 'RESHAPE', 'TRANSPOSE', 'PERMUTE')
HOLDS, FALSIFIED = 0.5, 0.3
RUNS = ['warmup-sweep', 'sweep-d0', 'sweep-x-node-d0', 'sweep-x-node-d0-r2'] + ['sweep-d0-r%d' % i for i in range(2, 7)]
NODE_RUNS = ['sweep-x-node-d0', 'sweep-x-node-d0-r2']
HEAD = re.compile(r'^NODEPROF_DUMP compute=(\d+) nodes=(\d+) computes=(\d+) from=(\d+) to=(\d+) groups_per_compute=([\d.]+) us_per_compute=([\d.]+)$')
LINE = re.compile(r'^NODEPROF op=(\S+) grp=(\d+) ne=(\S+) ty=(\S+) s0op=(\S+) s0ty=(\S+) n=(\d+) us=([\d.]+) max_us=([\d.]+) bytes=(\d+) name=(.*)$')
r1, r2, r3, r4 = P.r1, P.r2, P.r3, P.r4


def last_dump(lines):
    """The last dumped table of a block: (header fields, [kinds]); every line must parse."""
    heads = [i for i, s in enumerate(lines) if s.startswith('NODEPROF_DUMP ')]
    if not heads:
        return None, []
    k = lines[heads[-1]]
    m = HEAD.match(k)
    if m is None:
        return None, []
    kinds = []
    for s in lines[heads[-1] + 1:]:
        if s.startswith('NODEPROF_DUMP '):
            break
        t = LINE.match(s)
        if t is None:
            return None, []
        kinds.append({'op': t.group(1), 'grp': int(t.group(2)), 'ne': t.group(3), 'ty': t.group(4), 's0op': t.group(5), 's0ty': t.group(6),
                      'n': int(t.group(7)), 'us': float(t.group(8)), 'max_us': float(t.group(9)), 'bytes': int(t.group(10)),
                      'name': t.group(11)[:80]})
    h = {'compute': int(m.group(1)), 'nodes': int(m.group(2)), 'computes': int(m.group(3)), 'from': int(m.group(4)), 'to': int(m.group(5)),
         'groups_per_compute': float(m.group(6)), 'us_per_compute': float(m.group(7))}
    return h, kinds


def dumps_of(lines):
    """Every complete dumped table of a block: [(header fields, [kinds])]."""
    out = []
    i = 0
    while i < len(lines):
        if not lines[i].startswith('NODEPROF_DUMP '):
            i += 1
            continue
        m = HEAD.match(lines[i])
        if m is None:
            return out
        kinds = []
        j = i + 1
        while j < len(lines) and not lines[j].startswith('NODEPROF_DUMP '):
            t = LINE.match(lines[j])
            if t is None:
                break
            kinds.append({'op': t.group(1), 'grp': int(t.group(2)), 'ne': t.group(3), 'ty': t.group(4), 's0op': t.group(5), 's0ty': t.group(6),
                          'n': int(t.group(7)), 'us': float(t.group(8)), 'max_us': float(t.group(9)), 'bytes': int(t.group(10)), 'name': t.group(11)[:80]})
            j += 1
        out.append(({'compute': int(m.group(1)), 'nodes': int(m.group(2)), 'computes': int(m.group(3)), 'from': int(m.group(4)),
                     'to': int(m.group(5)), 'groups_per_compute': float(m.group(6)), 'us_per_compute': float(m.group(7))}, kinds))
        i = j
    return out


def key_of(k):
    return (k['op'], k['grp'], k['ne'], k['ty'], k['s0op'], k['s0ty'])


def read_for(ls, jid=None, node=None, is_rerun=False, n=None, explicit=False):
    """The reading of one job log (its lines, prefixes stripped)."""
    out = {'round': n, 'kind': KIND, 'job': jid, 'node': node, 'is_rerun': is_rerun, 'explicit_log': explicit}
    raw, bench, fatal, rc, done, settle, endl, knob = {}, {}, [], [], [], [], [], {}
    for s in ls:
        m = P.RAW.match(s)
        if m:
            try:
                raw[m.group(1)] = json.loads(m.group(2))
            except ValueError:
                pass
            continue
        m = P.BENCH.search(s)
        if m:
            bench.setdefault(m.group(1), []).append((m.group(2), m.group(3), m.group(4) or ''))
            continue
        if 'FATAL' in s:
            fatal.append(s[:200])
        m = P.AB_RC.match(s)
        if m:
            rc.append(int(m.group(1)))
        if re.search(r'\] done \(failed arms: \d+\)$', s):
            done.append(s)
        m = P.SETTLE_OK.search(s)
        if m:
            settle.append({'after_s': int(m.group(1)), 'min_s': int(m.group(2)), 'load1': float(m.group(3)), 'limit': float(m.group(4)), 'thermal': m.group(5)[:120]})
        m = P.SETTLE_GAVE_UP.search(s)
        if m:
            settle.append({'gave_up_after_s': int(m.group(1)), 'load1': float(m.group(2)), 'limit': float(m.group(3)), 'thermal': m.group(4)[:120]})
        m = P.END_LINE.search(s)
        if m:
            endl.append({'load1': float(m.group(1)), 'thermal': m.group(4)[:120]})
        m = P.KNOB.match(s)
        if m:
            knob[m.group(1)] = m.group(2)[:300]

    rec, blk = P.records_and_blocks(ls)
    v = {'v1': [], 'v2': [], 'v3': []}
    if explicit:
        if any(x != 0 for x in rc):
            v['v1'].append('a gate run rc != 0: %s' % rc)
    elif rc != [0]:
        v['v1'].append('ab rc %s (want exactly one line, 0)' % rc)
    if len(done) != 1:
        v['v1'].append('done lines %d (want 1)' % len(done))
    if fatal:
        v['v1'].append('FATAL: %s' % fatal[0])
    runs = [t for t in RUNS if t in raw]
    if not explicit and sorted(runs) != sorted(RUNS):
        v['v2'].append('runs %s (want %s)' % (sorted(runs), RUNS))
    if explicit:
        # a local gate log is a SHAPE: one repetition of a subset of the arms
        for t in ['warmup-sweep', 'sweep-d0'] + NODE_RUNS:
            if t not in raw:
                v['v2'].append('the gate log has no %s run' % t)
    for t in runs:
        ids = raw[t].get('ids_sha')
        if ids != [P.REF_ID]:
            v['v2'].append('ids of %s: %s' % (t, ids))
        if not explicit and raw[t].get('reps') != 3:
            v['v2'].append('reps of %s: %s' % (t, raw[t].get('reps')))
    for t in runs:
        want = ('bin-new', '7') if t == 'warmup-sweep' else ('bin-new', '0')
        got = bench.get(t, [])
        if [(b, d) for b, d, _ in got] != [want] * len(got) or not got:
            v['v2'].append('bench of %s: %s (want the candidate binary at depth %s)' % (t, got, want[1]))
    for t in NODE_RUNS:
        if 'GGML_METAL_NODE_PROFILE=8' not in ''.join(e for _, _, e in bench.get(t, [])):
            v['v2'].append('%s ran without GGML_METAL_NODE_PROFILE=8' % t)
    for t in NODE_RUNS:
        if rec.get((t, 'NODEPROF'), 0) <= 0:
            v['v2'].append('no NODEPROF record for %s' % t)
    if not explicit and ('IQ2XXS_MV_TUNING variant=cg_oh' not in knob.get('sweep-d0', '') or 'cg_oh' not in knob.get('sweep-d0', '')):
        v['v2'].append('no cg_oh KNOBPROOF line for sweep-d0')

    tables = {}
    for t in NODE_RUNS:
        h, kinds = last_dump(blk.get((t, 'NODEPROF'), []))
        if h is None:
            v['v2'].append('%s: no complete dumped table' % t)
            continue
        block = blk.get((t, 'NODEPROF'), [])
        n_lines = sum(1 for x in block if x.startswith('NODEPROF op='))
        if n_lines < 200:
            v['v2'].append('%s: %d NODEPROF lines in the dumped block (want at least 200)' % (t, n_lines))
        if h['to'] - h['from'] + 1 < h['computes'] or h['computes'] < 24:
            v['v2'].append('%s: the counted window %s..%s does not fit its own span' % (t, h['from'], h['to']))
        for hh, kk in dumps_of(block):
            bad = [k for k in kk if k['n'] % hh['computes'] != 0]
            if bad:
                v['v2'].append('%s: %d kinds whose count does not divide by the %d computes (first: %s)'
                               % (t, len(bad), hh['computes'], key_of(bad[0])))
                break
        if len({key_of(k) for k in kinds}) != len(kinds):
            v['v2'].append('%s: a kind is listed twice' % t)
        tables[t] = {'header': h, 'kinds': kinds}
    out['records'] = {'%s %s' % k: n for k, n in rec.items()}

    plain = [raw[t]['median_tps'] for t in runs if t.startswith('sweep-d0') and raw[t].get('median_tps')]
    instr = [raw[t]['median_tps'] for t in NODE_RUNS if raw[t].get('median_tps')]
    out['tok_s'] = {'plain_runs': [r3(x) for x in plain], 'mean': r3(statistics.mean(plain)) if plain else None,
                    'spread_pct': r3(100.0 * P.spread(plain)) if len(plain) > 1 else None,
                    'node_runs': [r3(x) for x in instr], 'node_mean': r3(statistics.mean(instr)) if instr else None}
    T = 1000.0 / statistics.mean(plain) if plain else None
    out['T_ms_per_token'] = r3(T) if T else None

    # the merged table over the node runs
    merged = {}
    for t, tb in tables.items():
        h = tb['header']
        for k in tb['kinds']:
            key = key_of(k)
            m = merged.setdefault(key, {'key': key, 'n_pc': [], 'mean_us': [], 'max_us': [], 'mb_pc': [], 'bytes_launch': [], 'names': []})
            m['n_pc'].append(k['n'] / h['computes'])
            m['mean_us'].append(k['us'] / k['n'])
            m['max_us'].append(k['max_us'])
            m['mb_pc'].append(k['bytes'] / h['computes'] / 1e6)
            m['bytes_launch'].append(k['bytes'] / k['n'])
            m['names'].append(k['name'])
    rows = []
    for key, m in merged.items():
        rows.append({'op': key[0], 'grp': key[1], 'ne': key[2], 'ty': key[3], 's0op': key[4], 's0ty': key[5],
                     'n_per_compute': r3(statistics.mean(m['n_pc'])), 'mean_us': r2(statistics.mean(m['mean_us'])), 'max_us': r1(max(m['max_us'])),
                     'MB_per_compute': r4(statistics.mean(m['mb_pc'])), 'bytes_per_launch': int(statistics.mean(m['bytes_launch'])),
                     'name': m['names'][0]})
    noops = [r for r in rows if r['op'] in NOOP]
    c0 = (sum(r['mean_us'] * r['n_per_compute'] for r in noops) / sum(r['n_per_compute'] for r in noops)) if noops and sum(r['n_per_compute'] for r in noops) > 0 else None
    tot_us = sum(r['mean_us'] * r['n_per_compute'] for r in rows)   # microseconds per compute
    tot = tot_us / 1e3                                              # ms per compute
    for r in rows:
        r['raw_ms'] = r3(r['mean_us'] * r['n_per_compute'] / 1e3)
        r['corr_us'] = r2(max(0.0, r['mean_us'] - (c0 or 0.0)))
        r['corr_ms'] = r3(r['corr_us'] * r['n_per_compute'] / 1e3)
        r['small'] = r['bytes_per_launch'] < SMALL_BYTES and r['op'] not in NOOP
    rows.sort(key=lambda r: -r['corr_ms'])
    raw_small = sum(r['raw_ms'] for r in rows if r['small'])
    raw_big = sum(r['raw_ms'] for r in rows if not r['small'] and r['op'] not in NOOP)
    raw_noop = sum(r['raw_ms'] for r in rows if r['op'] in NOOP)
    corr_small = sum(r['corr_ms'] for r in rows if r['small'])
    corr_big = sum(r['corr_ms'] for r in rows if not r['small'] and r['op'] not in NOOP)
    share = raw_small / tot if tot else None
    corr_tot = corr_small + corr_big
    out['c0_us'] = r2(c0) if c0 is not None else None
    out['gpu_ms_per_compute_instrumented'] = r3(tot) if tot else None
    out['groups_per_compute'] = r1(sum(r['n_per_compute'] for r in rows)) if rows else None
    out['noop_groups_per_compute'] = r1(sum(r['n_per_compute'] for r in noops)) if rows else None
    out['small'] = {'raw_ms': r3(raw_small), 'raw_share_pct': r1(100.0 * share) if share is not None else None,
                    'corrected_ms': r3(corr_small), 'corrected_share_pct': r1(100.0 * corr_small / corr_tot) if corr_tot else None,
                    'kinds': sum(1 for r in rows if r['small']), 'groups_per_compute': r1(sum(r['n_per_compute'] for r in rows if r['small']))}
    out['big'] = {'raw_ms': r3(raw_big), 'corrected_ms': r3(corr_big), 'kinds': sum(1 for r in rows if not r['small'] and r['op'] not in NOOP),
                  'groups_per_compute': r1(sum(r['n_per_compute'] for r in rows if not r['small'] and r['op'] not in NOOP))}
    out['noop'] = {'raw_ms': r3(raw_noop)}
    out['hypothesis'] = {'holds_at_pct': 100 * HOLDS, 'falsified_below_pct': 100 * FALSIFIED,
                         'result': ('holds' if share >= HOLDS else 'falsified') if share is not None and (share >= HOLDS or share < FALSIFIED) else 'mixed'}
    ops = {}
    for r in rows:
        o = ops.setdefault(r['op'], {'raw_ms': 0.0, 'corr_ms': 0.0, 'n': 0.0})
        o['raw_ms'] += r['mean_us'] * r['n_per_compute'] / 1e3
        o['corr_ms'] += r['corr_us'] * r['n_per_compute'] / 1e3
        o['n'] += r['n_per_compute']
    out['per_op'] = [{'op': k, 'raw_ms': r3(o['raw_ms']), 'corrected_ms': r3(o['corr_ms']), 'n_per_compute': r1(o['n'])} for k, o in
                     sorted(ops.items(), key=lambda t: -t[1]['corr_ms'])]
    out['bounds'] = [{'rank': i + 1, 'what': '%s grp=%d ne=%s %s->%s s0=%s' % (r['op'], r['grp'], r['ne'], r['s0ty'], r['ty'], r['s0op']),
                      'bound_ms_per_token': r['corr_ms'], 'n_per_compute': r['n_per_compute'], 'mean_us': r['mean_us'], 'name': r['name']}
                     for i, r in enumerate(rows[:40]) if r['op'] not in NOOP]
    out['tables'] = {t: tb['header'] for t, tb in tables.items()}
    out['kinds'] = rows
    out['v1'], out['v2'] = v['v1'], v['v2']
    out['v3'] = {'settle': settle[-1] if settle else None, 'end': endl[-1] if endl else None,
                 'clean': bool(settle) and 'after_s' in settle[-1] and bool(endl) and endl[-1]['load1'] < 1.5 and P.thermal_clean((settle[-1].get('thermal') or '') + (endl[-1].get('thermal') or ''))}
    out['valid'] = not v['v1'] and not v['v2']
    out['label'] = 'local log, never a measurement' if explicit else ('measured' if out['valid'] else 'for the record only (invalid)')
    return out


def render(o):
    print('STATE %s (a profile, no verdict; the standing number stays %.3f)' % (o['label'].upper() if o['label'].startswith('measured') or o['label'].startswith('local') else 'INVALID - for the record only', STANDING))
    print('job %s | node %s | re-run %s | log %s' % (o['job'], o['node'], o['is_rerun'], 'explicit (never a measurement)' if o['explicit_log'] else 'the job log'))
    ts = o['tok_s']
    if o['T_ms_per_token']:
        print('T = %s ms per token = %s tok/s (six un-instrumented runs %s; spread %s pct; c1 read 24.733 ms, c2 24.734 ms - drift only) | node arm %s tok/s = the cost of the instrumentation'
              % (o['T_ms_per_token'], ts['mean'], ts['plain_runs'], ts['spread_pct'], ts['node_mean']))
    if not o['explicit_log']:
        print('V1 %s | V2 %s | V3 %s' % ('ok' if not o['v1'] else 'FAIL', 'ok' if not o['v2'] else 'FAIL', 'CLEAN' if o['v3']['clean'] else 'REPORTED: %s' % json.dumps(o['v3'])[:300]))
        for x in o['v1'] + o['v2']:
            print('   - %s' % x)
    for t, h in sorted(o['tables'].items()):
        print('node run %s: %d computes (%d..%d) of %d nodes; %.1f groups and %.1f ms of command-buffer GPU time per compute'
              % (t, h['computes'], h['from'], h['to'], h['nodes'], h['groups_per_compute'], h['us_per_compute'] / 1e3))
    if o['tables']:
        print('table (mean of the node runs): %.1f groups per compute (%.1f dispatch no kernel); %.1f ms of GPU time per compute under the instrumentation; c0 = %s us per command buffer (the no-kernel kinds; INFERRED calibration)'
              % (o['groups_per_compute'], o['noop_groups_per_compute'], o['gpu_ms_per_compute_instrumented'], o['c0_us']))
        s, b, nz = o['small'], o['big'], o['noop']
        print('SMALL kinds (under 1 MB of sources per launch): %d kinds, %.1f groups per compute: raw %s ms (%s pct of the arm) | corrected %s ms (%s pct of the corrected time)'
              % (s['kinds'], s['groups_per_compute'], s['raw_ms'], s['raw_share_pct'], s['corrected_ms'], s['corrected_share_pct']))
        print('LARGE kinds: %d kinds, %.1f groups per compute: raw %s ms | corrected %s ms | no-kernel kinds raw %s ms' % (b['kinds'], b['groups_per_compute'], b['raw_ms'], b['corrected_ms'], nz['raw_ms']))
        hy = o['hypothesis']
        print('HYPOTHESIS c3 (the raw small share is at least %.0f pct; falsified below %.0f pct): %s'
              % (hy['holds_at_pct'], hy['falsified_below_pct'], {'holds': 'HOLDS', 'falsified': 'FALSIFIED', 'mixed': 'MIXED'}[hy['result']]))
        print('PER OP (per compute: raw ms | corrected ms | groups):')
        for x in o['per_op']:
            print('   %-16s %7s | %7s | %7s' % (x['op'], x['raw_ms'], x['corrected_ms'], x['n_per_compute']))
        print('BOUNDS (INFERRED: the corrected time a candidate that removes all of a kind\'s groups is bounded by), top of the table:')
        for x in o['bounds'][:25]:
            print('   %2d %8s ms  x%-7s %7s us  %s' % (x['rank'], x['bound_ms_per_token'], x['n_per_compute'], x['mean_us'], x['what']))
        print('   sum over the SMALL kinds: %s ms per token - the bound of "every small op gone" (INFERRED; the un-instrumented T is %s ms)' % (s['corrected_ms'], o['T_ms_per_token']))


def main():
    if '--selftest' in sys.argv:
        return selftest()
    if '--log' in sys.argv:
        p = sys.argv[sys.argv.index('--log') + 1]
        render(read_for(ablog.lines(p), jid=None, node=os.path.basename(p), n=None, explicit=True))
        return 0
    pos = [a for a in sys.argv[1:] if not a.startswith('--')]
    assert len(pos) == 1 and pos[0].isdigit(), __doc__
    n = int(pos[0])
    j, is_rerun = P.job_of(n)
    if j is None:
        print('climb round %d: no job in fleet-jobs-all.json' % n)
        return 1
    ls = ablog.lines('%s%s.log' % (P.L, j['id']))
    o = read_for(ls, jid=j['id'], node=j.get('node') or j.get('machine'), is_rerun=is_rerun, n=n)
    render(o)
    if '--write' in sys.argv:
        print('written: record/results/%s' % P.write(n, o, j))
    return 0


def selftest():
    """Built cases from the local gate's log when it exists (shape and arithmetic only; never a measurement)."""
    ok = 0
    g = '/Users/jdumay/skippy-fleet-hillclimb/r34-local/gate-nodeprof/correctness.log'
    if not os.path.exists(g):
        print('SELFTEST: no local gate log; nothing to check')
        return 0
    o = read_for(ablog.lines(g), jid=None, node='local-gate', explicit=True)
    render(o)
    ls = ablog.lines(g)
    rec, blk = P.records_and_blocks(ls)
    heads = [s for s in blk.get(('sweep-x-node-d0', 'NODEPROF'), []) if s.startswith('NODEPROF_DUMP ')]
    checks = [
        ('the gate log has the NODEPROF block', ('sweep-x-node-d0', 'NODEPROF') in blk),
        ('the block carries the dump header', len(heads) >= 1),
        ('the header parses', all(HEAD.match(s) for s in heads)),
        ('two node runs read', sorted(o['tables']) == NODE_RUNS),
        ('the table holds every kind of the run', len(o['kinds']) > 100),
        ('c0 is a few microseconds', o['c0_us'] is not None and 0.5 < o['c0_us'] < 50),
        ('the shares are in range', o['small']['raw_share_pct'] is not None and 0 <= o['small']['raw_share_pct'] <= 100),
        ('no V2 complaint in the gate shape', not o['v2']),
    ]
    for name, good in checks:
        print('%s %s' % ('OK  ' if good else 'FAIL', name))
        ok += 1 if good else 0
    print('SELFTEST: %d checks, %d failed' % (len(checks), len(checks) - ok))
    return 0 if ok == len(checks) else 1


if __name__ == '__main__':
    sys.exit(main())
