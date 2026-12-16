#!/usr/bin/python3
"""m6bns_unfused.py <job id> [--write] [--log <path>] --selftest

Round 48 (M6B-NS c16): the reader of the unfused-dispatch STRUCTURE profile of the standing state at depth 0 on an M6 node.
No patch: the kept arm of the standing bundle runs with SKIPPY_PIPELAT=1 SKIPPY_OPUNFUSED=1, and dspark-unfused.patch counts every
node encoded as a SINGLE op (neither a fused group nor a no-op) by op and by its four extents, cumulatively per server process,
printing one OPUNFUSED line per graph compute (after the OPUNFUSEDCTX line of that compute). The standing harness copies no
OPUNFUSED record into the job log: the round's bundle adds that dump (a tail of the lines starting OPUNFUSED, between RECORDS_BEGIN and
RECORDS_END) to run_ab_sync.sh and nothing else. A PROFILE round: no arm is kept or reverted; the standing number does not move.

Reading (the rules are registered in Part A of record/FLEET.md before the spec):
  a segment = one dump block the harness copied into the job log (RECORDS_BEGIN <run> OPUNFUSED up to RECORDS_END), tagged by the run name;
  a steady decode step = two consecutive dumps of one segment whose compute indices differ by one and whose node counts are equal;
  the decode node count = the node count with the most such steps;
  the per-step table = the difference of the two cumulative dumps (op, extents, count per step);
  V1: the arm's env carries both switches as whole whitespace-delimited items in at least 2 env lines (one per run), and the log holds
      OPUNFUSEDCTX and OPUNFUSED lines; a dump line that is cut or malformed makes no step pair and is counted (at most the larger of 2 and 2 pct of the dump lines);
  V2: the table is stable - the most common per-step table occurs at least 3 times in at least 2 segments;
  V3: its total lies between 1000 and the step dispatch count the kept arm's KNOBPROOF lines print (single ops + fused groups).
The time estimate per kind joins the round-40 op-level table (record/results/m6bns-c3-m6b-1438f6545bed.json: instrumented, so an
overstatement) on op and extents; kinds without a round-40 row are listed without a time.
Writes record/results/m6bns-c16-m6b-<bundle>.json once (never overwrites). Nothing here is a speed decision.
"""
import collections
import hashlib
import json
import os
import re
import sys
import tempfile


def selftest():
    """The synthetic-log check; returns a list of problems (empty = pass)."""
    return _selftest_problems()

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
KIND = 'm6bns-unfused'
ROUND = 48
BID = '58f0be0e2673'
R40 = ROOT + '/record/results/m6bns-c3-m6b-1438f6545bed.json'
OUT = ROOT + '/record/results/m6bns-c16-m6b-%s.json' % BID
SWITCHES = ('SKIPPY_PIPELAT=1', 'SKIPPY_OPUNFUSED=1')
MIN_ENV_LINES, MIN_STEPS, MIN_SEGS, MIN_TOTAL = 2, 3, 2, 1000

CTX = re.compile(r'OPUNFUSEDCTX ctx=(\d+) compute=(\d+) nodes=(-?\d+)')
DUMP = re.compile(r'OPUNFUSED \| (.*)$')
SHAPE = re.compile(r'\[(-?\d+)x(-?\d+)x(-?\d+)x(-?\d+)\]=(\d+)')
STEP = re.compile(r'step_nodes=(\d+) step_dispatches=(\d+) step_elided=(\d+)')
TAG = re.compile(r'KNOBPROOF tag=(\S+)')
BEGIN = re.compile(r'RECORDS_BEGIN (\S+) OPUNFUSED\s*$')          # the harness dump block of one server log (recovery-src/bundles/<id>/run_ab_sync.sh)
ENDM = re.compile(r'RECORDS_END (\S+) OPUNFUSED\s*$')


def env_has(env, token):
    """A switch is a whole whitespace-delimited item of the env list (the harness prints 'env' once for the whole list)."""
    return re.search(r'(?:^|\s)' + re.escape(token) + r'(?=[\s)])', env) is not None   # the harness closes its env list with ')'


def parse_dump(items):
    """'MUL_MAT=940 [2304x1x1x1]=48 [4096x1x1x1]=24' -> {('MUL_MAT', (2304, 1, 1, 1)): 48, ...}; asserts the op totals agree."""
    table = {}
    for item in items:
        item = item.strip()
        if not item:
            continue
        op, _, rest = item.partition(' ')
        name, _, total = op.partition('=')
        shapes = {(int(a), int(b), int(c), int(d)): int(n) for a, b, c, d, n in SHAPE.findall(rest)}
        assert name and total.isdigit() and shapes and rest.strip().startswith('['), ('dump item', item[:80])
        assert sum(shapes.values()) == int(total), ('op total differs from its shapes', name, total, shapes)
        for sh, n in shapes.items():
            key = (name, sh)
            assert key not in table, ('a shape listed twice', key)
            table[key] = n
    return table


def read_log(path):
    """The dump blocks the harness copied (RECORDS_BEGIN <run> OPUNFUSED ... RECORDS_END): one segment per block, tagged by the run name."""
    segments, cur, env_lines = [], None, 0
    with open(path, errors='replace') as fh:
        for line in fh:
            m = BEGIN.search(line)
            if m:
                cur = {'ctx': None, 'tag': m.group(1), 'dumps': [], 'step': None}
                segments.append(cur)
                continue
            if ENDM.search(line):
                cur = None
                continue
            if cur is None:
                if ' env ' in line and all(env_has(line, t) for t in SWITCHES):
                    env_lines += 1
                continue
            m = CTX.search(line)
            if m:
                ctx, compute, nodes = int(m.group(1)), int(m.group(2)), int(m.group(3))
                cur['ctx'] = ctx
                cur['dumps'].append({'compute': compute, 'nodes': nodes, 'table': None})
                continue
            m = DUMP.search(line)
            if m and cur['dumps'] and cur['dumps'][-1]['table'] is None:
                body = m.group(1).rstrip()
                if body.endswith('"'):
                    body = body[:-1].rstrip()
                try:
                    cur['dumps'][-1]['table'] = parse_dump(body.split(' | '))
                except AssertionError as e:   # a cut or malformed line: it makes no step (reported)
                    cur['dumps'][-1]['table'] = 'bad'
                    cur['dumps'][-1]['bad'] = str(e)[:120]
                continue
    return segments, env_lines


def steps_of(segments):
    """Every steady step: (segment index, node count, per-step table)."""
    out = []
    for si, seg in enumerate(segments):
        d = seg['dumps']
        for a, b in zip(d, d[1:]):
            if b['compute'] == a['compute'] + 1 and a['nodes'] == b['nodes'] and isinstance(a['table'], dict) and isinstance(b['table'], dict):
                diff = {}
                for key in set(a['table']) | set(b['table']):
                    n = b['table'].get(key, 0) - a['table'].get(key, 0)
                    assert n >= 0, ('a cumulative count went backwards', si, key)
                    if n:
                        diff[key] = n
                out.append((si, a['nodes'], tuple(sorted(diff.items()))))
    return out


def r40_index():
    idx = collections.defaultdict(list)
    for row in json.load(open(R40))['kinds']:
        idx[(row['op'], tuple(int(x) for x in row['ne'].split(',')))].append(row)
    return idx


def read(path):
    segments, env_lines = read_log(path)
    steps = steps_of(segments)
    v1 = {'env_lines': env_lines, 'segments_with_dumps': sum(1 for s in segments if s['dumps']),
          'dump_lines': sum(len(s['dumps']) for s in segments),
          'bad_dump_lines': sum(1 for s in segments for d in s['dumps'] if d['table'] == 'bad')}
    v1['ok'] = env_lines >= MIN_ENV_LINES and v1['dump_lines'] > 0 and v1['bad_dump_lines'] <= max(2, v1['dump_lines'] // 50)   # a few cut lines spoil no step pair
    by_nodes = collections.Counter(n for _, n, _ in steps)
    decode_nodes = by_nodes.most_common(1)[0][0] if by_nodes else None
    tables = collections.Counter(t for _, n, t in steps if n == decode_nodes)
    modal, modal_n = (tables.most_common(1)[0] if tables else ((), 0))
    segs = sorted({si for si, n, t in steps if n == decode_nodes and t == modal})
    v2 = {'steps': len(steps), 'decode_nodes': decode_nodes, 'steps_at_decode_nodes': sum(by_nodes[n] for n in [decode_nodes] if decode_nodes),
          'distinct_tables': len(tables), 'modal_count': modal_n, 'modal_segments': segs}
    v2['ok'] = modal_n >= MIN_STEPS and len(segs) >= MIN_SEGS
    kept = sorted({(int(m.group(1)), int(m.group(2)), int(m.group(3))) for m in STEP.finditer(open(path, errors='replace').read())})
    total = sum(n for _, n in modal)
    v3 = {'single_ops_per_step': total, 'kept_step_nodes_dispatches_elided': kept}
    v3['ok'] = MIN_TOTAL <= total and bool(kept) and all(total <= d for _, d, _ in kept)
    idx = r40_index()
    table = []
    for (op, sh), n in modal:
        rows = idx.get((op, sh), [])
        w = sum(r['n_per_compute'] for r in rows)
        mean = (sum(r['n_per_compute'] * r['mean_us'] for r in rows) / w) if w else None
        table.append({'op': op, 'ne': list(sh), 'count_per_step': n,
                      'r40_n_per_compute': (w if rows else None), 'r40_mean_us': mean,
                      'est_us_per_step': (n * mean if mean else None),
                      'r40_names': sorted({r['name'] for r in rows})[:6], 'small': bool(rows) and all(r.get('small') for r in rows)})
    table.sort(key=lambda r: (-(r['est_us_per_step'] or -1), -r['count_per_step']))
    est = sum(r['est_us_per_step'] for r in table if r['est_us_per_step'] is not None)
    unmatched = sum(r['count_per_step'] for r in table if r['est_us_per_step'] is None)
    return {
        'kind': KIND, 'round': ROUND, 'bundle': BID, 'valid': bool(v1['ok'] and v2['ok'] and v3['ok']),
        'v1': v1, 'v2': v2, 'v3': v3,
        'table': table,
        'totals': {'single_ops_per_step': total, 'est_ms_per_step_matched': round(est / 1000.0, 3),
                   'single_ops_without_r40_row': unmatched, 'kinds': len(table)},
        'decision': 'RECORDED ONLY - a structure profile: no arm is kept or reverted; the standing number does not move',
    }


def show(res, log):
    print('log', os.path.basename(log))
    for k in ('v1', 'v2', 'v3'):
        print(k, json.dumps(res[k], sort_keys=True))
    print('totals', json.dumps(res['totals'], sort_keys=True))
    print('%-12s %-22s %6s %7s %9s %9s  %s' % ('op', 'ne', 'n_step', 'r40_n', 'r40_mean', 'est_us', 'r40 names'))
    for r in res['table'][:45]:
        print('%-12s %-22s %6d  %7s  %9s  %9s  %s' % (
            r['op'], 'x'.join(str(x) for x in r['ne']), r['count_per_step'],
            ('%g' % r['r40_n_per_compute']) if r['r40_n_per_compute'] is not None else '-',
            ('%.2f' % r['r40_mean_us']) if r['r40_mean_us'] is not None else '-',
            ('%.0f' % r['est_us_per_step']) if r['est_us_per_step'] is not None else '-', ','.join(r['r40_names'])[:40]))
    print('VALID' if res['valid'] else 'INVALID', '-', res['decision'])


def _selftest_problems():
    def dump(t):
        by_op = collections.defaultdict(dict)
        for (op, sh), n in t.items():
            by_op[op][sh] = n
        return ' | '.join('%s=%d %s' % (op, sum(d.values()), ' '.join('[%s]=%d' % ('x'.join(str(x) for x in sh), n) for sh, n in sorted(d.items())))
                          for op, d in sorted(by_op.items()))
    def mk(seg, base, reps):
        name = 'server-sweep-x-unf-d0' + ('' if seg == 1 else '-r2')
        out = ['[out] KNOBPROOF tag=sweep-d0-r%d C6PROOF compute=23 nodes=11473 streak=15 | step_nodes=11473 step_dispatches=3579 step_elided=2760 step_c6_groups=336 step_c6_elided=608 step_chunks=45' % seg,
               '[out] [08:00:59] bench sweep-x-unf-d0%s (bin-new depth 0 env GGML_METAL_C6_DISPATCH=1 %s %s) load: 0.86 0.93 1.17' % (('' if seg == 1 else '-r2'), SWITCHES[0], SWITCHES[1]),
               '[out] RECORDS %s OPUNFUSED count=400' % name, '[out] RECORDS_BEGIN %s OPUNFUSED ' % name]
        cum = collections.Counter()
        out.append('[out] OPUNFUSEDCTX ctx=%d compute=1 nodes=300000' % seg); out.append('[out] OPUNFUSED | ' + dump({('ADD', (4096, 1, 1, 1)): 5}))
        cum.update({('ADD', (4096, 1, 1, 1)): 5})
        for i in range(reps):
            cum.update(base)
            out.append('[out] OPUNFUSEDCTX ctx=%d compute=%d nodes=11473' % (seg, 10 + i)); out.append('[out] OPUNFUSED | ' + dump({k: v for k, v in cum.items()}))
        out.append('[out] RECORDS_END %s OPUNFUSED ' % name)
        return out
    base = {('ADD', (4096, 1, 1, 1)): 96, ('SCALE', (4096, 1, 1, 1)): 190, ('MUL_MAT', (2304, 1, 1, 1)): 48, ('SUB', (1025, 24, 1, 1)): 48}
    base[('MUL_MAT', (2304, 1, 1, 1))] = 48
    for i in range(950):                                    # a tall synthetic table: above the 1000 floor
        base[('ADD', (64 + i, 1, 1, 1))] = 1
    lines = mk(1, base, 5) + mk(2, base, 4)
    fd, path = tempfile.mkstemp(suffix='.log'); os.close(fd)
    with open(path, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    res = read(path)
    problems = []
    if not res['valid']:
        problems.append('the synthetic log does not read VALID: %s' % json.dumps({k: res[k] for k in ('v1', 'v2', 'v3')}, sort_keys=True))
    if res['v3']['single_ops_per_step'] != sum(base.values()):
        problems.append('single ops %s != %s' % (res['v3']['single_ops_per_step'], sum(base.values())))
    if not (res['v2']['modal_count'] == 7 and res['v2']['modal_segments'] == [0, 1]):
        problems.append('stability %s' % json.dumps(res['v2'], sort_keys=True))
    cut = [l for l in lines if 'OPUNFUSED |' in l][:1]
    fd2, path2 = tempfile.mkstemp(suffix='.log'); os.close(fd2)
    with open(path2, 'w') as fh:
        fh.write('\n'.join([l[:len(l) // 2] if ('OPUNFUSED |' in l and l is cut[0]) else l for l in lines]) + '\n')
    r2 = read(path2)
    if not (r2['v1']['bad_dump_lines'] == 1 and r2['valid']):
        problems.append('a cut dump line must be reported and must not break the reading: %s' % json.dumps(r2['v1'], sort_keys=True))
    os.remove(path2)
    os.remove(path)
    print('SELFTEST', 'OK' if not problems else 'FAILED', json.dumps(res['totals'], sort_keys=True))
    return problems


def main():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    args = [a for a in sys.argv[1:]]
    if args == ['--selftest']:
        return 1 if selftest() else 0
    write = '--write' in args
    args = [a for a in args if a != '--write']
    log = None
    if '--log' in args:
        i = args.index('--log'); log = args[i + 1]; del args[i:i + 2]
    assert len(args) == 1 and re.fullmatch(r'job_[0-9a-z]{15,16}', args[0])   # 2026-12-16T15:18Z: lab ids have 15 or 16 characters after job_ (job_k7v24rkwh3x7hnq has 15); an argument-pattern fix BEFORE the first read of any job - nothing of V1-V3 touched, __doc__
    job = args[0]
    log = log or ROOT + '/job-logs/%s.log' % job
    res = read(log)
    res['job'] = job
    res['log_sha256_16'] = hashlib.sha256(open(log, 'rb').read()).hexdigest()[:16]
    show(res, log)
    if write:
        assert res['valid'], 'an INVALID reading writes no result file (the ONE jy rerun is the registered answer)'
        assert not os.path.exists(OUT), 'the result file exists: a result file once'
        with open(OUT, 'w') as fh:
            json.dump(res, fh, indent=1, sort_keys=True)
        print('written', OUT)
    return 0


if __name__ == '__main__':
    sys.exit(main())
