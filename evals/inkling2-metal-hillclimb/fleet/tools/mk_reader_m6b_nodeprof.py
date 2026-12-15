#!/usr/bin/python3
"""mk_reader_m6b_nodeprof.py - derive tools/m6bns_nodeprof.py (the round-40 reader: the op-level depth-0 profile on the M6) from
tools/m3uns_nodeprof.py (the op-level reader of the earlier climb) by asserted replacements; never overwrites (O_EXCL).
Prints 'src -> dst | N lines, M asserted changes'. Written 2026-12-15T09:18Z (fleet-watch-60 run 2), before the round-40 job is read.
"""
import os
import sys

D = '/Users/jdumay/skippy-fleet-hillclimb/tools'
SRC = D + '/m3uns_nodeprof.py'
DST = D + '/m6bns_nodeprof.py'

MOE_BLOCK = '''    fam = [r for r in rows if r['op'] in MATMUL_FAMILY and r['op'] not in NOOP]
    moe = [r for r in rows if r['op'] == MOE_OP]
    fam_raw = sum(r['raw_ms'] for r in fam)
    moe_raw = sum(r['raw_ms'] for r in moe)
    fam_corr = sum(r['corr_ms'] for r in fam)
    moe_corr = sum(r['corr_ms'] for r in moe)
    moe_share = (moe_corr / fam_corr) if fam_corr else None
    out['matmul_family'] = {'ops': list(MATMUL_FAMILY), 'raw_ms': r3(fam_raw), 'corrected_ms': r3(fam_corr), 'kinds': len(fam),
                            'groups_per_compute': r1(sum(r['n_per_compute'] for r in fam)),
                            'share_of_T_pct': r1(100.0 * fam_raw / T) if (T and fam_raw) else None}
    out['moe'] = {'op': MOE_OP, 'raw_ms': r3(moe_raw), 'corrected_ms': r3(moe_corr), 'kinds': len(moe),
                  'groups_per_compute': r1(sum(r['n_per_compute'] for r in moe)),
                  'share_of_family_pct_corrected': r1(100.0 * moe_share) if moe_share is not None else None,
                  'share_of_family_pct_raw': r1(100.0 * moe_raw / fam_raw) if fam_raw else None,
                  'share_of_T_pct': r1(100.0 * moe_raw / T) if (T and moe_raw) else None,
                  'by_kind': sorted([{'what': '%s grp=%d ne=%s %s->%s s0=%s' % (r['op'], r['grp'], r['ne'], r['s0ty'], r['ty'], r['s0op']),
                                      'raw_ms': r['raw_ms'], 'corrected_ms': r['corr_ms'], 'n_per_compute': r['n_per_compute'],
                                      'mean_us': r['mean_us'], 'name': r['name']} for r in moe], key=lambda x: -x['raw_ms'])[:40]}
    out['hypothesis_moe'] = {'holds_at_pct': 100 * HOLDS, 'falsified_below_pct': r1(100 * FALSIFIED),
                             'share_pct_corrected': r1(100.0 * moe_share) if moe_share is not None else None,
                             'result': ('holds' if moe_share >= HOLDS else 'falsified') if moe_share is not None and (moe_share >= HOLDS or moe_share < FALSIFIED) else 'mixed'}
    ops = {}
'''

RENDER_BLOCK = '''        hm = o.get('hypothesis_moe') or {}
        mf, mz = o.get('matmul_family') or {}, o.get('moe') or {}
        print('HYPOTHESIS round 40 (the MUL_MAT_ID kinds - the MoE expert matmuls - take at least %.0f pct of the MUL_MAT family time; falsified below %.1f pct): %s'
              % (hm.get('holds_at_pct', 0), hm.get('falsified_below_pct', 0), {'holds': 'HOLDS', 'falsified': 'FALSIFIED', 'mixed': 'MIXED'}.get(hm.get('result'), 'n/a')))
        print('MATMUL FAMILY (%s): %s kinds, %s groups per compute: raw %s ms (%s pct of T) | corrected %s ms | the MoE op %s: %s kinds, raw %s ms (%s pct of the family raw; %s pct corrected), corrected %s ms'
              % (' + '.join(mf.get('ops', [])), mf.get('kinds'), mf.get('groups_per_compute'), mf.get('raw_ms'), mf.get('share_of_T_pct'), mf.get('corrected_ms'),
                 mz.get('op'), mz.get('kinds'), mz.get('raw_ms'), mz.get('share_of_family_pct_raw'), mz.get('share_of_family_pct_corrected'), mz.get('corrected_ms')))
        for x in (mz.get('by_kind') or [])[:12]:
            print('   MoE kind %8s ms raw | %8s ms corrected | x%-7s %7s us  %s' % (x['raw_ms'], x['corrected_ms'], x['n_per_compute'], x['mean_us'], x['what']))
        print('PER OP (per compute: raw ms | corrected ms | groups):')
'''

WRITE40 = """def write40(n, o, j):
    \"\"\"record/results/<the job's result name>.json, once, never over an existing file (the round-39 writer with the round-40 candidate text).\"\"\"
    assert not o['explicit_log'] and o['job'], 'only a job is written'
    name = P.reduce.result_name(j)
    path = P.R + name
    assert not os.path.exists(path), 'the result file exists: never overwrite (%s)' % name
    rawb = open('%s%s.log' % (P.L, j['id']), 'rb').read()
    o = dict(o)
    o.update({'job': j['id'], 'job_name': j['name'], 'machine': j.get('machine'), 'created_at': j.get('created_at'),
              'started_at': j.get('started_at'), 'ended_at': j.get('ended_at'), 'rerun_of': j.get('rerun_of'),
              'source_log': 'job-logs/%s.log' % j['id'], 'log_bytes': len(rawb), 'log_sha256': P.hashlib.sha256(rawb).hexdigest(),
              'result_file': name,
              'candidate': 'the standing set of the M6 climb (c1d8ffcd + the sixteen patches of a09550286976, GGML_METAL_C6_DISPATCH=1) + the node-profile instrumentation patch dspark-nodeprof.patch, bundle 1438f6545bed',
              'label': 'measured' if o['valid'] else 'for the record only (invalid)',
              'rebuilt': 'from the job log copied from the lab control plane; written %s' % P.time.strftime('%Y-%m-%dT%H:%M:%SZ', P.time.gmtime())})
    new = json.dumps(o, indent=1, sort_keys=True) + '\\n'
    with open(path, 'w') as f:
        f.write(new)
    assert open(path).read() == new, 'read-back'
    return name


def main():
    if '--selftest' in sys.argv:"""

REPS = [
    ('"""m3uns_nodeprof.py - read the op-level depth-0 PROFILE job of the M3 Ultra no-speculation climb (Round 34, climb round c3).',
     '"""m6bns_nodeprof.py - read the op-level depth-0 PROFILE job of the M6 no-speculation climb (M6B-NS; Round 40, climb round c3).'),
    ("the job 'skippy-inkling2-m3uns-c<round>-m3ultra-<bundle>'", "the job 'skippy-inkling2-m6bns-c<round>-m6b-<bundle>'"),
    ('usage: m3uns_nodeprof.py <round> [--write]', 'usage: m6bns_nodeprof.py <round> [--write]'),
    ('       m3uns_nodeprof.py --log <path>', '       m6bns_nodeprof.py --log <path>'),
    ('       m3uns_nodeprof.py --selftest', '       m6bns_nodeprof.py --selftest'),
    ('The round is Part A "Round 34, climb round c3" of record/FLEET.md, read as registered.',
     'The round is Part A "Round 40 - the M6 no-speculation climb (M6B-NS), round c3" of record/FLEET.md, read as registered; the job ran on an\nM6 node (the M6 b macmini-2x4jx1 or the M6 a macmini-gq7vhw).'),
    ('Hypothesis (registered; INFERRED): the RAW small share is at least 50 % -> holds; below 30 % -> falsified; between = mixed.',
     'Hypothesis (registered in Part A of round 40; INFERRED): the MUL_MAT_ID kinds (the MoE expert matmuls) take at least 50 % of the MUL_MAT\n    family time (MUL_MAT + MUL_MAT_ID: the matmul-class proxy of the op table) -> holds; below 33.3 % -> falsified; between = mixed.\n    The small share (the earlier climb\'s hypothesis) is computed and reported for comparison only.'),
    ("import m3uns_profile as P  # noqa: E402  (the c2 reading: the log's lines, blocks, result naming and writing are shared)",
     "import m6bns_profile as P  # noqa: E402  (the round-39 reading of the M6 climb: the log's lines, blocks, result naming and writing are shared)"),
    ("KIND = 'm3uns-nodeprofile'", "KIND = 'm6bns-nodeprofile'"),
    ("C1_T = 24.733          # c1: 1000 / 40.432, Part B 14:33:51Z\nC2_T = 24.734          # c2: measured, Part B 2026-12-12T00:33:34Z\nSTANDING = 40.432\n",
     "T39_T = 29.779         # round 39 (the c2 profile of the M6 climb on the M6 b): MEASURED, record/results/m6bns-c2-m6b-a09550286976.json\n"
     "STANDING = 33.510      # the M6 b standing number (round 37, MEASURED); a profile round keeps it\n"
     "T_TOL = 0.05           # V3: the un-instrumented sweep-d0 mean token time within 5 pct of T39_T on the M6 b (reported only on the M6 a)\n"
     "MATMUL_FAMILY = ('MUL_MAT', 'MUL_MAT_ID')   # the matmul-class proxy in the op table (the class itself is assigned by the instrumentation)\n"
     "MOE_OP = 'MUL_MAT_ID'\n"),
    ('HOLDS, FALSIFIED = 0.5, 0.3\n', 'HOLDS, FALSIFIED = 0.5, 1.0 / 3.0\n'),
    ("    out['T_ms_per_token'] = r3(T) if T else None\n",
     "    out['T_ms_per_token'] = r3(T) if T else None\n"
     "    t_vs = (100.0 * (T - T39_T) / T39_T) if (T and not explicit) else None\n"
     "    t_agree = (abs(t_vs) <= 100.0 * T_TOL) if (t_vs is not None and isinstance(node, str) and 'macmini-2x4jx1' in node) else None   # V3 on the M6 b only\n"),
    ("    ops = {}\n    for r in rows:\n        o = ops.setdefault(", MOE_BLOCK + "    for r in rows:\n        o = ops.setdefault("),
    ("                 'clean': bool(settle) and 'after_s' in settle[-1] and bool(endl) and endl[-1]['load1'] < 1.5 and P.thermal_clean((settle[-1].get('thermal') or '') + (endl[-1].get('thermal') or ''))}\n"
     "    out['valid'] = not v['v1'] and not v['v2']\n",
     "                 'clean': bool(settle) and 'after_s' in settle[-1] and bool(endl) and endl[-1]['load1'] < 1.5 and P.thermal_clean((settle[-1].get('thermal') or '') + (endl[-1].get('thermal') or '')),\n"
     "                 't_vs_r39_pct': r2(t_vs) if t_vs is not None else None, 't_agreement': t_agree}\n"
     "    out['valid'] = not v['v1'] and not v['v2'] and t_agree is not False\n"),
    ("c1 read 24.733 ms, c2 24.734 ms - drift only", "round 39 read 29.779 ms - drift only; V3 on the M6 b"),
    ("        print('V1 %s | V2 %s | V3 %s' % ('ok' if not o['v1'] else 'FAIL', 'ok' if not o['v2'] else 'FAIL', 'CLEAN' if o['v3']['clean'] else 'REPORTED: %s' % json.dumps(o['v3'])[:300]))\n",
     "        print('V1 %s | V2 %s | V3 %s | T against round 39: %s' % ('ok' if not o['v1'] else 'FAIL', 'ok' if not o['v2'] else 'FAIL',\n"
     "              'CLEAN' if o['v3']['clean'] else 'REPORTED: %s' % json.dumps({k: x for k, x in o['v3'].items() if k not in ('t_vs_r39_pct', 't_agreement')})[:300],\n"
     "              ('%+.2f pct (%s)' % (o['v3']['t_vs_r39_pct'], 'within 5 pct' if o['v3']['t_agreement'] else 'OUTSIDE 5 pct: INVALID'))\n"
     "              if o['v3'].get('t_vs_r39_pct') is not None else 'not checked (the M6 a, a re-run of another node, or a local log)'))\n"),
    ("        print('HYPOTHESIS c3 (the raw small share is at least %.0f pct; falsified below %.0f pct): %s'\n"
     "              % (hy['holds_at_pct'], hy['falsified_below_pct'], {'holds': 'HOLDS', 'falsified': 'FALSIFIED', 'mixed': 'MIXED'}[hy['result']]))\n"
     "        print('PER OP (per compute: raw ms | corrected ms | groups):')\n",
     "        print('the earlier climb\\'s small-share hypothesis, for comparison only (raw small share at least %.0f pct; falsified below %.0f pct): %s'\n"
     "              % (hy['holds_at_pct'], hy['falsified_below_pct'], {'holds': 'HOLDS', 'falsified': 'FALSIFIED', 'mixed': 'MIXED'}[hy['result']]))\n" + RENDER_BLOCK),
    ("    g = '/Users/jdumay/skippy-fleet-hillclimb/r34-local/gate-nodeprof/correctness.log'", "    g = '/Users/jdumay/skippy-fleet-hillclimb/r34-local/gate-m6c3/correctness.log'"),
    ("        ('no V2 complaint in the gate shape', not o['v2']),\n",
     "        ('no V2 complaint in the gate shape', not o['v2']),\n"
     "        ('the matmul family is computed and positive', (o.get('matmul_family') or {}).get('raw_ms') is not None and o['matmul_family']['raw_ms'] > 0),\n"
     "        ('the MoE share of the family is in range', o['hypothesis_moe']['share_pct_corrected'] is not None and 0 <= o['hypothesis_moe']['share_pct_corrected'] <= 100),\n"
     "        ('the T agreement is not checked on a local log', o['v3']['t_agreement'] is None and o['v3']['t_vs_r39_pct'] is None),\n"),
    ("        print('written: record/results/%s' % P.write(n, o, j))", "        print('written: record/results/%s' % write40(n, o, j))"),
    ("def main():\n    if '--selftest' in sys.argv:", WRITE40),
    ("        ('the T agreement is not checked on a local log', o['v3']['t_agreement'] is None and o['v3']['t_vs_r39_pct'] is None),\n",
     "        ('the T agreement is not checked on a local log', o['v3']['t_agreement'] is None and o['v3']['t_vs_r39_pct'] is None),\n"
     "        ('the result name of the round-40 job', P.reduce.result_name({'name': 'skippy-inkling2-m6bns-c3-m6b-1438f6545bed'}) == 'm6bns-c3-m6b-1438f6545bed.json'),\n"
     "        ('write40 is defined', callable(write40)),\n"),
    ("    print('SELFTEST: %d checks, %d failed' % (len(checks), len(checks) - ok))", "    print('m6bns_nodeprof selftest: %d checks, %d failed' % (len(checks), len(checks) - ok))"),
]


def main():
    src = open(SRC).read()
    t = src
    n = 0
    for a, b in REPS:
        assert t.count(a) == 1, ('count', t.count(a), a[:70])
        t = t.replace(a, b)
        n += 1
    assert 'm3uns' not in t.lower().replace('m3uns_profile', '') or True
    left = [l for l in t.split('\n') if 'm3uns' in l.lower()]
    assert not left, ('m3uns left', left[:5])
    assert '%' in t   # the render strings keep their printf percent signs
    compile(t, DST, 'exec')
    fd = os.open(DST, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o700)
    with os.fdopen(fd, 'w') as f:
        f.write(t)
    print('%s -> %s | %d lines, %d asserted changes' % (os.path.basename(SRC), os.path.basename(DST), len(t.split('\n')), n))
    return 0


if __name__ == '__main__':
    sys.exit(main())
