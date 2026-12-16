#!/usr/bin/python3
"""decide_c16.py [-\\-result <path>] [-\\-selftest] - the decision of round 48 (M6B-NS c16) by its REGISTERED hypothesis (Part A, record/FLEET.md,
written 2026-12-16T13:07:07Z): the (op, shape) kinds repeated at least 16 times per decode step carry at least half of the single-op dispatches
AND their measured time (the round-40 join, est_us_per_step) is at least 1.0 pct of T -> HOLDS; otherwise FALSIFIED (the class 'fusion of the
remaining single-op dispatches' closes by measurement and the FLASH_ATTN_EXT f32 inner path follows). T is T_ms_per_token of the round-40 result
file record/results/m6bns-c3-m6b-1438f6545bed.json (MEASURED on the M6 b in round 40) - the same file the reader joins for the time estimate.
Prints the inputs, the two conditions and the candidate table (the repeated kinds by estimated time). Writes nothing."""
import json
import sys

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
RES = ROOT + '/record/results/m6bns-c16-m6b-58f0be0e2673.json'
R40 = ROOT + '/record/results/m6bns-c3-m6b-1438f6545bed.json'
REPEAT = 16
PCT = 1.0


def decide(res, t_ms):
    t_us = t_ms * 1000.0
    table = res['table']
    total = res['totals']['single_ops_per_step']
    rep = [r for r in table if r['count_per_step'] >= REPEAT]
    rep_n = sum(r['count_per_step'] for r in rep)
    est_all = sum(r['est_us_per_step'] for r in table if r['est_us_per_step'] is not None)
    est_rep = sum(r['est_us_per_step'] for r in rep if r['est_us_per_step'] is not None)
    unmatched = sum(r['count_per_step'] for r in table if r['est_us_per_step'] is None)
    a = rep_n * 2 >= total
    b = est_rep >= PCT / 100.0 * t_us
    return {'valid': res['valid'], 't_ms_r40': t_ms, 'singles_per_step': total, 'kinds': len(table), 'repeated_kinds': len(rep),
            'repeated_singles': rep_n, 'repeated_share_pct': round(100.0 * rep_n / total, 3) if total else None,
            'cond_a_half_singles': a, 'est_us_matched_all': round(est_all, 1), 'est_us_repeated': round(est_rep, 1),
            'est_repeated_pct_of_T': round(100.0 * est_rep / t_us, 3) if t_us else None,
            'est_all_pct_of_T': round(100.0 * est_all / t_us, 3) if t_us else None,
            'unmatched_singles': unmatched, 'cond_b_time_ge_1pct': b,
            'verdict': ('HOLDS' if (a and b) else 'FALSIFIED') if res['valid'] else 'INVALID - no decision',
            'candidates': sorted([{'op': r['op'], 'ne': list(r['ne']), 'n_step': r['count_per_step'], 'est_us': r['est_us_per_step']} for r in rep],
                                 key=lambda r: (-(r['est_us'] or -1), -r['n_step']))[:16]}


def main():
    if '--selftest' in sys.argv:
        res = {'valid': True, 'totals': {'single_ops_per_step': 1000}, 'table': [
            {'op': 'ADD', 'ne': (4096, 1, 1, 1), 'count_per_step': 300, 'est_us_per_step': 30.0},
            {'op': 'MUL', 'ne': (4096, 1, 48, 1), 'count_per_step': 200, 'est_us_per_step': 400.0},
            {'op': 'X', 'ne': (1, 1, 1, 1), 'count_per_step': 5, 'est_us_per_step': None},
            {'op': 'Y', 'ne': (2, 1, 1, 1), 'count_per_step': 495, 'est_us_per_step': 100.0}]}
        d = decide(res, 29.211)
        assert d['verdict'] == 'HOLDS' and d['repeated_singles'] == 995 and abs(d['est_repeated_pct_of_T'] - 1.814) < 0.01, d
        res['table'][1]['est_us_per_step'] = 100.0
        d = decide(res, 29.211)
        assert d['verdict'] == 'FALSIFIED' and d['cond_a_half_singles'] and not d['cond_b_time_ge_1pct'], d
        print('SELFTEST OK', json.dumps({k: d[k] for k in ('verdict', 'repeated_singles', 'est_repeated_pct_of_T')}))
        return 0
    p = [a for a in sys.argv[1:] if a.startswith('--result=')]
    path = p[0][9:] if p else RES
    res = json.load(open(path))
    t_ms = json.load(open(R40))['T_ms_per_token']
    d = decide(res, t_ms)
    print(json.dumps({k: v for k, v in d.items() if k != 'candidates'}, indent=1, sort_keys=True))
    print('%-12s %-22s %6s %10s  %7s' % ('op', 'ne', 'n_step', 'est_us', 'pct_T'))
    for c in d['candidates']:
        print('%-12s %-22s %6d %10s  %7s' % (c['op'], str(tuple(c['ne'])), c['n_step'], ('%.1f' % c['est_us']) if c['est_us'] is not None else '-',
                                            ('%.3f' % (100.0 * c['est_us'] / (t_ms * 1000.0))) if c['est_us'] is not None else '-'))
    print('ROUND 48 HYPOTHESIS', d['verdict'])
    return 0 if res['valid'] else 1


if __name__ == '__main__':
    sys.exit(main())
