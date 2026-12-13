#!/usr/bin/python3
"""m3uns_varsweep.py - read the depth-0 variant sweep of the M3 Ultra no-speculation climb (Round 34, climb round c4).

usage: m3uns_varsweep.py <round> [--write]   the job 'skippy-inkling2-m3uns-c<round>-m3ultra-<bundle>' (its re-run when one exists);
                                              --write also puts record/results/<result file>.json (never over an existing file)
       m3uns_varsweep.py --log <path>         an explicit log (a local gate's, for the shape): printed, never written
       m3uns_varsweep.py --selftest           built cases; no log and no record is read

The round is Part A "Round 34, climb round c4" of record/FLEET.md, read as registered. It is a SWEEP: no A/B arm, no baseline arm,
no verdict; the standing number does not move. Runs of the job (the c1 binary throughout - c4 changes no code):
    warmup-sweep (depth 7) | the settle | 3 x sweep-d0[-r2..-r3] (no extra environment: the default cg_oh variant)
    | nine arms sweep-x-<variant>-d0[-r2] (GGML_METAL_IQ2XXS_MV=<variant>: off, v1, r8, ru_oh, rm_oh, f16c_bal, mk_bal,
      g64m_oh, f4c_oh), two runs each, interleaved twice over the arm list.
Readings (from the job log only):
    per arm  the median tok/s of each run, the arm mean, its spread (max - min over the mean), and the difference of the arm's
             mean against the plain arm's mean, in pct and in ms of token time (T = 1000 / tok/s);
    proof    every run's KNOBPROOF line: the variant the process selected and the id-path pipeline base it derived. An arm whose
             variant fell back to the reference kernel (selected=0, or a base without the variant's suffix) is reported as NOT
             FIRED and excluded from the ranking - never counted as a slow variant;
    bound    the c3 bound of the kind this sweep moves (MUL_MAT_ID iq2_xxs on ffn_moe_gate_up-0, 48 launches per token, 1.274 ms
             corrected per token = 5.1 pct of c3's T = 24.792 ms), and the arm's own saving expressed against it (INFERRED).
Hypothesis (registered): the best variant's arm mean is at least 1.0 pct above the plain arm's -> CANDIDATE (it goes to c5's paired
    A/B); below 1.0 pct -> NO CANDIDATE, the family is closed and c5 takes the FLASH_ATTN_EXT bound (1.191 ms per token).
Validity (registered): V1 ab rc=0, done (failed arms: 0), no FATAL; V2 the warm-up, the three plain runs and the two runs of every
    variant arm present, the ids line 280359ac9279c7e0 in every run, every run's KNOBPROOF naming the arm's variant, the plain arm on
    cg_oh; V3 (the settle) is reported. INVALID -> the ONE `jy rerun`; invalid twice -> NOT MEASURED.
The tool prints; it writes only with --write, and never over an existing result file.
"""
import hashlib
import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ablog  # noqa: E402

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
L = ROOT + '/job-logs/'
R = ROOT + '/record/results/'
NAME = 'skippy-inkling2-m3uns-c%d-m3ultra-'
KIND = 'm3uns-varsweep'
REF_ID = '280359ac9279c7e0'
VARIANTS = ['off', 'v1', 'r8', 'ru_oh', 'rm_oh', 'f16c_bal', 'mk_bal', 'g64m_oh', 'f4c_oh']
PLAIN = 'sweep-d0'
BAR_PCT = 1.0                      # the registered line
C3 = {'T_ms': 24.792, 'bound_ms': 1.274, 'launches': 48, 'mean_us': 39.91, 'share_pct': 5.1, 'second': 'FLASH_ATTN_EXT 1.191 ms'}
RAW = re.compile(r'^RAWRESULT result-(\S+) INKLING2_RESULT (\{.*\})$')
PROOF = re.compile(r'^KNOBPROOF tag=(\S+) IQ2XXS_MV_TUNING variant=(\S+) smem=(\d+) selected=(\d)(?: ; MUL_MV_ID_TUNING base=(\S+))?')
SETTLE = re.compile(r'^\[\d\d:\d\d:\d\d\] settle: (.*)$')


def r2(x):
    return round(float(x), 2)


def spread(vals):
    return (max(vals) - min(vals)) / statistics.mean(vals) * 100.0


def arm_tags(tags, plain=False, variant=None):
    """Every run of one arm present in the log: the plain arm's sweep-d0[-rN] or a variant's sweep-x-<v>-d0[-rN].
    ALL runs are taken - a subset would be a cherry-pick."""
    if plain:
        rx = re.compile(r'^' + re.escape(PLAIN) + r'(-r\d+)?$')
    else:
        rx = re.compile(r'^sweep-x-' + re.escape(variant) + r'-d0(-r\d+)?$')
    return sorted([t for t in tags if rx.match(t)], key=lambda t: (len(t), t))


def fired(v, proof):
    """A run's proof fired when the process selected a variant and the base carries that variant's suffix (off has none)."""
    if proof is None:
        return False
    var, sel, base = proof['variant'], proof['selected'], proof['base']
    if sel != '1' and var != 'off':
        return False
    if var != v:
        return False
    if v == 'off':
        return True                                   # the reference kernel: selected=0 and no variant suffix
    return base.endswith('_' + v) or base.endswith('_v2' + v)


def read_for(ls, jid=None, node=None, is_rerun=False, n=None, explicit=False):
    o = {'kind': KIND, 'round': n, 'job': jid, 'node': node, 'rerun': is_rerun, 'explicit_log': explicit,
         'c3': C3, 'variants': VARIANTS, 'bar_pct': BAR_PCT}
    # the runs
    recs, proofs, order = {}, {}, []
    for s in ls:
        m = RAW.match(s)
        if m:
            recs[m.group(1)] = json.loads(m.group(2))
            order.append(m.group(1))
        m = PROOF.match(s)
        if m:
            proofs[m.group(1)] = {'variant': m.group(2), 'smem': int(m.group(3)), 'selected': m.group(4), 'base': m.group(5)}
    o['run_tags'] = order
    # V1
    v1 = [('ab rc=0', any(s.strip() == 'ab rc=0' for s in ls)),
          ('failed arms 0', sum(1 for s in ls if s.endswith('] done (failed arms: 0)')) == 1),
          ('no FATAL', not any(s.startswith('FATAL') or '] FATAL' in s for s in ls))]
    o['v1'] = v1
    # V2
    checks = []
    arms = [(PLAIN, arm_tags(order, plain=True), 'cg_oh')] + [(v, arm_tags(order, variant=v), v) for v in VARIANTS]
    o['arms'] = [(lab, tags) for lab, tags, _ in arms]
    missing = [lab for lab, tags, _ in arms if len(tags) < 2]
    checks.append(('every arm has its runs (the plain arm 6, each variant 2)', not missing and 'warmup-sweep' in recs))
    o['missing'] = missing
    stray = [t for t in order if t != 'warmup-sweep' and not any(t in tags for _, tags, _ in arms)]
    checks.append(('no run outside the ten arms', not stray))
    o['stray'] = stray
    ids_ok = all(recs[t].get('ids_sha') == [REF_ID] for t in recs)
    checks.append(('the reference ids in every run', ids_ok))
    reps_ok = all(recs[t].get('reps') == 3 for t in recs)
    checks.append(('3 repetitions per run', reps_ok))
    proof_ok, not_fired = True, []
    for label, tags, want_var in arms:
        for t in tags:
            if t not in recs:
                continue
            p = proofs.get(t)
            if not fired(want_var if want_var != 'cg_oh' else 'cg_oh', p):
                proof_ok = False
                not_fired.append({'arm': label, 'run': t, 'proof': p})
    checks.append(('every run\'s KNOBPROOF names the arm\'s variant', proof_ok))
    o['not_fired'] = not_fired
    o['v2'] = {'checks': checks}
    # V3
    st = [m.group(1) for s in ls for m in [SETTLE.match(s)] if m]
    o['v3'] = {'settle': st[0] if st else None}
    # the arms
    rows = []
    for label, tags, want_var in arms:
        vals = [recs[t]['median_tps'] for t in tags if t in recs]
        if not vals:
            rows.append({'arm': label, 'variant': want_var, 'runs': 0})
            continue
        rows.append({'arm': label, 'variant': want_var, 'runs': len(vals), 'tps_runs': [r2(x) for x in vals],
                     'mean_tps': statistics.mean(vals), 'spread_pct': spread(vals) if len(vals) > 1 else None,
                     'fired': all(fired(want_var if want_var != 'cg_oh' else 'cg_oh', proofs.get(t)) for t in tags if t in recs)})
    base = next((r for r in rows if r['arm'] == PLAIN and r.get('runs')), None)
    o['plain'] = base
    if base:
        Tp = 1000.0 / base['mean_tps']
        for r in rows:
            if r.get('runs') and r['arm'] != PLAIN:
                r['delta_pct'] = (r['mean_tps'] - base['mean_tps']) / base['mean_tps'] * 100.0
                r['delta_ms'] = Tp - 1000.0 / r['mean_tps']
        ranked = sorted([r for r in rows if r.get('runs') and r.get('fired') and r['arm'] != PLAIN],
                        key=lambda r: -r['mean_tps'])
        o['ranked'] = ranked
        best = ranked[0] if ranked else None
        o['best'] = best
        o['plain_T_ms'] = Tp
    # the hypothesis, as registered
    best = o.get('best')
    o['hypothesis'] = {'bar_pct': BAR_PCT,
                       'result': ('candidate' if best and best['delta_pct'] >= BAR_PCT else 'no candidate'),
                       'best': None if not best else {'arm': best['arm'], 'delta_pct': r2(best['delta_pct'])}}
    o['bound'] = {'kind': 'MUL_MAT_ID iq2_xxs on ffn_moe_gate_up-0', 'c3_bound_ms_per_token': C3['bound_ms'],
                  'c3_share_pct': C3['share_pct'], 'launches_per_token': C3['launches'], 'mean_us_per_launch': C3['mean_us'],
                  'note': ('INFERRED: the arm\'s saving in ms of token time against the c3 bound of the kind; a saving above the '
                           'bound means the knob moved more than this kind or the plain arm drifted')}
    o['state'] = state(o)
    return o


def state(o):
    if not all(ok for _, ok in o['v1']) or not all(ok for _, ok in o['v2']['checks']):
        return 'INVALID'
    return 'MEASURED'


def f3(x):
    return '%.3f' % x


def render(o):
    if o.get('explicit_log'):
        print('source: an explicit log (shape only) - not a measurement')
    if o.get('job'):
        print('job %s %s on %s%s' % (o['job'], o['round'] and ('round c%d' % o['round']) or '', o['node'] or '-',
                                     ' (a re-run)' if o.get('rerun') else ''))
    print('STATE: %s (a sweep - no verdict; the standing number does not move)' % o['state'])
    print('runs read: %d (%s)' % (len(o['run_tags']), '; '.join('%s: %d' % (lab, len(t)) for lab, t in o.get('arms', []))))
    p = o.get('plain')
    if p:
        print('plain arm %s: %d runs %s -> mean %s tok/s, spread %s pct, T %s ms/token' % (
            p['arm'], p['runs'], p['tps_runs'], r2(p['mean_tps']), f3(p['spread_pct'] or 0), f3(o['plain_T_ms'])))
    print('%-10s %6s %22s %8s %8s %8s %s' % ('arm', 'runs', 'median tok/s per run', 'mean', 'spread%', 'delta%', 'delta ms/token'))
    rows = [r for r in ([o['plain']] if o.get('plain') else [])] + [r for r in (o.get('ranked') or [])]
    seen = set()
    for r in rows:
        if r['arm'] in seen:
            continue
        seen.add(r['arm'])
        print('%-10s %6s %22s %8s %8s %8s %s' % (
            r['arm'], r.get('runs', 0), ','.join(str(x) for x in r.get('tps_runs', [])),
            r2(r.get('mean_tps', 0)), f3(r['spread_pct']) if r.get('spread_pct') is not None else '-',
            ('%+.3f' % r['delta_pct']) if 'delta_pct' in r else 'plain',
            ('%+.3f' % r['delta_ms']) if 'delta_ms' in r else '-'))
    if o.get('not_fired'):
        print('NOT FIRED (excluded from the ranking): %s' % '; '.join('%s/%s' % (x['arm'], x['run']) for x in o['not_fired']))
    h = o['hypothesis']
    print('hypothesis (registered, bar %s pct): %s%s' % (
        h['bar_pct'], h['result'].upper(), '' if not h['best'] else ' - best %s at %+.3f pct' % (h['best']['arm'], h['best']['delta_pct'])))
    b = o['bound']
    print('bound (INFERRED, c3): %s = %s ms per token = %s pct of c3 T; %d launches at %s us; next bound %s' % (
        b['kind'], b['c3_bound_ms_per_token'], b['c3_share_pct'], b['launches_per_token'], b['mean_us_per_launch'], C3['second']))
    if o.get('best'):
        print('the best arm\'s saving (%s ms) against the bound (%s ms): %s' % (
            f3(o['best']['delta_ms']), b['c3_bound_ms_per_token'],
            'within it (INFERRED: the knob moved this kind)' if abs(o['best']['delta_ms']) <= b['c3_bound_ms_per_token']
            else 'above it (INFERRED: the knob moved more than this kind, or the plain arm drifted)'))
    print('V1: ' + '; '.join('%s=%s' % (k, 'ok' if ok else 'FAIL') for k, ok in o['v1']))
    print('V2: ' + '; '.join('%s=%s' % (k, 'ok' if ok else 'FAIL') for k, ok in o['v2']['checks']))
    print('V3: %s' % (o['v3']['settle'] or 'no settle line')[:230])


def job_of(n):
    p = ROOT + '/fleet-jobs-all.json'
    js = json.load(open(p)) if os.path.exists(p) else []
    js = [j for j in js if j['name'].startswith(NAME % n)]
    reruns = [j for j in js if j.get('rerun_of')]
    if reruns:
        return reruns[-1], True
    return (js[0], False) if js else (None, False)


def result_name(j):
    bid = j['name'].rsplit('-', 1)[-1]
    return 'm3uns-c4-m3ultra-%s.json' % bid


def write(o, j):
    assert not o['explicit_log'] and o['job'], 'only a job is written'
    name = result_name(j)
    path = R + name
    assert not os.path.exists(path), 'the result file exists: never overwrite (%s)' % name
    raw = open('%s%s.log' % (L, j['id']), 'rb').read()
    o = dict(o)
    o.update({'job': j['id'], 'job_name': j['name'], 'machine': j.get('machine'), 'created_at': j.get('created_at'),
              'started_at': j.get('started_at'), 'ended_at': j.get('ended_at'), 'rerun_of': j.get('rerun_of'),
              'source_log': 'job-logs/%s.log' % j['id'], 'log_bytes': len(raw),
              'log_sha256': hashlib.sha256(raw).hexdigest(), 'result_file': name,
              'candidate': 'the kept set of round 34 c1 (c1d8ffcd + the fourteen Metal-side patches), no new patch'})
    for k in ('plain', 'ranked', 'best'):
        if k in o and o[k] is None:
            del o[k]
    open(path, 'w').write(json.dumps(o, indent=1, sort_keys=True, default=str) + '\n')
    print('wrote %s' % path)
    return name


def selftest():
    def mk(tag, tps, var, sel='1', base=None, reps=3, ids=(REF_ID,)):
        if base is None:
            base = 'kernel_mul_mv_id_iq2_xxs_f32_v2' + var
        rec = {'tag': tag, 'depth': '0', 'reps': reps, 'median_tps': tps, 'min_tps': tps, 'max_tps': tps,
               'ids_sha': list(ids), 'tokens': []}
        return ['RAWRESULT result-%s INKLING2_RESULT %s' % (tag, json.dumps(rec)),
                'KNOBPROOF tag=%s IQ2XXS_MV_TUNING variant=%s smem=2176 selected=%s ; MUL_MV_ID_TUNING base=%s nsg=2 nr0=4 smem=2176'
                % (tag, var, sel, base)]
    # case 1: a variant clears the bar
    ls = ['ab rc=0', '[14:00:00] done (failed arms: 0)', '[14:01:00] settle: 1500s (>= 1500s, load 1.2 < 1.5); thermal record: No x;']
    ls += mk('warmup-sweep', 30.0, 'cg_oh')
    for i, t in enumerate([PLAIN, PLAIN + '-r2', PLAIN + '-r3', PLAIN + '-r4', PLAIN + '-r5', PLAIN + '-r6']):
        ls += mk(t, 40.0 + 0.1 * i, 'cg_oh')
    for v, tps in zip(VARIANTS, [40.0, 40.6, 39.0, 41.0, 40.2, 39.8, 40.1, 39.5, 40.3]):
        ls += mk('sweep-x-%s-d0' % v, tps, v)
        ls += mk('sweep-x-%s-d0-r2' % v, tps + 0.05, v)
    o = read_for(ls, jid='job_test', node='macstudio-4f19x', n=4)
    assert o['state'] == 'MEASURED', o['state']
    assert o['hypothesis']['result'] == 'candidate' and o['hypothesis']['best']['arm'] == 'ru_oh', o['hypothesis']
    assert o['best']['delta_pct'] > 1.5, o['best']
    # case 2: a variant falls back to the reference kernel -> NOT FIRED, never ranked
    ls2 = [s for s in ls if 'sweep-x-ru_oh-d0-r2' not in s and 'variant=ru_oh' not in s]
    ls2 += mk('sweep-x-ru_oh-d0', 60.0, 'ru_oh', sel='0', base='kernel_mul_mv_id_iq2_xxs_f32')
    ls2 += mk('sweep-x-ru_oh-d0-r2', 60.0, 'ru_oh', sel='0', base='kernel_mul_mv_id_iq2_xxs_f32')
    o2 = read_for(ls2, jid='job_test2', node='n', n=4)
    assert any(x['arm'] == 'ru_oh' for x in o2['not_fired']), o2['not_fired']
    assert all(r['arm'] != 'ru_oh' for r in o2['ranked']), [r['arm'] for r in o2['ranked']]
    # case 3: nothing clears the bar
    ls3 = [s for s in ls if not s.startswith('RAWRESULT result-sweep-x-') and not s.startswith('KNOBPROOF tag=sweep-x-')]
    for v in VARIANTS:
        ls3 += mk('sweep-x-%s-d0' % v, 39.9, v)
        ls3 += mk('sweep-x-%s-d0-r2' % v, 40.0, v)
    o3 = read_for(ls3, jid='job_test3', node='n', n=4)
    assert o3['hypothesis']['result'] == 'no candidate', o3['hypothesis']
    # case 4: a missing arm and a wrong id are INVALID
    o4 = read_for([s for s in ls if 'sweep-x-f4c_oh-d0' not in s], jid='job_test4', node='n', n=4)
    assert o4['state'] == 'INVALID', o4['state']
    o5 = read_for([s if 'result-sweep-d0 ' not in s else s.replace(REF_ID, 'deadbeef') for s in ls], jid='job_test5', node='n', n=4)
    assert o5['state'] == 'INVALID', o5['state']
    print('selftest: 5 cases pass (candidate, not-fired exclusion, no candidate, missing arm, wrong ids)')


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    if '--selftest' in sys.argv:
        selftest()
        return 0
    if '--log' in sys.argv:
        path = sys.argv[sys.argv.index('--log') + 1]
        o = read_for(ablog.lines(path), explicit=True)
        render(o)
        return 0
    assert len(args) == 1 and args[0].isdigit(), __doc__
    n = int(args[0])
    j, is_rerun = job_of(n)
    assert j is not None, 'no job of round c%d in fleet-jobs-all.json' % n
    ls = ablog.lines('%s%s.log' % (L, j['id']))
    o = read_for(ls, jid=j['id'], node=j.get('node') or j.get('machine'), is_rerun=is_rerun, n=n)
    render(o)
    if '--write' in sys.argv:
        assert o['state'] == 'MEASURED' or '--force' in sys.argv, 'INVALID: nothing is written'
        write(o, j)
    return 0


if __name__ == '__main__':
    sys.exit(main())
