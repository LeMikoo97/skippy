#!/usr/bin/python3
"""m3uns_c9.py - read the depth-0 dispatch-mechanics sweep of the M3 Ultra climb (Round 34, climb round c9).

usage: m3uns_c9.py <round> [--write]   the job 'skippy-inkling2-m3uns-c<round>-m3ultra-<bundle>' in fleet-jobs-all.json and
                                          job-logs/<id>.log (save_logs.sh first); --write also puts record/results/<result file>.json
                                          (never over an existing file; only a MEASURED reading is written)
       m3uns_c9.py --log <path>         an explicit log (a local gate's, for the shape): printed, never written
       m3uns_c9.py --selftest           built cases; no log and no record is read

The round is Part A "Round 34, climb round c9" of record/FLEET.md (2026-12-14T19:22:00Z) and its ADDENDUM (19:35:30Z), read AS
REGISTERED. It is a SWEEP: no A/B arm, no baseline arm, no verdict on the standing number. One binary (the kept set + the c6 patch),
runs of the job: warmup-sweep (depth 7) | the settle | the plain arm sweep-d0[-rN] x 6 (the kept state: GGML_METAL_C6_DISPATCH=1) |
sweep-x-<arm>-d0[-r2] for 16 arms (the kept switch plus the arm's knob; `base` = the kept switch alone, the repeatability control).
Proof, per run:
    P1  the harness's `bench <tag> (... depth 0 env <pairs>)` line lists EXACTLY the run's registered pairs as whole items - the kept
        switch in every run, each knob arm its own pair, the plain arm and `base` nothing else;
    P2  the backend's init lines in the run's KNOBPROOF dump: `use concurrency`, `use residency sets`, `use shared buffers` (true /
        false), `creating a residency set collection (keep_alive = <n> s)` and the warning `n_cb = <v>, using n_cb > 2`. A family is
        OBSERVABLE only if the PLAIN ARM's dump carries it (the n_cb warning: any run carries it) - the ADDENDUM's observability rule;
        where a family is observable every run must show its registered value; where it is not, P2 is WAIVED for that family in every
        arm, the reading prints it and the arms stand on P1. ncb2, nmf0/3/5 and nmm1/1024 print nothing at any level: P1 is their proof.
    a knob arm with a missing or wrong proof is NOT PROVEN: excluded from the ranking and recorded, never counted as slow. The plain
    arm or `base` without its proof makes the reading INVALID.
Readings: per arm the median tok/s of each run, the mean, the spread, and the difference of the arm's mean against the plain arm's
mean in pct and in ms of token time (T = 1000 / tok/s). All runs are taken - a subset would be a cherry-pick.
Control: `base` within +-1.0 pct of the plain arm, or the reading is INVALID.
Hypothesis (registered): a knob arm whose depth-0 mean is at least +1.0 pct above the plain arm's -> CANDIDATE (it goes to ONE paired
A/B round under the climb's rule); otherwise NO CANDIDATE and the class is CLOSED. `noconc` and `noshb` are references expected to be
slower; they are ranked like any knob arm and carry no validity role.
Validity: V1 rc = 0, `done (failed arms: 0)`, no FATAL; V2 the warm-up, the plain arm's six runs and both runs of every arm present, no
stray run, the ids line 280359ac9279c7e0 in every run, depth 0 on every arm run, the plain arm's proofs. INVALID -> the ONE `jy rerun`;
invalid twice -> NOT MEASURED. The tool prints; it writes only with --write.
"""
import hashlib
import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ablog                 # noqa: E402
import m3uns_fasweep as F    # noqa: E402  (the c5 sweep reader: the job lookup, the result name, the helpers)

R, L = F.R, F.L
KIND = 'm3uns-c9'
PLAIN = 'sweep-d0'
KEPT = 'GGML_METAL_C6_DISPATCH=1'
# (label, knob pair or None) - the EXPECT row 9 of tools/submit_m3uns.py, in its order
ARMS = [('base', None),
        ('ncb2', 'GGML_METAL_N_CB=2'), ('ncb3', 'GGML_METAL_N_CB=3'), ('ncb4', 'GGML_METAL_N_CB=4'),
        ('ncb6', 'GGML_METAL_N_CB=6'), ('ncb8', 'GGML_METAL_N_CB=8'),
        ('nmf0', 'GGML_METAL_N_MAIN_FRAC=0.0'), ('nmf3', 'GGML_METAL_N_MAIN_FRAC=0.3'), ('nmf5', 'GGML_METAL_N_MAIN_FRAC=0.5'),
        ('nmm1', 'GGML_METAL_N_MAIN_MIN=1'), ('nmm1024', 'GGML_METAL_N_MAIN_MIN=1024'),
        ('nores', 'GGML_METAL_NO_RESIDENCY=1'),
        ('rka0', 'GGML_METAL_RESIDENCY_KEEP_ALIVE_S=0'), ('rka60', 'GGML_METAL_RESIDENCY_KEEP_ALIVE_S=60'),
        ('noconc', 'GGML_METAL_CONCURRENCY_DISABLE=1'), ('noshb', 'GGML_METAL_SHARED_BUFFERS_DISABLE=1')]
REFERENCES = ('noconc', 'noshb')
CONTROL = 'base'
PLAIN_RUNS = 6
BAR_PCT = 1.0
CONTROL_PCT = 1.0
BENCH = re.compile(r'\] bench (\S+) \((\S+) depth (\d+)([^\n]*)\) load:')
DUMP = re.compile(r'KNOBPROOF tag=(\S+) (.*)$')
FAMILIES = [  # (name, regex, expected value for an arm given the plain arm's own value)
    ('use concurrency', re.compile(r'use concurrency\s*=\s*(true|false)'),
     lambda arm, plain: 'false' if arm == 'noconc' else 'true'),
    ('use residency sets', re.compile(r'use residency sets\s*=\s*(true|false)'),
     lambda arm, plain: 'false' if arm == 'nores' else 'true'),
    ('use shared buffers', re.compile(r'use shared buffers\s*=\s*(true|false)'),
     lambda arm, plain: 'false' if arm == 'noshb' else 'true'),
    ('residency set collection', re.compile(r'creating a residency set collection \(keep_alive = (\d+) s\)'),
     lambda arm, plain: {'rka0': '0', 'rka60': '60'}.get(arm, plain)),
    ('n_cb =', re.compile(r'n_cb = (\d+), using n_cb > 2'),
     lambda arm, plain: (arm[3:] if arm and re.fullmatch(r'ncb[3-9]|ncb[1-9][0-9]', arm) else None))]
PLAIN_CARRIES = ('use concurrency', 'use residency sets', 'use shared buffers', 'residency set collection')
r2, f3 = F.r2, F.f3


def arm_tags(tags, plain=False, name=None):
    """Every run of one arm present in the log. ALL runs are taken."""
    if plain:
        rx = re.compile(r'^' + re.escape(PLAIN) + r'(-r\d+)?$')
    else:
        rx = re.compile(r'^sweep-x-' + re.escape(name) + r'-d0(-r\d+)?$')
    return sorted([t for t in tags if rx.match(t)], key=lambda t: (len(t), t))


def expected_pairs(arm):
    return {KEPT} if arm in (None, 'base') else {KEPT, dict(ARMS)[arm]}


def read_for(ls, jid=None, node=None, is_rerun=False, n=None, explicit=False):
    o = {'kind': KIND, 'round': n, 'job': jid, 'node': node, 'rerun': is_rerun, 'explicit_log': explicit,
         'arms_registered': [a for a, _ in ARMS], 'references': list(REFERENCES), 'control': CONTROL,
         'bar_pct': BAR_PCT, 'control_pct': CONTROL_PCT, 'plain_runs_registered': PLAIN_RUNS}
    recs, order, bench, dumps = {}, [], {}, {}
    for s in ls:
        m = F.RAW.match(s)
        if m:
            recs[m.group(1)] = json.loads(m.group(2))
            order.append(m.group(1))
            continue
        m = BENCH.search(s)
        if m:
            x = m.group(4).strip()
            bench[m.group(1)] = {'depth': m.group(3), 'pairs': sorted(x[4:].split()) if x.startswith('env ') else [],
                                 'no_env': x == ''}
            continue
        m = DUMP.search(s)
        if m:
            # the dump joins a server log's lines with ' ; ', all under the line's own run tag
            dumps.setdefault(m.group(1), []).append(m.group(2))
    o['run_tags'] = order
    o['bench'] = bench
    # V1
    o['v1'] = [('ab rc=0', any(s.strip() == 'ab rc=0' for s in ls)),
               ('failed arms 0', sum(1 for s in ls if s.endswith('] done (failed arms: 0)')) == 1),
               ('no FATAL', not any(s.startswith('FATAL') or '] FATAL' in s for s in ls))]

    def dump_text(tag):
        return ' ; '.join(dumps.get(tag, []))

    def fam_values(tag, rx):
        return sorted(set(m for m in rx.findall(dump_text(tag))))

    plain = arm_tags(order, plain=True)
    named = [(name, arm_tags(order, name=name)) for name, _ in ARMS]
    o['arms'] = [('plain', plain)] + named
    # observability, decided on the PLAIN ARM's dump alone (the n_cb warning: any run)
    observ = {}
    for fname, rx, _ in FAMILIES:
        if fname in PLAIN_CARRIES:
            observ[fname] = bool(plain) and all(fam_values(t, rx) for t in plain)
        else:
            observ[fname] = any(fam_values(t, rx) for t in order)
    o['observable'] = observ
    o['waived'] = [f for f, ok in observ.items() if not ok]
    plain_vals = {fname: (fam_values(plain[0], rx)[:1] or [None])[0] if plain else None for fname, rx, _ in FAMILIES}
    o['plain_p2'] = plain_vals

    def proof(tag, arm):
        """P1 and P2 of ONE run: (ok, why)."""
        why = []
        b = bench.get(tag)
        want = expected_pairs(arm)
        if b is None or b['no_env'] and want or (b is not None and b['pairs'] != sorted(want)):
            why.append('P1: the bench line carries %s, registered %s' % (
                'no env' if b is None or b['no_env'] else ' '.join(b['pairs']), ' '.join(sorted(want)) or 'none'))
        p2 = {}
        for fname, rx, exp in FAMILIES:
            if not observ[fname]:
                continue
            e = exp(arm, plain_vals[fname])
            got = fam_values(tag, rx)
            p2[fname] = got
            if e is None:
                if got:
                    why.append('P2 %s: %s, registered none' % (fname, '/'.join(got)))
            elif got != [e]:
                why.append('P2 %s: %s, registered %s' % (fname, '/'.join(got) or 'no line', e))
        return (not why), why, p2

    checks = []
    checks.append(('warmup-sweep present', 'warmup-sweep' in recs))
    checks.append(('the plain arm has its %d runs' % PLAIN_RUNS, len(plain) == PLAIN_RUNS))
    o['missing'] = [name for name, tags in named if len(tags) != 2]
    checks.append(('each arm has two runs', not o['missing']))
    stray = [t for t in order if t != 'warmup-sweep' and not any(t in tags for _, tags in o['arms'])]
    o['stray'] = stray
    checks.append(('no run outside the plain arm and the 16 arms', not stray))
    checks.append(('the reference ids in every run', all(recs[t].get('ids_sha') == [F.REF_ID] for t in recs)))
    checks.append(('depth 0 on every arm run', all(recs[t].get('depth') == '0' for t in order if t != 'warmup-sweep')))
    pp = {t: proof(t, None) for t in plain}
    o['plain_proof'] = {t: list(v[1]) for t, v in pp.items() if not v[0]}
    checks.append(('the plain arm\'s proofs (P1, and P2 where observable)', all(v[0] for v in pp.values()) and bool(plain)))
    o['v2'] = {'checks': checks}
    # the proofs of the arms
    o['proof'] = {}
    for name, tags in named:
        pr = {t: proof(t, name) for t in tags}
        o['proof'][name] = {'ok': bool(tags) and all(v[0] for v in pr.values()),
                            'why': {t: v[1] for t, v in pr.items() if v[1]},
                            'p2': {t: v[2] for t, v in pr.items() if v[2]}}
    o['not_proven'] = [name for name, _ in named if not o['proof'][name]['ok']]
    st = [m.group(1) for s in ls for m in [F.SETTLE.match(s)] if m]
    ld = [m.group(1) for s in ls for m in [F.LOADEND.match(s)] if m]
    o['v3'] = {'settle': st[0] if st else None, 'load_end': ld[0] if ld else None}
    # the rows
    rows = []
    for name, tags in o['arms']:
        vals = [recs[t]['median_tps'] for t in tags if t in recs]
        row = {'arm': name, 'runs': len(vals), 'tps_runs': [r2(x) for x in vals]}
        if vals:
            row.update({'mean_tps': statistics.mean(vals), 'spread_pct': F.spread(vals) if len(vals) > 1 else None})
        if name != 'plain':
            row['knob'] = dict(ARMS)[name]
            row['reference'] = name in REFERENCES
            row['proven'] = o['proof'][name]['ok']
        rows.append(row)
    o['rows'] = rows
    base = next((r for r in rows if r['arm'] == 'plain' and r.get('runs')), None)
    o['plain'] = base
    if base:
        Tp = 1000.0 / base['mean_tps']
        o['plain_T_ms'] = Tp
        for r in rows:
            if r.get('runs') and r['arm'] != 'plain':
                r['delta_pct'] = (r['mean_tps'] - base['mean_tps']) / base['mean_tps'] * 100.0
                r['delta_ms'] = Tp - 1000.0 / r['mean_tps']
        ranked = sorted([r for r in rows if r.get('runs') and r.get('proven') and r['arm'] not in ('plain', CONTROL)],
                        key=lambda r: -r['mean_tps'])
        o['ranked'] = ranked
        o['best'] = ranked[0] if ranked else None
    ctrl = next((r for r in rows if r['arm'] == CONTROL), None)
    control_ok = bool(ctrl and ctrl.get('runs') and ctrl.get('proven') and 'delta_pct' in ctrl and abs(ctrl['delta_pct']) <= CONTROL_PCT)
    o['control_band'] = {'arm': CONTROL, 'delta_pct': r2(ctrl['delta_pct']) if ctrl and 'delta_pct' in ctrl else None,
                         'ok': control_ok, 'line_pct': CONTROL_PCT}
    win = None
    for r in o.get('ranked') or []:
        if r['arm'] != CONTROL and r.get('delta_pct', -999) >= BAR_PCT:
            win = r
            break
    o['hypothesis'] = {'bar_pct': BAR_PCT, 'result': 'candidate' if win else 'no candidate',
                       'arm': None if not win else win['arm'], 'delta_pct': None if not win else r2(win['delta_pct']),
                       'waived_families': o['waived'], 'not_proven': o['not_proven']}
    o['state'] = state(o)
    return o


def state(o):
    if not all(ok for _, ok in o['v1']) or not all(ok for _, ok in o['v2']['checks']):
        return 'INVALID'
    if not o['control_band']['ok']:
        return 'INVALID'
    return 'MEASURED'


def state_why(o):
    bad = [k for k, ok in o['v1'] if not ok] + [k for k, ok in o['v2']['checks'] if not ok]
    if not o['control_band']['ok']:
        c = o['control_band']
        bad.append('the control arm %s is %s pct from the plain arm or unproven (line +-%s pct)' % (c['arm'], c['delta_pct'], c['line_pct']))
    return '; '.join(bad) if bad else 'every registered check holds'


def render(o):
    if o.get('explicit_log'):
        print('source: an explicit log (shape only) - not a measurement')
    if o.get('job'):
        print('job %s round c%s on %s%s' % (o['job'], o.get('round') or '-', o['node'] or '-',
                                            ' (a re-run)' if o.get('rerun') else ''))
    print('STATE: %s (%s)' % (o['state'], state_why(o) if o['state'] == 'INVALID'
                              else 'a sweep - no verdict; the standing number does not move'))
    print('runs read: %d (plain %d; %s)' % (len(o['run_tags']), len(o['arms'][0][1]),
                                            '; '.join('%s %d' % (n, len(t)) for n, t in o['arms'][1:])))
    print('P2 families observable: %s | waived: %s | the plain arm prints: %s' % (
        ', '.join(f for f, ok in o['observable'].items() if ok) or 'none',
        ', '.join(o['waived']) or 'none',
        '; '.join('%s = %s' % (f, v) for f, v in o['plain_p2'].items())))
    if o['waived']:
        print('P2 not observable: %s - waived for that family in every arm by the ADDENDUM; the arms stand on P1' % ', '.join(o['waived']))
    p = o.get('plain')
    if p:
        print('plain arm (the kept state): %d runs %s -> mean %s tok/s, spread %s pct, T %s ms/token' % (
            p['runs'], p['tps_runs'], r2(p['mean_tps']), f3(p['spread_pct'] or 0), f3(o['plain_T_ms'])))
    print('%-8s %-34s %4s %18s %8s %8s %9s %9s %s' % ('arm', 'knob', 'runs', 'median tok/s per run', 'mean', 'spread%', 'delta%', 'delta ms', 'proof'))
    for name, tags in o['arms']:
        row = next(x for x in o['rows'] if x['arm'] == name)
        print('%-8s %-34s %4s %18s %8s %8s %9s %9s %s' % (
            name, 'kept state' if name == 'plain' else (dict(ARMS)[name] or 'kept switch alone'), row.get('runs', 0),
            ','.join(str(x) for x in row.get('tps_runs', [])), r2(row.get('mean_tps', 0)),
            f3(row['spread_pct']) if row.get('spread_pct') is not None else '-',
            ('%+.3f' % row['delta_pct']) if 'delta_pct' in row else 'plain',
            ('%+.3f' % row['delta_ms']) if 'delta_ms' in row else '-',
            'plain' if name == 'plain' else ('ok' if row.get('proven') else 'NOT PROVEN')))
    for name in o['not_proven']:
        for t, why in o['proof'][name]['why'].items():
            print('NOT PROVEN %s %s: %s' % (name, t, ' | '.join(why)))
        if not o['proof'][name]['why']:
            print('NOT PROVEN %s: no run' % name)
    if o['plain_proof']:
        for t, why in o['plain_proof'].items():
            print('PLAIN ARM PROOF MISSING %s: %s' % (t, ' | '.join(why)))
    c = o['control_band']
    print('control (%s, the kept switch alone through the arm path): delta %s pct -> %s (line +-%s pct)' % (
        c['arm'], c['delta_pct'], 'inside the band' if c['ok'] else 'OUT OF BAND OR UNPROVEN - the round is INVALID, not read', c['line_pct']))
    h = o['hypothesis']
    if o['state'] == 'INVALID':
        print('hypothesis (registered, bar %s pct): NOT READ - the round is INVALID as registered (the arm numbers above are '
              'EVIDENCE ONLY, never a decision)' % h['bar_pct'])
    else:
        print('hypothesis (registered, bar %s pct): %s%s%s' % (
            h['bar_pct'], h['result'].upper(), '' if not h['arm'] else ' - %s at %+.3f pct (goes to ONE paired A/B round)' % (h['arm'], h['delta_pct']),
            '' if not h['not_proven'] else ' | NOT PROVEN, excluded from the ranking: %s' % ', '.join(h['not_proven'])))
    print('V1: ' + '; '.join('%s=%s' % (k, 'ok' if ok else 'FAIL') for k, ok in o['v1']))
    print('V2: ' + '; '.join('%s=%s' % (k, 'ok' if ok else 'FAIL') for k, ok in o['v2']['checks']))
    print('V3: settle %s | load at the end of the timed phase: %s' % (
        (o['v3']['settle'] or 'no settle line')[:150], o['v3']['load_end'] or 'no load line'))


def write(o, j, n):
    assert not o['explicit_log'] and o['job'], 'only a job is written'
    assert o['state'] == 'MEASURED', 'INVALID: nothing is written'
    name = F.result_name(j, n)
    path = R + name
    assert not os.path.exists(path), 'the result file exists: never overwrite (%s)' % name
    raw = open('%s%s.log' % (L, j['id']), 'rb').read()
    o = dict(o)
    o.update({'job': j['id'], 'job_name': j['name'], 'machine': j.get('machine_node') or j.get('machine'), 'created_at': j.get('created_at'),
              'started_at': j.get('started_at'), 'ended_at': j.get('ended_at'), 'rerun_of': j.get('rerun_of'),
              'source_log': 'job-logs/%s.log' % j['id'], 'log_bytes': len(raw),
              'log_sha256': hashlib.sha256(raw).hexdigest(), 'result_file': name,
              'candidate': 'the c8 bundle a09550286976 (the kept set + the c6 patch + the dormant c7 and c8 patches); no new patch; '
                           'a depth-0 environment sweep on the kept state (GGML_METAL_C6_DISPATCH=1 in every run)'})
    open(path, 'w').write(json.dumps(o, indent=1, sort_keys=True, default=str) + '\n')
    print('wrote %s' % path)
    return name


def selftest():
    KEPT_LINE = 'C6PROOF compute=23 nodes=11473 streak=15 dispatches=81553'
    INFO = {'use concurrency': 'ggml_metal_context_init: use concurrency    = %s',
            'use residency sets': 'ggml_metal_device_init: use residency sets    = %s',
            'use shared buffers': 'ggml_metal_device_init: use shared buffers    = %s',
            'residency set collection': 'ggml_metal_device_init: creating a residency set collection (keep_alive = %s s)',
            'n_cb =': 'ggml_metal_set_n_cb: n_cb = %s, using n_cb > 2 is not recommended and can degrade the performance'}

    def mk(tag, tps):
        rec = {'tag': tag, 'depth': '0', 'reps': 3, 'median_tps': tps, 'min_tps': tps, 'max_tps': tps,
               'ids_sha': [F.REF_ID], 'tokens': []}
        return 'RAWRESULT result-%s INKLING2_RESULT %s' % (tag, json.dumps(rec))

    def run(tag, arm, tps, info=True, env=True, wrong=None):
        """arm None = the plain arm; wrong = a family the run prints with a WRONG value; env False = no env on the bench line."""
        pairs = sorted(expected_pairs(arm))
        bench = '[16:00:00] bench %s (bin-new depth 0%s) load: 1.2 1.3 1.4' % (tag, (' env ' + ' '.join(pairs)) if (pairs and env) else '')
        lines = [bench, mk(tag, tps)]
        if not info:
            return lines + ['KNOBPROOF tag=%s %s' % (tag, KEPT_LINE)]
        vals = {}
        for fname, rx, exp in FAMILIES:
            e = exp(arm, '5')
            if wrong is not None and fname == wrong:
                e = {'true': 'false', 'false': 'true', '5': '9', '0': '60'}.get(e, e)
                if e is None:
                    e = '7'
            if e is not None:
                vals[fname] = INFO[fname] % e
        dump = ' ; '.join([KEPT_LINE] + [vals[f] for f, _ in [(x[0], x) for x in FAMILIES] if f in vals])
        return lines + ['KNOBPROOF tag=%s %s' % (tag, dump)]

    def base(plain_tps, arm_tps, info=True, wrong=None, env=True):
        ls = ['ab rc=0', '[16:00:00] done (failed arms: 0)',
              '[16:00:00] settle: 1500s (>= 1500s, load 1.2 < 1.5); thermal record: No x;',
              '[16:20:00] end of the timed phase: load: 1.20 1.30 1.40; thermal record: No x;',
              'RAWRESULT result-warmup-sweep INKLING2_RESULT %s' % json.dumps(
                  {'tag': 'warmup-sweep', 'depth': '7', 'reps': 3, 'median_tps': 90.0, 'ids_sha': [F.REF_ID], 'tokens': []})]
        for i, t in enumerate(plain_tps):
            tag = PLAIN if i == 0 else '%s-r%d' % (PLAIN, i + 1)
            ls += run(tag, None, t, info=info, env=env)
        for name, _ in ARMS:
            for i, t in enumerate(arm_tps(name)):
                tag = 'sweep-x-%s-d0%s' % (name, '' if i == 0 else '-r2')
                ls += run(tag, name, t, info=info, env=env, wrong=wrong[2] if (wrong and (name, i) == wrong[:2]) else None)
        return ls

    P = 42.2

    def same(name):
        return [P, P]

    # case 1: ncb2 clears the bar with every proof observable -> CANDIDATE, MEASURED
    ls = base([P] * PLAIN_RUNS, lambda n: [43.4, 43.3] if n == 'ncb2' else same(n))
    o = read_for(ls, jid='job_test', node='macstudio-4f19n3', n=9)
    assert o['state'] == 'MEASURED', (o['state'], state_why(o))
    assert o['hypothesis']['result'] == 'candidate' and o['hypothesis']['arm'] == 'ncb2', o['hypothesis']
    assert all(o['observable'].values()) and not o['not_proven'] and o['control_band']['ok'], (o['observable'], o['not_proven'])
    assert len(o['rows']) == 17 and all(r['runs'] == 2 for r in o['rows'][1:]), [(r['arm'], r['runs']) for r in o['rows']]
    # case 2: the server log carries NO init line -> every family waived, the arms stand on P1, still MEASURED
    o2 = read_for(base([P] * PLAIN_RUNS, lambda n: [43.4, 43.3] if n == 'ncb3' else same(n), info=False), jid='j2', node='n', n=9)
    assert o2['state'] == 'MEASURED' and o2['hypothesis']['arm'] == 'ncb3', (o2['state'], state_why(o2))
    assert len(o2['waived']) == 5 and not o2['not_proven'], (o2['waived'], o2['not_proven'])
    # case 3: noconc prints `use concurrency = true` although observable -> NOT PROVEN (wrong=(arm, run index, family)), excluded
    o3 = read_for(base([P] * PLAIN_RUNS, lambda n: [30.0, 30.1] if n == 'noconc' else same(n), wrong=('noconc', 0, 'use concurrency')),
                  jid='j3', node='n', n=9)
    assert o3['state'] == 'MEASURED' and o3['not_proven'] == ['noconc'], (o3['state'], o3['not_proven'])
    assert all(r['arm'] != 'noconc' for r in o3['ranked']) and o3['hypothesis']['result'] == 'no candidate'
    # case 4: the control out of band -> INVALID, not read
    o4 = read_for(base([P] * PLAIN_RUNS, lambda n: [43.5, 43.6] if n == 'base' else same(n)), jid='j4', node='n', n=9)
    assert o4['state'] == 'INVALID', (o4['state'], state_why(o4))
    # case 5: a missing run, a wrong id, a failed arm, a plain run without its env line -> INVALID
    o5 = read_for([s for s in ls if 'result-sweep-x-ncb2-d0 ' not in s], jid='j5', node='n', n=9)
    assert o5['state'] == 'INVALID', o5['state']
    o6 = read_for([s.replace(F.REF_ID, 'deadbeef') if 'result-sweep-d0 ' in s else s for s in ls], jid='j6', node='n', n=9)
    assert o6['state'] == 'INVALID', o6['state']
    o7 = read_for([s.replace('failed arms: 0', 'failed arms: 1') for s in ls], jid='j7', node='n', n=9)
    assert o7['state'] == 'INVALID', o7['state']
    o8 = read_for([s.replace('] bench sweep-d0-r3 (bin-new depth 0 env GGML_METAL_C6_DISPATCH=1)', '] bench sweep-d0-r3 (bin-new depth 0')
                   for s in ls], jid='j8', node='n', n=9)
    assert o8['state'] == 'INVALID' and o8['plain_proof'], (o8['state'], o8['plain_proof'])
    # case 6: a knob run whose bench line lacks its knob -> NOT PROVEN; the n_cb family observed only in the ncb arms
    o9 = read_for([s.replace(' env GGML_METAL_C6_DISPATCH=1 GGML_METAL_N_MAIN_MIN=1024)', ' env GGML_METAL_C6_DISPATCH=1)')
                   if 'bench sweep-x-nmm1024-d0 ' in s else s for s in ls], jid='j9', node='n', n=9)
    assert o9['state'] == 'MEASURED' and o9['not_proven'] == ['nmm1024'], (o9['state'], o9['not_proven'])
    # case 7: nothing clears the bar -> NO CANDIDATE, the class closes
    o10 = read_for(base([P] * PLAIN_RUNS, lambda n: [P + 0.3, P + 0.4] if n == 'nmf3' else same(n)), jid='j10', node='n', n=9)
    assert o10['hypothesis']['result'] == 'no candidate' and o10['best']['arm'] == 'nmf3', o10['hypothesis']
    render(o)
    print('selftest: 10 cases pass (candidate; P2 all waived when no init line is carried; a wrong observable line NOT PROVEN; '
          'control out of band, a missing run, wrong ids, a failed arm, a plain run without env -> INVALID; a missing knob pair NOT '
          'PROVEN; no candidate)')


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    if '--selftest' in sys.argv:
        selftest()
        return 0
    if '--log' in sys.argv:
        path = sys.argv[sys.argv.index('--log') + 1]
        render(read_for(ablog.lines(path), explicit=True))
        return 0
    assert len(args) == 1 and re.fullmatch(r'[0-9]+[a-z]?', args[0]), __doc__
    n = args[0]
    j, is_rerun = F.job_of(n)
    assert j is not None, 'no job of round c%s in fleet-jobs-all.json (regenerate the lab view with all statuses first)' % n
    ls = ablog.lines('%s%s.log' % (L, j['id']))
    o = read_for(ls, jid=j['id'], node=j.get('machine_node') or j.get('node') or j.get('machine'), is_rerun=is_rerun, n=n)
    render(o)
    if '--write' in sys.argv:
        write(o, j, n)
    return 0


if __name__ == '__main__':
    sys.exit(main())
