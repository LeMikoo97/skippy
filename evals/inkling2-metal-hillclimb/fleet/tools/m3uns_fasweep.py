#!/usr/bin/python3
"""m3uns_fasweep.py - read the depth-0 FA vec decode-configuration sweep of the M3 Ultra climb (Round 34, climb round c5).

usage: m3uns_fasweep.py <round> [--write]   the job 'skippy-inkling2-m3uns-c<round>-m3ultra-<bundle>' (a round label may carry a
                                              letter suffix - 5b is c5 re-registered with the proof dump widened; its re-run when one exists);
                                              --write also puts record/results/<result file>.json (never over an existing file)
       m3uns_fasweep.py --log <path>         an explicit log (a local gate's, for the shape): printed, never written
       m3uns_fasweep.py --selftest           built cases; no log and no record is read

The round is Part A "Round 34, climb round c5" of record/FLEET.md, read AS REGISTERED. It is a SWEEP: no A/B arm, no baseline
arm, no verdict; the standing number does not move. Runs of the job (one binary, arms differ by one env leaf):
    warmup-sweep (depth 7) | the settle | the plain arm sweep-d0[-rN] (no extra environment: the table's own configuration)
    | sweep-x-ne1-d0[-r2] (GGML_METAL_FA_VEC_CFG=1,1) | sweep-x-ne2-d0[-r2] (1,2) | sweep-x-ne4-d0[-r2] (1,4, the CONTROL)
Readings (from the job log only):
    per arm  the median tok/s of each run, the arm mean, its spread (max - min over the mean), and the difference of the arm's
             mean against the plain arm's mean, in pct and in ms of token time (T = 1000 / tok/s);
    proof    every FA_VEC_PICK line of the log, grouped by (cfg, src): a run prints one line per distinct shape key, and the
             line carries the RESOLVED configuration, so an arm whose own configuration never reached the pipeline is reported
             as NOT FIRED and excluded from the ranking - never counted as a slow configuration. The cfg value names the arm
             (ne1 1,1 / ne2 1,2 / ne4 1,4) and src=knob vs src=table separates ne4 from the plain arm's own (1,4);
    bound    the c3 rank-2 bound (FLASH_ATTN_EXT 1.833 ms raw / 1.191 ms corrected per token = 48 launches at 38.18 us) and
             the arm's saving expressed against it (INFERRED);
    control  ne4 is the table's own configuration forced through the knob: outside +-1.0 pct of the plain arm the round is
             INVALID (caveat (iii) of the registration), never read.
Hypothesis (registered): at least one of ne1 and ne2 lifts its arm's depth-0 mean by >= 1.0 pct over the plain arm's -> CANDIDATE
    (it goes to c6's paired A/B as this family's decode row); otherwise NO CANDIDATE and the row's decode domain is closed.
Validity (registered): V1 rc = 0, `done (failed arms: 0)`, no FATAL; V2 the warm-up and all four arms present with their runs and
    the ids line 280359ac9279c7e0 in every run; the plain arm prints FA_VEC_PICK src=table cfg=1,4; each knob arm prints its own
    cfg with src=knob; V3 (the settle and the load at the end of the timed phase) is reported. INVALID -> the ONE `jy rerun`;
    invalid twice -> NOT MEASURED.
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
NAME = 'skippy-inkling2-m3uns-c%s-m3ultra-'
KIND = 'm3uns-fasweep'
REF_ID = '280359ac9279c7e0'
PLAIN = 'sweep-d0'
ARMS = [('ne1', (1, 1)), ('ne2', (1, 2)), ('ne4', (1, 4))]
CONTROL = 'ne4'
BAR_PCT = 1.0                      # the registered hypothesis line
CONTROL_PCT = 1.0                  # caveat (iii): the control must reproduce the plain arm within +-1.0 pct
KEYS_PER_PROCESS = 6               # the patch prints once per distinct key; the c5 gate logged six per run
C3 = {'kind': 'FLASH_ATTN_EXT node_89 (rank 2 of the c3 table)', 'T_ms': 24.792, 'raw_ms': 1.833, 'corrected_ms': 1.191,
      'launches': 48, 'mean_us': 38.18, 'raw_share_pct': 7.4, 'corrected_share_pct': 4.8}
RAW = re.compile(r'^RAWRESULT result-(\S+) INKLING2_RESULT (\{.*\})$')
TAG = re.compile(r'(?:KNOBPROOF tag=(\S+)|GATE_(?:LINE|RECORDS) (\S+)) ')
PICK = re.compile(r'FA_VEC_PICK family=(\d+) dtype=(\d+) dk=(\d+) dv=(\d+) '
                  r'ne11_b=(\d+) ne01_b=(\d+) cfg=(\d),(\d) src=(\S+)')
SETTLE = re.compile(r'^\[\d\d:\d\d:\d\d\] settle: (.*)$')
LOADEND = re.compile(r'^\[\d\d:\d\d:\d\d\] end of the timed phase: load: (.*)$')


def r2(x):
    return round(float(x), 2)


def spread(vals):
    return (max(vals) - min(vals)) / statistics.mean(vals) * 100.0


def arm_tags(tags, plain=False, name=None):
    """Every run of one arm present in the log. ALL runs are taken - a subset would be a cherry-pick."""
    if plain:
        rx = re.compile(r'^' + re.escape(PLAIN) + r'(-r\d+)?$')
    else:
        rx = re.compile(r'^sweep-x-' + re.escape(name) + r'-d0(-r\d+)?$')
    return sorted([t for t in tags if rx.match(t)], key=lambda t: (len(t), t))


def pick_key(p):
    return (p['ne11_b'], p['ne01_b'])


def cfg_of(p):
    return (p['q'], p['ne'])


def read_for(ls, jid=None, node=None, is_rerun=False, n=None, explicit=False):
    o = {'kind': KIND, 'round': n, 'job': jid, 'node': node, 'rerun': is_rerun, 'explicit_log': explicit,
         'c3': C3, 'arms_registered': [a for a, _ in ARMS], 'bar_pct': BAR_PCT, 'control_pct': CONTROL_PCT}
    recs, order, picks = {}, [], []
    for s in ls:
        m = RAW.match(s)
        if m:
            recs[m.group(1)] = json.loads(m.group(2))
            order.append(m.group(1))
            continue
        m = PICK.search(s) if 'FA_VEC_PICK' in s else None
        if m:
            # a dump line may carry SEVERAL picks (the c5b dump joins one process's six shape keys with ' ; '), so every
            # occurrence on the line is read, all under the line's own run tag
            mt = TAG.search(s)
            tag = (mt.group(1) or mt.group(2)) if mt else None
            for m in PICK.finditer(s):
                picks.append({'tag': tag, 'family': int(m.group(1)), 'dtype': int(m.group(2)), 'dk': int(m.group(3)),
                              'dv': int(m.group(4)), 'ne11_b': int(m.group(5)), 'ne01_b': int(m.group(6)),
                              'q': int(m.group(7)), 'ne': int(m.group(8)), 'src': m.group(9)})
    o['run_tags'] = order
    o['picks'] = picks
    o['families'] = sorted({p['family'] for p in picks})
    o['dtypes'] = sorted({p['dtype'] for p in picks})
    o['head'] = sorted({(p['dk'], p['dv']) for p in picks})
    # V1
    o['v1'] = [('ab rc=0', any(s.strip() == 'ab rc=0' for s in ls)),
               ('failed arms 0', sum(1 for s in ls if s.endswith('] done (failed arms: 0)')) == 1),
               ('no FATAL', not any(s.startswith('FATAL') or '] FATAL' in s for s in ls))]
    # V2
    checks = []
    plain = arm_tags(order, plain=True)
    named = [(name, arm_tags(order, name=name), cfg) for name, cfg in ARMS]
    o['arms'] = [('plain', plain)] + [(name, tags) for name, tags, _ in named]
    o['missing'] = [name for name, tags, _ in named if len(tags) != 2]
    checks.append(('warmup-sweep present', 'warmup-sweep' in recs))
    checks.append(('the plain arm has its runs', len(plain) >= 1))
    checks.append(('each knob arm has two runs', not o['missing']))
    stray = [t for t in order if t != 'warmup-sweep' and not any(t in tags for _, tags in o['arms'])]
    checks.append(('no run outside the four arms', not stray))
    o['stray'] = stray
    checks.append(('the reference ids in every run', all(recs[t].get('ids_sha') == [REF_ID] for t in recs)))
    checks.append(('depth 0 on every arm run', all(recs[t].get('depth') == '0' for t in order if t != 'warmup-sweep')))
    # the proofs, grouped by (cfg, src)
    groups = {}
    for p in picks:
        groups.setdefault((cfg_of(p), p['src']), []).append(p)
    o['proof_groups'] = [{'cfg': list(k[0]), 'src': k[1], 'lines': len(v),
                          'decode_keys': sorted({pick_key(x) for x in v if x['ne01_b'] == 0}),
                          'buckets': sorted({x['ne11_b'] for x in v}),
                          'runs_inferred': round(len(v) / float(KEYS_PER_PROCESS), 2)} for k, v in sorted(groups.items())]
    plain_table = [p for p in picks if p['src'] == 'table' and cfg_of(p) == (1, 4) and p['ne01_b'] == 0]
    checks.append(('the plain arm resolves src=table cfg=1,4 at decode', bool(plain_table) or explicit))
    fired = {}
    for name, cfg in ARMS:
        hit = [p for p in picks if p['src'] == 'knob' and cfg_of(p) == cfg and p['ne01_b'] == 0]
        other = [p for p in picks if p['src'] == 'knob' and cfg_of(p) == cfg and p['ne01_b'] != 0]
        fired[name] = {'cfg': list(cfg), 'decode_lines': len(hit), 'batch_lines': len(other),
                       'decode_keys': sorted({pick_key(x) for x in hit}), 'fired': bool(hit)}
    o['fired'] = fired
    checks.append(('each knob arm reaches the pipeline with its own cfg (src=knob)',
                   all(fired[name]['fired'] for name, _ in ARMS)))
    o['v2'] = {'checks': checks}
    # V3
    st = [m.group(1) for s in ls for m in [SETTLE.match(s)] if m]
    ld = [m.group(1) for s in ls for m in [LOADEND.match(s)] if m]
    o['v3'] = {'settle': st[0] if st else None, 'load_end': ld[0] if ld else None}
    # the arms
    rows = []
    for name, tags in o['arms']:
        vals = [recs[t]['median_tps'] for t in tags if t in recs]
        row = {'arm': name, 'runs': len(vals), 'tps_runs': [r2(x) for x in vals]}
        if vals:
            row.update({'mean_tps': statistics.mean(vals), 'spread_pct': spread(vals) if len(vals) > 1 else None})
        if name != 'plain':
            row['fired'] = fired[name]['fired']
            row['cfg'] = list(dict(ARMS)[name])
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
        ranked = sorted([r for r in rows if r.get('runs') and r.get('fired') and r['arm'] != 'plain'],
                        key=lambda r: -r['mean_tps'])
        o['ranked'] = ranked
        o['best'] = ranked[0] if ranked else None
    # the control, then the hypothesis, as registered
    ctrl = next((r for r in rows if r['arm'] == CONTROL), None)
    # the control's band is about the NUMBER, not the proof: when the proof is missing the round is already
    # INVALID by V2, and reporting the control as out of band would misstate the cause
    control_ok = bool(ctrl and ctrl.get('runs') and 'delta_pct' in ctrl and abs(ctrl['delta_pct']) <= CONTROL_PCT)
    o['control'] = {'arm': CONTROL, 'delta_pct': r2(ctrl['delta_pct']) if ctrl and 'delta_pct' in ctrl else None,
                    'ok': control_ok, 'line_pct': CONTROL_PCT}
    win = None
    for r in o.get('ranked') or []:
        if r['arm'] in ('ne1', 'ne2') and r.get('delta_pct', -999) >= BAR_PCT:
            win = r
            break
    o['hypothesis'] = {'bar_pct': BAR_PCT, 'result': 'candidate' if win else 'no candidate',
                       'arm': None if not win else win['arm'],
                       'delta_pct': None if not win else r2(win['delta_pct'])}
    o['bound'] = {'kind': C3['kind'], 'raw_ms_per_token': C3['raw_ms'], 'corrected_ms_per_token': C3['corrected_ms'],
                  'launches_per_token': C3['launches'], 'mean_us_per_launch': C3['mean_us'],
                  'note': ('INFERRED: the arm\'s saving in ms of token time against the c3 bound of this kind; a saving above the '
                           'raw bound means the configuration moved more than this kind or the plain arm drifted')}
    o['state'] = state(o)
    return o


def state(o):
    if not all(ok for _, ok in o['v1']) or not all(ok for _, ok in o['v2']['checks']):
        return 'INVALID'
    if not o['control']['ok']:
        return 'INVALID'
    return 'MEASURED'


def state_why(o):
    bad = [k for k, ok in o['v1'] if not ok] + [k for k, ok in o['v2']['checks'] if not ok]
    if not o['control']['ok']:
        bad.append('the control arm is outside +-%s pct of the plain arm' % CONTROL_PCT)
    return '; '.join(bad) if bad else 'every registered check holds'


def f3(x):
    return '%.3f' % x


def render(o):
    if o.get('explicit_log'):
        print('source: an explicit log (shape only) - not a measurement')
    if o.get('job'):
        print('job %s round c%s on %s%s' % (o['job'], o.get('round') or '-', o['node'] or '-',
                                            ' (a re-run)' if o.get('rerun') else ''))
    print('STATE: %s (%s)' % (o['state'], state_why(o) if o['state'] == 'INVALID'
                              else 'a sweep - no verdict; the standing number does not move'))
    print('runs read: %d (%s)' % (len(o['run_tags']), '; '.join('%s: %d' % (lab, len(t)) for lab, t in o['arms'])))
    print('resolved on this device: family %s, KV dtype %s, head %s' % (
        o['families'] or '?', o['dtypes'] or '?', o['head'] or '?'))
    p = o.get('plain')
    if p:
        print('plain arm: %d runs %s -> mean %s tok/s, spread %s pct, T %s ms/token' % (
            p['runs'], p['tps_runs'], r2(p['mean_tps']), f3(p['spread_pct'] or 0), f3(o['plain_T_ms'])))
    print('%-6s %-8s %4s %20s %8s %8s %9s %10s %s' % ('arm', 'cfg', 'runs', 'median tok/s per run', 'mean',
                                                      'spread%', 'delta%', 'delta ms', 'fired'))
    for name, tags in o['arms']:
        row = next(x for x in o['rows'] if x['arm'] == name)
        cfg = 'table' if name == 'plain' else '%d,%d' % tuple(dict(ARMS)[name])
        print('%-6s %-8s %4s %20s %8s %8s %9s %10s %s' % (
            name, cfg, row.get('runs', 0), ','.join(str(x) for x in row.get('tps_runs', [])),
            r2(row.get('mean_tps', 0)), f3(row['spread_pct']) if row.get('spread_pct') is not None else '-',
            ('%+.3f' % row['delta_pct']) if 'delta_pct' in row else 'plain',
            ('%+.3f' % row['delta_ms']) if 'delta_ms' in row else '-',
            'plain' if name == 'plain' else ('yes' if row.get('fired') else 'NOT FIRED')))
    not_fired = [name for name, _ in ARMS if not o['fired'][name]['fired']]
    if not_fired:
        print('NOT FIRED (excluded from the ranking): %s' % ', '.join(not_fired))
    for g in o['proof_groups']:
        print('proof cfg=%d,%d src=%-5s lines=%-3d buckets=%s decode keys=%s (runs inferred %s)' % (
            g['cfg'][0], g['cfg'][1], g['src'], g['lines'], g['buckets'], g['decode_keys'], g['runs_inferred']))
    c = o['control']
    print('control (%s, the table\'s own configuration forced through the knob): delta %s pct -> %s (line +-%s pct)%s' % (
        c['arm'], c['delta_pct'], 'inside the band' if c['ok'] else 'OUT OF BAND - the round is INVALID, not read',
        c['line_pct'], '' if o['fired'][c['arm']]['fired'] else ' [its own proof line is MISSING: %s]' % 'not fired'))
    h = o['hypothesis']
    if o['state'] == 'INVALID':
        print('hypothesis (registered, bar %s pct): NOT READ - the round is INVALID as registered (the arm numbers '
              'above are EVIDENCE ONLY, never a decision)' % h['bar_pct'])
    else:
        print('hypothesis (registered, bar %s pct): %s%s' % (
            h['bar_pct'], h['result'].upper(),
            '' if not h['arm'] else ' - %s at %+.3f pct' % (h['arm'], h['delta_pct'])))
    b = o['bound']
    print('bound (INFERRED, c3 rank 2): %s = %s ms raw / %s ms corrected per token; %d launches at %s us' % (
        b['kind'], b['raw_ms_per_token'], b['corrected_ms_per_token'], b['launches_per_token'], b['mean_us_per_launch']))
    if o.get('best'):
        print('the best arm\'s saving (%s ms) against the bound (%s raw): %s' % (
            f3(o['best']['delta_ms']), b['raw_ms_per_token'],
            'within it (INFERRED: the configuration moved this kind)'
            if abs(o['best']['delta_ms']) <= b['raw_ms_per_token']
            else 'above it (INFERRED: more than this kind, or the plain arm drifted)'))
    print('V1: ' + '; '.join('%s=%s' % (k, 'ok' if ok else 'FAIL') for k, ok in o['v1']))
    print('V2: ' + '; '.join('%s=%s' % (k, 'ok' if ok else 'FAIL') for k, ok in o['v2']['checks']))
    print('V3: settle %s | load at the end of the timed phase: %s' % (
        (o['v3']['settle'] or 'no settle line')[:150], o['v3']['load_end'] or 'no load line'))


def job_of(n):
    p = ROOT + '/fleet-jobs-all.json'
    js = json.load(open(p)) if os.path.exists(p) else []
    js = [j for j in js if j['name'].startswith(NAME % n)]
    reruns = [j for j in js if j.get('rerun_of')]
    if reruns:
        return reruns[-1], True
    return (js[0], False) if js else (None, False)


def result_name(j, n):
    bid = j['name'].rsplit('-', 1)[-1]
    return 'm3uns-c%s-m3ultra-%s.json' % (n, bid)


def write(o, j, n):
    assert not o['explicit_log'] and o['job'], 'only a job is written'
    name = result_name(j, n)
    path = R + name
    assert not os.path.exists(path), 'the result file exists: never overwrite (%s)' % name
    raw = open('%s%s.log' % (L, j['id']), 'rb').read()
    o = dict(o)
    o.update({'job': j['id'], 'job_name': j['name'], 'machine': j.get('machine'), 'created_at': j.get('created_at'),
              'started_at': j.get('started_at'), 'ended_at': j.get('ended_at'), 'rerun_of': j.get('rerun_of'),
              'source_log': 'job-logs/%s.log' % j['id'], 'log_bytes': len(raw),
              'log_sha256': hashlib.sha256(raw).hexdigest(), 'result_file': name,
              'candidate': 'the c1 tree (c1d8ffcd + the fourteen Metal-side patches, tree 07e94090) + the FA vec '
                           'measurement switch dspark-favec-knob.patch; no kernel change, no table row change'})
    for k in ('plain', 'ranked', 'best'):
        if k in o and o[k] is None:
            del o[k]
    open(path, 'w').write(json.dumps(o, indent=1, sort_keys=True, default=str) + '\n')
    print('wrote %s' % path)
    return name


def selftest():
    def mk(tag, tps, reps=3):
        rec = {'tag': tag, 'depth': '0', 'reps': reps, 'median_tps': tps, 'min_tps': tps, 'max_tps': tps,
               'ids_sha': [REF_ID], 'tokens': []}
        return ['RAWRESULT result-%s INKLING2_RESULT %s' % (tag, json.dumps(rec))]

    def pk(*keys):  # one process's six lines: (cfg, src) over the six shape keys the gate logged
        cfg, src = keys
        rows = [(0, 0), (0, 1), (1, 0), (1, 3), (2, 0), (2, 3)]
        return ['FA_VEC_PICK family=9 dtype=2 dk=128 dv=128 ne11_b=%d ne01_b=%d cfg=%d,%d src=%s' % (
            b1, b0, cfg[0], cfg[1], src) for b1, b0 in rows]

    def wm(tps):
        rec = {'tag': 'warmup-sweep', 'depth': '7', 'reps': 3, 'median_tps': tps, 'min_tps': tps, 'max_tps': tps,
               'ids_sha': [REF_ID], 'tokens': []}
        return ['RAWRESULT result-warmup-sweep INKLING2_RESULT %s' % json.dumps(rec)]

    def base(plain_tps, arm_tps, control_tps=40.0, knob_proof=False):
        """knob_proof: the real spec's dump prints ONE line per run - `KNOBPROOF tag=<run> ` then the process's six keys
        joined by ' ; ' (the c5b log's own format, 78 picks in 13 lines)."""
        def pre(tag, lines):
            return ['KNOBPROOF tag=%s %s' % (tag, ' ; '.join(lines))] if knob_proof else lines
        ls = ['ab rc=0', '[16:00:00] done (failed arms: 0)',
              '[16:00:00] settle: 1500s (>= 1500s, load 1.2 < 1.5); thermal record: No x;',
              '[16:20:00] end of the timed phase: load: 1.20 1.30 1.40; thermal record: No x;']
        ls += wm(90.0)
        for i, t in enumerate(plain_tps):
            tag = PLAIN if i == 0 else '%s-r%d' % (PLAIN, i + 1)
            ls += mk(tag, t)
            # the plain arm's own proof: the table decides, bucket 0 gives the baseline (1,1)
            ls += pre(tag, pk((1, 4), 'table')[:2] + pk((1, 4), 'table')[2:])
        for name, tps in arm_tps:
            cfg = dict(ARMS)[name]
            for i, t in enumerate(tps):
                tag = 'sweep-x-%s-d0%s' % (name, '' if i == 0 else '-r2')
                ls += mk(tag, t)
                ls += pre(tag, pk(cfg, 'knob'))
        return ls

    # case 1: ne2 clears the bar -> CANDIDATE, MEASURED
    ls = base([40.30, 40.35, 40.28], [('ne1', [40.10, 40.20]), ('ne2', [41.10, 41.20]), ('ne4', [40.30, 40.34])])
    o = read_for(ls, jid='job_test', node='macstudio-4f19n3', n=5)
    assert o['state'] == 'MEASURED', (o['state'], state_why(o))
    assert o['hypothesis']['result'] == 'candidate' and o['hypothesis']['arm'] == 'ne2', o['hypothesis']
    assert o['control']['ok'], o['control']
    # case 2: an arm's knob never reached the pipeline -> NOT FIRED, never ranked
    ls2 = [s for s in ls if 'cfg=1,2 src=knob' not in s]
    ls2 += pk((1, 2), 'table')
    o2 = read_for(ls2, jid='job_test2', node='n', n=5)
    assert any(r['arm'] != 'ne2' for r in o2['ranked']), [r['arm'] for r in o2['ranked']]
    assert o2['hypothesis']['result'] == 'no candidate', o2['hypothesis']
    # case 3: nothing clears the bar
    ls3 = base([40.30, 40.35, 40.28], [('ne1', [40.00, 40.10]), ('ne2', [40.20, 40.30]), ('ne4', [40.30, 40.34])])
    o3 = read_for(ls3, jid='job_test3', node='n', n=5)
    assert o3['hypothesis']['result'] == 'no candidate' and o3['state'] == 'MEASURED', o3['hypothesis']
    # case 4: the control out of band -> INVALID, not read
    ls4 = base([40.30, 40.35, 40.28], [('ne1', [40.00, 40.10]), ('ne2', [40.20, 40.30]), ('ne4', [41.90, 42.00])])
    o4 = read_for(ls4, jid='job_test4', node='n', n=5)
    assert o4['state'] == 'INVALID', (o4['state'], state_why(o4))
    # case 5: a missing run and a wrong id are INVALID
    o5 = read_for([s for s in ls if 'result-sweep-x-ne1-d0 ' not in s], jid='job_test5', node='n', n=5)
    assert o5['state'] == 'INVALID', o5['state']
    o6 = read_for([s.replace(REF_ID, 'deadbeef') if 'result-sweep-d0 ' in s else s for s in ls], jid='job_test6', node='n', n=5)
    assert o6['state'] == 'INVALID', o6['state']
    # case 7: the REAL log's format - each proof line carries the `KNOBPROOF tag=<run> ` prefix (the c5b dump); it must read
    # exactly as the unprefixed lines do (this is the defect that made the first read of job_cc3nmk01cea1gjc INVALID)
    ls7 = base([40.30, 40.35, 40.28], [('ne1', [40.10, 40.20]), ('ne2', [41.10, 41.20]), ('ne4', [40.30, 40.34])],
               knob_proof=True)
    o7 = read_for(ls7, jid='job_test7', node='n', n='5b')
    assert o7['state'] == 'MEASURED' and o7['hypothesis']['arm'] == 'ne2', (o7['state'], o7['hypothesis'])
    assert o7['picks'] and o7['picks'][0]['tag'] == PLAIN, o7['picks'][:1]
    print('selftest: 7 cases pass (candidate, not-fired exclusion, no candidate, control out of band, missing run, wrong ids, '
          'the KNOBPROOF tag=<run> prefix the real dump uses)')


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
    assert len(args) == 1 and re.fullmatch(r'[0-9]+[a-z]?', args[0]), __doc__
    n = args[0]
    j, is_rerun = job_of(n)
    assert j is not None, 'no job of round c%d in fleet-jobs-all.json' % n
    ls = ablog.lines('%s%s.log' % (L, j['id']))
    o = read_for(ls, jid=j['id'], node=j.get('node') or j.get('machine'), is_rerun=is_rerun, n=n)
    render(o)
    if '--write' in sys.argv:
        assert o['state'] == 'MEASURED' or '--force' in sys.argv, 'INVALID: nothing is written'
        write(o, j, n)
    return 0


if __name__ == '__main__':
    sys.exit(main())
