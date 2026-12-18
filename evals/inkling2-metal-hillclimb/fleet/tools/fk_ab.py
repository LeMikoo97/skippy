#!/usr/bin/python3
"""fk_ab.py - read a fusion round of the fused-kernel climb (CAMPAIGN.md): ONE job, six interleaved A/B pairs at depth 0.

usage: fk_ab.py <round> [--write]     the job 'skippy-inkling2-fk-<round>-m6-<bundle>' of fleet-jobs-all.json (its re-run when one exists);
                                      --write also puts record/results/<result file>.json (never over an existing file)
       fk_ab.py <round> --log <path>  an explicit log: printed, never written, never a measurement
       fk_ab.py --selftest            built cases; the real record is not read

The round (its entry in ROUNDS, written by the round's build tool before any submit): ONE binary = the standing bundle + the round's
patch (dormant unless its switch is set). Per repetition the harness runs
    old-d7 | new-ctrl-d7 | new-ctrl-d0 | new-<lab>-d7 | new-<lab>-d0 | old-d0
control = new-ctrl-d0 (the kept env), candidate = new-<lab>-d0 (the kept env + the switch). old-* is reported only.
THE RULE (CAMPAIGN.md, Measure): KEEP when the paired mean >= +1.0 pct, se <= max(0.3 pct, mean / 5), at least 5 of 6 pairs in
favour, AND the outputs match the control (the reference ids in every run; the local gate ran before the submit). Otherwise REJECT.
INVALID = the measurement broke (a missing arm, a missing proof, fewer than six clean pairs): fix the tool and re-run once.
What is checked, in the order of the output:
    V1      ab rc=0, done (failed arms: 0), no FATAL, 6 timed records per depth-0 arm, 3 repetitions per run, every run served by its
            binary at its depth, the kept env in every new run, the switch in the candidate runs only;
    proof   the candidate's own proof line(s) (ROUNDS[r]['proof_exact']: the distinct lines a candidate depth-0 run must carry, and no
            other run may) and the C6PROOF step (ROUNDS[r]['step']: the step_dispatches of control and candidate, when the round fixes them);
    V2      the reference ids in every run; V3 the settle and the end load (reported; 'lower bound (node busy)' when not clean);
    V4      the spread of every depth-0 arm <= 12 pct, ONE dipped run tolerated (excluded with its whole repetition, on clean records).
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
KIND = 'fk-ab'
REF_ID = '280359ac9279c7e0'
LIMIT = 0.12                      # V4: the spread of an arm (max - min) / mean
BAR_PCT = 1.0
SUFFIXES = ['', '-r2', '-r3', '-r4', '-r5', '-r6']
KEEP = ['GGML_METAL_C6_DISPATCH=1', 'GGML_METAL_MUL_MV_SMALL_K=128', 'GGML_METAL_MUL_MV_NSG=1']   # the kept env of the standing bundle
DEAD = ('failed', 'cancelled', 'canceled', 'error', 'timeout', 'lost', 'dead')
BENCH = re.compile(r'\] bench (\S+) \((\S+) depth (\d+)([^\n]*)\) load:')
RAW = re.compile(r'^RAWRESULT result-(\S+) INKLING2_RESULT (\{.*\})$')
KNOB = re.compile(r'^KNOBPROOF tag=(\S+)\s*(.*?)\s*$')
C6 = re.compile(r'step_nodes=(\d+) step_dispatches=(\d+) step_elided=(\d+)(?: step_c6_groups=\d+ step_c6_elided=\d+ step_chunks=(\d+))?')
SETTLE_OK = re.compile(r'\] settle: (\d+)s after the build \(>= (\d+)s, 1-min load ([0-9.]+) < ([0-9.]+)\); thermal record: (.*)$')
SETTLE_GAVE_UP = re.compile(r'\] settle: stopped waiting after (\d+)s \(1-min load ([0-9.]+), limit ([0-9.]+)\); thermal record: (.*)$')
END_LINE = re.compile(r'\] end of the timed phase: load: ([0-9.]+) ([0-9.]+) ([0-9.]+); thermal record: (.*)$')

# the rounds: filled by each round's build tool (recovery-src/fk_rounds.json is merged in at import; this dict is the built-in set)
ROUNDS = {}


def load_rounds():
    p = ROOT + '/recovery-src/fk_rounds.json'
    if os.path.exists(p):
        ROUNDS.update(json.load(open(p)))


def r3(x):
    return round(float(x), 3)


def spread(vals):
    return (max(vals) - min(vals)) / statistics.mean(vals)


def robust(vals):
    """The record's robust mean: runs more than 10 % from the median run excluded."""
    med = statistics.median(vals)
    return statistics.mean([v for v in vals if abs(v / med - 1.0) <= 0.10])


def thermal_clean(text):
    clauses = [c.strip() for c in (text or '').split(';') if c.strip()]
    return bool(clauses) and all(c.startswith('No ') for c in clauses)


def env_has(env, token):
    """A switch is read as a whole whitespace-delimited item of the bench line's env list, never as the substring of another item."""
    return re.search(r'(?:^|\s)' + re.escape(token) + r'(?=\s|$)', env) is not None


def pair_stats(new, ref):
    """Paired per-run gains of `new` against `ref` (run rK against run rK), both {suffix: tok/s}."""
    gains = [100.0 * (new[s] / ref[s] - 1.0) for s in sorted(new) if s in ref]
    g = {'n': len(gains), 'mean_pct': r3(statistics.mean(gains)) if gains else None,
         'se_pct': r3(statistics.stdev(gains) / len(gains) ** 0.5) if len(gains) > 1 else None,
         'pairs_in_favour': sum(1 for x in gains if x > 0), 'pair_gains_pct': [r3(x) for x in gains]}
    g['robust_gain_pct'] = r3(100.0 * (robust(list(new.values())) / robust(list(ref.values())) - 1.0)) if new and ref else None
    g['se_limit_pct'] = None if g['mean_pct'] is None else r3(max(0.3, abs(g['mean_pct']) / 5.0))
    return g


def read_for(ls, rd, jid=None, node=None, is_rerun=False, explicit=False):
    """The reading of one log: the job's lines (prefixes stripped)."""
    lab = rd['label']
    pre = {'ctrl_d0': 'new-ctrl-d0', 'fx_d0': 'new-%s-d0' % lab, 'old_d0': 'old-d0',
           'ctrl_d7': 'new-ctrl-d7', 'fx_d7': 'new-%s-d7' % lab, 'old_d7': 'old-d7'}
    cells = ['ctrl_d0', 'fx_d0', 'old_d0', 'ctrl_d7', 'fx_d7', 'old_d7']
    d0 = [c for c in cells if c.endswith('d0')]
    out = {'kind': KIND, 'round': rd['round'], 'job': jid, 'node': node, 'is_rerun': is_rerun, 'explicit_log': explicit,
           'decision_pair': '%s vs %s' % (pre['fx_d0'], pre['ctrl_d0']), 'bar_pct': BAR_PCT, 'mechanism': rd['mechanism'],
           'switch': rd['switch'], 'hypothesis': rd.get('hypothesis'), 'bound': rd.get('bound'), 'patch': rd.get('patch')}
    recs, order = {}, []
    for s in ls:
        m = RAW.match(s)
        if m:
            try:
                recs[m.group(1)] = json.loads(m.group(2))
            except ValueError:
                pass
            order.append(m.group(1))
    out['run_tags'] = order
    knob = {}
    for s in ls:
        m = KNOB.match(s)
        if m:
            knob[m.group(1)] = [x.strip() for x in m.group(2).split(' ; ') if x.strip()]
    # ---- the arms
    arms = {c: {} for c in cells}
    for t in order:
        for c in cells:
            if t.startswith(pre[c]):
                sfx = t[len(pre[c]):]
                if sfx in SUFFIXES and (c.endswith('d0') or not t.endswith('-d0')):
                    arms[c][sfx] = recs[t].get('median_tps')
    out['runs'] = arms
    bench, fatal, rc, done = {}, [], [], []
    for s in ls:
        m = BENCH.search(s)
        if m:
            bench[m.group(1)] = (m.group(2), m.group(3), m.group(4).strip())
        if 'FATAL' in s:
            fatal.append(s[:200])
        if s.strip().startswith('ab rc='):
            rc.append(s.strip())
        if 'done (failed arms: ' in s:
            done.append(s.strip())
    # ---- the proof
    proof = {}
    for t, items in knob.items():
        pl = [x for x in items if rd['proof_prefix'] in x]
        c6 = []
        for x in items:
            if x.startswith('C6PROOF'):
                m = C6.search(x)
                c6.append(None if m is None else {'step_nodes': int(m.group(1)), 'step_dispatches': int(m.group(2)), 'step_elided': int(m.group(3)),
                                                 'step_chunks': (int(m.group(4)) if m.group(4) else None)})
        proof[t] = {'lines': pl, 'distinct': sorted(set(pl)), 'c6': c6, 'step': c6[0] if c6 and c6[0] else None}
    out['proof'] = {t: {'proof_lines': len(v['lines']), 'proof_distinct': v['distinct'], 'step': v['step']} for t, v in proof.items()}
    missing, bad = [], []
    for c in cells:
        for s in arms[c]:
            t = pre[c] + s
            if t not in knob:
                missing.append(t)
                continue
            d = proof[t]['distinct']
            want = rd['proof_exact'] if c in ('fx_d0', 'fx_d7') else []
            if d != want:
                bad.append('%s: proof lines %s (expected %s)' % (t, d or 'none', want or 'none'))
    for c in d0:
        for s in arms[c]:
            t = pre[c] + s
            st = (proof.get(t) or {}).get('step')
            if c != 'old_d0' and not st:
                bad.append('%s: no C6PROOF step line' % t)
    step_ok = None
    if rd.get('step'):
        st = rd['step']
        cs = [(proof.get(pre['ctrl_d0'] + s) or {}).get('step') for s in arms['ctrl_d0']]
        fs = [(proof.get(pre['fx_d0'] + s) or {}).get('step') for s in arms['fx_d0']]
        step_ok = (bool(cs) and bool(fs) and all(x is not None for x in cs + fs) and
                   all(x['step_dispatches'] == st['ctrl'] for x in cs if x) and all(x['step_dispatches'] == st['fx'] for x in fs if x)
                   and (st.get('ctrl') is None or st.get('fx') is None or st['ctrl'] - st['fx'] == st.get('removed', st['ctrl'] - st['fx'])))
        ch = st.get('chunks')
        if step_ok and ch:
            step_ok = (all(x['step_chunks'] == ch['ctrl'] for x in cs if x) and all(x['step_chunks'] == ch['fx'] for x in fs if x)
                       and ch['ctrl'] - ch['fx'] == ch.get('removed', ch['ctrl'] - ch['fx']))
            if not step_ok:
                bad.append('the C6PROOF step_chunks of control %s / candidate %s differ from the registered %s' % (
                    sorted(x['step_chunks'] for x in cs if x), sorted(x['step_chunks'] for x in fs if x), ch))
        if not step_ok:
            bad.append('the C6PROOF step_dispatches of control %s / candidate %s differ from the registered %s' % (
                sorted(x['step_dispatches'] for x in cs if x), sorted(x['step_dispatches'] for x in fs if x), st))
    reduction = sorted(((proof.get(pre['ctrl_d0'] + s) or {}).get('step', {}).get('step_dispatches') if (proof.get(pre['ctrl_d0'] + s) or {}).get('step') else None,
                        (proof.get(pre['fx_d0'] + s) or {}).get('step', {}).get('step_dispatches') if (proof.get(pre['fx_d0'] + s) or {}).get('step') else None)
                       for s in arms['ctrl_d0'])
    out['reduction'] = [{'ctrl_step_dispatches': a, 'fx_step_dispatches': b, 'removed': (a - b) if (a is not None and b is not None) else None} for a, b in reduction]
    # ---- V1
    sw = rd['switch']
    env_ok = all(((env_has(bench[pre[c] + s][2], sw)) == c.startswith('fx')) for c in cells for s in arms[c] if pre[c] + s in bench)
    keep_ok = all(all(env_has(bench[pre[c] + s][2], k) for k in KEEP) for c in cells if not c.startswith('old') for s in arms[c] if pre[c] + s in bench)
    v1 = [('ab rc=0', bool(rc) and rc[-1] == 'ab rc=0'),
          ('done (failed arms: 0)', bool(done) and done[-1].endswith('done (failed arms: 0)')),
          ('no FATAL line', not fatal),
          ('6 timed records per depth-0 arm', all(sorted(arms[c]) == SUFFIXES for c in d0)),
          ('3 repetitions per run', all(recs[t].get('reps') == 3 for t in order)),
          ('every run served by its binary at its depth',
           all(bench.get(pre[c] + s, ('', '', ''))[:2] == ('bin-old' if c.startswith('old') else 'bin-new', c[-1]) for c in cells for s in arms[c])),
          ('the kept env in every new run', keep_ok),
          ('the switch in the candidate runs only', env_ok)]
    out['v1'] = v1
    v1_ok = all(ok for _, ok in v1)
    # ---- V2 (the outputs match the control)
    ids = {t: sorted({x for x in (recs.get(t) or {}).get('ids_sha') or []}) for t in order}
    ids_ok = all(t in recs and ids[t] == [REF_ID] for t in order) and all(pre[c] + s in recs for c in cells for s in arms[c])
    out['v2'] = {'ids_per_run': ids, 'reference_in_every_run': ids_ok, 'runs_present': sorted(t for t in order if t in recs)}
    # ---- V3 (load)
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
                 'thermal_at_start': th_start[:300], 'thermal_at_end': th_end[:300]}
    # ---- V4: spreads with ONE tolerated dipped run (excluded with its whole repetition, on clean records only)
    dipped = {}
    for c in d0:
        vals = arms[c]
        d = []
        if len(vals) == 6:
            med = statistics.median(vals.values())
            for s, v in vals.items():
                others = [x for t, x in vals.items() if t != s]
                if v < 0.75 * med and len(others) == 5 and spread(others) <= LIMIT:
                    d.append(s)
        dipped[c] = d
    n_d = sum(len(v) for v in dipped.values())
    spreads = {c: (r3(spread(list(arms[c].values()))) if len(arms[c]) >= 2 else None) for c in d0}
    excl, after = None, None
    if all(v is not None and v <= LIMIT for v in spreads.values()):
        v4_ok = True
    elif n_d == 1 and clean:
        c = next(x for x in dipped if dipped[x])
        excl = (c, dipped[c][0])
        keep = {c2: {s: v for s, v in arms[c2].items() if s != excl[1]} for c2 in d0}
        after = {c2: r3(spread(list(keep[c2].values()))) for c2 in d0}
        v4_ok = all(v is not None and v <= LIMIT for v in after.values())
    else:
        v4_ok = False
    out['v4'] = {'spread_pct': {c: (None if v is None else r3(100.0 * v)) for c, v in spreads.items()}, 'dipped_runs': dipped,
                 'spread_after_exclusion_pct': None if after is None else {c: r3(100.0 * v) for c, v in after.items()},
                 'excluded_repetition': None if excl is None else {'arm': excl[0], 'suffix': excl[1]}, 'ok': v4_ok}
    proof_ok = not missing and not bad
    out['proof_missing'], out['proof_bad'], out['proof_ok'] = missing, bad, proof_ok
    out['label_note'] = 'lower bound (node busy)' if gave_up else None
    # ---- the paired gains
    skip = {excl[1]} if excl else set()
    kept = {c: {s: v for s, v in arms[c].items() if s not in skip} for c in d0}
    out['kept'] = kept
    out['n_kept'] = {c: len(kept[c]) for c in d0}
    out['means'] = {c: (r3(statistics.mean(kept[c].values())) if kept[c] else None) for c in d0}
    out['robust_means'] = {c: (r3(robust(list(kept[c].values()))) if kept[c] else None) for c in d0}
    out['arms'] = {c: {'n': len(kept[c]), 'mean_tps': out['means'][c], 'robust_mean_tps': out['robust_means'][c],
                       'runs': {pre[c] + s: v for s, v in kept[c].items()}} for c in d0}
    out['gain_d0'] = pair_stats(kept['fx_d0'], kept['ctrl_d0'])
    out['fx_vs_old_d0'] = pair_stats(kept['fx_d0'], kept['old_d0'])
    out['ctrl_vs_old_d0'] = pair_stats(kept['ctrl_d0'], kept['old_d0'])
    g7c, g7f = {s: v for s, v in arms['fx_d7'].items() if s not in skip}, {s: v for s, v in arms['ctrl_d7'].items() if s not in skip}
    out['gain_d7_reported_only'] = pair_stats(g7f, g7c) if (g7c and g7f) else None
    base_ok = v1_ok and v4_ok and proof_ok
    out['valid'] = base_ok and len(kept['fx_d0']) == 6 and len(kept['ctrl_d0']) == 6
    out['invalid_because'] = [k for k, ok in v1 if not ok] + ([] if v4_ok else ['V4 spread']) \
        + (['proof missing: ' + ', '.join(missing)] if missing else []) + bad \
        + ([] if len(kept['fx_d0']) == 6 and len(kept['ctrl_d0']) == 6 else ['fewer than six clean pairs'])
    # ---- the decision (CAMPAIGN.md): KEEP or REJECT; the outputs are part of the rule
    g = out['gain_d0']
    m, se, fav, nn = g['mean_pct'], g['se_pct'], g['pairs_in_favour'], g['n']
    if not out['valid'] or m is None:
        out['decision'], out['why'] = 'INVALID', None
    elif not ids_ok:
        out['decision'], out['why'] = 'REJECT', 'the outputs differ from the control'
    elif m >= BAR_PCT and se is not None and se <= g['se_limit_pct'] and fav >= 5 and nn == 6:
        out['decision'], out['why'] = 'KEEP', None
    else:
        why = []
        if m < BAR_PCT:
            why.append('the paired mean %s %% is below +1.0 %%' % r3(m))
        if se is None or se > g['se_limit_pct']:
            why.append('se %s %% is above the limit %s %%' % (se, g['se_limit_pct']))
        if fav < 5:
            why.append('%d of %d pairs in favour (5 required)' % (fav, nn))
        out['decision'], out['why'] = 'REJECT', '; '.join(why)
    return out


def state(o):
    tail = (' - ' + o['label_note']) if o.get('label_note') else ''
    if o['decision'] == 'INVALID':
        s = 'INVALID (%s)%s' % (', '.join(o['invalid_because']) or 'no reading', tail)
        if o['job']:
            s += (' - the ONE allowed re-run: `jy rerun %s`' % o['job']) if not o['is_rerun'] else ' - NOT MEASURED (invalid twice)'
        return s
    return o['decision'] + (' (' + o['why'] + ')' if o.get('why') else '') + tail


def render(o):
    f = lambda x: '-' if x is None else '%.3f' % x      # noqa: E731
    print('fused-kernel climb round %s (%s) - job %s%s - node %s - %s' % (
        o['round'], o['switch'], o['job'], ' (the re-run)' if o['is_rerun'] else '', o['node'], o['mechanism']))
    print('STATE: ' + state(o))
    g = o['gain_d0']
    print('DECISION depth 0, %s: paired gain %s pct (se %s, limit %s; %d of %d pairs in favour; pairs %s)' % (
        o['decision_pair'], f(g['mean_pct']), f(g['se_pct']), f(g['se_limit_pct']), g['pairs_in_favour'], g['n'], g['pair_gains_pct']))
    print('means depth 0: control %s | candidate %s | old %s tok/s (robust %s / %s)' % (
        f(o['means']['ctrl_d0']), f(o['means']['fx_d0']), f(o['means']['old_d0']), f(o['robust_means']['ctrl_d0']), f(o['robust_means']['fx_d0'])))
    for k, title in (('fx_vs_old_d0', 'reference: candidate against old-d0'), ('ctrl_vs_old_d0', 'reference: control against old-d0 (drift)'),
                     ('gain_d7_reported_only', 'reported only, depth 7: candidate against control')):
        gg = o.get(k)
        if gg:
            print('%s: paired gain %s pct (se %s; %d of %d pairs in favour)' % (title, f(gg['mean_pct']), f(gg['se_pct']), gg['pairs_in_favour'], gg['n']))
    print('bound (round-1 budget, instrumented us per step): %s' % json.dumps(o.get('bound'), sort_keys=True))
    print('proof: candidate lines per run %s' % {t: v['proof_distinct'] for t, v in sorted(o['proof'].items()) if t.startswith('new-') and '-d0' in t})
    print('proof: step dispatches control -> candidate per pair %s' % o['reduction'])
    print('V1: ' + '; '.join('%s=%s' % (k, 'ok' if ok else 'FAIL') for k, ok in o['v1']))
    print('V2: reference ids in every run = %s' % o['v2']['reference_in_every_run'])
    print('V3: %s | load at end %s (limit %s) | records clean %s' % ((o['v3']['settle'] or 'no settle line')[:150], o['v3']['load_at_end'], o['v3']['load_limit'], o['v3']['records_clean']))
    print('V4: spreads %s pct | dipped %s | excluded %s' % (o['v4']['spread_pct'], {c: v for c, v in o['v4']['dipped_runs'].items() if v}, o['v4']['excluded_repetition']))


# ---------------------------------------------------------------- the record
def job_of(rd):
    p = ROOT + '/fleet-jobs-all.json'
    js = json.load(open(p)) if os.path.exists(p) else []
    js = [j for j in js if j['name'].startswith(rd['name'])]
    live = [j for j in js if j.get('status') not in DEAD]
    if live:
        js = live
    reruns = [j for j in js if j.get('rerun_of')]
    if reruns:
        return reruns[-1], True
    return (js[0], False) if js else (None, False)


def read(rd):
    j, is_rerun = job_of(rd)
    if j is None:
        return None, None
    ls = ablog.lines('%s%s.log' % (L, j['id']))
    return read_for(ls, rd, jid=j['id'], node=j.get('machine'), is_rerun=is_rerun), j


def write(o, j, rd):
    assert not o['explicit_log'] and o['job'], 'only a job is written'
    name = reduce.result_name(j)
    if rd.get('pack'):
        assert re.fullmatch(r'[a-z0-9]+', rd['label']), rd['label']
        name = name[:-len('.json')] + '-' + rd['label'] + '.json'
    path = R + name
    assert not os.path.exists(path), 'the result file exists: never overwrite (%s)' % name
    rawb = open('%s%s.log' % (L, j['id']), 'rb').read()
    o = dict(o)
    o.update({'job': j['id'], 'job_name': j['name'], 'machine': j.get('machine'), 'created_at': j.get('created_at'),
              'started_at': j.get('started_at'), 'ended_at': j.get('ended_at'), 'rerun_of': j.get('rerun_of'),
              'source_log': 'job-logs/%s.log' % j['id'], 'log_bytes': len(rawb), 'log_sha256': hashlib.sha256(rawb).hexdigest(),
              'result_file': name, 'candidate': rd['candidate'], 'patch_sha256': rd.get('patch_sha256'),
              'label': 'measured' if o['valid'] else 'for the record only (invalid)',
              'rebuilt': 'from the job log copied from the lab control plane; written %s' % time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
    new = json.dumps(o, indent=1, sort_keys=True) + '\n'
    with open(path, 'w') as fh:
        fh.write(new)
    assert open(path).read() == new, 'read-back'
    return name


# ---------------------------------------------------------------- self-test (built cases; the real record is not read)
TEST_RD = {'round': 'rT', 'label': 'fx', 'name': 'skippy-inkling2-fk-rT-m6-', 'switch': 'GGML_METAL_FX=1', 'mechanism': 'a built test mechanism',
           'proof_prefix': 'FXPROOF', 'proof_exact': ['FXPROOF sites=199 fused=199'], 'step': {'ctrl': 3577, 'fx': 3378, 'removed': 199},
           'candidate': 'the standing bundle + the test patch behind GGML_METAL_FX', 'hypothesis': 'test', 'bound': {'CONT': 503.0}}


def job_log(rd=TEST_RD, gain=2.0, ids=None, failed=0, rc=0, switch_leak=None, proof_bad=False, step_fx=None, reps=6, dip=None, busy=False,
            against=(), against_gain=-0.3, chunks=None):
    ls = []
    th = 'No thermal warning level has been recorded;No performance warning level has been recorded;No CPU power status has been recorded;'
    ls.append('[01:00:00] settle: stopped waiting after 2400s (1-min load 1.97, limit 1.5); thermal record: ' + th if busy
              else '[01:00:00] settle: 1500s after the build (>= 1500s, 1-min load 1.10 < 1.5); thermal record: ' + th)
    ls.append('[01:00:00] end of the timed phase: load: 0.9 1.0 1.1; thermal record: ' + th)
    keep = ' '.join(KEEP)
    for i, s in enumerate(SUFFIXES[:reps]):
        fac = 1.0 + 0.005 * i          # a slow drift over the repetitions, the same in both arms
        for tag, tps, env in (('old-d7' + s, 40.0, ''), ('new-ctrl-d7' + s, 45.0, ' env ' + keep), ('new-ctrl-d0' + s, 33.5 * fac, ' env ' + keep),
                             ('new-fx-d7' + s, 46.0, ' env ' + keep + ' ' + rd['switch']), ('new-fx-d0' + s, 33.5 * fac * (1 + (gain if i not in against else against_gain) / 100.0), ' env ' + keep + ' ' + rd['switch']),
                             ('old-d0' + s, 30.7, '')):
            bin_ = 'bin-old' if tag.startswith('old') else 'bin-new'
            if switch_leak == 'in_ctrl' and tag == 'new-ctrl-d0' + s:
                env += ' ' + rd['switch']
            if switch_leak == 'missing' and tag == 'new-fx-d0' + s:
                env = env.replace(' ' + rd['switch'], '')
            if dip and tag == dip[0] + dip[1]:
                tps *= 0.70
            depth = '7' if '-d7' in tag else '0'
            ls.append('[01:00:00] bench %s (%s depth %s%s) load: 1.0 1.1 1.2' % (tag, bin_, depth, env))
            o = {'tag': tag, 'reps': 3, 'median_tps': tps, 'ids_sha': [ids or REF_ID]}
            ls.append('RAWRESULT result-%s INKLING2_RESULT %s' % (tag, json.dumps(o)))
            items = ['use concurrency: 1']
            if not tag.startswith('old') and tag.startswith('new-ctrl'):
                items.append('C6PROOF compute=23 nodes=11473 streak=15 dispatches=81553 elided=59033 | step_nodes=11473 step_dispatches=%d step_elided=2762%s' % (
                    rd['step']['ctrl'], (' step_c6_groups=336 step_c6_elided=608 step_chunks=%d' % chunks[0]) if chunks else ''))
            if tag.startswith('new-fx'):
                d = rd['step']['fx'] if step_fx is None else step_fx
                items.append('C6PROOF compute=23 nodes=11473 streak=15 dispatches=81553 elided=59033 | step_nodes=11473 step_dispatches=%d step_elided=2762%s' % (
                    d, (' step_c6_groups=336 step_c6_elided=608 step_chunks=%d' % chunks[1]) if chunks else ''))
                items.append(rd['proof_exact'][0] if not proof_bad else 'FXPROOF sites=0 fused=0')
            ls.append('KNOBPROOF tag=%s %s' % (tag, ' ; '.join(items)))
    ls.append('ab rc=%d' % rc)
    ls.append('[01:00:00] done (failed arms: %d)' % failed)
    return ['[out] ' + x for x in ls]


def selftest():
    n = 0

    def ok(cond, what):
        nonlocal n
        assert cond, what
        n += 1
    rd = dict(TEST_RD)
    o = read_for([ablog.PREFIX.sub('', x) for x in job_log()], rd, jid='job_x', node='macmini-2x4jx1')
    ok(o['valid'] and o['decision'] == 'KEEP', 'a +2 pct gain with six clean pairs and the proof is KEEP: ' + str(o['invalid_because']) + str(o.get('why')))
    ok(abs(o['gain_d0']['mean_pct'] - 2.0) < 1e-6 and o['gain_d0']['pairs_in_favour'] == 6 and o['gain_d0']['se_pct'] == 0.0, 'the paired gain of proportional arms')
    ok(o['reduction'][0] == {'ctrl_step_dispatches': 3577, 'fx_step_dispatches': 3378, 'removed': 199}, 'the reduction per pair')
    # round 3 (a sync that disappears): the dispatch count is the same, the command-buffer boundaries drop 45 -> 6
    rd3 = dict(TEST_RD, step={'ctrl': 3577, 'fx': 3577, 'removed': 0, 'chunks': {'ctrl': 45, 'fx': 6, 'removed': 39}})
    o = read_for([ablog.PREFIX.sub('', x) for x in job_log(rd3, chunks=(45, 6))], rd3, jid='job_x', node='macmini-2x4jx1')
    ok(o['valid'] and o['proof_ok'] and o['decision'] == 'KEEP' and o['reduction'][0]['removed'] == 0, 'the chunk rule 45 -> 6 passes with equal dispatch counts')
    o = read_for([ablog.PREFIX.sub('', x) for x in job_log(rd3, chunks=(45, 23))], rd3, jid='job_x', node='macmini-2x4jx1')
    ok(not o['valid'] and any('step_chunks' in x for x in o['proof_bad']), 'a chunk count other than the registered one is a proof failure')
    o = read_for([ablog.PREFIX.sub('', x) for x in job_log(gain=0.4)], rd, jid='job_x', node='macmini-2x4jx1')
    ok(o['valid'] and o['decision'] == 'REJECT' and 'below +1.0' in o['why'], 'a +0.4 pct gain is REJECT')
    # a noisy +2 pct: one pair against -> mean ok but 5 of 6 only -> still KEEP; two against -> REJECT
    o = read_for([ablog.PREFIX.sub('', x) for x in job_log(gain=1.3, against=(2,))], rd, jid='job_x', node='macmini-2x4jx1')
    ok(o['decision'] == 'KEEP' and o['gain_d0']['pairs_in_favour'] == 5, '5 of 6 pairs in favour with the mean and se inside the limits is KEEP: ' + str(o.get('why')) + str(o['gain_d0']))
    o = read_for([ablog.PREFIX.sub('', x) for x in job_log(gain=2.0, against=(1, 3))], rd, jid='job_x', node='macmini-2x4jx1')
    ok(o['valid'] and o['decision'] == 'REJECT' and 'pairs in favour' in o['why'], '4 of 6 pairs in favour is REJECT: ' + str(o.get('why')))
    o = read_for([ablog.PREFIX.sub('', x) for x in job_log(ids='deadbeef00000000')], rd, jid='job_x', node='macmini-2x4jx1')
    ok(o['valid'] and o['decision'] == 'REJECT' and 'outputs differ' in o['why'], 'other outputs are REJECT (never KEEP)')
    o = read_for([ablog.PREFIX.sub('', x) for x in job_log(switch_leak='in_ctrl')], rd, jid='job_x', node='macmini-2x4jx1')
    ok(not o['valid'] and 'the switch in the candidate runs only' in str(o['invalid_because']), 'the switch in a control run is INVALID')
    o = read_for([ablog.PREFIX.sub('', x) for x in job_log(switch_leak='missing')], rd, jid='job_x', node='macmini-2x4jx1')
    ok(not o['valid'], 'the switch missing from a candidate run is INVALID')
    o = read_for([ablog.PREFIX.sub('', x) for x in job_log(proof_bad=True)], rd, jid='job_x', node='macmini-2x4jx1')
    ok(not o['valid'] and any('proof lines' in x for x in o['invalid_because']), 'a wrong proof line is INVALID, never a slow arm')
    o = read_for([ablog.PREFIX.sub('', x) for x in job_log(step_fx=3500)], rd, jid='job_x', node='macmini-2x4jx1')
    ok(not o['valid'] and any('step_dispatches' in x for x in o['invalid_because']), 'a step count that differs from the registered one is INVALID')
    o = read_for([ablog.PREFIX.sub('', x) for x in job_log(reps=5)], rd, jid='job_x', node='macmini-2x4jx1')
    ok(not o['valid'] and 'fewer than six clean pairs' in o['invalid_because'], 'five pairs are INVALID')
    o = read_for([ablog.PREFIX.sub('', x) for x in job_log(rc=1)], rd, jid='job_x', node='macmini-2x4jx1')
    ok(not o['valid'] and 'jy rerun job_x' in state(o), 'a non-zero rc is INVALID and names the re-run')
    o = read_for([ablog.PREFIX.sub('', x) for x in job_log(dip=('new-ctrl-d0', '-r3'))], rd, jid='job_x', node='macmini-2x4jx1')
    o = read_for([ablog.PREFIX.sub('', x) for x in job_log(dip=('new-ctrl-d0', '-r3'))], rd, jid='job_x', node='macmini-2x4jx1')
    ok(not o['valid'] and o['decision'] == 'INVALID' and 'fewer than six clean pairs' in o['invalid_because']
       and o['v4']['excluded_repetition'] == {'arm': 'ctrl_d0', 'suffix': '-r3'} and o['n_kept']['ctrl_d0'] == 5,
       'a dipped run leaves five clean pairs: INVALID (never KEEP), the exclusion recorded')
    o = read_for([ablog.PREFIX.sub('', x) for x in job_log(busy=True)], rd, jid='job_x', node='macmini-2x4jx1')
    ok(o['valid'] and o['label_note'] == 'lower bound (node busy)', 'a busy node is labelled, not invalid')
    q = read_for([], rd, jid=None, node=None)
    ok(not q['valid'] and q['gain_d0']['mean_pct'] is None, 'an empty input reads without raising')
    print('fk_ab selftest: %d checks OK' % n)


def main():
    load_rounds()
    if '--selftest' in sys.argv:
        return selftest()
    args = [a for a in sys.argv[1:] if a not in ('--write', '--log')]
    assert args and args[0] in ROUNDS, 'rounds known: %s' % ', '.join(sorted(ROUNDS))
    rd = ROUNDS[args[0]]
    if '--log' in sys.argv:
        p = sys.argv[sys.argv.index('--log') + 1]
        render(read_for(ablog.lines(p), rd, jid=None, node=os.path.basename(p), explicit=True))
        return 0
    o, j = read(rd)
    if o is None:
        print('fused-kernel climb round %s: no job in fleet-jobs-all.json' % rd['round'])
        return 1
    render(o)
    if '--write' in sys.argv:
        print('written: record/results/%s' % write(o, j, rd))
    return 0


if __name__ == '__main__':
    sys.exit(main())
