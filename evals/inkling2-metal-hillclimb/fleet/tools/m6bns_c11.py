#!/usr/bin/python3
"""m6bns_c11.py - the reader of round 38 (M6B-NS) c11: the host-side call-stack PROFILE of the kept state at depth 0 on the M6 (both nodes).

Derived from tools/m3uns_c11.py by recovery-src/gen-m6bns-c11-reader.py (asserted replacements). The differences: KIND; the result name
(m6bns-c11-m6b-<bundle>.json); the job lookup by its own name; and the second half of P3: on the M6 b the plain mean within 1.5 pct of the
M6 b standing 33.510 tok/s (MEASURED: the kept-d0 arm of round 37); on the M6 a no number of this climb exists, so that half is NOT
APPLIED there and the unsampled base arm against the plain arm (the control band) carries the neutrality check (Part A, Round 38).

A PROFILE round (Part A 'Round 38 - the M6 b no-speculation climb (M6B-NS), round c11' 2026-12-15, registered BEFORE the spec; the proofs,
the buckets and the rule are those of c11 on the M3 Ultra): no patch, no
verdict, nothing kept; the standing number does not move. The run part of the job is c10's with ONE arm (base, the kept
switch alone through the arm path = the repeatability control) - it is read by tools/m3uns_c10.py (m3uns_c10 as C) with its
ARMS set to the base arm only, so V1-V3, the proofs and the control band are c10's own code. This file adds:
  - the SAMPLE section of the job log (the watcher): 'SAMPLE START <tag> pid=N at=S', 'SAMPLE PROC <tag> pid=N comm=<name>',
    'SAMPLE BEGIN <tag> <header>', the 'Sort by top of stack' section (one leaf per line; the count is the FIRST token or,
    on macOS 27, the LAST token), an empty line, 'SAMPLE END <tag>', then 'WATCHER DONE samples=N' and 'samples taken: N';
  - the buckets by leaf family: backend (the ggml-metal backend's own code), driver_entry (the Metal encoder entry points),
    driver_other (the driver's own code), queue (command-buffer commit, waitUntil, semaphores), sched (the ggml graph and
    scheduler and llama.cpp), idle (kernel waits), other (everything else; its top symbols are printed);
  - P1 each sample names the server: a START, a PROC line whose comm ends in llama-server and the same pid in the header,
    and the kept switch on the run's bench line (the plain arm's proof, c10's); P2 each sampled tag is a completed plain run;
    P3 the plain arm's six medians within 2.5 pct of their mean; on the M6 b in addition the mean within 1.5 pct of 33.510 tok/s (round 37,
    MEASURED); on the M6 a that second half is not applied (no number of this climb exists there);
  - the hypothesis on the NON-IDLE share (ADDENDUM 2): at least 50 pct of the non-idle samples in the backend's own code.
usage: m6bns_c11.py 11 [--write]   |   --selftest   |   --log <path> (shape only, never written)
"""
import hashlib, json, os, re, sys

import m3uns_c10 as C

F, R, L = C.F, C.R, C.L
KIND = 'm6bns-c11'; ROUND = '11'; PLAIN_RUNS = 6; SAMPLES = 3
ROUNDS = ('11', '11b')     # 11b = the ONE repeat by the corrected watcher (the ADDENDUM to Round 38): same proofs, same kind
JOB_NAME = 'skippy-inkling2-m6bns-c11-m6b-a09550286976'


def job_name(n):
    """the job name of a round: 11 -> the c11 job, 11b -> the c11b job (the ONE repeat). Fixed 2026-12-15T02:09Z: main looked up JOB_NAME
    for every round, so 11b re-read the closed c11 log (nothing was written)."""
    assert n in ROUNDS, n
    return JOB_NAME if n == '11' else JOB_NAME.replace('-c11-', '-c11b-')

M6_B = 'macmini-2x4jx1'; M6_A = 'macmini-gq7vhw'
REF_TPS = 33.510; P3_SELF = 2.5; P3_REF = 1.5; HYP_PCT = 50.0   # REF_TPS: the M6 b standing number (round 37 kept-d0 arm, MEASURED)
r2, f3 = C.r2, C.f3

RE_BEGIN = re.compile(r'^SAMPLE BEGIN (\S+) (.*)$')
RE_END = re.compile(r'^SAMPLE END (\S+)$')
RE_START = re.compile(r'^SAMPLE START (\S+) pid=(\d+) at=(\d+)$')
RE_PROC = re.compile(r'^SAMPLE PROC (\S+) pid=(\d+) comm=(.*)$')
RE_DONE = re.compile(r'^WATCHER DONE samples=(\d+)$')
RE_TAKEN = re.compile(r'^samples taken: (\d+)$')
RE_TAG = re.compile(r'^sweep-d0(-r\d+)?$')

IDLE = ('workq_kernreturn', 'kevent', 'mach_msg', 'psynch_cvwait', 'cond_wait', 'semwait_signal', 'ulock_wait', 'select', 'psynch_mutexwait')
QUEUE = ('commit', 'waituntil', 'semaphore', 'dispatch_group_wait', 'addcompletedhandler', 'mtlcommandbuffer', 'cmdbuffer', 'mtldispatch')
DRIVER_ENTRY = ('mtlcomputecommandencoder', 'dispatchthreadgroups', 'dispatchthreads', 'setbuffer', 'setbytes', 'setcomputepipelinestate',
                'setthreadgroupmemory', 'newbuffer', 'newcomputepipelinestate', 'newcommandbuffer', 'newlibrary', 'mtlcommandqueue')
DRIVER_OTHER = ('-[mtl', 'gpus_', 'ioaccel', 'iogpu', 'mtl', 'metal', 'agx', 'cams')
BACKEND = ('ggml_metal', 'ggmlmetal', 'metal_encoder', 'ggml-backend-metal', 'ggml_backend_metal')
SCHED = ('ggml_backend_sched', 'ggml_graph', 'ggml_backend_', 'ggml_', 'llama_', 'llama')
BUCKETS = ('backend', 'driver_entry', 'driver_other', 'queue', 'sched', 'idle', 'other')


def bucket_of(sym, mod):
    s = (sym + ' ' + mod).lower()
    if any(k in s for k in BACKEND):
        return 'backend'
    if any(k in s for k in DRIVER_ENTRY):
        return 'driver_entry'
    if any(k in s for k in QUEUE):
        return 'queue'
    if any(k in s for k in IDLE):
        return 'idle'
    if any(k in s for k in DRIVER_OTHER):
        return 'driver_other'
    if any(k in s for k in SCHED):
        return 'sched'
    return 'other'


def leaf_count(tokens):
    """the sample count of a top-of-stack line: the FIRST token when numeric (older systems), else the LAST token (macOS 27)."""
    if tokens and tokens[0].isdigit():
        return int(tokens[0]), tokens[1:]
    if len(tokens) >= 2 and tokens[-1].isdigit():
        return int(tokens[-1]), tokens[:-1]
    return None, None


def parse_samples(ls):
    starts, procs, blocks, done, taken = {}, {}, {}, [], []
    cur = None
    for line in ls:
        m = RE_START.match(line)
        if m:
            starts[m.group(1)] = (int(m.group(2)), int(m.group(3))); continue
        m = RE_PROC.match(line)
        if m:
            procs[m.group(1)] = (int(m.group(2)), m.group(3).strip()); continue
        m = RE_BEGIN.match(line)
        if m:
            cur = {'tag': m.group(1), 'header': m.group(2).strip(), 'leaves': [], 'unparsed': 0}; continue
        m = RE_END.match(line)
        if m and cur is not None:
            blocks[m.group(1)] = cur; cur = None; continue
        m = RE_DONE.match(line)
        if m:
            done.append(int(m.group(1))); continue
        m = RE_TAKEN.match(line)
        if m:
            taken.append(int(m.group(1))); continue
        if cur is not None:
            if not line.strip() or line.startswith('Sort by top of stack'):
                continue
            toks = line.split()
            cnt, rest = leaf_count(toks)
            if cnt is None:
                cur['unparsed'] += 1; continue
            mod = ''
            mm = re.search(r'\(in ([^)]*)\)', line)
            if mm:
                mod = mm.group(1)
            end = rest.index('(in') if '(in' in rest else len(rest)
            sym = ' '.join(rest[:end]) or (rest[0] if rest else '?')
            cur['leaves'].append([sym, mod, cnt])
    return starts, procs, blocks, done, taken


def read_for(ls, jid=None, node=None, is_rerun=False, n=ROUND, explicit=False):
    saved = (C.ARMS, C.KIND)
    C.ARMS, C.KIND = [('base', None)], KIND
    try:
        o = C.read_for(ls, jid=jid, node=node, is_rerun=is_rerun, n=n, explicit=explicit)
    finally:
        C.ARMS, C.KIND = saved
    for k in ('ranked', 'best'):
        o.pop(k, None)
    o.update({'kind': KIND, 'round': ROUND, 'explicit_log': explicit})
    starts, procs, blocks, done, taken = parse_samples(ls)
    samples = {}
    for tag in sorted(blocks):
        b = blocks[tag]
        tot = sum(c for _, _, c in b['leaves'])
        per = {k: 0 for k in BUCKETS}
        for sym, mod, cnt in b['leaves']:
            per[bucket_of(sym, mod)] += cnt
        samples[tag] = {'pid': starts.get(tag, (None, None))[0], 'comm': procs.get(tag, (None, ''))[1],
                        'header': b['header'], 'leaves': len(b['leaves']), 'unparsed_lines': b['unparsed'],
                        'total': tot, 'non_idle': tot - per['idle'], 'per_bucket': per,
                        'top_leaves': sorted(b['leaves'], key=lambda x: -x[2])[:12]}
    tot = sum(s['total'] for s in samples.values())
    idle = sum(s['per_bucket']['idle'] for s in samples.values())
    non_idle = tot - idle
    shares = {k: {'count': sum(s['per_bucket'][k] for s in samples.values()),
                  'all_pct': round(100.0 * sum(s['per_bucket'][k] for s in samples.values()) / tot, 3) if tot else None,
                  'nonidle_pct': round(100.0 * sum(s['per_bucket'][k] for s in samples.values()) / non_idle, 3) if non_idle else None}
              for k in BUCKETS}
    shares['idle']['nonidle_pct'] = None   # the idle share of the non-idle samples is not a number
    other_top = {}
    for s in samples.values():
        for sym, mod, cnt in s['top_leaves']:
            if bucket_of(sym, mod) == 'other':
                other_top[sym] = other_top.get(sym, 0) + cnt
    o['samples'] = samples; o['shares'] = shares
    o['sample_totals'] = {'all': tot, 'idle': idle, 'non_idle': non_idle,
                          'watcher_done': done[-1] if done else None, 'samples_taken': taken[-1] if taken else None}
    o['other_top'] = sorted(other_top.items(), key=lambda x: -x[1])[:12]
    # P1 - each sample names the server process (START, PROC with a llama-server comm, the same pid in the header) and
    # the kept switch on the run's bench line (the plain arm's proof, read by c10's code); three samples in all
    p1 = []
    for tag, s in samples.items():
        ok = (s['pid'] is not None and s['comm'].endswith('llama-server')
              and re.search(r'Sampling process %d for' % s['pid'], s['header']) is not None)
        p1.append(('%s names the server (pid %s, comm %s)' % (tag, s['pid'], s['comm'] or '-'), ok))
    p1.append(('three samples in all (%d blocks; watcher done %s; taken %s)' % (len(samples), o['sample_totals']['watcher_done'], o['sample_totals']['samples_taken']),
               len(samples) == SAMPLES and o['sample_totals']['samples_taken'] == SAMPLES))
    p1.append(('the kept switch on every plain run bench line (c10 proof)', not o['plain_proof']))
    # P2 - each sampled tag is a completed plain-arm run (the watcher triggers on a decoding slot of the live server by construction)
    p2 = [('%s is a completed plain run' % t, RE_TAG.match(t) is not None and t in o['run_tags']) for t in samples]
    p2.append(('every plain run is sampled at most once', len(samples) == len(set(samples))))
    # P3 - the sampler was neutral: the plain arm tight around its mean; on the M6 b the mean within 1.5 pct of the standing number;
    # on the M6 a no number exists, so that half is NOT APPLIED (Part A, Round 38)
    p = o['plain']
    runs = p['tps_runs'] if p else []
    mean = sum(runs) / len(runs) if runs else 0.0
    dev = max(abs(x - mean) / mean * 100.0 for x in runs) if runs else 999.0
    ref = abs(mean - REF_TPS) / REF_TPS * 100.0 if mean else 999.0
    p3 = [('the six plain medians within 2.5 pct of their mean (max dev %s pct)' % f3(dev), len(runs) == PLAIN_RUNS and dev <= P3_SELF)]
    if o.get('node') == M6_B:
        p3.append(('the plain mean %s within 1.5 pct of the M6 b standing %s (off %s pct)' % (r2(mean), REF_TPS, f3(ref)), ref <= P3_REF))
    elif o.get('node') == M6_A:
        p3.append(('the node is the M6 a: no number of this climb exists there - the reference half of P3 is NOT APPLIED '
                   '(the control band carries the neutrality check)', True))
    else:
        p3.append(('the node %s is neither M6 node - the reference half of P3 cannot be applied' % o.get('node'), False))
    o['proofs'] = {'P1': p1, 'P2': p2, 'P3': p3}
    be = shares['backend']['nonidle_pct']
    holds = be is not None and be >= HYP_PCT
    o['hypothesis'] = {'bar_pct': HYP_PCT, 'result': 'holds' if holds else 'fails', 'arm': None, 'delta_pct': None, 'not_proven': [],
                       'backend_nonidle_pct': be, 'basis': 'the non-idle share over all samples (ADDENDUM 2)',
                       'text': 'at least 50 pct of the encode-thread time is in the backend\'s own per-node code',
                       'next': ('c12 is the per-node host code of the backend (the largest such function by samples)' if holds else
                                'c12 is the larger of the Metal driver entry points (fewer or cheaper dispatch calls) and the waiting (commit and concurrency structure)')}
    bad = [k for k, ok in p1 + p2 + p3 if not ok]
    if bad or o['state'] != 'MEASURED':
        o['state'] = 'INVALID'
        o['why'] = '; '.join(bad + ([C.state_why(o)] if o['state'] != 'MEASURED' else []))
    else:
        o['why'] = 'every registered check holds'
    o['candidate'] = ('the c9b bundle a09550286976 (the kept set + the c6 patch; GGML_METAL_C6_DISPATCH=1 in every run); no patch; '
                      'a host-side call-stack PROFILE at depth 0 on the M6 (round 38, M6B-NS): three samples of the server process during plain-arm decodes')
    return o


def render(o):
    if o.get('explicit_log'):
        print('source: an explicit log (shape only) - not a measurement')
    if o.get('job'):
        print('job %s round c%s on %s%s' % (o['job'], o.get('round') or '-', o['node'] or '-', ' (a re-run)' if o.get('rerun') else ''))
    print('STATE: %s (%s)' % (o['state'], o['why'] if o['state'] == 'INVALID' else 'a PROFILE round - no verdict; the standing number does not move'))
    p = o.get('plain')
    if p:
        print('plain arm (the kept state): %d runs %s -> mean %s tok/s, spread %s pct, T %s ms/token' % (
            p['runs'], p['tps_runs'], r2(p['mean_tps']), f3(p['spread_pct'] or 0), f3(o['plain_T_ms'])))
    for name, tags in o['arms']:
        row = next((x for x in o['rows'] if x['arm'] == name), None)
        if row and name != 'plain':
            print('%-8s %-16s %2d runs %s -> mean %s tok/s, delta %s pct (%s ms), proof %s' % (
                name, 'kept switch alone', row.get('runs', 0), ','.join(str(x) for x in row.get('tps_runs', [])), r2(row.get('mean_tps', 0)),
                ('%+.3f' % row['delta_pct']) if 'delta_pct' in row else '-', ('%+.3f' % row['delta_ms']) if 'delta_ms' in row else '-',
                'ok' if row.get('proven') else 'NOT PROVEN'))
    c = o['control_band']
    print('control (%s): delta %s pct -> %s (line +-%s pct)' % (c['arm'], c['delta_pct'], 'inside the band' if c['ok'] else 'OUT OF BAND OR UNPROVEN', c['line_pct']))
    for k in ('P1', 'P2', 'P3'):
        print('%s: ' % k + '; '.join('%s=%s' % (n, 'ok' if ok else 'FAIL') for n, ok in o['proofs'][k]))
    st = o['sample_totals']
    print('samples: %d blocks | counts all %s, idle %s, non-idle %s | watcher done %s, taken %s' % (
        len(o['samples']), st['all'], st['idle'], st['non_idle'], st['watcher_done'], st['samples_taken']))
    print('%-14s %9s %9s %10s' % ('bucket', 'count', 'all pct', 'nonidle pct'))
    for k in BUCKETS:
        s = o['shares'][k]
        print('%-14s %9d %9s %10s' % (k, s['count'], f3(s['all_pct']) if s['all_pct'] is not None else '-', f3(s['nonidle_pct']) if s['nonidle_pct'] is not None else '-'))
    for tag, s in sorted(o['samples'].items()):
        print('sample %s: pid %s comm %s | %s | %d leaves, %d unparsed lines, %d counts, %d non-idle' % (
            tag, s['pid'], s['comm'], s['header'][:60], s['leaves'], s['unparsed_lines'], s['total'], s['non_idle']))
        print('   top: ' + '; '.join('%s (%s) %d [%s]' % (a, b, c2, bucket_of(a, b)) for a, b, c2 in s['top_leaves'][:6]))
    if o['other_top']:
        print('other bucket, top symbols: ' + '; '.join('%s %d' % x for x in o['other_top']))
    h = o['hypothesis']
    if o['state'] == 'INVALID':
        print('hypothesis (registered): NOT READ - the round is INVALID as registered (the shares above are EVIDENCE ONLY)')
    else:
        print('hypothesis (registered): %s - backend own code = %s pct of the non-idle samples (bar %s pct; %s)' % (
            h['result'].upper(), f3(h['backend_nonidle_pct']), h['bar_pct'], h['basis']))
        print('next round by the registered outcome: ' + h['next'])
        if o['shares']['other']['nonidle_pct'] >= 15.0:
            print('NOTE: the other bucket holds %s pct of the non-idle samples - classify its top symbols before c12 is registered' % f3(o['shares']['other']['nonidle_pct']))
    print('V1: ' + '; '.join('%s=%s' % (k, 'ok' if ok else 'FAIL') for k, ok in o['v1']))
    print('V2: ' + '; '.join('%s=%s' % (k, 'ok' if ok else 'FAIL') for k, ok in o['v2']['checks']))
    print('V3: settle %s | load at the end of the timed phase: %s' % ((o['v3']['settle'] or 'no settle line')[:150], o['v3']['load_end'] or 'no load line'))


def result_name(j, n):
    bid = j['name'].rsplit('-', 1)[-1]
    return 'm6bns-c%s-m6b-%s.json' % (n, bid)


def job_of(name):
    """the job of this round in fleet-jobs-all.json by its name; a re-run (rerun_of set) wins, as tools/m3uns_fasweep.py does."""
    p = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/fleet-jobs-all.json'
    js = [j for j in json.load(open(p)) if j.get('name') == name] if os.path.exists(p) else []
    reruns = [j for j in js if j.get('rerun_of')]
    if reruns:
        return reruns[-1], True
    return (js[0], False) if js else (None, False)


def write(o, j, n):
    assert not o['explicit_log'] and o['job'], 'only a job is written'
    assert o['state'] == 'MEASURED', 'INVALID: nothing is written'
    name = result_name(j, n)
    path = R + name
    assert not os.path.exists(path), 'the result file exists: never overwrite (%s)' % name
    raw = open('%s%s.log' % (L, j['id']), 'rb').read()
    o = dict(o)
    o.update({'job': j['id'], 'job_name': j['name'], 'machine': j.get('machine_node') or j.get('machine'), 'created_at': j.get('created_at'),
              'started_at': j.get('started_at'), 'ended_at': j.get('ended_at'), 'rerun_of': j.get('rerun_of'),
              'source_log': 'job-logs/%s.log' % j['id'], 'log_bytes': len(raw), 'log_sha256': hashlib.sha256(raw).hexdigest(), 'result_file': name})
    open(path, 'w').write(json.dumps(o, indent=1, sort_keys=True, default=str) + '\n')
    print('wrote %s' % path)
    return name


def selftest():
    KEPT_LINE = 'C6PROOF compute=23 nodes=11473 streak=15 dispatches=81553'

    def mk(tag, tps):
        return 'RAWRESULT result-%s INKLING2_RESULT %s' % (tag, json.dumps(
            {'tag': tag, 'depth': '0', 'reps': 3, 'median_tps': tps, 'min_tps': tps, 'max_tps': tps, 'ids_sha': [F.REF_ID], 'tokens': []}))

    def run(tag, tps):
        return ['[16:00:00] bench %s (bin-new depth 0 env GGML_METAL_C6_DISPATCH=1) load: 1.2 1.3 1.4' % tag, mk(tag, tps),
                'KNOBPROOF tag=%s %s' % (tag, KEPT_LINE)]

    def base(plain, base_tps):
        ls = ['ab rc=0', '[16:00:00] done (failed arms: 0)',
              '[16:00:00] settle: 1500s (>= 1500s, load 1.2 < 1.5); thermal record: No x;',
              '[16:20:00] end of the timed phase: load: 1.20 1.30 1.40; thermal record: No x;',
              'RAWRESULT result-warmup-sweep INKLING2_RESULT %s' % json.dumps(
                  {'tag': 'warmup-sweep', 'depth': '7', 'reps': 3, 'median_tps': 90.0, 'ids_sha': [F.REF_ID], 'tokens': []})]
        for i, t in enumerate(plain):
            ls += run('sweep-d0' if i == 0 else 'sweep-d0-r%d' % (i + 1), t)
        for i, t in enumerate(base_tps):
            ls += run('sweep-x-base-d0' + ('' if i == 0 else '-r2'), t)
        return ls

    def sblock(tag, pid, leaves, fmt='last', comm='./llama-server', header=True):
        ls = ['SAMPLE START %s pid=%d at=%d' % (tag, pid, 100), 'SAMPLE PROC %s pid=%d comm=%s' % (tag, pid, comm),
              'SAMPLE BEGIN %s %s' % (tag, ('Sampling process %d for 1 second with 1 millisecond of run time between samples' % pid)[:90] if header else ''),
              'Sort by top of stack, same collapsed (when >= 5):']
        for sym, mod, cnt in leaves:
            ls.append(('%d %s  (in %s)' % (cnt, sym, mod)) if fmt == 'first' else ('%s  (in %s) %d' % (sym, mod, cnt)))
        return ls + ['', 'SAMPLE END %s' % tag]

    def with_samples(ls, blocks, taken=3):
        return ls + [x for b in blocks for x in b] + ['WATCHER DONE samples=%d' % taken, 'samples taken: %d' % taken]

    P = 42.3
    L1 = [('__workq_kernreturn', 'libsystem_kernel.dylib', 600), ('kevent', 'libsystem_kernel.dylib', 300),
          ('ggml_metal_enc_encode', 'llama-server', 500), ('ggml_metal_fusion_info_init', 'llama-server', 100),
          ('-[MTLComputeCommandEncoder setBuffer:offset:atIndex:]', 'Metal', 200),
          ('-[MTLComputeCommandEncoder dispatchThreadgroups:threadsPerThreadgroup:]', 'Metal', 150),
          ('-[MTLCommandBuffer commit]', 'Metal', 50), ('dispatch_semaphore_wait', 'libdispatch.dylib', 50), ('memcpy', 'libsystem_platform.dylib', 100)]
    ok = with_samples(base([P] * PLAIN_RUNS, [P, P]), [sblock('sweep-d0', 4242, L1), sblock('sweep-d0-r2', 4243, L1), sblock('sweep-d0-r3', 4244, L1)])
    o = read_for(ok, jid='job_t', node=M6_A, n=11)
    assert o['state'] == 'MEASURED', (o['state'], o['why'])
    assert o['hypothesis']['result'] == 'holds' and abs(o['shares']['backend']['nonidle_pct'] - 52.174) < 0.01, (o['hypothesis'], o['shares']['backend'])
    assert o['shares']['driver_entry']['nonidle_pct'] == 30.435 and o['shares']['idle']['all_pct'] == 43.902 and o['sample_totals']['non_idle'] == 3450, o['shares']
    assert all(ok_ for _, ok_ in o['proofs']['P1'] + o['proofs']['P2'] + o['proofs']['P3']), o['proofs']
    # case 2: the count FIRST (older systems); the backend share under the bar -> fails -> c12 is the driver and the waiting
    L2 = [('__workq_kernreturn', 'libsystem_kernel.dylib', 500), ('ggml_metal_enc_encode', 'llama-server', 200),
          ('-[MTLComputeCommandEncoder setBuffer:offset:atIndex:]', 'Metal', 700), ('memcpy', 'libsystem_platform.dylib', 100)]
    o2 = read_for(with_samples(base([P] * PLAIN_RUNS, [P, P]), [sblock('sweep-d0', 9, L2, fmt='first'), sblock('sweep-d0-r2', 9, L2, fmt='first'),
                                                                sblock('sweep-d0-r3', 9, L2, fmt='first')]), jid='job_t', node=M6_A, n=11)
    assert o2['state'] == 'MEASURED' and o2['hypothesis']['result'] == 'fails' and o2['shares']['backend']['nonidle_pct'] == 20.0, (o2['state'], o2['why'], o2['shares']['backend'])
    assert 'driver entry points' in o2['hypothesis']['next']
    # case 3: the sampler was not neutral (one plain run 5 pct off) -> INVALID
    o3 = read_for(with_samples(base([P, P, P, P, P, P * 1.05], [P, P]), [sblock('sweep-d0', 4242, L1), sblock('sweep-d0-r2', 4243, L1), sblock('sweep-d0-r3', 4244, L1)]),
                  jid='job_t', node=M6_A, n=11)
    assert o3['state'] == 'INVALID' and [n for n, k in o3['proofs']['P3'] if not k], (o3['state'], o3['why'])
    # case 4: on the M6 b the plain mean far from the M6 b standing number -> INVALID by the reference half of P3
    o4 = read_for(with_samples(base([P * 1.03] * PLAIN_RUNS, [P * 1.03] * 2), [sblock('sweep-d0', 1, L1), sblock('sweep-d0-r2', 1, L1), sblock('sweep-d0-r3', 1, L1)]), jid='job_t', node=M6_B, n=11)
    assert o4['state'] == 'INVALID' and o4['proofs']['P3'][1][1] is False, (o4['state'], o4['why'])
    # case 5: only two samples -> INVALID by P1
    o5 = read_for(with_samples(base([P] * PLAIN_RUNS, [P, P]), [sblock('sweep-d0', 4242, L1), sblock('sweep-d0-r2', 4243, L1)], taken=2), jid='job_t', node=M6_A, n=11)
    assert o5['state'] == 'INVALID' and [n for n, k in o5['proofs']['P1'] if not k], (o5['state'], o5['why'])
    # case 6: no sample at all (a missing trigger) -> INVALID by P1
    o6 = read_for(base([P] * PLAIN_RUNS, [P, P]) + ['WATCHER DONE samples=0', 'samples taken: 0'], jid='job_t', node=M6_A, n=11)
    assert o6['state'] == 'INVALID' and o6['sample_totals']['all'] == 0, (o6['state'], o6['why'])
    # case 7: the sampled process is not the server -> INVALID by P1
    o7 = read_for(with_samples(base([P] * PLAIN_RUNS, [P, P]), [sblock('sweep-d0', 4242, L1, comm='python3'), sblock('sweep-d0-r2', 4243, L1), sblock('sweep-d0-r3', 4244, L1)]),
                  jid='job_t', node=M6_A, n=11)
    assert o7['state'] == 'INVALID' and any('names the server' in n and not k for n, k in o7['proofs']['P1']), (o7['state'], o7['why'])
    # case 8: the header pid differs from the START pid -> INVALID by P1
    o8 = read_for(with_samples(base([P] * PLAIN_RUNS, [P, P]), [sblock('sweep-d0', 4242, L1, header=False), sblock('sweep-d0-r2', 4243, L1), sblock('sweep-d0-r3', 4244, L1)]),
                  jid='job_t', node=M6_A, n=11)
    assert o8['state'] == 'INVALID', (o8['state'], o8['why'])
    # case 9: a sampled tag that is not a plain run -> INVALID by P2
    o9 = read_for(with_samples(base([P] * PLAIN_RUNS, [P, P]), [sblock('sweep-x-base-d0', 4242, L1), sblock('sweep-d0-r2', 4243, L1), sblock('sweep-d0-r3', 4244, L1)]),
                  jid='job_t', node=M6_A, n=11)
    assert o9['state'] == 'INVALID' and any(not k for _, k in o9['proofs']['P2']), (o9['state'], o9['why'])
    # case 10: the base control out of band -> INVALID (c10's band)
    o10 = read_for(with_samples(base([P] * PLAIN_RUNS, [P * 1.05, P * 1.05]), [sblock('sweep-d0', 4242, L1), sblock('sweep-d0-r2', 4243, L1), sblock('sweep-d0-r3', 4244, L1)]),
                   jid='job_t', node=M6_A, n=11)
    assert o10['state'] == 'INVALID' and not o10['control_band']['ok'], (o10['state'], o10['why'])
    # case 11: a truncated leaf line (its count cut off) is counted as unparsed, never as a zero-count leaf
    bad = sblock('sweep-d0', 4242, L1); bad.insert(4, 'a_very_long_symbol_name_that_was_cut_at_170_chars  (in some)')
    o11 = read_for(with_samples(base([P] * PLAIN_RUNS, [P, P]), [bad, sblock('sweep-d0-r2', 4243, L1), sblock('sweep-d0-r3', 4244, L1)]), jid='job_t', node=M6_A, n=11)
    assert o11['samples']['sweep-d0']['unparsed_lines'] == 1 and o11['state'] == 'MEASURED', (o11['samples']['sweep-d0'], o11['state'])
    # case 12: on the M6 b the reference half of P3 is applied and holds at the standing number; case 13: on the M6 a it is NOT APPLIED
    S12 = [sblock('sweep-d0', 4242, L1), sblock('sweep-d0-r2', 4243, L1), sblock('sweep-d0-r3', 4244, L1)]
    o12 = read_for(with_samples(base([33.5] * PLAIN_RUNS, [33.5, 33.5]), S12), jid='job_t', node=M6_B, n=11)
    o13 = read_for(with_samples(base([31.0] * PLAIN_RUNS, [31.0, 31.0]), S12), jid='job_t', node=M6_A, n=11)
    assert o12['state'] == 'MEASURED' and o12['proofs']['P3'][1][1] is True, (o12['state'], o12['why'])
    assert o13['state'] == 'MEASURED' and 'NOT APPLIED' in o13['proofs']['P3'][1][0], (o13['state'], o13['why'])
    # case 14: on the M6 b a plain mean 4 pct above the standing number -> INVALID by the reference half of P3
    o14 = read_for(with_samples(base([34.9] * PLAIN_RUNS, [34.9, 34.9]), S12), jid='job_t', node=M6_B, n=11)
    assert o14['state'] == 'INVALID' and o14['proofs']['P3'][1][1] is False, (o14['state'], o14['why'])
    render(o)
    n15, n15b = job_name('11b'), job_name('11')
    assert n15 == 'skippy-inkling2-m6bns-c11b-m6b-a09550286976' and n15b == JOB_NAME and '-c11-' not in n15, (n15, n15b)
    print('selftest: 15 cases pass (holds on the non-idle share with the count last; fails with the count first; P3 breaches, two samples, no sample, '
          'a non-server comm, a header pid mismatch, a non-plain tag and a control out of band -> INVALID; a truncated line is unparsed)')


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    if '--selftest' in sys.argv:
        selftest()
        return 0
    if '--log' in sys.argv:
        path = sys.argv[sys.argv.index('--log') + 1]
        render(read_for(C.ablog.lines(path), explicit=True))
        return 0
    assert len(args) == 1 and args[0] in ROUNDS, __doc__
    n = args[0]
    j, is_rerun = job_of(job_name(n))
    assert j is not None, 'no job of round c%s in fleet-jobs-all.json (regenerate the lab view with all statuses first)' % n
    ls = C.ablog.lines('%s%s.log' % (L, j['id']))
    o = read_for(ls, jid=j['id'], node=j.get('machine_node') or j.get('node') or j.get('machine'), is_rerun=is_rerun, n=n)
    render(o)
    if '--write' in sys.argv:
        write(o, j, n)
    return 0


if __name__ == '__main__':
    sys.exit(main())
