#!/usr/bin/python3
"""submit_m3uns.py - submit the lab job of one climb round of the M3 Ultra no-speculation climb, once.

usage: submit_m3uns.py <climb round> [--write]
Dry run by default (validates recovery-src/specs/m3uns-c<round>-m3ultra.json and prints what would be submitted; no spec
content is printed). --write submits it once with `jy submit` (the file is {"spec": ...}; a bare dict fails the lab's
validation), parses only the job id and status lines, records them in recovery-src/m3uns-c<round>-submit.json and appends
the id to recovery-src/job-ids-from-page.json.
Refuses to run again once the round's submit record holds a job (never submit a job twice; a re-run is `jy rerun`).
"""
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import time

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
IDS = os.path.join(ROOT, 'recovery-src/job-ids-from-page.json')
NODE = 'macstudio-4f19n3'
LINE = re.compile(r'^job\s+(job_[a-z0-9]+)\s*$', re.M)          # `jy submit` prints the id and the status on two lines
STATUS = re.compile(r'^status\s+(\w+)\s*$', re.M)
# the environment each climb round's job was registered with (Part A of record/FLEET.md): round 1 = the A/B against the baseline
# arm with the candidate variant `metal:`; round 2 = the depth-0 profile (depth-sweep mode, no A/B arms, two instrumented arms)
EXPECT = {
    1: {'INKLING2_NEW_ENV': 'metal:', 'INKLING2_AB_D0': '1', 'INKLING2_AB_ENV_ONLY': '0', 'INKLING2_SWEEP': '0'},
    2: {'INKLING2_NEW_ENV': '', 'INKLING2_AB_D0': '1', 'INKLING2_AB_ENV_ONLY': '0', 'INKLING2_SWEEP': '0',
        'INKLING2_DEPTH_SWEEP': '0',
        'INKLING2_SWEEP_EXTRA': 'cls:SKIPPY_OPPROFILE=1 GGML_METAL_OP_PROFILE=1;pipe:SKIPPY_PIPELAT=1',
        'INKLING2_SWEEP_EXTRA_DEPTH': '0'},
    3: {'INKLING2_NEW_ENV': '', 'INKLING2_AB_D0': '1', 'INKLING2_AB_ENV_ONLY': '0', 'INKLING2_SWEEP': '0',
        'INKLING2_DEPTH_SWEEP': '0',
        'INKLING2_SWEEP_EXTRA': 'node:GGML_METAL_NODE_PROFILE=8',
        'INKLING2_SWEEP_EXTRA_DEPTH': '0'},
    # round 4 = the iq2_xxs MoE gate/up variant sweep at depth 0 (nine GGML_METAL_IQ2XXS_MV arms, no new patch, no harness change)
    4: {'INKLING2_NEW_ENV': '', 'INKLING2_AB_D0': '1', 'INKLING2_AB_ENV_ONLY': '0', 'INKLING2_SWEEP': '0',
        'INKLING2_DEPTH_SWEEP': '0',
        'INKLING2_SWEEP_EXTRA': 'off:GGML_METAL_IQ2XXS_MV=off;v1:GGML_METAL_IQ2XXS_MV=v1;r8:GGML_METAL_IQ2XXS_MV=r8;'
                                'ru_oh:GGML_METAL_IQ2XXS_MV=ru_oh;rm_oh:GGML_METAL_IQ2XXS_MV=rm_oh;'
                                'f16c_bal:GGML_METAL_IQ2XXS_MV=f16c_bal;mk_bal:GGML_METAL_IQ2XXS_MV=mk_bal;'
                                'g64m_oh:GGML_METAL_IQ2XXS_MV=g64m_oh;f4c_oh:GGML_METAL_IQ2XXS_MV=f4c_oh',
        'INKLING2_SWEEP_EXTRA_DEPTH': '0'},
    # round 5 = the FA vec decode-configuration sweep at depth 0 (two untested legal decode configurations of family 9's row through ONE
    # measurement switch, plus the positive control that forces the table's own configuration; no harness change)
    5: {'INKLING2_NEW_ENV': '', 'INKLING2_AB_D0': '1', 'INKLING2_AB_ENV_ONLY': '0', 'INKLING2_SWEEP': '0',
        'INKLING2_DEPTH_SWEEP': '0',
        'INKLING2_SWEEP_EXTRA': 'ne1:GGML_METAL_FA_VEC_CFG=1,1;ne2:GGML_METAL_FA_VEC_CFG=1,2;'
                                'ne4:GGML_METAL_FA_VEC_CFG=1,4',
        'INKLING2_SWEEP_EXTRA_DEPTH': '0'},
    # round 5b = the SAME question as round 5, re-registered on the operator's word "Rerun it": the identical bundle and arms, and the
    # job's inline proof dump widened to FA_VEC_PICK (the clause c5's job could not satisfy)
    '5b': {'INKLING2_NEW_ENV': '', 'INKLING2_AB_D0': '1', 'INKLING2_AB_ENV_ONLY': '0', 'INKLING2_SWEEP': '0',
           'INKLING2_DEPTH_SWEEP': '0',
           'INKLING2_SWEEP_EXTRA': 'ne1:GGML_METAL_FA_VEC_CFG=1,1;ne2:GGML_METAL_FA_VEC_CFG=1,2;'
                                   'ne4:GGML_METAL_FA_VEC_CFG=1,4',
           'INKLING2_SWEEP_EXTRA_DEPTH': '0'},
    # round 6 = the dispatch class: ONE candidate binary with two variants (kept: no extra environment, the kept tree's dispatches;
    # c6: GGML_METAL_C6_DISPATCH=1), the A/B mode with the depth-0 arms - six arms per repetition, decided new-c6-d0 against
    # new-kept-d0 (Part A 'Round 34, climb round c6' and its addendum, registered 2026-12-13T23:18Z, before the spec)
    6: {'INKLING2_NEW_ENV': 'kept:;c6:GGML_METAL_C6_DISPATCH=1', 'INKLING2_AB_D0': '1', 'INKLING2_AB_ENV_ONLY': '0',
          'INKLING2_SWEEP': '0', 'INKLING2_DEPTH_SWEEP': '', 'INKLING2_SWEEP_EXTRA': '', 'INKLING2_SWEEP_EXTRA_DEPTH': '0'},
    # round 7 = the tail of the model's residual query mix() in ONE dispatch behind GGML_METAL_C7_MIX (one new patch on top of the kept set
    # + the c6 patch; kept = the kept state, the c6 switch set; c7 = the c6 switch and the c7 switch set)
    7: {'INKLING2_NEW_ENV': 'kept:GGML_METAL_C6_DISPATCH=1;c7:GGML_METAL_C6_DISPATCH=1 GGML_METAL_C7_MIX=1', 'INKLING2_AB_D0': '1',
          'INKLING2_AB_ENV_ONLY': '0', 'INKLING2_SWEEP': '0', 'INKLING2_DEPTH_SWEEP': '', 'INKLING2_SWEEP_EXTRA': '',
          'INKLING2_SWEEP_EXTRA_DEPTH': '0'},
    # round 8 = the layout class: the 199 copies of the mix slices per decode step disappear by layout, builder only, behind INKLING2_C8_LAYOUT
    # (one new patch on top of the kept set + the c6 patch; kept = the kept state, the c6 switch set; c8 = the c6 switch and INKLING2_C8_LAYOUT=1;
    # Part A 'Round 34, climb round c8' 2026-12-14T14:18:11Z and its ADDENDUM, before the spec)
    8: {'INKLING2_NEW_ENV': 'kept:GGML_METAL_C6_DISPATCH=1;c8:GGML_METAL_C6_DISPATCH=1 INKLING2_C8_LAYOUT=1', 'INKLING2_AB_D0': '1',
        'INKLING2_AB_ENV_ONLY': '0', 'INKLING2_SWEEP': '0', 'INKLING2_DEPTH_SWEEP': '', 'INKLING2_SWEEP_EXTRA': '',
        'INKLING2_SWEEP_EXTRA_DEPTH': '0'},
    # round 9 = the dispatch-mechanics class: a depth-0 env sweep on the kept state, NO new patch (the c8 bundle's patch queue, the c8 switch
    # never set). The plain arm is the kept state (INKLING2_NEW_ENV kept:GGML_METAL_C6_DISPATCH=1 - the harness runs the plain arm with the
    # first variant and a sweep arm with its own pairs only), so every arm carries the kept switch plus its knob; base = the kept switch
    # alone (the repeatability control); Part A 'Round 34, climb round c9' 2026-12-14T19:22:00Z and its ADDENDUM, before the spec
    9: {'INKLING2_NEW_ENV': 'kept:GGML_METAL_C6_DISPATCH=1', 'INKLING2_AB_D0': '1', 'INKLING2_AB_ENV_ONLY': '0', 'INKLING2_SWEEP': '0',
        'INKLING2_DEPTH_SWEEP': '0',
        'INKLING2_SWEEP_EXTRA': ';'.join('%s:%s' % (k, v) for k, v in (
            ('base', 'GGML_METAL_C6_DISPATCH=1'),
            ('ncb2', 'GGML_METAL_C6_DISPATCH=1 GGML_METAL_N_CB=2'), ('ncb3', 'GGML_METAL_C6_DISPATCH=1 GGML_METAL_N_CB=3'),
            ('ncb4', 'GGML_METAL_C6_DISPATCH=1 GGML_METAL_N_CB=4'), ('ncb6', 'GGML_METAL_C6_DISPATCH=1 GGML_METAL_N_CB=6'),
            ('ncb8', 'GGML_METAL_C6_DISPATCH=1 GGML_METAL_N_CB=8'),
            ('nmf0', 'GGML_METAL_C6_DISPATCH=1 GGML_METAL_N_MAIN_FRAC=0.0'), ('nmf3', 'GGML_METAL_C6_DISPATCH=1 GGML_METAL_N_MAIN_FRAC=0.3'),
            ('nmf5', 'GGML_METAL_C6_DISPATCH=1 GGML_METAL_N_MAIN_FRAC=0.5'),
            ('nmm1', 'GGML_METAL_C6_DISPATCH=1 GGML_METAL_N_MAIN_MIN=1'), ('nmm1024', 'GGML_METAL_C6_DISPATCH=1 GGML_METAL_N_MAIN_MIN=1024'),
            ('nores', 'GGML_METAL_C6_DISPATCH=1 GGML_METAL_NO_RESIDENCY=1'),
            ('rka0', 'GGML_METAL_C6_DISPATCH=1 GGML_METAL_RESIDENCY_KEEP_ALIVE_S=0'),
            ('rka60', 'GGML_METAL_C6_DISPATCH=1 GGML_METAL_RESIDENCY_KEEP_ALIVE_S=60'),
            ('noconc', 'GGML_METAL_C6_DISPATCH=1 GGML_METAL_CONCURRENCY_DISABLE=1'),
            ('noshb', 'GGML_METAL_C6_DISPATCH=1 GGML_METAL_SHARED_BUFFERS_DISABLE=1'))),
        'INKLING2_SWEEP_EXTRA_DEPTH': '0'},
}
# round 9b = round 9's spec CORRECTED (Part A ADDENDUM 2 of 2026-12-14T20:04:44Z): the IDENTICAL environment. The first c9 submission
# (job_y2tt5mp9zqv3mjh, cancelled, HISTORY) ran the c8 configuration: the job's inline command EXPORTS the INKLING2 variables before it
# starts the harness and the c9 maker changed runtime.env only. From here on the submit check asserts every export line against runtime.env.
EXPECT['9b'] = dict(EXPECT[9])

# round 10 = the backend default optimization passes: a depth-0 env sweep on the kept state, NO new patch (the c9b bundle's patch queue,
# the c8 switch never set). The plain arm is the kept state (INKLING2_NEW_ENV kept:GGML_METAL_C6_DISPATCH=1 - the harness runs the plain
# arm with the first variant and a sweep arm with its own pairs only), so every arm carries the kept switch plus its setting; base = the
# kept switch alone (the repeatability control); Part A 'Round 34, climb round c10' 2026-12-14T21:38:45Z, before the spec
EXPECT[10] = dict(EXPECT[9], INKLING2_SWEEP_EXTRA=';'.join('%s:%s' % (k, v) for k, v in (
    ('base', 'GGML_METAL_C6_DISPATCH=1'),
    ('nofusion', 'GGML_METAL_C6_DISPATCH=1 GGML_METAL_FUSION_DISABLE=1'),
    ('nogopt', 'GGML_METAL_C6_DISPATCH=1 GGML_METAL_GRAPH_OPTIMIZE_DISABLE=1'),
    ('nobf16', 'GGML_METAL_C6_DISPATCH=1 GGML_METAL_BF16_DISABLE=1'))))

# round 11 = the host-side call-stack PROFILE of the kept state at depth 0 (Part A 'Round 34, climb round c11' 2026-12-14T23:04:19Z, with its
# ADDENDUM, before the spec): no new patch (the c9b bundle's patch queue), the plain arm = the kept state (unsampled, the neutrality control
# against the c10 plain arm), base = the kept switch alone (the repeatability control). The watcher is in the job's command line, never in the
# environment: the environment is c10's minus its three pass arms.
EXPECT[11] = dict(EXPECT[10], INKLING2_SWEEP_EXTRA='base:GGML_METAL_C6_DISPATCH=1')
# round 11b = c11's ONE repeat by the CORRECTED watcher (ADDENDUM 3 of Part A, 2026-12-15T01:03Z, before the spec): the environment
# is c11's; only the label INKLING2_CANDIDATE differs (checked like any other round). Never a jy rerun of job_pyh6qyqe5h000dw: its
# identical command would reproduce the defect.
EXPECT['11b'] = EXPECT[11]
# round 12 = the per-lookup MUL_MV_ID_TUNING stderr write of the kept Metal backend, behind GGML_METAL_C12_NO_TUNING_LOG (one new patch on
# top of the kept set + the c6 patch; kept = the kept state, the c6 switch set; c12 = the c6 switch and GGML_METAL_C12_NO_TUNING_LOG=1;
# Part A 'Round 34, climb round c12' 2026-12-15T02:38:40Z and its ADDENDUM 02:56:36Z, before the spec)
EXPECT[12] = {'INKLING2_NEW_ENV': 'kept:GGML_METAL_C6_DISPATCH=1;c12:GGML_METAL_C6_DISPATCH=1 GGML_METAL_C12_NO_TUNING_LOG=1',
              'INKLING2_AB_D0': '1', 'INKLING2_AB_ENV_ONLY': '0', 'INKLING2_SWEEP': '0', 'INKLING2_DEPTH_SWEEP': '', 'INKLING2_SWEEP_EXTRA': '',
              'INKLING2_SWEEP_EXTRA_DEPTH': '0',
              'INKLING2_PATCHES': ' '.join([
                  'dspark-opprofile.patch', 'dspark-fusionstats.patch', 'dspark-chunking.patch', 'dspark-unfused.patch', 'dspark-classrun.patch',
                  'dspark-fusion3d.patch', 'dspark-widebin.patch', 'dspark-ctltanh.patch', 'dspark-relbias.patch', 'dspark-mixtail.patch',
                  'dspark-convstore.patch', 'dspark-iq2kernel-cgoh.patch', 'dspark-iq2xxs-m1-default.patch', 'dspark-iq2xxs-m2-default.patch',
                  'dspark-c6-dispatch.patch', 'dspark-c12-tuning-log.patch'])}


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    assert len(args) == 1 and re.fullmatch(r'[0-9]+[a-z]?', args[0]), __doc__
    n = args[0] if not args[0].isdigit() else int(args[0])
    write = '--write' in sys.argv
    cand = 'm3uns-c%s-m3ultra' % n
    path = os.path.join(ROOT, 'recovery-src/specs/%s.json' % cand)
    rec = os.path.join(ROOT, 'recovery-src/%s-submit.json' % cand)
    s = json.load(open(path))
    env = s['runtime']['env']
    bid = s['runtime']['flags']['bundle_digest']
    rev = s['runtime']['workspace']['repos'][0]['rev']
    assert s['name'] == 'skippy-inkling2-%s-%s' % (cand, bid), s['name']
    assert re.fullmatch(r'[0-9a-f]{40}', rev) and env['JIANYANG_COMMIT'] == rev, 'revision'
    patches = env['INKLING2_PATCHES'].split()
    assert patches and len(set(patches)) == len(patches) and all(p.endswith('.patch') for p in patches), 'patch list'
    assert n in EXPECT, 'no climb round %s is registered' % n
    assert {k: env[k] for k in EXPECT[n]} == EXPECT[n], 'the environment is not the registered one'
    # the inline command EXPORTS the environment before it starts the harness: every export line must equal runtime.env
    exported = 0
    for l in s['runtime']['command'].split('\n'):
        if l.startswith('export INKLING2_') and l.endswith('"'):
            k, v = l[len('export '):-1].split('="', 1)
            assert env.get(k) == v, ('an export line of the command differs from runtime.env', k)
            exported += 1
    assert exported == len([k for k in env if k.startswith('INKLING2_')]), 'the command must export every INKLING2 variable'
    assert env['INKLING2_CANDIDATE'] == cand and s['runtime']['flags']['candidate'] == cand
    assert env['INKLING2_ARM_REPS'] == '6' and env['INKLING2_REPS'] == '3' and env['INKLING2_CTX'] == '4096', 'protocol'
    chunks = sorted((int(k[7:]), v) for k, v in env.items() if k.startswith('BUNDLE_'))
    assert [i for i, _ in chunks] == list(range(1, len(chunks) + 1)) and all(v for _, v in chunks), 'bundle chunks'
    assert hashlib.sha256(''.join(v for _, v in chunks).encode()).hexdigest()[:12] == bid, 'the chunks are not the bundle'
    assert s['target']['nodes'] == [NODE] and s['target']['executor'] == 'lab' and s['target']['num_nodes'] == 1
    print('%s | node %s | rev %s | %d candidate patches | bundle %s (%d chunks) | budget %d s' % (
        s['name'], NODE, rev[:8], len(patches), bid, len(chunks), s['budget']['max_duration_s']))
    if os.path.exists(rec):
        done = json.load(open(rec))
        assert done.get('job'), 'a submit record without a job id: read it before doing anything (%s)' % os.path.basename(rec)
        print('RECORD EXISTS (%s): %s status %s - never submit a job twice; a re-run is `jy rerun %s`' % (
            os.path.basename(rec), done['job'], done.get('status'), done['job']))
        return 0
    if not write:
        print('dry run OK - the spec validates; nothing submitted; re-run with --write')
        return 0
    tmp = '/tmp/%s-submit.json' % cand
    with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'w') as f:
        json.dump({'spec': s}, f)
    os.chmod(tmp, 0o600)
    assert stat.S_IMODE(os.stat(tmp).st_mode) == 0o600
    log = '/tmp/%s-submit.log' % cand
    with open(log, 'w') as lf:
        os.chmod(log, 0o600)
        r = subprocess.run(['jy', 'submit', tmp], stdout=lf, stderr=subprocess.STDOUT,
                           env=dict(os.environ, PATH='/opt/homebrew/bin:/usr/local/bin:' + os.path.expanduser('~') + '/.local/bin:' + os.path.expanduser('~') + '/.cargo/bin:' + os.environ.get('PATH', '')))
    txt = open(log, errors='replace').read()
    m, st = LINE.search(txt), STATUS.search(txt)
    out = {'round': n, 'job': m.group(1) if m else None, 'status': st.group(1) if st else None,
           'note_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    fd = os.open(rec, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w') as f:
        f.write(json.dumps(out, indent=1, sort_keys=True) + '\n')
    assert json.load(open(rec)) == out, 'record read-back'
    if not m or not st:
        err = re.search(r'(validation_failed|Error[^\n]{0,160})', txt)
        print('SUBMIT FAILED rc=%d: %s - recorded in %s; read the lab before any other submit' % (
            r.returncode, err.group(1) if err else 'no job line', os.path.basename(rec)))
        return 1
    ids = json.load(open(IDS))
    before = len(ids)
    if out['job'] not in ids:
        ids.append(out['job'])
    open(IDS, 'w').write(json.dumps(ids, indent=1) + '\n')
    assert json.load(open(IDS)) == ids
    print('%s  status %s  (record %s; id list %d -> %d)' % (out['job'], out['status'], os.path.basename(rec), before, len(ids)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
