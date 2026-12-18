#!/usr/bin/python3
"""submit_fk1.py [--write] - derive (and with --write submit ONCE) the fused-kernel climb's round-1 job on the M6:
the depth-0 STEP BUDGET (per kernel kind: commands, us, bytes and GB/s per step, against the un-instrumented T).

The spec is derived from the round-48 c16 re-run M6 spec (recovery-src/specs/m6bns-c16-m6b-r2.json: the standing bundle
58f0be0e2673 with the kept env, BOTH M6 nodes, node_hw M6-24GB, the depth-0 sweep with INKLING2_SWEEP_EXTRA arms at
INKLING2_SWEEP_EXTRA_DEPTH=0 - the form the round-39 profile used) with exactly these differences, each asserted and
reverted for the identity check:
  the job name; flags.bundle_digest and the BUNDLE_* chunks (the new bundle = the standing bundle + dspark-opkind.patch
  LAST + the kind record block of the harness); INKLING2_PATCHES (+ dspark-opkind.patch, the command AND the env);
  INKLING2_CANDIDATE; INKLING2_SWEEP_EXTRA (the cls arm SKIPPY_OPPROFILE=1 GGML_METAL_OP_PROFILE=1 and the kind arm
  SKIPPY_OPPROFILE=8 GGML_METAL_OP_PROFILE=2, both on the kept env, in the command AND the env); INKLING2_PORT.
Everything else is asserted equal to the source, among them the round-42 sccache env (CMAKE_C_COMPILER_LAUNCHER=/usr/bin/env,
CMAKE_CXX_COMPILER_LAUNCHER=/usr/bin/env, SCCACHE_DISABLE=1). The spec is written once to recovery-src/specs/fk-r1-m6.json
(mode 600). Dry run by default (no env value is printed). --write submits it once with `jy submit`, parses only the job id
and status lines, records them in recovery-src/fk-r1-m6-submit.json and appends the id to recovery-src/job-ids-from-page.json.
Refuses to run again once the submit record holds a job (never submit a job twice; a re-run is `jy rerun`)."""
import copy
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from submit_m3uns import IDS, LINE, STATUS   # noqa: E402

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
SRC = ROOT + '/recovery-src/specs/m6bns-c16-m6b-r2.json'
OUT = ROOT + '/recovery-src/specs/fk-r1-m6.json'
REC = ROOT + '/recovery-src/fk-r1-m6-submit.json'
CHUNKS = ROOT + '/recovery-src/bundles/fk1-work/bundle-chunks.json'
import m6_target   # noqa: E402
NODES = m6_target.target_nodes()
OLD_BID = '58f0be0e2673'
KEPT = 'GGML_METAL_C6_DISPATCH=1 GGML_METAL_MUL_MV_SMALL_K=128 GGML_METAL_MUL_MV_NSG=1'
OLD_X = 'unf:' + KEPT + ' SKIPPY_PIPELAT=1 SKIPPY_OPUNFUSED=1'
NEW_X = 'cls:' + KEPT + ' SKIPPY_OPPROFILE=1 GGML_METAL_OP_PROFILE=1;kind:' + KEPT + ' SKIPPY_OPPROFILE=8 GGML_METAL_OP_PROFILE=2'
OLD_CAND, NEW_CAND = 'm6bns-c16-m6b', 'fk-r1-m6'
OLD_PORT, NEW_PORT = '19599', '19640'
NEW_PATCH = 'dspark-opkind.patch'


def bare(d):
    return d['spec'] if isinstance(d, dict) and set(d) == {'spec'} else d


def derive(src, bid, chunks):
    assert src['name'] == 'skippy-inkling2-m6bns-c16-m6b-' + OLD_BID and src['priority'] == 50
    assert src['target'] == {'executor': 'lab', 'nodes': list(NODES), 'num_nodes': 1, 'spot': False}
    fl = src['runtime']['flags']
    assert fl['node_hw'] == 'M6-24GB' and fl['bundle_digest'] == OLD_BID and fl['candidate'] == OLD_CAND
    env = src['runtime']['env']
    # the round-42 sccache env stays
    assert env['CMAKE_C_COMPILER_LAUNCHER'] == '/usr/bin/env' and env['CMAKE_CXX_COMPILER_LAUNCHER'] == '/usr/bin/env' and env['SCCACHE_DISABLE'] == '1', 'sccache env'
    # the profile protocol stays (the round-39 form: the depth-0 sweep, the extra arms at depth 0, six plain runs)
    assert env['INKLING2_DEPTH_SWEEP'] == '0' and env['INKLING2_SWEEP_EXTRA_DEPTH'] == '0' and env['INKLING2_SWEEP'] == '0'
    assert env['INKLING2_AB_D0'] == '1' and env['INKLING2_ARM_REPS'] == '6' and env['INKLING2_REPS'] == '3' and env['INKLING2_OLD_ENV'] == ''
    assert env['INKLING2_NEW_ENV'] == 'kept:' + KEPT and env['INKLING2_SWEEP_EXTRA'] == OLD_X and env['INKLING2_CANDIDATE'] == OLD_CAND
    assert env['INKLING2_PORT'] == OLD_PORT
    patches = env['INKLING2_PATCHES'].split()
    assert len(patches) == 18 and NEW_PATCH not in patches and patches[-1] == 'dspark-favec-decode-split.patch'
    old_chunks = sorted((int(k[7:]), v) for k, v in env.items() if k.startswith('BUNDLE_'))
    assert [i for i, _ in old_chunks] == list(range(1, 13)) and hashlib.sha256(''.join(v for _, v in old_chunks).encode()).hexdigest()[:12] == OLD_BID
    assert hashlib.sha256(''.join(chunks).encode()).hexdigest()[:12] == bid and len(chunks) == 12
    # the command's exports and the env must agree on every INKLING2_ key both carry
    exps = dict(line[len('export '):].split('=', 1) for line in src['runtime']['command'].split('\n') if line.startswith('export INKLING2_'))
    assert all(env[k] == v.strip('"') for k, v in exps.items() if k in env), 'a command export differs from the env'
    s = copy.deepcopy(src)
    s['name'] = 'skippy-inkling2-fk-r1-m6-' + bid
    s['runtime']['flags']['bundle_digest'] = bid
    s['runtime']['flags']['candidate'] = NEW_CAND
    L = s['runtime']['command'].split('\n')
    subs = [('export INKLING2_PORT="%s"' % OLD_PORT, 'export INKLING2_PORT="%s"' % NEW_PORT),
            ('export INKLING2_CANDIDATE="%s"' % OLD_CAND, 'export INKLING2_CANDIDATE="%s"' % NEW_CAND),
            ('export INKLING2_PATCHES="%s"' % env['INKLING2_PATCHES'], 'export INKLING2_PATCHES="%s %s"' % (env['INKLING2_PATCHES'], NEW_PATCH)),
            ('export INKLING2_SWEEP_EXTRA="%s"' % OLD_X, 'export INKLING2_SWEEP_EXTRA="%s"' % NEW_X)]
    for a, b in subs:
        assert L.count(a) == 1, a
        L = [b if l == a else l for l in L]
    assert 'bash "$WORK/run_ab_sync.sh"' in L and not any('sample' in x or 'WCHK' in x for x in L)
    s['runtime']['command'] = '\n'.join(L)
    e = s['runtime']['env']
    e['INKLING2_PORT'] = NEW_PORT
    e['INKLING2_CANDIDATE'] = NEW_CAND
    e['INKLING2_PATCHES'] = env['INKLING2_PATCHES'] + ' ' + NEW_PATCH
    e['INKLING2_SWEEP_EXTRA'] = NEW_X
    for k in list(e):
        if k.startswith('BUNDLE_'):
            del e[k]
    for i, c in enumerate(chunks, 1):
        e['BUNDLE_%d' % i] = c
    back = copy.deepcopy(s)
    back['name'] = src['name']
    back['runtime']['flags']['bundle_digest'] = OLD_BID
    back['runtime']['flags']['candidate'] = OLD_CAND
    back['runtime']['command'] = src['runtime']['command']
    back['runtime']['env'] = copy.deepcopy(src['runtime']['env'])
    assert json.dumps(back, sort_keys=True) == json.dumps(src, sort_keys=True), 'a seventh difference'
    assert s['budget']['max_duration_s'] == 14400 and s['retries'] == 0
    exps2 = dict(line[len('export '):].split('=', 1) for line in s['runtime']['command'].split('\n') if line.startswith('export INKLING2_'))
    assert all(s['runtime']['env'][k] == v.strip('"') for k, v in exps2.items() if k in s['runtime']['env']), 'the new exports differ from the new env'
    assert {k for k in s['runtime']['env'] if k.startswith('BUNDLE_')} == {'BUNDLE_%d' % i for i in range(1, 13)}
    assert set(s['runtime']['env']) == set(src['runtime']['env']), 'an env key was added or removed'
    return s, len(patches) + 1


def main():
    args = [a for a in sys.argv[1:] if a != '--write']
    assert not args, __doc__
    write = '--write' in sys.argv
    bc = json.load(open(CHUNKS))
    bid, chunks = bc['bundle'], bc['chunks']
    src = bare(json.load(open(SRC)))
    s, n_patches = derive(src, bid, chunks)
    txt = json.dumps(s, indent=1, sort_keys=True) + '\n'
    sha = hashlib.sha256(txt.encode()).hexdigest()
    if os.path.exists(OUT):
        assert bare(json.load(open(OUT))) == s, 'the existing spec file differs from the derived spec'
    else:
        fd = os.open(OUT, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(txt)
        assert stat.S_IMODE(os.stat(OUT).st_mode) == 0o600 and bare(json.load(open(OUT))) == s
    print('%s | nodes %s | node_hw %s | priority %d | %d patches | bundle %s (12 chunks) | budget %d s | port %s' % (
        s['name'], NODES, s['runtime']['flags']['node_hw'], s['priority'], n_patches, bid, s['budget']['max_duration_s'], NEW_PORT))
    print('spec %s | sha256 %s | arms: 6 x sweep-d0 plain (T), 2 x cls (OPPROFILE=1, class table), 2 x kind (OPPROFILE=8 OP_PROFILE=2, the kind table), depth 0' % (
        os.path.basename(OUT), sha[:16]))
    if os.path.exists(REC):
        done = json.load(open(REC))
        assert done.get('job'), 'a submit record without a job id: read it before doing anything'
        print('RECORD EXISTS: %s status %s - never submit a job twice; a re-run is `jy rerun %s`' % (done['job'], done.get('status'), done['job']))
        return 0
    if not write:
        print('dry run OK - nothing submitted; re-run with --write')
        return 0
    tmp = '/tmp/fk-r1-m6-submit.json'
    with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'w') as f:
        json.dump({'spec': s}, f)
    os.chmod(tmp, 0o600)
    assert stat.S_IMODE(os.stat(tmp).st_mode) == 0o600
    log = '/tmp/fk-r1-m6-submit.log'
    with open(log, 'w') as lf:
        os.chmod(log, 0o600)
        home = os.path.expanduser('~')
        r = subprocess.run(['jy', 'submit', tmp], stdout=lf, stderr=subprocess.STDOUT,
                           env=dict(os.environ, PATH='/opt/homebrew/bin:/usr/local/bin:' + home + '/.local/bin:' + home + '/.cargo/bin:' + os.environ.get('PATH', '')))
    out_txt = open(log, errors='replace').read()
    m, st = LINE.search(out_txt), STATUS.search(out_txt)
    out = {'round': 'fk-r1', 'campaign': 'Inkling 2 Mini (Q4) on M6 - fused-kernel hill climb (CAMPAIGN.md)',
           'candidate': 'round 1: the step budget on M6 (per kernel kind, depth 0; a profile, no verdict; the standing number does not move)',
           'job': m.group(1) if m else None, 'status': st.group(1) if st else None,
           'note_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
           'spec': 'recovery-src/specs/fk-r1-m6.json', 'spec_sha256': sha, 'derived_from': 'recovery-src/specs/m6bns-c16-m6b-r2.json', 'bundle': bid,
           'differences': ['name', 'flags.bundle_digest + BUNDLE_1..12', 'INKLING2_PATCHES (+dspark-opkind.patch, command and env)',
                           'INKLING2_CANDIDATE', 'INKLING2_SWEEP_EXTRA (cls and kind arms, command and env)', 'INKLING2_PORT']}
    fd = os.open(REC, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w') as f:
        f.write(json.dumps(out, indent=1, sort_keys=True) + '\n')
    assert json.load(open(REC)) == out
    if not m or not st:
        err = re.search(r'(validation_failed|Error[^\n]{0,160})', out_txt)
        print('SUBMIT FAILED rc=%d: %s - recorded; read the lab before any other submit' % (r.returncode, err.group(1) if err else 'no job line'))
        return 1
    ids = json.load(open(IDS))
    before = len(ids)
    if out['job'] not in ids:
        ids.append(out['job'])
    open(IDS, 'w').write(json.dumps(ids, indent=1) + '\n')
    assert json.load(open(IDS)) == ids
    print('%s  status %s  (record %s; id list %d -> %d)' % (out['job'], out['status'], os.path.basename(REC), before, len(ids)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
