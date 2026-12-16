#!/usr/bin/python3
"""submit_m6bns_c16.py [--write] - derive (and with --write submit ONCE) the round-48 c16 job on the two M6 nodes (Round 48, M6B-NS; a PROFILE
round: no patch, no verdict; Part A of record/FLEET.md registered 2026-12-16T13:07:07Z before any spec; the local gate
r34-local/gate-m6c16/correctness.log PASSED 2026-12-16T13:04:29Z - 13 checks, 0 failed; the reader tools/m6bns_unfused.py is self-tested).

The spec is derived from recovery-src/specs/m6bns-c15-m6b.json (the round-47 job spec that built and ran on the M6 nodes, with the three
launcher keys that neutralize the compiler launcher) with these differences, each asserted: the name, the candidate and the bundle digest
(m6bns-c16-m6b, 58f0be0e2673); the twelve BUNDLE chunks of the new bundle (the standing bundle b4545b536a96 with ONLY run_ab_sync.sh changed:
the OPUNFUSED record of the instrumented extra-arm logs; the eighteen patches byte for byte, asserted here against the base bundle);
INKLING2_NEW_ENV becomes the kept cell only; INKLING2_SWEEP_EXTRA becomes the one instrumented arm unf = the kept env plus SKIPPY_PIPELAT=1
SKIPPY_OPUNFUSED=1 at INKLING2_SWEEP_EXTRA_DEPTH 0 (two runs, as the harness header says); the command's exports follow (candidate, port
19599, NEW_ENV, SWEEP_EXTRA). Everything else is asserted equal: the nodes (BOTH M6 nodes), node_hw, priority 50, budget 14400 s, retries 0,
the three launcher keys, INKLING2_PATCHES (18), reps 3, arm reps 6, ctx 4096, AB_D0, SWEEP 0, the KNOBPROOF grep. The spec is written once
to recovery-src/specs/m6bns-c16-m6b.json (mode 600). Dry run by default (no env value is printed). --write submits it once with `jy submit`,
parses only the job id and status lines, records them in recovery-src/m6bns-c16-m6b-submit.json and appends the id to
recovery-src/job-ids-from-page.json. A submit record with a job id stops every later --write: never submit a job twice.
"""
import base64
import copy
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import time

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
SRC = ROOT + '/recovery-src/specs/m6bns-c15-m6b.json'
OUT = ROOT + '/recovery-src/specs/m6bns-c16-m6b.json'
REC = ROOT + '/recovery-src/m6bns-c16-m6b-submit.json'
OLD_BID, BID, HW, CAND = 'b4545b536a96', '58f0be0e2673', 'M6-24GB', 'm6bns-c16-m6b'
PORT = '19599'
ADD_ENV = {'CMAKE_C_COMPILER_LAUNCHER': '/usr/bin/env', 'CMAKE_CXX_COMPILER_LAUNCHER': '/usr/bin/env', 'SCCACHE_DISABLE': '1'}
HEAD_A = '## Round 48 - the M6 no-speculation climb (M6B-NS), round c16'
GATE = ROOT + '/r34-local/gate-m6c16/correctness.log'
KEPT = ['GGML_METAL_C6_DISPATCH=1', 'GGML_METAL_MUL_MV_SMALL_K=128', 'GGML_METAL_MUL_MV_NSG=1']   # the standing kept env
NEW_ENV = 'kept:' + ' '.join(KEPT)
XENV = 'unf:' + ' '.join(KEPT) + ' SKIPPY_PIPELAT=1 SKIPPY_OPUNFUSED=1'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from submit_m3uns import IDS, LINE, STATUS   # noqa: E402
import m6_target   # noqa: E402
import m6bns_unfused as R   # noqa: E402

NODES = m6_target.target_nodes()          # BOTH M6 nodes: the operator's word of 2026-12-14T12:26Z


def bare(d):
    return d['spec'] if isinstance(d, dict) and set(d) == {'spec'} else d


def sha_file(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def derive(src):
    assert src['name'] == 'skippy-inkling2-m6bns-c15-m6b-' + OLD_BID and src['priority'] == 50
    assert src['target'] == {'executor': 'lab', 'nodes': list(NODES), 'num_nodes': 1, 'spot': False}
    fl = src['runtime']['flags']
    assert fl['node_hw'] == HW and fl['bundle_digest'] == OLD_BID and fl['candidate'] == 'm6bns-c15-m6b'
    env = src['runtime']['env']
    assert all(env.get(k) == v for k, v in ADD_ENV.items()), 'the source spec must carry the three launcher keys'
    assert env['JIANYANG_COMMIT'] == src['runtime']['workspace']['repos'][0]['rev']
    assert env['INKLING2_CANDIDATE'] == 'm6bns-c15-m6b' and env['INKLING2_DEPTH_SWEEP'] == '' and env['INKLING2_SWEEP_EXTRA'] == ''
    assert env['INKLING2_ARM_REPS'] == '6' and env['INKLING2_REPS'] == '3' and env['INKLING2_CTX'] == '4096'
    assert env['INKLING2_AB_D0'] == '1' and env['INKLING2_AB_ENV_ONLY'] == '0'
    assert env['INKLING2_PORT'] == '19598', env['INKLING2_PORT']
    assert env['INKLING2_SWEEP'] == '0' and env['INKLING2_SWEEP_EXTRA_DEPTH'] == '0' and env['INKLING2_SWEEP_ROUNDS'] == '3'
    old_chunks = sorted((int(k[7:]), v) for k, v in env.items() if k.startswith('BUNDLE_'))
    assert [i for i, _ in old_chunks] == list(range(1, 13)) and hashlib.sha256(''.join(v for _, v in old_chunks).encode()).hexdigest()[:12] == OLD_BID
    patches = env['INKLING2_PATCHES'].split()
    assert len(patches) == 18 and len(set(patches)) == 18 and patches[-1] == 'dspark-favec-decode-split.patch' and 'dspark-unfused.patch' in patches
    assert env['INKLING2_NEW_ENV'].split(';')[0] == NEW_ENV, 'the kept cell must be the standing kept env'
    raw = open('%s/recovery-src/bundles/%s/BUNDLE.tar.xz' % (ROOT, BID), 'rb').read()
    b64 = base64.b64encode(raw).decode()
    assert hashlib.sha256(b64.encode()).hexdigest()[:12] == BID, 'the bundle id must be the digest of its base64 text'
    chunks = [b64[i:i + 11000] for i in range(0, len(b64), 11000)]
    assert len(chunks) == 12 and all(len(c) == 11000 for c in chunks[:-1]), len(chunks)
    man = json.load(open('%s/recovery-src/bundles/%s/MANIFEST.json' % (ROOT, BID)))
    assert man.get('derived_from') == OLD_BID and man.get('bundle') == BID and man.get('patch_change') == [], 'the manifest must name the standing bundle as its base and no patch change'
    assert hashlib.sha256(raw).hexdigest() == man['digests']['sha256_xz']
    for p in patches:   # the eighteen patches byte for byte those of the standing bundle
        h = sha_file('%s/recovery-src/bundles/%s/%s' % (ROOT, BID, p))
        assert h == man['queue_sha256'][p] == sha_file('%s/recovery-src/bundles/%s/%s' % (ROOT, OLD_BID, p)), p
    s = copy.deepcopy(src)
    e = s['runtime']['env']
    for i, _ in old_chunks:
        del e['BUNDLE_%d' % i]
    for i, c in enumerate(chunks, 1):
        e['BUNDLE_%d' % i] = c
    e['INKLING2_CANDIDATE'] = CAND
    e['INKLING2_PORT'] = PORT
    e['INKLING2_NEW_ENV'] = NEW_ENV
    e['INKLING2_SWEEP_EXTRA'] = XENV
    cmd = src['runtime']['command']
    for old, new in [('export INKLING2_CANDIDATE="m6bns-c15-m6b"', 'export INKLING2_CANDIDATE="%s"' % CAND),
                     ('export INKLING2_PORT="19598"', 'export INKLING2_PORT="%s"' % PORT),
                     ('export INKLING2_NEW_ENV="%s"' % env['INKLING2_NEW_ENV'], 'export INKLING2_NEW_ENV="%s"' % NEW_ENV),
                     ('export INKLING2_SWEEP_EXTRA=""', 'export INKLING2_SWEEP_EXTRA="%s"' % XENV)]:
        assert cmd.count(old) == 1, old[:48]
        cmd = cmd.replace(old, new)
    assert cmd.count(CAND) == 1 and 'm6bns-c15' not in cmd and '19598' not in cmd and 'FA_VEC_CFG' not in cmd.split("grep -E '")[0]
    assert cmd.count('bash "$WORK/run_ab_sync.sh"') == 1 and cmd.split('\n')[-2:] == ['exit $rc', '']
    s['runtime']['command'] = cmd
    s['runtime']['flags'] = dict(fl, bundle_digest=BID, candidate=CAND)
    s['name'] = 'skippy-inkling2-m6bns-c16-m6b-' + BID
    assert all(s[k] == src[k] for k in src if k not in ('runtime', 'name'))
    assert all(s['runtime'][k] == src['runtime'][k] for k in src['runtime'] if k not in ('env', 'command', 'flags'))
    changed = sorted(k for k in e if e[k] != env.get(k))
    # the tar.xz streams of the two bundles share their leading members, so the leading base64 chunks may be identical by content (the digest above is what counts)
    assert set(changed) <= set(['INKLING2_CANDIDATE', 'INKLING2_PORT', 'INKLING2_NEW_ENV', 'INKLING2_SWEEP_EXTRA'] + ['BUNDLE_%d' % i for i in range(1, 13)]), changed
    assert {'INKLING2_CANDIDATE', 'INKLING2_PORT', 'INKLING2_NEW_ENV', 'INKLING2_SWEEP_EXTRA'} <= set(changed) and any(k.startswith('BUNDLE_') for k in changed), changed
    assert set(e) == set(env) and all(e[k] == v for k, v in ADD_ENV.items()) and e['INKLING2_PATCHES'] == env['INKLING2_PATCHES']
    # the command's exports and the env must agree on every INKLING2_ key both carry
    exps = dict(line[len('export '):].split('=', 1) for line in s['runtime']['command'].split('\n') if line.startswith('export INKLING2_'))
    assert all(e[k] == v.strip('"') for k, v in exps.items() if k in e), 'the new exports differ from the new env'
    assert s['budget']['max_duration_s'] == 14400 and s['retries'] == 0
    # the reader's constants: the bundle, the round, the kind and the two switches of the arm
    assert (R.BID, R.ROUND, R.KIND) == (BID, 48, 'm6bns-unfused') and R.SWITCHES == ('SKIPPY_PIPELAT=1', 'SKIPPY_OPUNFUSED=1')
    arms = dict(x.split(':', 1) for x in (NEW_ENV + ';' + XENV).split(';'))
    assert sorted(arms) == ['kept', 'unf'] and arms['kept'].split() == KEPT and arms['unf'].split() == KEPT + list(R.SWITCHES)
    return s


def main():
    args = [a for a in sys.argv[1:] if a != '--write']
    assert not args, __doc__
    write = '--write' in sys.argv
    fle = open(ROOT + '/record/FLEET.md', encoding='utf-8').read()
    assert fle.count(HEAD_A) == 1, 'Part A "Round 48" must be registered first'
    gate = open(GATE, errors='replace').read().rstrip('\n').split('\n')
    assert any(x.startswith('GATE VERDICT PASS') for x in gate[-4:]) and gate[-3].startswith('r48-c16-local-gate: verdict rc=0') and gate[-2].startswith('GATE VERDICT PASS') and gate[-1].startswith('GATE_RUN_EXIT 0 ')   # the c16 gate writes: verdict rc, GATE VERDICT, GATE_RUN_EXIT, 'the local gate of round 48 must have passed'
    bad = R.selftest()
    assert not bad, 'the reader selftest must pass: %s' % bad
    src = bare(json.load(open(SRC)))
    s = derive(src)
    txt = json.dumps(s, indent=1, sort_keys=True) + '\n'
    sha = hashlib.sha256(txt.encode()).hexdigest()
    if os.path.exists(OUT):
        assert bare(json.load(open(OUT))) == s, 'the existing spec file differs from the derived spec'
    else:
        fd = os.open(OUT, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(txt)
        assert stat.S_IMODE(os.stat(OUT).st_mode) == 0o600 and bare(json.load(open(OUT))) == s
    print('%s | nodes %s | node_hw %s | priority %d | 18 patches (byte for byte the standing queue) | bundle %s (12 chunks) | launcher keys 3 | budget %d s | retries %d' % (
        s['name'], NODES, HW, s['priority'], BID, s['budget']['max_duration_s'], s['retries']))
    print('spec %s | sha256 %s | %d bytes | command %d lines | derived from the c15 spec: name, candidate, bundle chunks, digest, NEW_ENV (kept only), SWEEP_EXTRA (the unf arm), port - asserted; everything else equal' % (
        os.path.basename(OUT), sha[:16], len(txt), len(s['runtime']['command'].split('\n'))))
    if os.path.exists(REC):
        done = json.load(open(REC))
        assert done.get('job'), 'a submit record without a job id: read it before doing anything'
        print('RECORD EXISTS: %s status %s - never submit a job twice; a re-run is `jy rerun %s`' % (done['job'], done.get('status'), done['job']))
        return 0
    if not write:
        print('dry run OK - nothing submitted; re-run with --write')
        return 0
    tmp = '/tmp/m6bns-c16-m6b-submit.json'
    with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'w') as f:
        json.dump({'spec': s}, f)
    os.chmod(tmp, 0o600)
    assert stat.S_IMODE(os.stat(tmp).st_mode) == 0o600
    log = '/tmp/m6bns-c16-m6b-submit.log'
    with open(log, 'w') as lf:
        os.chmod(log, 0o600)
        home = os.path.expanduser('~')
        r = subprocess.run(['jy', 'submit', tmp], stdout=lf, stderr=subprocess.STDOUT,
                           env=dict(os.environ, PATH='/opt/homebrew/bin:/usr/local/bin:' + home + '/.local/bin:' + home + '.cargo/bin:' + os.environ.get('PATH', '')))
    out_txt = open(log, errors='replace').read()
    m, st = LINE.search(out_txt), STATUS.search(out_txt)
    if not (m and st):
        jm = re.search(r'"id"\s*:\s*"(job_[a-z0-9]+)"', out_txt)
        js = re.search(r'"status"\s*:\s*"(\w+)"', out_txt)
        m, st = (jm, js) if (jm and js) else (m, st)
    out = {'round': 48, 'campaign': 'M6B-NS',
           'candidate': 'round 48 c16: the unfused-dispatch structure profile of the standing state at depth 0 (a PROFILE round: no patch, no verdict) on the bundle 58f0be0e2673 (the standing bundle with only the OPUNFUSED record of run_ab_sync.sh); the arm unf = the kept env plus SKIPPY_PIPELAT=1 SKIPPY_OPUNFUSED=1',
           'job': m.group(1) if m else None, 'status': st.group(1) if st else None,
           'note_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
           'spec': 'recovery-src/specs/m6bns-c16-m6b.json', 'spec_sha256': sha, 'derived_from': 'recovery-src/specs/m6bns-c15-m6b.json', 'bundle': BID,
           'gate': 'r34-local/gate-m6c16/correctness.log: GATE VERDICT PASS 2026-12-16T13:04:29Z (13 checks, 0 failed)',
           'differences': ['name, candidate and bundle digest (m6bns-c16-m6b, 58f0be0e2673)',
                           'the twelve BUNDLE chunks of the new bundle (only run_ab_sync.sh differs from the standing bundle; the eighteen patches byte for byte)',
                           'INKLING2_NEW_ENV = kept only', 'INKLING2_SWEEP_EXTRA = unf: the kept env plus SKIPPY_PIPELAT=1 SKIPPY_OPUNFUSED=1, at depth 0',
                           'port 19599']}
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
