#!/usr/bin/python3
"""submit_m6bns_c14.py [--write] - derive (and with --write submit ONCE) the round-46 c14 job on the two M6 nodes (Round 46, M6B-NS;
Part A of record/FLEET.md registered 2026-12-16T02:24:45Z before any spec; the local gate r34-local/gate-m6c14 PASSED 02:44:33Z
on its first run - seven cells, no arm withdrawn; the reader tools/m6bns_iq2oh.py is self-tested).

The spec is derived from recovery-src/specs/m6bns-c5-m6b-r3.json (the round-42 job spec that built and ran on the M6 nodes, with the
three launcher keys that neutralize the compiler launcher) with these differences, each asserted: the name, the candidate and the
bundle digest (m6bns-c14-m6b, 043788d69b66); the eleven BUNDLE chunks of the new bundle (41ad949f4e90 + dspark-iq2kernel-idoh.patch
LAST; 38 files); INKLING2_PATCHES gains the eighteenth patch (dspark-iq2kernel-idoh.patch); INKLING2_NEW_ENV becomes the seven-cell list
kept | f16t | f16c | mk | mkc | f4t | g64 (every cell the c6 switch plus the round-42 kept env; the six modes add
GGML_METAL_IQ2XXS_MV=<mode>_oh); the command's exports follow (candidate, patches, port 19597) and its KNOBPROOF grep gains
IQ2XXS_MV_TUNING. Everything else is asserted equal: the nodes (BOTH M6 nodes), node_hw, priority 50, budget 14400 s, retries 0, the
three launcher keys, reps 3, arm reps 6, ctx 4096, AB_D0. The spec is written once to recovery-src/specs/m6bns-c14-m6b.json (mode 600).
Dry run by default (no env value is printed). --write submits it once with `jy submit`, parses only the job id and status lines, records
them in recovery-src/m6bns-c14-m6b-submit.json and appends the id to recovery-src/job-ids-from-page.json. A submit record with a job id
stops every later --write: never submit a job twice.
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
SRC = ROOT + '/recovery-src/specs/m6bns-c5-m6b-r3.json'
OUT = ROOT + '/recovery-src/specs/m6bns-c14-m6b.json'
REC = ROOT + '/recovery-src/m6bns-c14-m6b-submit.json'
OLD_BID, BID, HW = '41ad949f4e90', '043788d69b66', 'M6-24GB'
PORT = '19597'
ADD_ENV = {'CMAKE_C_COMPILER_LAUNCHER': '/usr/bin/env', 'CMAKE_CXX_COMPILER_LAUNCHER': '/usr/bin/env', 'SCCACHE_DISABLE': '1'}
NEW_PATCH = 'dspark-iq2kernel-idoh.patch'
HEAD_A = '## Round 46 - the M6 no-speculation climb (M6B-NS), round c14'
GATE = ROOT + '/r34-local/gate-m6c14/correctness.log'
MODES = (('f16t', 'f16t_oh'), ('f16c', 'f16c_oh'), ('mk', 'mk_oh'), ('mkc', 'mkc_oh'), ('f4t', 'f4t_oh'), ('g64', 'g64_oh'))
KEPT = ['GGML_METAL_C6_DISPATCH=1', 'GGML_METAL_MUL_MV_SMALL_K=128', 'GGML_METAL_MUL_MV_NSG=1']   # the round-42 kept env
NEW_ENV = ';'.join(['kept:' + ' '.join(KEPT)] + ['%s:%s GGML_METAL_IQ2XXS_MV=%s' % (l, ' '.join(KEPT), v) for l, v in MODES])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from submit_m3uns import IDS, LINE, STATUS   # noqa: E402
import m6_target   # noqa: E402
import m6bns_iq2oh as R   # noqa: E402

NODES = m6_target.target_nodes()          # BOTH M6 nodes: the operator's word of 2026-12-14T12:26Z


def bare(d):
    return d['spec'] if isinstance(d, dict) and set(d) == {'spec'} else d


def derive(src):
    assert src['name'] == 'skippy-inkling2-m6bns-c5-m6b-' + OLD_BID and src['priority'] == 50
    assert src['target'] == {'executor': 'lab', 'nodes': list(NODES), 'num_nodes': 1, 'spot': False}
    fl = src['runtime']['flags']
    assert fl['node_hw'] == HW and fl['bundle_digest'] == OLD_BID and fl['candidate'] == 'm6bns-c5-m6b'
    env = src['runtime']['env']
    assert all(env.get(k) == v for k, v in ADD_ENV.items()), 'the source spec must carry the three launcher keys'
    assert env['JIANYANG_COMMIT'] == src['runtime']['workspace']['repos'][0]['rev']
    assert env['INKLING2_CANDIDATE'] == 'm6bns-c5-m6b' and env['INKLING2_DEPTH_SWEEP'] == '' and env['INKLING2_SWEEP_EXTRA'] == ''
    assert env['INKLING2_ARM_REPS'] == '6' and env['INKLING2_REPS'] == '3' and env['INKLING2_CTX'] == '4096'
    assert env['INKLING2_AB_D0'] == '1' and env['INKLING2_AB_ENV_ONLY'] == '0'
    assert env['INKLING2_PORT'] == '19581', env['INKLING2_PORT']
    old_chunks = sorted((int(k[7:]), v) for k, v in env.items() if k.startswith('BUNDLE_'))
    assert [i for i, _ in old_chunks] == list(range(1, 12)) and hashlib.sha256(''.join(v for _, v in old_chunks).encode()).hexdigest()[:12] == OLD_BID
    patches = env['INKLING2_PATCHES'].split()
    assert len(patches) == 17 and len(set(patches)) == 17 and patches[-1] == 'dspark-mulmv-shape.patch' and NEW_PATCH not in patches
    raw = open('%s/recovery-src/bundles/%s/BUNDLE.tar.xz' % (ROOT, BID), 'rb').read()
    b64 = base64.b64encode(raw).decode()
    assert hashlib.sha256(b64.encode()).hexdigest()[:12] == BID, 'the bundle id must be the digest of its base64 text'
    chunks = [b64[i:i + 11000] for i in range(0, len(b64), 11000)]
    assert len(chunks) == 11 and all(len(c) == 11000 for c in chunks[:-1]), len(chunks)
    man = json.load(open('%s/recovery-src/bundles/%s/MANIFEST.json' % (ROOT, BID)))
    assert man.get('derived_from') == OLD_BID and man.get('bundle') == BID, 'the manifest must name the kept bundle as its base'
    assert man['queue_sha256'][NEW_PATCH] == hashlib.sha256(open('%s/recovery-src/bundles/%s/%s' % (ROOT, BID, NEW_PATCH), 'rb').read()).hexdigest()
    assert hashlib.sha256(raw).hexdigest() == man['digests']['sha256_xz']
    s = copy.deepcopy(src)
    e = s['runtime']['env']
    for i, _ in old_chunks:
        del e['BUNDLE_%d' % i]
    for i, c in enumerate(chunks, 1):
        e['BUNDLE_%d' % i] = c
    e['INKLING2_CANDIDATE'] = 'm6bns-c14-m6b'
    e['INKLING2_PATCHES'] = ' '.join(patches + [NEW_PATCH])
    e['INKLING2_PORT'] = PORT
    e['INKLING2_NEW_ENV'] = NEW_ENV
    cmd = src['runtime']['command']
    for old, new in [('export INKLING2_CANDIDATE="m6bns-c5-m6b"', 'export INKLING2_CANDIDATE="m6bns-c14-m6b"'),
                     ('export INKLING2_PATCHES="%s"' % env['INKLING2_PATCHES'], 'export INKLING2_PATCHES="%s"' % e['INKLING2_PATCHES']),
                     ('export INKLING2_PORT="19581"', 'export INKLING2_PORT="%s"' % PORT),
                     ('export INKLING2_NEW_ENV="%s"' % env['INKLING2_NEW_ENV'], 'export INKLING2_NEW_ENV="%s"' % NEW_ENV),
                     ("grep -E 'MUL_MV_TUNING|C6PROOF|", "grep -E 'IQ2XXS_MV_TUNING|MUL_MV_TUNING|C6PROOF|")]:
        assert cmd.count(old) == 1, old[:48]
        cmd = cmd.replace(old, new)
    assert 'IQ2XXS_MV_TUNING|MUL_MV_TUNING|C6PROOF' in cmd and 'IQ2XXS_MV_TUNING' not in src['runtime']['command']
    assert cmd.count('m6bns-c14-m6b') == 1 and 'm6bns-c5' not in cmd and '19581' not in cmd
    assert cmd.count('bash "$WORK/run_ab_sync.sh"') == 1 and cmd.split('\n')[-2:] == ['exit $rc', '']
    s['runtime']['command'] = cmd
    s['runtime']['flags'] = dict(fl, bundle_digest=BID, candidate='m6bns-c14-m6b')
    s['name'] = 'skippy-inkling2-m6bns-c14-m6b-' + BID
    assert all(s[k] == src[k] for k in src if k not in ('runtime', 'name'))
    assert all(s['runtime'][k] == src['runtime'][k] for k in src['runtime'] if k not in ('env', 'command', 'flags'))
    changed = sorted(k for k in e if e[k] != env.get(k))
    # the tar.xz streams of the two bundles share their leading members, so the leading base64 chunks may be identical by content (the digest above is what counts)
    assert set(changed) <= set(['INKLING2_CANDIDATE', 'INKLING2_PATCHES', 'INKLING2_PORT', 'INKLING2_NEW_ENV'] + ['BUNDLE_%d' % i for i in range(1, 12)]), changed
    assert {'INKLING2_CANDIDATE', 'INKLING2_NEW_ENV', 'INKLING2_PATCHES'} <= set(changed) and any(k.startswith('BUNDLE_') for k in changed), changed
    assert set(e) == set(env) and all(e[k] == v for k, v in ADD_ENV.items())
    # the command's exports and the env must agree on every INKLING2_ key both carry
    exps = dict(line[len('export '):].split('=', 1) for line in s['runtime']['command'].split('\n') if line.startswith('export INKLING2_'))
    assert all(e[k] == v.strip('"') for k, v in exps.items() if k in e), 'the new exports differ from the new env'
    assert s['budget']['max_duration_s'] == 14400 and s['retries'] == 0
    # the reader's arms: the labels and variants of tools/m6bns_iq2oh.py
    arms = dict(x.split(':', 1) for x in NEW_ENV.split(';'))
    assert sorted(arms) == sorted(R.LABELS) and arms['kept'].split() == KEPT
    assert all(arms[l].split() == KEPT + [R.KNOB_ITEM[l]] for l in R.LABELS if l != 'kept')
    assert all(R.KNOB_ITEM[l] == 'GGML_METAL_IQ2XXS_MV=%s' % R.VAR[l] for l in R.LABELS if l != 'kept') and R.VAR['kept'] == 'cg_oh'
    assert [R.VAR[l] for l, _ in MODES] == [v for _, v in MODES] and [l for l, _ in MODES] == R.LABELS[1:]
    return s


def main():
    args = [a for a in sys.argv[1:] if a != '--write']
    assert not args, __doc__
    write = '--write' in sys.argv
    fle = open(ROOT + '/record/FLEET.md', encoding='utf-8').read()
    assert fle.count(HEAD_A) == 1, 'Part A "Round 46" must be registered first'
    gate = open(GATE, errors='replace').read().rstrip('\n').split('\n')
    assert any(x.startswith('GATE VERDICT PASS') for x in gate[-3:]) and gate[-1].startswith('r46-c14-local-gate: verdict rc=0'), 'the local gate of round 46 must have passed'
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
    print('%s | nodes %s | node_hw %s | priority %d | 18 patches | bundle %s (11 chunks) | launcher keys 3 | budget %d s | retries %d' % (
        s['name'], NODES, HW, s['priority'], BID, s['budget']['max_duration_s'], s['retries']))
    print('spec %s | sha256 %s | %d bytes | command %d lines | derived from the c5 r3 spec: name, candidate, bundle chunks, digest, patches, NEW_ENV (seven cells), port, the KNOBPROOF grep - asserted; everything else equal' % (
        os.path.basename(OUT), sha[:16], len(txt), len(s['runtime']['command'].split('\n'))))
    if os.path.exists(REC):
        done = json.load(open(REC))
        assert done.get('job'), 'a submit record without a job id: read it before doing anything'
        print('RECORD EXISTS: %s status %s - never submit a job twice; a re-run is `jy rerun %s`' % (done['job'], done.get('status'), done['job']))
        return 0
    if not write:
        print('dry run OK - nothing submitted; re-run with --write')
        return 0
    tmp = '/tmp/m6bns-c14-m6b-submit.json'
    with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'w') as f:
        json.dump({'spec': s}, f)
    os.chmod(tmp, 0o600)
    assert stat.S_IMODE(os.stat(tmp).st_mode) == 0o600
    log = '/tmp/m6bns-c14-m6b-submit.log'
    with open(log, 'w') as lf:
        os.chmod(log, 0o600)
        home = os.path.expanduser('~')
        r = subprocess.run(['jy', 'submit', tmp], stdout=lf, stderr=subprocess.STDOUT,
                           env=dict(os.environ, PATH='/opt/homebrew/bin:/usr/local/bin:' + home + '/.local/bin:' + home + '/.cargo/bin:' + os.environ.get('PATH', '')))
    out_txt = open(log, errors='replace').read()
    m, st = LINE.search(out_txt), STATUS.search(out_txt)
    if not (m and st):
        jm = re.search(r'"id"\s*:\s*"(job_[a-z0-9]+)"', out_txt)
        js = re.search(r'"status"\s*:\s*"(\w+)"', out_txt)
        m, st = (jm, js) if (jm and js) else (m, st)
    out = {'round': 46, 'campaign': 'M6B-NS',
           'candidate': 'round 46 c14: the iq2_xxs MoE gate/up GEMV owner/helper arms at depth 0 on the bundle 043788d69b66 (kept, f16t_oh, f16c_oh, mk_oh, mkc_oh, f4t_oh, g64_oh)',
           'job': m.group(1) if m else None, 'status': st.group(1) if st else None,
           'note_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
           'spec': 'recovery-src/specs/m6bns-c14-m6b.json', 'spec_sha256': sha, 'derived_from': 'recovery-src/specs/m6bns-c5-m6b-r3.json', 'bundle': BID,
           'gate': 'r34-local/gate-m6c14/correctness.log: GATE VERDICT PASS 2026-12-16T02:44:33Z (first run, seven cells, no arm withdrawn)',
           'differences': ['name, candidate and bundle digest (m6bns-c14-m6b, 043788d69b66)', 'the eleven BUNDLE chunks of the new bundle',
                           'INKLING2_PATCHES + dspark-iq2kernel-idoh.patch (18)', 'INKLING2_NEW_ENV = kept | f16t | f16c | mk | mkc | f4t | g64, every cell the c6 switch plus the round-42 kept env, the six modes add GGML_METAL_IQ2XXS_MV=<mode>_oh',
                           'port 19597', 'the KNOBPROOF grep gains IQ2XXS_MV_TUNING']}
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
