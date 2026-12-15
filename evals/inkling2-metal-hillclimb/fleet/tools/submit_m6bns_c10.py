#!/usr/bin/python3
"""submit_m6bns_c10.py [--write] - derive (and with --write submit ONCE) the round-44 c10 job on the two M6 nodes (Round 44, M6B-NS; Part A of
record/FLEET.md registered 2026-12-15T19:18:31Z before any spec; the local gate r34-local/gate-m6c10 PASSED
17:20:10Z on its second attempt - the first failed the token check of the workgroup-count arms, which are WITHDRAWN; the reader
tools/m6bns_q2shape.py is self-tested).

The spec is derived from recovery-src/specs/m6bns-c5-m6b-r3.json (the round-42 job spec that built and ran on the M6 nodes, with the three
launcher keys that neutralize the compiler launcher) with these differences, each asserted: the name, the candidate and the bundle digest
(m6bns-c10-m6b, fadc24a9bafb); the twelve BUNDLE chunks of the new bundle (41ad949f4e90 + dspark-q2mv-shape.patch LAST; 38 files);
INKLING2_PATCHES gains the eighteenth patch (dspark-q2mv-shape.patch); INKLING2_NEW_ENV becomes the four-arm kept | s1 | s4 | s1r4 list (every arm the c6 switch plus the
round-42 kept env; s1, s4 and s1r4 add GGML_METAL_Q2_0_MV_NSG, s1r4 also GGML_METAL_Q2_0_MV_NR0=4); the command's exports follow (candidate, patches, port 19593) and its KNOBPROOF
grep gains MUL_MV_ID_Q2_SHAPE. Everything else is asserted equal: the nodes (BOTH M6 nodes), node_hw, priority 50, budget 14400 s, retries 0, the
three launcher keys, reps 3, arm reps 6, ctx 4096, AB_D0. The spec is written once to recovery-src/specs/m6bns-c10-m6b.json (mode 600).
Dry run by default (no env value is printed). --write submits it once with `jy submit`, parses only the job id and status lines, records
them in recovery-src/m6bns-c10-m6b-submit.json and appends the id to recovery-src/job-ids-from-page.json. A submit record with a job id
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
OUT = ROOT + '/recovery-src/specs/m6bns-c10-m6b.json'
REC = ROOT + '/recovery-src/m6bns-c10-m6b-submit.json'
OLD_BID, BID, HW = '41ad949f4e90', 'fadc24a9bafb', 'M6-24GB'
ADD_ENV = {'CMAKE_C_COMPILER_LAUNCHER': '/usr/bin/env', 'CMAKE_CXX_COMPILER_LAUNCHER': '/usr/bin/env', 'SCCACHE_DISABLE': '1'}
NEW_PATCH = 'dspark-q2mv-shape.patch'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from submit_m3uns import IDS, LINE, STATUS   # noqa: E402
import m6_target   # noqa: E402
import m6bns_q2shape as R   # noqa: E402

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
    assert env['INKLING2_CANDIDATE'] == 'm6bns-c5-m6b' and env['INKLING2_DEPTH_SWEEP'] == '' and env['INKLING2_SWEEP_EXTRA'] == ''
    assert env['INKLING2_ARM_REPS'] == '6' and env['INKLING2_REPS'] == '3' and env['INKLING2_CTX'] == '4096' and env['INKLING2_AB_D0'] == '1'
    old_chunks = sorted((int(k[7:]), v) for k, v in env.items() if k.startswith('BUNDLE_'))
    assert [i for i, _ in old_chunks] == list(range(1, 12)) and hashlib.sha256(''.join(v for _, v in old_chunks).encode()).hexdigest()[:12] == OLD_BID
    patches = env['INKLING2_PATCHES'].split()
    assert len(patches) == 17 and patches[-1] == 'dspark-mulmv-shape.patch' and NEW_PATCH not in patches
    raw = open('%s/recovery-src/bundles/%s/BUNDLE.tar.xz' % (ROOT, BID), 'rb').read()
    b64 = base64.b64encode(raw).decode()
    assert hashlib.sha256(b64.encode()).hexdigest()[:12] == BID, 'the bundle id must be the digest of its base64 text'
    chunks = [b64[i:i + 11000] for i in range(0, len(b64), 11000)]
    assert len(chunks) == 12 and all(len(c) == 11000 for c in chunks[:-1])
    man = json.load(open('%s/recovery-src/bundles/%s/MANIFEST.json' % (ROOT, BID)))
    assert man.get('derived_from') == OLD_BID, 'the manifest must name the kept bundle as its base'
    C6 = 'GGML_METAL_C6_DISPATCH=1'
    s = copy.deepcopy(src)
    e = s['runtime']['env']
    for i, _ in old_chunks:
        del e['BUNDLE_%d' % i]
    for i, c in enumerate(chunks, 1):
        e['BUNDLE_%d' % i] = c
    e['INKLING2_CANDIDATE'] = 'm6bns-c10-m6b'
    e['INKLING2_PATCHES'] = ' '.join(patches + [NEW_PATCH])
    e['INKLING2_PORT'] = '19593'
    e['INKLING2_NEW_ENV'] = ';'.join('%s:%s' % (l, ' '.join([C6] + (R.KNOB_ITEMS.get(l) or R.KEPT_ITEMS))) for l in R.LABELS)
    arms = dict(x.split(':', 1) for x in e['INKLING2_NEW_ENV'].split(';'))
    assert sorted(arms) == sorted(R.LABELS) and all(arms[l].split() == [C6] + (R.KNOB_ITEMS.get(l) or R.KEPT_ITEMS) for l in R.LABELS)
    cmd = src['runtime']['command']
    for old, new in [('export INKLING2_CANDIDATE="m6bns-c5-m6b"', 'export INKLING2_CANDIDATE="m6bns-c10-m6b"'),
                     ('export INKLING2_PATCHES="%s"' % env['INKLING2_PATCHES'], 'export INKLING2_PATCHES="%s"' % e['INKLING2_PATCHES']),
                     ('export INKLING2_PORT="19581"', 'export INKLING2_PORT="19593"'),
                     ('export INKLING2_NEW_ENV="%s"' % env['INKLING2_NEW_ENV'], 'export INKLING2_NEW_ENV="%s"' % e['INKLING2_NEW_ENV']),
                     ("grep -E 'MUL_MV_TUNING|C6PROOF|", "grep -E 'MUL_MV_TUNING|MUL_MV_ID_Q2_SHAPE|C6PROOF|")]:
        assert cmd.count(old) == 1, old[:48]
        cmd = cmd.replace(old, new)
    assert 'MUL_MV_ID_Q2_SHAPE|C6PROOF' in cmd and cmd.count('m6bns-c10-m6b') == 1 and 'm6bns-c5' not in cmd and '19581' not in cmd
    s['runtime']['command'] = cmd
    s['runtime']['flags'] = dict(fl, bundle_digest=BID, candidate='m6bns-c10-m6b')
    s['name'] = 'skippy-inkling2-m6bns-c10-m6b-' + BID
    assert all(s[k] == src[k] for k in src if k not in ('runtime', 'name'))
    assert all(s['runtime'][k] == src['runtime'][k] for k in src['runtime'] if k not in ('env', 'command', 'flags'))
    changed = sorted(k for k in e if e[k] != env.get(k))
    # the tar.xz streams of the two bundles share their leading xz blocks, so the leading base64 chunks are identical by content (asserted by the digest above)
    assert set(changed) <= set(['INKLING2_CANDIDATE', 'INKLING2_PATCHES', 'INKLING2_PORT', 'INKLING2_NEW_ENV'] + ['BUNDLE_%d' % i for i in range(1, 13)]), changed
    assert {'BUNDLE_12', 'INKLING2_CANDIDATE', 'INKLING2_NEW_ENV', 'INKLING2_PATCHES'} <= set(changed), changed
    assert set(e) == set(env) | {'BUNDLE_12'} and all(e[k] == v for k, v in ADD_ENV.items())
    assert s['budget']['max_duration_s'] == 14400 and s['retries'] == 0
    return s


def main():
    args = [a for a in sys.argv[1:] if a != '--write']
    assert not args, __doc__
    write = '--write' in sys.argv
    fle = open(ROOT + '/record/FLEET.md', encoding='utf-8').read()
    assert fle.count('## Round 44 - the M6 no-speculation climb (M6B-NS), round c10') == 1, 'Part A "Round 44" must be registered first'
    assert fle.count('**Amended 2026-12-15T17:33:06Z (before any spec and before any submit):**') == 1, 'the amendment must be registered'
    gate = open(ROOT + '/r34-local/gate-m6c10/correctness.log', errors='replace').read().rstrip('\n').split('\n')
    assert any(x.startswith('GATE VERDICT PASS') for x in gate[-3:]) and gate[-1].startswith('r44-c10-local-gate: verdict rc=0'), 'the local gate of round 44 must have passed'
    assert not R.selftest(), 'the reader selftest must pass'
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
    print('%s | nodes %s | node_hw %s | priority %d | 18 patches | bundle %s (12 chunks) | budget %d s | retries %d' % (
        s['name'], NODES, HW, s['priority'], BID, s['budget']['max_duration_s'], s['retries']))
    print('spec %s | sha256 %s | %d bytes | derived from the c5 r3 spec: name, candidate, bundle chunks, patches, NEW_ENV (kept | s1 | s4 | s1r4), port, the KNOBPROOF grep - asserted; everything else equal' % (
        os.path.basename(OUT), sha[:16], len(txt)))
    if os.path.exists(REC):
        done = json.load(open(REC))
        assert done.get('job'), 'a submit record without a job id: read it before doing anything'
        print('RECORD EXISTS: %s status %s - never submit a job twice; a re-run is `jy rerun %s`' % (done['job'], done.get('status'), done['job']))
        return 0
    if not write:
        print('dry run OK - nothing submitted; re-run with --write')
        return 0
    tmp = '/tmp/m6bns-c10-m6b-submit.json'
    with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'w') as f:
        json.dump({'spec': s}, f)
    os.chmod(tmp, 0o600)
    assert stat.S_IMODE(os.stat(tmp).st_mode) == 0o600
    log = '/tmp/m6bns-c10-m6b-submit.log'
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
    out = {'round': 44, 'campaign': 'M6B-NS', 'candidate': 'round 44 c10: the q2_0 MoE down GEMV thread-shape arms at depth 0 on the bundle fadc24a9bafb (env-only on a new patch: kept, s1, s4, s1r4)',
           'job': m.group(1) if m else None, 'status': st.group(1) if st else None,
           'note_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
           'spec': 'recovery-src/specs/m6bns-c10-m6b.json', 'spec_sha256': sha, 'derived_from': 'recovery-src/specs/m6bns-c5-m6b-r3.json', 'bundle': BID,
           'differences': ['name, candidate and bundle digest (m6bns-c10-m6b, fadc24a9bafb)', 'twelve BUNDLE chunks of the new bundle', 'INKLING2_PATCHES + dspark-q2mv-shape.patch (18)',
                           'INKLING2_NEW_ENV = kept | s1 | s4 | s1r4, every arm the c6 switch plus the round-42 kept env, s1 | s4 | s1r4 add GGML_METAL_Q2_0_MV_NSG, s1r4 also GGML_METAL_Q2_0_MV_NR0=4', 'port 19593', 'the KNOBPROOF grep gains MUL_MV_ID_Q2_SHAPE']}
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
