#!/usr/bin/python3
"""submit_m6bns_c5_r3.py [--write] - derive (and with --write submit ONCE) the re-submission of the round-42 c5 job on the M6 after two
build failures of the lab job environment (Round 42, M6B-NS; Part A of record/FLEET.md registered 2026-12-15T12:50:34Z, amended
13:19:16Z and amended a second time before this re-submission; local gate r34-local/gate-m6c5 PASSED 13:23:03Z; reader
tools/m6bns_mulmvshape.py self-tested).

job_77xm5g1vdx7nj1n (M6 b, 13:49:31Z) and its one re-run job_25d0bh7wxtc5vxt (M6 a, 13:52:43Z) both FAILED at the kept-stack build
before any run: `sccache: error: path must be shorter than SUN_LEN` - since the jy release jobs of 11:51Z the lab job environment
runs sccache as the compiler launcher (INFERRED; the harness configures no launcher). NOT MEASURED: no run, no number.

The spec is derived from recovery-src/specs/m6bns-c5-m6b.json (the spec of the two failed jobs) with ONE difference, asserted:
the spec env gains three keys that neutralize the compiler launcher - CMAKE_C_COMPILER_LAUNCHER=/usr/bin/env,
CMAKE_CXX_COMPILER_LAUNCHER=/usr/bin/env and SCCACHE_DISABLE=1 (the compilers run directly). Everything else is asserted equal:
the name, the candidate, the bundle 41ad949f4e90 and its eleven chunks, the seventeen patches, the six-arm NEW_ENV, the command,
the nodes (BOTH M6 nodes), priority 50, budget 14400 s, retries 0. Refuses unless Part A "Round 42" is registered AND both its
amendment paragraphs are registered AND the gate log passed. The spec is written once to recovery-src/specs/m6bns-c5-m6b-r3.json
(mode 600). Dry run by default (no env value is printed). --write submits it once with `jy submit`, parses only the job id and
status lines, records them in recovery-src/m6bns-c5-m6b-submit3.json and appends the id to recovery-src/job-ids-from-page.json.
A submit record with a job id stops every later --write: never submit a job twice.
"""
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
SRC = ROOT + '/recovery-src/specs/m6bns-c5-m6b.json'
OUT = ROOT + '/recovery-src/specs/m6bns-c5-m6b-r3.json'
REC = ROOT + '/recovery-src/m6bns-c5-m6b-submit3.json'
BID, HW = '41ad949f4e90', 'M6-24GB'
FAILED = ['job_77xm5g1vdx7nj1n', 'job_25d0bh7wxtc5vxt']
ADD_ENV = {'CMAKE_C_COMPILER_LAUNCHER': '/usr/bin/env', 'CMAKE_CXX_COMPILER_LAUNCHER': '/usr/bin/env', 'SCCACHE_DISABLE': '1'}
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from submit_m3uns import IDS, LINE, STATUS   # noqa: E402
import m6_target   # noqa: E402
import m6bns_mulmvshape as R   # noqa: E402

NODES = m6_target.target_nodes()          # BOTH M6 nodes: the operator's word of 2026-12-14T12:26Z


def bare(d):
    return d['spec'] if isinstance(d, dict) and set(d) == {'spec'} else d


def derive(src):
    name = 'skippy-inkling2-m6bns-c5-m6b-' + BID
    assert src['name'] == name and src['priority'] == 50
    assert src['target'] == {'executor': 'lab', 'nodes': list(NODES), 'num_nodes': 1, 'spot': False}
    fl = src['runtime']['flags']
    assert fl['node_hw'] == HW and fl['bundle_digest'] == BID and fl['candidate'] == 'm6bns-c5-m6b'
    env = src['runtime']['env']
    assert env['INKLING2_CANDIDATE'] == 'm6bns-c5-m6b' and env['INKLING2_DEPTH_SWEEP'] == '' and env['INKLING2_SWEEP_EXTRA'] == ''
    patches = env['INKLING2_PATCHES'].split()
    assert len(patches) == 17 and patches[-1] == 'dspark-mulmv-shape.patch'
    chunks = sorted((int(k[7:]), v) for k, v in env.items() if k.startswith('BUNDLE_'))
    assert [i for i, _ in chunks] == list(range(1, 12)) and hashlib.sha256(''.join(v for _, v in chunks).encode()).hexdigest()[:12] == BID
    assert all(k not in env for k in ADD_ENV), 'the source spec already carries a launcher key'
    arms = dict(x.split(':', 1) for x in env['INKLING2_NEW_ENV'].split(';'))
    C6 = 'GGML_METAL_C6_DISPATCH=1'
    assert sorted(arms) == sorted(R.LABELS) and arms['kept'] == C6 and all(arms[l].split() == [C6] + R.KNOB_ITEMS[l] for l in R.LABELS if l != 'kept')
    assert 'MUL_MV_TUNING|C6PROOF' in src['runtime']['command'] and 'IQ2XXS' not in src['runtime']['command']
    s = copy.deepcopy(src)
    s['runtime']['env'].update(ADD_ENV)
    assert s['runtime']['command'] == src['runtime']['command'] and s['runtime']['flags'] == src['runtime']['flags'] and s['name'] == src['name']
    assert all(s[k] == src[k] for k in src if k != 'runtime') and all(s['runtime'][k] == src['runtime'][k] for k in src['runtime'] if k != 'env')
    assert sorted(k for k in s['runtime']['env'] if s['runtime']['env'][k] != src['runtime']['env'].get(k)) == sorted(ADD_ENV)
    assert set(s['runtime']['env']) == set(src['runtime']['env']) | set(ADD_ENV)
    assert s['budget']['max_duration_s'] == 14400 and s['retries'] == 0
    return s


def main():
    args = [a for a in sys.argv[1:] if a != '--write']
    assert not args, __doc__
    write = '--write' in sys.argv
    fle = open(ROOT + '/record/FLEET.md', encoding='utf-8').read()
    assert fle.count('## Round 42 - the M6 no-speculation climb (M6B-NS), round c5') == 1, 'Part A "Round 42" must be registered first'
    assert fle.count('**Amended 2026-12-15T13:19:16Z (before any spec and before any submit):**') == 1, 'the first amendment must be registered'
    assert fle.count('(second amendment, before the re-submission and before any measurement):**') == 1, 'the second amendment must be registered'
    gate = open(ROOT + '/r34-local/gate-m6c5/correctness.log', errors='replace').read().rstrip('\n').split('\n')
    assert any(x.startswith('GATE VERDICT PASS') for x in gate[-3:]) and gate[-1].startswith('r42-c5-local-gate: verdict rc=0'), 'the local gate of round 42 must have passed'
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
    print('%s | nodes %s | node_hw %s | priority %d | 17 patches | bundle %s (11 chunks) | budget %d s | retries %d' % (
        s['name'], NODES, HW, s['priority'], BID, s['budget']['max_duration_s'], s['retries']))
    print('spec %s | sha256 %s | %d bytes | one difference from the c5 spec: the env keys %s (the compiler launcher neutralized), asserted' % (
        os.path.basename(OUT), sha[:16], len(txt), sorted(ADD_ENV)))
    if os.path.exists(REC):
        done = json.load(open(REC))
        assert done.get('job'), 'a submit record without a job id: read it before doing anything'
        print('RECORD EXISTS: %s status %s - never submit a job twice; a re-run is `jy rerun %s`' % (done['job'], done.get('status'), done['job']))
        return 0
    if not write:
        print('dry run OK - nothing submitted; re-run with --write')
        return 0
    tmp = '/tmp/m6bns-c5-m6b-r3-submit.json'
    with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'w') as f:
        json.dump({'spec': s}, f)
    os.chmod(tmp, 0o600)
    assert stat.S_IMODE(os.stat(tmp).st_mode) == 0o600
    log = '/tmp/m6bns-c5-m6b-r3-submit.log'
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
    out = {'round': 42, 'campaign': 'M6-NS', 'candidate': 'round 42 c5 re-submission after two build failures of the lab job environment: the small-K dense q8_0 GEMV thread-shape arms at depth 0 on the bundle 41ad949f4e90 (env-only; kept, sk1, sk1r4, sk1r8, sk2, sk2r4)',
           'job': m.group(1) if m else None, 'status': st.group(1) if st else None,
           'note_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
           'spec': 'recovery-src/specs/m6bns-c5-m6b-r3.json', 'spec_sha256': sha, 'derived_from': 'recovery-src/specs/m6bns-c5-m6b.json', 'bundle': BID,
           'failed_before': FAILED, 'differences': ['env + CMAKE_C_COMPILER_LAUNCHER=/usr/bin/env, CMAKE_CXX_COMPILER_LAUNCHER=/usr/bin/env, SCCACHE_DISABLE=1 (the compilers run directly)']}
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
