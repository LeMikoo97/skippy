#!/usr/bin/python3
"""submit_m6bns_c11.py [--write] - submit ONCE the round-38 c11b job on the M6 - the ONE repeat of c11 by the CORRECTED watcher (the ADDENDUM to Round 38 of Part A) (Round 38, M6B-NS; Part A of record/FLEET.md).

The spec is the c11b spec (recovery-src/specs/m3uns-c11b-m3ultra.json: c11 with the corrected watcher) with exactly three differences: the job name; target.nodes = BOTH M6
nodes from tools/m6_target.py (the operator's word of 2026-12-14T12:26Z); the flag node_hw (M6-24GB). Everything else is asserted equal.
Refuses unless Part A "Round 38" is registered. The spec is written once to recovery-src/specs/m6bns-c11b-m6b.json (mode 600).
Dry run by default (no spec content is printed). --write submits it once with `jy submit` (the file is {"spec": ...}), parses only the job
id and status lines, records them in recovery-src/m6bns-c11b-m6b-submit.json and appends the id to recovery-src/job-ids-from-page.json.
Refuses to run again once the submit record holds a job (never submit a job twice; a re-run is `jy rerun`).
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from submit_m3uns import EXPECT, IDS, LINE, STATUS   # noqa: E402

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
SRC = ROOT + '/recovery-src/specs/m3uns-c11b-m3ultra.json'
REF = ROOT + '/recovery-src/specs/r30-sync-m6b.json'          # an earlier M6 b round: its node and its node_hw flag
OUT = ROOT + '/recovery-src/specs/m6bns-c11b-m6b.json'
REC = ROOT + '/recovery-src/m6bns-c11b-m6b-submit.json'
HW, BID = 'M6-24GB', 'a09550286976'
import m6_target   # noqa: E402
NODES = m6_target.target_nodes()          # BOTH M6 nodes: the operator's word of 2026-12-14T12:26Z
NAME = 'skippy-inkling2-m6bns-c11b-m6b-' + BID
ROUND_KEYS = re.compile(r'^(BUNDLE_|INKLING2_(CANDIDATE|NEW_ENV|OLD_ENV|PATCHES|AB_D0|SWEEP|DEPTH_SWEEP)|JIANYANG_COMMIT)')


def bare(d):
    return d['spec'] if isinstance(d, dict) and set(d) == {'spec'} else d


def main():
    args = [a for a in sys.argv[1:] if a != '--write']
    assert not args, __doc__
    write = '--write' in sys.argv
    fle = open(ROOT + '/record/FLEET.md', encoding='utf-8').read()
    assert fle.count('## Round 38 - the M6 b no-speculation climb (M6B-NS)') == 1, 'Part A "Round 38" must be registered first'
    r38 = fle.split('## Round 38 - the M6 b no-speculation climb (M6B-NS)', 1)[1].split('## Round 36 -')[0]
    assert r38.count('### ADDENDUM to Round 38 (M6B-NS), round c11') == 1 and 'c11b' in r38 and 'jy rerun' in r38, 'the ADDENDUM to Round 38 (the repeat by the corrected spec) must be registered first'
    src = bare(json.load(open(SRC)))
    ref = bare(json.load(open(REF)))
    assert src['name'] == 'skippy-inkling2-m3uns-c11b-m3ultra-' + BID and src['priority'] == 50
    assert src['target'] == {'executor': 'lab', 'nodes': ['macstudio-4f19n3'], 'num_nodes': 1, 'spot': False}
    assert src['runtime']['flags']['node_hw'] == 'M3Ultra-256GB' and src['runtime']['flags']['bundle_digest'] == BID
    env = src['runtime']['env']
    rev = src['runtime']['workspace']['repos'][0]['rev']
    assert rev == 'c1d8ffcd8c68c0b7666d958433dae934348e8bd9' and env['JIANYANG_COMMIT'] == rev
    patches = env['INKLING2_PATCHES'].split()
    assert len(patches) == 16 and len(set(patches)) == 16, 'patch list'
    assert all(p.endswith('.patch') for p in patches)
    assert {k: env[k] for k in EXPECT['11b']} == EXPECT['11b'], 'the environment is not the registered one'
    assert env['INKLING2_ARM_REPS'] == '6' and env['INKLING2_REPS'] == '3' and env['INKLING2_CTX'] == '4096', 'protocol'
    chunks = sorted((int(k[7:]), v) for k, v in env.items() if k.startswith('BUNDLE_'))
    assert [i for i, _ in chunks] == list(range(1, 12)) and hashlib.sha256(''.join(v for _, v in chunks).encode()).hexdigest()[:12] == BID
    assert ref['target']['nodes'] == NODES[:1] and ref['runtime']['flags']['node_hw'] == HW, 'the reference M6 b round (the M6 b first)'
    renv = ref['runtime']['env']
    assert all(env[k] == v for k, v in renv.items() if not ROUND_KEYS.match(k)), 'an environment entry differs between the M6 b rounds and c11b'
    assert ref['runtime']['workspace']['build'] == src['runtime']['workspace']['build'], 'the build script differs'
    s = copy.deepcopy(src)
    s['name'] = NAME
    s['target']['nodes'] = list(NODES)
    s['runtime']['flags']['node_hw'] = HW
    back = copy.deepcopy(s)
    back['name'] = src['name']
    back['target']['nodes'] = src['target']['nodes']
    back['runtime']['flags']['node_hw'] = src['runtime']['flags']['node_hw']
    assert json.dumps(back, sort_keys=True) == json.dumps(src, sort_keys=True), 'a fifth difference'
    assert s['target'] == {'executor': 'lab', 'nodes': NODES, 'num_nodes': 1, 'spot': False} and s['budget']['max_duration_s'] == 14400
    txt = json.dumps(s, indent=1, sort_keys=True) + '\n'
    sha = hashlib.sha256(txt.encode()).hexdigest()
    if os.path.exists(OUT):
        assert bare(json.load(open(OUT))) == s, 'the existing spec file differs from the derived spec'
    else:
        fd = os.open(OUT, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(txt)
        assert stat.S_IMODE(os.stat(OUT).st_mode) == 0o600 and bare(json.load(open(OUT))) == s
    print('%s | nodes %s | node_hw %s | priority %d | rev %s | 16 patches | bundle %s (11 chunks) | budget %d s' % (
        s['name'], NODES, HW, s['priority'], rev[:8], BID, s['budget']['max_duration_s']))
    print('spec %s | sha256 %s | three differences from the c11b spec, asserted' % (os.path.basename(OUT), sha[:16]))
    if os.path.exists(REC):
        done = json.load(open(REC))
        assert done.get('job'), 'a submit record without a job id: read it before doing anything'
        print('RECORD EXISTS: %s status %s - never submit a job twice; a re-run is `jy rerun %s`' % (done['job'], done.get('status'), done['job']))
        return 0
    if not write:
        print('dry run OK - nothing submitted; re-run with --write')
        return 0
    tmp = '/tmp/m6bns-c11b-m6b-submit.json'
    with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'w') as f:
        json.dump({'spec': s}, f)
    os.chmod(tmp, 0o600)
    assert stat.S_IMODE(os.stat(tmp).st_mode) == 0o600
    log = '/tmp/m6bns-c11b-m6b-submit.log'
    with open(log, 'w') as lf:
        os.chmod(log, 0o600)
        home = os.path.expanduser('~')
        r = subprocess.run(['jy', 'submit', tmp], stdout=lf, stderr=subprocess.STDOUT,
                           env=dict(os.environ, PATH='/opt/homebrew/bin:/usr/local/bin:' + home + '/.local/bin:' + home + '/.cargo/bin:' + os.environ.get('PATH', '')))
    out_txt = open(log, errors='replace').read()
    m, st = LINE.search(out_txt), STATUS.search(out_txt)
    out = {'round': 38, 'campaign': 'M6B-NS', 'candidate': 'round 38 c11b: the ONE repeat of c11 by the corrected watcher - the host-side call-stack PROFILE of the kept state at depth 0 on the M6', 'job': m.group(1) if m else None,
           'status': st.group(1) if st else None, 'note_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
           'spec': 'recovery-src/specs/m6bns-c11b-m6b.json', 'spec_sha256': sha, 'derived_from': 'recovery-src/specs/m3uns-c11b-m3ultra.json',
           'differences': ['name', 'target.nodes', 'runtime.flags.node_hw']}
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
