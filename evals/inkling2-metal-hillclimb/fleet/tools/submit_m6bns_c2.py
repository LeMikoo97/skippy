#!/usr/bin/python3
"""submit_m6bns_c2.py [--write] - derive (and with --write submit ONCE) the round-39 c2 job on the M6: the depth-0 PROFILE of the
standing configuration (Round 39, M6B-NS; Part A of record/FLEET.md, registered 2026-12-15T07:20:29Z before this spec).

The spec is derived from the round-38 c11 M6 spec (recovery-src/specs/m6bns-c11-m6b.json: the standing bundle a09550286976, BOTH M6 nodes,
node_hw M6-24GB) with exactly these differences, each asserted and reverted for the identity check:
  the job name; INKLING2_CANDIDATE; INKLING2_SWEEP_EXTRA (the cls and the pipe arm, both with GGML_METAL_C6_DISPATCH=1) in the command AND in the env;
  the c11 watcher block and its sample listing removed from the command; flags.candidate.
Everything else is asserted equal to the source. Refuses unless Part A "Round 39" is registered. The spec is written once to
recovery-src/specs/m6bns-c2-m6b.json (mode 600). Dry run by default (no env value is printed). --write submits it once with `jy submit`
(the file is {"spec": ...}), parses only the job id and status lines, records them in recovery-src/m6bns-c2-m6b-submit.json and appends the id
to recovery-src/job-ids-from-page.json. Refuses to run again once the submit record holds a job (never submit a job twice; a re-run is `jy rerun`).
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
from submit_m3uns import IDS, LINE, STATUS   # noqa: E402

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
SRC = ROOT + '/recovery-src/specs/m6bns-c11-m6b.json'
C2M3 = ROOT + '/recovery-src/specs/m3uns-c2-m3ultra.json'      # the M3 c2 profile spec: the protocol values of a profile round
OUT = ROOT + '/recovery-src/specs/m6bns-c2-m6b.json'
REC = ROOT + '/recovery-src/m6bns-c2-m6b-submit.json'
HW, BID = 'M6-24GB', 'a09550286976'
import m6_target   # noqa: E402
NODES = m6_target.target_nodes()          # BOTH M6 nodes: the operator's word of 2026-12-14T12:26Z
NAME = 'skippy-inkling2-m6bns-c2-m6b-' + BID
OLD_CAND = 'export INKLING2_CANDIDATE="m3uns-c11-m3ultra"'
NEW_CAND = 'export INKLING2_CANDIDATE="m6bns-c2-m6b"'
OLD_X = 'export INKLING2_SWEEP_EXTRA="base:GGML_METAL_C6_DISPATCH=1"'
NEW_X = ('export INKLING2_SWEEP_EXTRA="cls:GGML_METAL_C6_DISPATCH=1 SKIPPY_OPPROFILE=1 GGML_METAL_OP_PROFILE=1;'
         'pipe:GGML_METAL_C6_DISPATCH=1 SKIPPY_PIPELAT=1"')
X_ENV = 'cls:GGML_METAL_C6_DISPATCH=1 SKIPPY_OPPROFILE=1 GGML_METAL_OP_PROFILE=1;pipe:GGML_METAL_C6_DISPATCH=1 SKIPPY_PIPELAT=1'
WATCH_A = 'SD="$OUTD/samples"'
WATCH_B = ') &'
TAIL_A = 'sleep 2'
TAIL_B = 'echo "ab rc=$rc"'
PROTOCOL_KEYS = ('INKLING2_AB_D0', 'INKLING2_SWEEP', 'INKLING2_SWEEP_EXTRA_DEPTH', 'INKLING2_SWEEP_ROUNDS', 'INKLING2_REPS',
                 'INKLING2_ARM_REPS', 'INKLING2_CTX', 'INKLING2_OLD_ENV')


def bare(d):
    return d['spec'] if isinstance(d, dict) and set(d) == {'spec'} else d


def cut(L, a, b, incl=False):
    """The lines from the one line `a` up to the one line `b` (including `b` only with incl) - each must occur exactly once."""
    assert L.count(a) == 1 and L.count(b) == 1, ('block ends', a, b, L.count(a), L.count(b))
    i, j = L.index(a), L.index(b)
    assert i < j, 'block order'
    return L[:i] + (L[j + 1:] if incl else L[j:]), L[i:j + 1]


def derive(src):
    assert src['name'] == 'skippy-inkling2-m6bns-c11-m6b-' + BID and src['priority'] == 50
    assert src['target'] == {'executor': 'lab', 'nodes': list(NODES), 'num_nodes': 1, 'spot': False}
    fl = src['runtime']['flags']
    assert fl['node_hw'] == HW and fl['bundle_digest'] == BID and fl['candidate'] == 'm3uns-c11-m3ultra'
    env = src['runtime']['env']
    rev = src['runtime']['workspace']['repos'][0]['rev']
    assert rev == 'c1d8ffcd8c68c0b7666d958433dae934348e8bd9' and env['JIANYANG_COMMIT'] == rev
    patches = env['INKLING2_PATCHES'].split()
    assert len(patches) == 16 and len(set(patches)) == 16 and 'dspark-opprofile.patch' in patches and 'dspark-c6-dispatch.patch' in patches
    chunks = sorted((int(k[7:]), v) for k, v in env.items() if k.startswith('BUNDLE_'))
    assert [i for i, _ in chunks] == list(range(1, 12)) and hashlib.sha256(''.join(v for _, v in chunks).encode()).hexdigest()[:12] == BID
    c2 = bare(json.load(open(C2M3)))['runtime']['env']
    assert env['INKLING2_NEW_ENV'] == 'kept:GGML_METAL_C6_DISPATCH=1' and env['INKLING2_CANDIDATE'] == 'm3uns-c11-m3ultra'
    assert env['INKLING2_SWEEP_EXTRA'] == 'base:GGML_METAL_C6_DISPATCH=1'
    assert all(env[k] == c2[k] for k in PROTOCOL_KEYS), 'the protocol of a profile round differs from the M3 c2 round'
    # the command's exports and the env must agree on every INKLING2_ key both carry (the c9 lesson)
    exps = dict(line[len('export '):].split('=', 1) for line in src['runtime']['command'].split('\n') if line.startswith('export INKLING2_'))
    assert all(env[k] == v.strip('"') for k, v in exps.items() if k in env), 'a command export differs from the env'
    s = copy.deepcopy(src)
    s['name'] = NAME
    fl = s['runtime']['flags']
    fl['candidate'] = 'm6bns-c2-m6b'
    L = s['runtime']['command'].split('\n')
    assert L.count(OLD_CAND) == 1 and L.count(OLD_X) == 1
    L = [NEW_CAND if l == OLD_CAND else NEW_X if l == OLD_X else l for l in L]
    L, w = cut(L, WATCH_A, WATCH_B, incl=True)
    assert w[0] == WATCH_A and w[-1] == WATCH_B and any('WCHK' in x for x in w) and any('/usr/bin/sample' in x for x in w), 'the watcher block'
    assert 'bash "$WORK/run_ab_sync.sh"' in L and L.index('bash "$WORK/run_ab_sync.sh"') < L.index(TAIL_A)
    L, t = cut(L, TAIL_A, TAIL_B)
    assert t[-1] == TAIL_B and 'echo "samples taken:' in t[-2] and any('SAMPLE BEGIN' in x for x in t), 'the sample listing'
    assert not any('sample' in x or 'WCHK' in x or 'WATCH' in x for x in L), 'a watcher line is left'
    s['runtime']['command'] = '\n'.join(L)
    e = s['runtime']['env']
    e['INKLING2_CANDIDATE'] = 'm6bns-c2-m6b'
    e['INKLING2_SWEEP_EXTRA'] = X_ENV
    back = copy.deepcopy(s)
    back['name'] = src['name']
    back['runtime']['flags']['candidate'] = src['runtime']['flags']['candidate']
    back['runtime']['command'] = src['runtime']['command']
    back['runtime']['env'] = copy.deepcopy(src['runtime']['env'])
    assert json.dumps(back, sort_keys=True) == json.dumps(src, sort_keys=True), 'a sixth difference'
    assert s['budget']['max_duration_s'] == 14400 and s['retries'] == 0
    exps2 = dict(line[len('export '):].split('=', 1) for line in s['runtime']['command'].split('\n') if line.startswith('export INKLING2_'))
    assert all(s['runtime']['env'][k] == v.strip('"') for k, v in exps2.items() if k in s['runtime']['env']), 'the new exports differ from the new env'
    return s, rev, len(w), len(t)


def main():
    args = [a for a in sys.argv[1:] if a != '--write']
    assert not args, __doc__
    write = '--write' in sys.argv
    fle = open(ROOT + '/record/FLEET.md', encoding='utf-8').read()
    assert fle.count('## Round 39 - the M6 no-speculation climb (M6B-NS), round c2') == 1, 'Part A "Round 39" must be registered first'
    src = bare(json.load(open(SRC)))
    s, rev, nw, nt = derive(src)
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
    print('spec %s | sha256 %s | command %d lines (watcher block %d lines and sample listing %d lines removed) | five differences from the c11 M6 spec, asserted' % (
        os.path.basename(OUT), sha[:16], len(s['runtime']['command'].split('\n')), nw, nt))
    if os.path.exists(REC):
        done = json.load(open(REC))
        assert done.get('job'), 'a submit record without a job id: read it before doing anything'
        print('RECORD EXISTS: %s status %s - never submit a job twice; a re-run is `jy rerun %s`' % (done['job'], done.get('status'), done['job']))
        return 0
    if not write:
        print('dry run OK - nothing submitted; re-run with --write')
        return 0
    tmp = '/tmp/m6bns-c2-m6b-submit.json'
    with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'w') as f:
        json.dump({'spec': s}, f)
    os.chmod(tmp, 0o600)
    assert stat.S_IMODE(os.stat(tmp).st_mode) == 0o600
    log = '/tmp/m6bns-c2-m6b-submit.log'
    with open(log, 'w') as lf:
        os.chmod(log, 0o600)
        home = os.path.expanduser('~')
        r = subprocess.run(['jy', 'submit', tmp], stdout=lf, stderr=subprocess.STDOUT,
                           env=dict(os.environ, PATH='/opt/homebrew/bin:/usr/local/bin:' + home + '/.local/bin:' + home + '/.cargo/bin:' + os.environ.get('PATH', '')))
    out_txt = open(log, errors='replace').read()
    m, st = LINE.search(out_txt), STATUS.search(out_txt)
    out = {'round': 39, 'campaign': 'M6B-NS', 'candidate': 'round 39 c2: the depth-0 PROFILE of the standing configuration on the M6 (no patch, no verdict)',
           'job': m.group(1) if m else None, 'status': st.group(1) if st else None,
           'note_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
           'spec': 'recovery-src/specs/m6bns-c2-m6b.json', 'spec_sha256': sha, 'derived_from': 'recovery-src/specs/m6bns-c11-m6b.json',
           'differences': ['name', 'INKLING2_CANDIDATE', 'INKLING2_SWEEP_EXTRA (command and env)', 'the c11 watcher block and sample listing removed',
                           'flags.candidate']}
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
