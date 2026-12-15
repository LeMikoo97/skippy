#!/usr/bin/python3
"""submit_m6bns_c4.py [--write] - derive (and with --write submit ONCE) the round-41 c4 job on the M6: the iq2_xxs MoE expert GEMV variant
arms (Round 41, M6B-NS; Part A of record/FLEET.md registered 2026-12-15T10:05:36Z and amended 10:08:04Z before this spec; local gate
r34-local/gate-m6c4 PASSED 2026-12-15T10:23Z; reader tools/m6bns_iq2var.py self-tested).

The spec is derived from the round-39 c2 M6 spec (recovery-src/specs/m6bns-c2-m6b.json: the standing bundle a09550286976, BOTH M6
nodes, node_hw M6-24GB, the sixteen patches) with exactly these differences, each asserted and reverted for the identity check:
  the job name; INKLING2_CANDIDATE (m6bns-c4-m6b); INKLING2_NEW_ENV = seven environment variants (kept; off; ruoh; r8; v1; ru; cgbal - the
  GGML_METAL_IQ2XXS_MV selector, GGML_METAL_C6_DISPATCH=1 in every arm) in the command AND in the env; INKLING2_DEPTH_SWEEP empty (the A/B
  mode, not the depth-sweep mode) in the command AND in the env; INKLING2_SWEEP_EXTRA empty in the command AND in the env; flags.candidate.
Everything else is asserted equal to the source. Refuses unless Part A "Round 41" is registered AND its amendment is registered. The spec is
written once to recovery-src/specs/m6bns-c4-m6b.json (mode 600). Dry run by default (no env value is printed). --write submits it once with
`jy submit` (the file is {"spec": ...}), parses only the job id and status lines, records them in recovery-src/m6bns-c4-m6b-submit.json and
appends the id to recovery-src/job-ids-from-page.json. Refuses to run again once the submit record holds a job (never submit a job twice;
a re-run is `jy rerun`).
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
SRC = ROOT + '/recovery-src/specs/m6bns-c2-m6b.json'
OUT = ROOT + '/recovery-src/specs/m6bns-c4-m6b.json'
REC = ROOT + '/recovery-src/m6bns-c4-m6b-submit.json'
HW, BID = 'M6-24GB', 'a09550286976'
import m6_target   # noqa: E402
NODES = m6_target.target_nodes()          # BOTH M6 nodes: the operator's word of 2026-12-14T12:26Z
NAME = 'skippy-inkling2-m6bns-c4-m6b-' + BID
C6 = 'GGML_METAL_C6_DISPATCH=1'
NEW_ENV = ';'.join(['kept:' + C6] + ['%s:%s GGML_METAL_IQ2XXS_MV=%s' % (l, C6, v) for l, v in
                                     (('off', 'off'), ('ruoh', 'ru_oh'), ('r8', 'r8'), ('v1', 'v1'), ('ru', 'ru'), ('cgbal', 'cg_bal'))])
REPS = [('export INKLING2_CANDIDATE="m6bns-c2-m6b"', 'export INKLING2_CANDIDATE="m6bns-c4-m6b"'),
        ('export INKLING2_NEW_ENV="kept:GGML_METAL_C6_DISPATCH=1"', 'export INKLING2_NEW_ENV="%s"' % NEW_ENV),
        ('export INKLING2_DEPTH_SWEEP="0"', 'export INKLING2_DEPTH_SWEEP=""'),
        ('export INKLING2_SWEEP_EXTRA="cls:GGML_METAL_C6_DISPATCH=1 SKIPPY_OPPROFILE=1 GGML_METAL_OP_PROFILE=1;pipe:GGML_METAL_C6_DISPATCH=1 SKIPPY_PIPELAT=1"',
         'export INKLING2_SWEEP_EXTRA=""')]
ENV_DIFF = {'INKLING2_CANDIDATE': 'm6bns-c4-m6b', 'INKLING2_NEW_ENV': NEW_ENV, 'INKLING2_DEPTH_SWEEP': '', 'INKLING2_SWEEP_EXTRA': ''}


def bare(d):
    return d['spec'] if isinstance(d, dict) and set(d) == {'spec'} else d


def derive(src):
    assert src['name'] == 'skippy-inkling2-m6bns-c2-m6b-' + BID and src['priority'] == 50
    assert src['target'] == {'executor': 'lab', 'nodes': list(NODES), 'num_nodes': 1, 'spot': False}
    fl = src['runtime']['flags']
    assert fl['node_hw'] == HW and fl['bundle_digest'] == BID and fl['candidate'] == 'm6bns-c2-m6b'
    env = src['runtime']['env']
    rev = src['runtime']['workspace']['repos'][0]['rev']
    assert rev == 'c1d8ffcd8c68c0b7666d958433dae934348e8bd9' and env['JIANYANG_COMMIT'] == rev
    patches = env['INKLING2_PATCHES'].split()
    assert len(patches) == 16 and len(set(patches)) == 16 and 'dspark-iq2kernel-cgoh.patch' in patches and 'dspark-c6-dispatch.patch' in patches
    chunks = sorted((int(k[7:]), v) for k, v in env.items() if k.startswith('BUNDLE_'))
    assert [i for i, _ in chunks] == list(range(1, 12)) and hashlib.sha256(''.join(v for _, v in chunks).encode()).hexdigest()[:12] == BID
    assert env['INKLING2_NEW_ENV'] == 'kept:GGML_METAL_C6_DISPATCH=1' and env['INKLING2_CANDIDATE'] == 'm6bns-c2-m6b'
    assert env['INKLING2_DEPTH_SWEEP'] == '0' and env['INKLING2_SWEEP_EXTRA'].startswith('cls:')
    assert env['INKLING2_AB_D0'] == '1' and env['INKLING2_AB_ENV_ONLY'] == '0' and env['INKLING2_ARM_REPS'] == '6' and env['INKLING2_REPS'] == '3'
    # the command's exports and the env must agree on every INKLING2_ key both carry (the c9 lesson)
    exps = dict(line[len('export '):].split('=', 1) for line in src['runtime']['command'].split('\n') if line.startswith('export INKLING2_'))
    assert all(env[k] == v.strip('"') for k, v in exps.items() if k in env), 'a command export differs from the env'
    s = copy.deepcopy(src)
    s['name'] = NAME
    L = s['runtime']['command'].split('\n')
    for a, b in REPS:
        assert L.count(a) == 1, ('export line', a[:60], L.count(a))
        L = [b if l == a else l for l in L]
    assert any('KNOBPROOF' in x and 'IQ2XXS_MV_TUNING' in x and 'C6PROOF' in x for x in L), 'the proof dump of the job command'
    assert L.count('bash "$WORK/run_ab_sync.sh"') == 1 and L[-2:] == ['exit $rc', '']
    s['runtime']['command'] = '\n'.join(L)
    fl = s['runtime']['flags']
    fl['candidate'] = 'm6bns-c4-m6b'
    e = s['runtime']['env']
    for k, v in ENV_DIFF.items():
        e[k] = v
    back = copy.deepcopy(s)
    back['name'] = src['name']
    back['runtime']['flags']['candidate'] = src['runtime']['flags']['candidate']
    back['runtime']['command'] = src['runtime']['command']
    back['runtime']['env'] = copy.deepcopy(src['runtime']['env'])
    assert json.dumps(back, sort_keys=True) == json.dumps(src, sort_keys=True), 'a sixth difference'
    assert s['budget']['max_duration_s'] == 14400 and s['retries'] == 0
    exps2 = dict(line[len('export '):].split('=', 1) for line in s['runtime']['command'].split('\n') if line.startswith('export INKLING2_'))
    assert all(s['runtime']['env'][k] == v.strip('"') for k, v in exps2.items() if k in s['runtime']['env']), 'the new exports differ from the new env'
    # the reader's arms: the labels and variants of tools/m6bns_iq2var.py
    import m6bns_iq2var as R
    arms = dict(x.split(':', 1) for x in NEW_ENV.split(';'))
    assert sorted(arms) == sorted(R.LABELS) and all(arms[l].split() == [C6, R.KNOB_ITEM[l]] for l in R.LABELS if l != 'kept') and arms['kept'] == C6
    assert all(R.KNOB_ITEM[l] == 'GGML_METAL_IQ2XXS_MV=%s' % R.VAR[l] for l in R.LABELS if l != 'kept')
    return s, rev


def main():
    args = [a for a in sys.argv[1:] if a != '--write']
    assert not args, __doc__
    write = '--write' in sys.argv
    fle = open(ROOT + '/record/FLEET.md', encoding='utf-8').read()
    assert fle.count('## Round 41 - the M6 no-speculation climb (M6B-NS), round c4') == 1, 'Part A "Round 41" must be registered first'
    assert fle.count('## Round 41 (AMENDMENT') == 1, 'the amendment of Part A "Round 41" must be registered first'
    gate = open(ROOT + '/r34-local/gate-m6c4/correctness.log', errors='replace').read()
    assert gate.rstrip('\n').split('\n')[-2].startswith('GATE VERDICT PASS'), 'the local gate of round 41 must have passed'
    src = bare(json.load(open(SRC)))
    s, rev = derive(src)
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
    print('spec %s | sha256 %s | %d bytes | command %d lines | five differences from the c2 M6 spec (name, CANDIDATE, NEW_ENV seven arms, DEPTH_SWEEP empty, SWEEP_EXTRA empty), asserted' % (
        os.path.basename(OUT), sha[:16], len(txt), len(s['runtime']['command'].split('\n'))))
    if os.path.exists(REC):
        done = json.load(open(REC))
        assert done.get('job'), 'a submit record without a job id: read it before doing anything'
        print('RECORD EXISTS: %s status %s - never submit a job twice; a re-run is `jy rerun %s`' % (done['job'], done.get('status'), done['job']))
        return 0
    if not write:
        print('dry run OK - nothing submitted; re-run with --write')
        return 0
    tmp = '/tmp/m6bns-c4-m6b-submit.json'
    with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'w') as f:
        json.dump({'spec': s}, f)
    os.chmod(tmp, 0o600)
    assert stat.S_IMODE(os.stat(tmp).st_mode) == 0o600
    log = '/tmp/m6bns-c4-m6b-submit.log'
    with open(log, 'w') as lf:
        os.chmod(log, 0o600)
        home = os.path.expanduser('~')
        r = subprocess.run(['jy', 'submit', tmp], stdout=lf, stderr=subprocess.STDOUT,
                           env=dict(os.environ, PATH='/opt/homebrew/bin:/usr/local/bin:' + home + '/.local/bin:' + home + '/.cargo/bin:' + os.environ.get('PATH', '')))
    out_txt = open(log, errors='replace').read()
    m, st = LINE.search(out_txt), STATUS.search(out_txt)
    out = {'round': 41, 'campaign': 'M6B-NS', 'candidate': 'round 41 c4: the iq2_xxs MoE expert GEMV variant arms at depth 0 on the standing bundle (env-only; kept, off, ru_oh, r8, v1, ru, cg_bal)',
           'job': m.group(1) if m else None, 'status': st.group(1) if st else None,
           'note_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
           'spec': 'recovery-src/specs/m6bns-c4-m6b.json', 'spec_sha256': sha, 'derived_from': 'recovery-src/specs/m6bns-c2-m6b.json',
           'differences': ['name', 'INKLING2_CANDIDATE', 'INKLING2_NEW_ENV (seven arms; command and env)', 'INKLING2_DEPTH_SWEEP empty (command and env)',
                           'INKLING2_SWEEP_EXTRA empty (command and env)', 'flags.candidate']}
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
