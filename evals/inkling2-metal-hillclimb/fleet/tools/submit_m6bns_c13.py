#!/usr/bin/python3
"""submit_m6bns_c13.py [--write] - derive (and with --write submit ONCE) the round-45 c13 job on the M6: the iq2_xxs MoE gate/up GEMV
selector-mode arms (Round 45, M6B-NS; Part A of record/FLEET.md registered 2026-12-15T21:47:15Z under the number c11 and amended
23:03:00Z (the number c13; four arms withdrawn after the local gate) and 23:16Z (a correction: f4t_oh and g64_oh withdrawn too); local gate r34-local/gate-m6c13b must PASS;
reader tools/m6bns_iq2mode.py self-tested).

The spec is derived from the round-42 c5 M6 spec of the same bundle (recovery-src/specs/m6bns-c5-m6b-r3.json: the standing bundle
41ad949f4e90, BOTH M6 nodes, node_hw M6-24GB, the seventeen patches, the three launcher keys) with exactly these differences, each
asserted and reverted for the identity check: the job name; INKLING2_CANDIDATE (m6bns-c13-m6b); INKLING2_NEW_ENV = three environment
cells (kept; cg; f4c - the GGML_METAL_IQ2XXS_MV selector on the round-42 kept env, GGML_METAL_C6_DISPATCH=1 in every cell)
in the command AND in the env; the proof dump's grep pattern gains IQ2XXS_MV_TUNING; flags.candidate. Everything else is asserted equal to the source. Refuses unless Part A "Round 45" is
registered AND its amendment is registered AND the reduced local gate passed. The spec is written once to
recovery-src/specs/m6bns-c13-m6b.json (mode 600). Dry run by default (no env value is printed). --write submits it once with
`jy submit` (the file is {"spec": ...}), parses only the job id and status lines, records them in
recovery-src/m6bns-c13-m6b-submit.json and appends the id to recovery-src/job-ids-from-page.json. Refuses to run again once the
submit record holds a job (never submit a job twice; a re-run is `jy rerun`).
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
SRC = ROOT + '/recovery-src/specs/m6bns-c5-m6b-r3.json'
OUT = ROOT + '/recovery-src/specs/m6bns-c13-m6b.json'
REC = ROOT + '/recovery-src/m6bns-c13-m6b-submit.json'
HW, BID = 'M6-24GB', '41ad949f4e90'
import m6_target   # noqa: E402
NODES = m6_target.target_nodes()          # BOTH M6 nodes: the operator's word of 2026-12-14T12:26Z
NAME = 'skippy-inkling2-m6bns-c13-m6b-' + BID
KEPT = ['GGML_METAL_C6_DISPATCH=1', 'GGML_METAL_MUL_MV_SMALL_K=128', 'GGML_METAL_MUL_MV_NSG=1']   # the round-42 kept env
MODES = (('cg', 'cg'), ('f4c', 'f4c_oh'))
NEW_ENV = ';'.join(['kept:' + ' '.join(KEPT)] + ['%s:%s GGML_METAL_IQ2XXS_MV=%s' % (l, ' '.join(KEPT), v) for l, v in MODES])
LAUNCHERS = ('CMAKE_C_COMPILER_LAUNCHER=/usr/bin/env', 'CMAKE_CXX_COMPILER_LAUNCHER=/usr/bin/env', 'SCCACHE_DISABLE=1')
GATE = ROOT + '/r34-local/gate-m6c13b/correctness.log'
HEAD_A = '## Round 45 - the M6 no-speculation climb (M6B-NS), round c11: the iq2_xxs MoE gate/up GEMV by the unswept bit-identical kernel modes of its selector'


def bare(d):
    return d['spec'] if isinstance(d, dict) and set(d) == {'spec'} else d


def derive(src):
    assert src['name'] == 'skippy-inkling2-m6bns-c5-m6b-' + BID and src['priority'] == 50
    assert src['target'] == {'executor': 'lab', 'nodes': list(NODES), 'num_nodes': 1, 'spot': False}
    fl = src['runtime']['flags']
    assert fl['node_hw'] == HW and fl['bundle_digest'] == BID and fl['candidate'] == 'm6bns-c5-m6b'
    env = src['runtime']['env']
    rev = src['runtime']['workspace']['repos'][0]['rev']
    assert env['JIANYANG_COMMIT'] == rev
    patches = env['INKLING2_PATCHES'].split()
    assert len(patches) == 17 and len(set(patches)) == 17 and 'dspark-iq2kernel-cgoh.patch' in patches and 'dspark-mulmv-shape.patch' in patches
    chunks = sorted((int(k[7:]), v) for k, v in env.items() if k.startswith('BUNDLE_'))
    assert [i for i, _ in chunks] == list(range(1, len(chunks) + 1)) and hashlib.sha256(''.join(v for _, v in chunks).encode()).hexdigest()[:12] == BID
    old_env = env['INKLING2_NEW_ENV']
    assert old_env.startswith('kept:GGML_METAL_C6_DISPATCH=1;sk1:GGML_METAL_C6_DISPATCH=1 GGML_METAL_MUL_MV_SMALL_K=128 GGML_METAL_MUL_MV_NSG=1;') and env['INKLING2_CANDIDATE'] == 'm6bns-c5-m6b'   # the pre-round-42 kept arm
    assert env['INKLING2_DEPTH_SWEEP'] == '' and env['INKLING2_SWEEP_EXTRA'] == ''
    assert env['INKLING2_AB_D0'] == '1' and env['INKLING2_AB_ENV_ONLY'] == '0' and env['INKLING2_ARM_REPS'] == '6' and env['INKLING2_REPS'] == '3'
    assert all(env[k] == v for k, v in (x.split('=') for x in LAUNCHERS)), 'the three launcher keys'
    # the command's exports and the env must agree on every INKLING2_ key both carry (the c9 lesson)
    exps = dict(line[len('export '):].split('=', 1) for line in src['runtime']['command'].split('\n') if line.startswith('export INKLING2_'))
    assert all(env[k] == v.strip('"') for k, v in exps.items() if k in env), 'a command export differs from the env'
    s = copy.deepcopy(src)
    s['name'] = NAME
    L = s['runtime']['command'].split('\n')
    # the proof dump of the job command must carry the IQ2XXS_MV_TUNING lines of every server log (the c5 spec predates that proof)
    DUMP_OLD = "grep -E 'MUL_MV_TUNING|C6PROOF|"
    DUMP_NEW = "grep -E 'IQ2XXS_MV_TUNING|MUL_MV_TUNING|C6PROOF|"
    assert src['runtime']['command'].count(DUMP_OLD) == 1 and 'IQ2XXS_MV_TUNING' not in src['runtime']['command']
    REPS = [('export INKLING2_CANDIDATE="m6bns-c5-m6b"', 'export INKLING2_CANDIDATE="m6bns-c13-m6b"'),
            ('export INKLING2_NEW_ENV="%s"' % old_env, 'export INKLING2_NEW_ENV="%s"' % NEW_ENV)]
    for a, b in REPS:
        assert L.count(a) == 1, ('export line', a[:60], L.count(a))
        L = [b if l == a else l for l in L]
    ix = [i for i, l in enumerate(L) if DUMP_OLD in l]
    assert len(ix) == 1, ('the dump line', len(ix))
    L[ix[0]] = L[ix[0]].replace(DUMP_OLD, DUMP_NEW)
    assert any('KNOBPROOF' in x and 'IQ2XXS_MV_TUNING' in x and 'C6PROOF' in x for x in L), 'the proof dump of the job command'
    assert L.count('bash "$WORK/run_ab_sync.sh"') == 1 and L[-2:] == ['exit $rc', '']
    s['runtime']['command'] = '\n'.join(L)
    fl = s['runtime']['flags']
    fl['candidate'] = 'm6bns-c13-m6b'
    e = s['runtime']['env']
    e['INKLING2_CANDIDATE'], e['INKLING2_NEW_ENV'] = 'm6bns-c13-m6b', NEW_ENV
    back = copy.deepcopy(s)
    back['name'] = src['name']
    back['runtime']['flags']['candidate'] = src['runtime']['flags']['candidate']
    back['runtime']['command'] = src['runtime']['command']
    back['runtime']['env'] = copy.deepcopy(src['runtime']['env'])
    assert json.dumps(back, sort_keys=True) == json.dumps(src, sort_keys=True), 'a fourth difference'
    assert s['budget']['max_duration_s'] == 14400 and s['retries'] == 0
    exps2 = dict(line[len('export '):].split('=', 1) for line in s['runtime']['command'].split('\n') if line.startswith('export INKLING2_'))
    assert all(s['runtime']['env'][k] == v.strip('"') for k, v in exps2.items() if k in s['runtime']['env']), 'the new exports differ from the new env'
    # the reader's arms: the labels and variants of tools/m6bns_iq2mode.py
    import m6bns_iq2mode as R
    arms = dict(x.split(':', 1) for x in NEW_ENV.split(';'))
    assert sorted(arms) == sorted(R.LABELS) and arms['kept'].split() == KEPT
    assert all(arms[l].split() == KEPT + [R.KNOB_ITEM[l]] for l in R.LABELS if l != 'kept')
    assert all(R.KNOB_ITEM[l] == 'GGML_METAL_IQ2XXS_MV=%s' % R.VAR[l] for l in R.LABELS if l != 'kept') and R.VAR['kept'] == 'cg_oh'
    assert [R.VAR[l] for l, _ in MODES] == [v for _, v in MODES] and [l for l, _ in MODES] == R.LABELS[1:]
    return s, rev


def main():
    args = [a for a in sys.argv[1:] if a != '--write']
    assert not args, __doc__
    write = '--write' in sys.argv
    fle = open(ROOT + '/record/FLEET.md', encoding='utf-8').read()
    assert fle.count(HEAD_A) == 1, 'Part A "Round 45" must be registered first'
    assert fle.count('## Round 45 (AMENDMENT, registered before any spec and before any submit') == 1, 'the amendment of Part A "Round 45" must be registered first'
    assert fle.count('## Round 45 (SECOND AMENDMENT, registered before any spec and before any submit') == 1, 'the second amendment of Part A "Round 45" must be registered first'
    gate = open(GATE, errors='replace').read()
    assert gate.rstrip('\n').split('\n')[-2].startswith('GATE VERDICT PASS'), 'the reduced local gate of round 45 must have passed'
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
    print('%s | nodes %s | node_hw %s | priority %d | rev %s | 17 patches | bundle %s | launcher keys 3 | budget %d s' % (
        s['name'], NODES, HW, s['priority'], rev[:8], BID, s['budget']['max_duration_s']))
    print('spec %s | sha256 %s | %d bytes | command %d lines | four differences from the c5 M6 spec (name, CANDIDATE, NEW_ENV three cells, the proof dump pattern), asserted' % (
        os.path.basename(OUT), sha[:16], len(txt), len(s['runtime']['command'].split('\n'))))
    if os.path.exists(REC):
        done = json.load(open(REC))
        assert done.get('job'), 'a submit record without a job id: read it before doing anything'
        print('RECORD EXISTS: %s status %s - never submit a job twice; a re-run is `jy rerun %s`' % (done['job'], done.get('status'), done['job']))
        return 0
    if not write:
        print('dry run OK - nothing submitted; re-run with --write')
        return 0
    tmp = '/tmp/m6bns-c13-m6b-submit.json'
    with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'w') as f:
        json.dump({'spec': s}, f)
    os.chmod(tmp, 0o600)
    assert stat.S_IMODE(os.stat(tmp).st_mode) == 0o600
    log = '/tmp/m6bns-c13-m6b-submit.log'
    with open(log, 'w') as lf:
        os.chmod(log, 0o600)
        home = os.path.expanduser('~')
        r = subprocess.run(['jy', 'submit', tmp], stdout=lf, stderr=subprocess.STDOUT,
                           env=dict(os.environ, PATH='/opt/homebrew/bin:/usr/local/bin:' + home + '/.local/bin:' + home + '/.cargo/bin:' + os.environ.get('PATH', '')))
    out_txt = open(log, errors='replace').read()
    m, st = LINE.search(out_txt), STATUS.search(out_txt)
    out = {'round': 45, 'campaign': 'M6B-NS', 'candidate': 'round 45 c13: the iq2_xxs MoE gate/up GEMV selector-mode arms at depth 0 on the standing bundle (env-only; kept, cg, f4c_oh)',
           'job': m.group(1) if m else None, 'status': st.group(1) if st else None,
           'note_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
           'spec': 'recovery-src/specs/m6bns-c13-m6b.json', 'spec_sha256': sha, 'derived_from': 'recovery-src/specs/m6bns-c5-m6b-r3.json',
           'differences': ['name', 'INKLING2_CANDIDATE', 'INKLING2_NEW_ENV (three cells; command and env)', 'the KNOBPROOF dump pattern (IQ2XXS_MV_TUNING added)', 'flags.candidate']}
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
