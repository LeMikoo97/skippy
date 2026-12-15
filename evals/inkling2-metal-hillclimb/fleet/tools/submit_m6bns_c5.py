#!/usr/bin/python3
"""submit_m6bns_c5.py [--write] - derive (and with --write submit ONCE) the round-42 c5 job on the M6: the small-K dense q8_0 GEMV
thread-shape arms (Round 42, M6B-NS; Part A of record/FLEET.md registered 2026-12-15T12:50:34Z and amended 13:19:16Z before this
spec; local gate r34-local/gate-m6c5 PASSED 2026-12-15T13:23:03Z; reader tools/m6bns_mulmvshape.py self-tested).

The spec is derived from the round-41 c4 M6 spec (recovery-src/specs/m6bns-c4-m6b.json: BOTH M6 nodes from tools/m6_target.py,
priority 50, budget 14400 s, retries 0). Differences, each asserted:
  - the bundle: a09550286976 REPLACED by 41ad949f4e90 (= a09550286976 + dspark-mulmv-shape.patch LAST; 37 files, 11 chunks of 11000
    base64 characters) - the eleven BUNDLE_n env chunks and flags.bundle_digest (the id is the first 12 hex of sha256 over the base64);
  - INKLING2_PATCHES gains dspark-mulmv-shape.patch LAST (seventeen; command and env);
  - the job name (skippy-inkling2-m6bns-c5-m6b-41ad949f4e90); INKLING2_CANDIDATE (m6bns-c5-m6b); flags.candidate;
  - INKLING2_NEW_ENV = six environment variants (kept; sk1; sk1r4; sk1r8; sk2; sk2r4 - the GGML_METAL_MUL_MV_SMALL_K / _NSG / _NR0
    knobs of the patch, GGML_METAL_C6_DISPATCH=1 in every arm) in the command AND in the env;
  - the KNOBPROOF grep of the job command names MUL_MV_TUNING (the patch's proof line) instead of IQ2XXS_MV_TUNING.
Everything else is asserted equal to the source. Refuses unless Part A "Round 42" is registered AND its amendment paragraph is
registered AND the gate log ends with GATE VERDICT PASS. The spec is written once to recovery-src/specs/m6bns-c5-m6b.json (mode 600).
Dry run by default (no env value is printed). --write submits it once with `jy submit` (the file is {"spec": ...}), parses only the
job id and status lines, records them in recovery-src/m6bns-c5-m6b-submit.json and appends the id to recovery-src/job-ids-from-page.json.
A submit record with a job id stops every later --write: never submit a job twice (a re-run is `jy rerun <the job id>`).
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
SRC = ROOT + '/recovery-src/specs/m6bns-c4-m6b.json'
OUT = ROOT + '/recovery-src/specs/m6bns-c5-m6b.json'
REC = ROOT + '/recovery-src/m6bns-c5-m6b-submit.json'
BUNDLE = ROOT + '/recovery-src/bundles/41ad949f4e90/BUNDLE.tar.xz'
OLD_BID, BID = 'a09550286976', '41ad949f4e90'
HW = 'M6-24GB'
CHUNK = 11000
NEW_PATCH = 'dspark-mulmv-shape.patch'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from submit_m3uns import IDS, LINE, STATUS   # noqa: E402
import m6_target   # noqa: E402
import m6bns_mulmvshape as R   # noqa: E402  (the round-42 reader: the labels and the knob items of the arms)

NODES = m6_target.target_nodes()          # BOTH M6 nodes: the operator's word of 2026-12-14T12:26Z
NAME = 'skippy-inkling2-m6bns-c5-m6b-' + BID
C6 = 'GGML_METAL_C6_DISPATCH=1'
NEW_ENV = ';'.join(['kept:' + C6] + ['%s:%s %s' % (l, C6, ' '.join(R.KNOB_ITEMS[l])) for l in R.LABELS if l != 'kept'])
REV = 'c1d8ffcd8c68c0b7666d958433dae934348e8bd9'
ENV_KEYS = ['INKLING2_CANDIDATE', 'INKLING2_NEW_ENV', 'INKLING2_PATCHES'] + ['BUNDLE_%d' % i for i in range(1, 12)]


def bare(d):
    return d['spec'] if isinstance(d, dict) and set(d) == {'spec'} else d


def new_chunks():
    raw = open(BUNDLE, 'rb').read()
    b64 = base64.b64encode(raw).decode()
    assert hashlib.sha256(b64.encode()).hexdigest()[:12] == BID, 'the bundle id is not the one registered'
    ch = [b64[i:i + CHUNK] for i in range(0, len(b64), CHUNK)]
    assert len(ch) == 11, len(ch)
    return ch


def derive(src):
    assert src['name'] == 'skippy-inkling2-m6bns-c4-m6b-' + OLD_BID and src['priority'] == 50
    assert src['target'] == {'executor': 'lab', 'nodes': list(NODES), 'num_nodes': 1, 'spot': False}
    fl = src['runtime']['flags']
    assert fl['node_hw'] == HW and fl['bundle_digest'] == OLD_BID and fl['candidate'] == 'm6bns-c4-m6b'
    env = src['runtime']['env']
    rev = src['runtime']['workspace']['repos'][0]['rev']
    assert rev == REV and env['JIANYANG_COMMIT'] == rev
    patches = env['INKLING2_PATCHES'].split()
    assert len(patches) == 16 and len(set(patches)) == 16 and NEW_PATCH not in patches and patches[-1] == 'dspark-c8-layout.patch'
    assert 'dspark-c6-dispatch.patch' in patches and 'dspark-iq2kernel-cgoh.patch' in patches
    chunks = sorted((int(k[7:]), v) for k, v in env.items() if k.startswith('BUNDLE_'))
    assert [i for i, _ in chunks] == list(range(1, 12)) and hashlib.sha256(''.join(v for _, v in chunks).encode()).hexdigest()[:12] == OLD_BID
    assert env['INKLING2_CANDIDATE'] == 'm6bns-c4-m6b' and env['INKLING2_NEW_ENV'].startswith('kept:' + C6 + ';off:')
    assert env['INKLING2_DEPTH_SWEEP'] == '' and env['INKLING2_SWEEP_EXTRA'] == ''
    assert env['INKLING2_AB_D0'] == '1' and env['INKLING2_AB_ENV_ONLY'] == '0' and env['INKLING2_ARM_REPS'] == '6' and env['INKLING2_REPS'] == '3'
    # the command's exports and the env must agree on every INKLING2_ key both carry (the c9 lesson)
    exps = dict(line[len('export '):].split('=', 1) for line in src['runtime']['command'].split('\n') if line.startswith('export INKLING2_'))
    assert all(env[k] == v.strip('"') for k, v in exps.items() if k in env), 'a command export differs from the env'
    s = copy.deepcopy(src)
    s['name'] = NAME
    L = s['runtime']['command'].split('\n')
    for a, b in [('export INKLING2_CANDIDATE="m6bns-c4-m6b"', 'export INKLING2_CANDIDATE="m6bns-c5-m6b"'),
                 ('export INKLING2_NEW_ENV="%s"' % env['INKLING2_NEW_ENV'], 'export INKLING2_NEW_ENV="%s"' % NEW_ENV),
                 ('export INKLING2_PATCHES="%s"' % env['INKLING2_PATCHES'], 'export INKLING2_PATCHES="%s %s"' % (env['INKLING2_PATCHES'], NEW_PATCH))]:
        assert L.count(a) == 1, ('command line', a[:60], L.count(a))
        L = [b if l == a else l for l in L]
    cmd = '\n'.join(L)
    ga, gb = "grep -E 'IQ2XXS_MV_TUNING|MUL_MV_ID_TUNING|C6PROOF", "grep -E 'MUL_MV_TUNING|C6PROOF"      # a span inside the KNOBPROOF line
    assert cmd.count(ga) == 1, ('the proof grep', cmd.count(ga))
    L = cmd.replace(ga, gb).split('\n')
    assert any('KNOBPROOF' in x and 'MUL_MV_TUNING' in x and 'C6PROOF' in x and 'IQ2XXS' not in x for x in L), 'the proof dump of the job command'
    assert L.count('bash "$WORK/run_ab_sync.sh"') == 1 and L[-2:] == ['exit $rc', '']
    s['runtime']['command'] = '\n'.join(L)
    fl = s['runtime']['flags']
    fl['candidate'] = 'm6bns-c5-m6b'
    fl['bundle_digest'] = BID
    e = s['runtime']['env']
    e['INKLING2_CANDIDATE'] = 'm6bns-c5-m6b'
    e['INKLING2_NEW_ENV'] = NEW_ENV
    e['INKLING2_PATCHES'] = env['INKLING2_PATCHES'] + ' ' + NEW_PATCH
    for i, c in enumerate(new_chunks(), 1):
        e['BUNDLE_%d' % i] = c
    # everything else equal to the source: top level, runtime, flags, and exactly the listed env keys
    assert sorted(s.keys()) == sorted(src.keys())
    assert all(s[k] == src[k] for k in src if k not in ('name', 'runtime')), 'a top-level difference'
    assert all(s['runtime'][k] == src['runtime'][k] for k in src['runtime'] if k not in ('command', 'flags', 'env')), 'a runtime difference'
    assert sorted(s['runtime']['flags']) == sorted(src['runtime']['flags'])
    assert [k for k in src['runtime']['flags'] if s['runtime']['flags'][k] != src['runtime']['flags'][k]] == ['bundle_digest', 'candidate'] or \
        sorted(k for k in src['runtime']['flags'] if s['runtime']['flags'][k] != src['runtime']['flags'][k]) == ['bundle_digest', 'candidate'], 'a flags difference'
    assert sorted(e) == sorted(src['runtime']['env']), 'an env key was added or removed'
    diff_keys = sorted(k for k in e if e[k] != src['runtime']['env'][k])
    assert set(diff_keys) <= set(ENV_KEYS) and {'INKLING2_CANDIDATE', 'INKLING2_NEW_ENV', 'INKLING2_PATCHES'} <= set(diff_keys), 'an env difference outside the listed keys'
    assert hashlib.sha256(''.join(e['BUNDLE_%d' % i] for i in range(1, 12)).encode()).hexdigest()[:12] == BID, 'the new chunks do not make the new bundle'
    assert s['budget']['max_duration_s'] == 14400 and s['retries'] == 0
    assert s['runtime']['env']['INKLING2_PATCHES'].split()[-1] == NEW_PATCH and len(s['runtime']['env']['INKLING2_PATCHES'].split()) == 17
    exps2 = dict(line[len('export '):].split('=', 1) for line in s['runtime']['command'].split('\n') if line.startswith('export INKLING2_'))
    assert all(s['runtime']['env'][k] == v.strip('"') for k, v in exps2.items() if k in s['runtime']['env']), 'the new exports differ from the new env'
    # the reader's arms: the labels and the knob items of tools/m6bns_mulmvshape.py
    arms = dict(x.split(':', 1) for x in NEW_ENV.split(';'))
    assert sorted(arms) == sorted(R.LABELS) and all(arms[l].split() == [C6] + R.KNOB_ITEMS[l] for l in R.LABELS if l != 'kept') and arms['kept'] == C6
    assert R.KIND == 'm6bns-mulmvshape' and R.NAME % 5 == NAME[:len(R.NAME % 5)]
    return s, rev


def main():
    args = [a for a in sys.argv[1:] if a != '--write']
    assert not args, __doc__
    write = '--write' in sys.argv
    fle = open(ROOT + '/record/FLEET.md', encoding='utf-8').read()
    assert fle.count('## Round 42 - the M6 no-speculation climb (M6B-NS), round c5') == 1, 'Part A "Round 42" must be registered first'
    assert fle.count('**Amended 2026-12-15T13:19:16Z (before any spec and before any submit):**') == 1, 'the amendment of Part A "Round 42" must be registered first'
    assert fle.count('41ad949f4e90') >= 1, 'the amended Part A names the bundle'
    gate = open(ROOT + '/r34-local/gate-m6c5/correctness.log', errors='replace').read().rstrip('\n').split('\n')
    assert any(x.startswith('GATE VERDICT PASS') for x in gate[-3:]) and gate[-1].startswith('r42-c5-local-gate: verdict rc=0'), 'the local gate of round 42 must have passed'
    assert not R.selftest(), 'the reader selftest must pass'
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
    print('%s | nodes %s | node_hw %s | priority %d | rev %s | 17 patches (%s LAST) | bundle %s (11 chunks) | budget %d s | retries %d' % (
        s['name'], NODES, HW, s['priority'], rev[:8], NEW_PATCH, BID, s['budget']['max_duration_s'], s['retries']))
    print('spec %s | sha256 %s | %d bytes | command %d lines | six differences from the c4 M6 spec (name, CANDIDATE, NEW_ENV six arms, '
          'PATCHES +1, the BUNDLE chunks and digest, the proof grep), asserted' % (os.path.basename(OUT), sha[:16], len(txt), len(s['runtime']['command'].split('\n'))))
    if os.path.exists(REC):
        done = json.load(open(REC))
        assert done.get('job'), 'a submit record without a job id: read it before doing anything'
        print('RECORD EXISTS: %s status %s - never submit a job twice; a re-run is `jy rerun %s`' % (done['job'], done.get('status'), done['job']))
        return 0
    if not write:
        print('dry run OK - nothing submitted; re-run with --write')
        return 0
    tmp = '/tmp/m6bns-c5-m6b-submit.json'
    with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'w') as f:
        json.dump({'spec': s}, f)
    os.chmod(tmp, 0o600)
    assert stat.S_IMODE(os.stat(tmp).st_mode) == 0o600
    log = '/tmp/m6bns-c5-m6b-submit.log'
    with open(log, 'w') as lf:
        os.chmod(log, 0o600)
        home = os.path.expanduser('~')
        r = subprocess.run(['jy', 'submit', tmp], stdout=lf, stderr=subprocess.STDOUT,
                           env=dict(os.environ, PATH='/opt/homebrew/bin:/usr/local/bin:' + home + '/.local/bin:' + home + '/.cargo/bin:' + os.environ.get('PATH', '')))
    out_txt = open(log, errors='replace').read()
    m, st = LINE.search(out_txt), STATUS.search(out_txt)
    out = {'round': 42, 'campaign': 'M6B-NS', 'candidate': 'round 42 c5: the small-K dense q8_0 GEMV thread-shape arms at depth 0 on the bundle 41ad949f4e90 (env-only; kept, sk1, sk1r4, sk1r8, sk2, sk2r4)',
           'job': m.group(1) if m else None, 'status': st.group(1) if st else None,
           'note_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
           'spec': 'recovery-src/specs/m6bns-c5-m6b.json', 'spec_sha256': sha, 'derived_from': 'recovery-src/specs/m6bns-c4-m6b.json', 'bundle': BID,
           'differences': ['name', 'INKLING2_CANDIDATE', 'INKLING2_NEW_ENV (six arms; command and env)', 'INKLING2_PATCHES + dspark-mulmv-shape.patch (command and env)',
                           'BUNDLE_1..11 and flags.bundle_digest (a09550286976 -> 41ad949f4e90)', 'the KNOBPROOF grep names MUL_MV_TUNING', 'flags.candidate']}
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
