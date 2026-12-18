#!/usr/bin/python3
"""submit_fk7.py [--write] - derive (and with --write submit ONCE) the fused-kernel climb's round-7 job on the M6: the
loop-control mix tail as one kernel (round 7: GGML_METAL_CTRL_TAIL=1, the CONT copies of the two half rows + the CONCAT +
the RMS_NORM of every one of the 96 ctrl sites of the step fused into one dispatch; 264 dispatches of the local step
removed, 3174 -> 2910, 45 -> 44 chunks, ids identical); one binary, six interleaved pairs at depth 0, the candidate judged
against the job's own control (tools/fk_ab.py r7).

The spec is derived from the round-6 spec (recovery-src/specs/fk-r6-m6.json: the same target, budget, sccache env,
protocol keys and command) with exactly these differences, each asserted and reverted for the identity check:
  the job name; flags.bundle_digest and the BUNDLE_* chunks (the round-7 bundle of recovery-src/build-bundle-fk7.py = the
  standing bundle + dspark-ctrl-tail.patch LAST, harness byte-identical; its digest is asserted against the chunks);
  INKLING2_PATCHES (the 19 standing patches + dspark-ctrl-tail.patch: the command AND the env); INKLING2_CANDIDATE
  (fk-r7-m6); INKLING2_NEW_ENV (the ctrl and tail variants over the kept env incl. GGML_METAL_MIX_DEPTH=1, the command
  AND the env); INKLING2_PORT (19646).
Everything else is asserted equal to the source, among them the round-42 sccache env (CMAKE_C_COMPILER_LAUNCHER=/usr/bin/env,
CMAKE_CXX_COMPILER_LAUNCHER=/usr/bin/env, SCCACHE_DISABLE=1), INKLING2_DEPTH_SWEEP and INKLING2_SWEEP_EXTRA empty (A/B mode),
INKLING2_AB_ENV_ONLY=0, INKLING2_AB_D0=1, INKLING2_ARM_REPS=6, INKLING2_REPS=3, both M6 nodes as any-of. The spec is written
once to recovery-src/specs/fk-r7-m6.json (mode 600). Dry run by default (no env value is printed). --write submits it once
with `jy submit`, parses only the job id and status lines, records them in recovery-src/fk-r7-m6-submit.json and appends the
id to recovery-src/job-ids-from-page.json. Refuses to run again once the submit record holds a job (a re-run is `jy rerun`)."""
import copy
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import tarfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from submit_m3uns import IDS, LINE, STATUS   # noqa: E402

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
SRC = ROOT + '/recovery-src/specs/fk-r6-m6.json'
OUT = ROOT + '/recovery-src/specs/fk-r7-m6.json'
REC = ROOT + '/recovery-src/fk-r7-m6-submit.json'
CHUNKS = ROOT + '/recovery-src/bundles/fk7-work/bundle-chunks.json'
ROUND, CAND = 'fk-r7', 'fk-r7-m6'
OLD_BID = 'ef27a1e42527'
OLD_CAND = 'fk-r6-m6'
OLD_PORT, NEW_PORT = '19645', '19646'
OLD_KEPT = 'GGML_METAL_C6_DISPATCH=1 GGML_METAL_MUL_MV_SMALL_K=128 GGML_METAL_MUL_MV_NSG=1'
KEPT = OLD_KEPT + ' GGML_METAL_MIX_DEPTH=1'
OLD_NEW_ENV = 'ctrl:' + OLD_KEPT + ';mix:' + OLD_KEPT + ' GGML_METAL_MIX_DEPTH=1'
NEW_NEW_ENV = 'ctrl:' + KEPT + ';tail:' + KEPT + ' GGML_METAL_CTRL_TAIL=1'
OLD_LAST, NEW_PATCH = 'dspark-mix-depth.patch', 'dspark-ctrl-tail.patch'
NODES = ['macmini-2x4jx1', 'macmini-gq7vhw']


def bare(d):
    return d['spec'] if isinstance(d, dict) and set(d) == {'spec'} else d


def chunks_of(env, n):
    ch = sorted((int(k[7:]), v) for k, v in env.items() if k.startswith('BUNDLE_'))
    assert [i for i, _ in ch] == list(range(1, n + 1)), 'BUNDLE_1..%d' % n
    return [v for _, v in ch]


def digest(chunks):
    return hashlib.sha256(''.join(chunks).encode()).hexdigest()[:12]


def derive(src, bid, chunks):
    assert src['name'] == 'skippy-inkling2-fk-r6-m6-' + OLD_BID and src['priority'] == 50
    assert src['target'] == {'executor': 'lab', 'nodes': NODES, 'num_nodes': 1, 'spot': False}
    fl = src['runtime']['flags']
    assert fl['node_hw'] == 'M6-24GB' and fl['bundle_digest'] == OLD_BID and fl['candidate'] == OLD_CAND and fl['quant'] == 'IQ2_M'
    env = src['runtime']['env']
    n_old = sum(1 for k in env if k.startswith('BUNDLE_'))
    assert env['CMAKE_C_COMPILER_LAUNCHER'] == '/usr/bin/env' and env['CMAKE_CXX_COMPILER_LAUNCHER'] == '/usr/bin/env' and env['SCCACHE_DISABLE'] == '1', 'sccache env'
    assert env['INKLING2_SWEEP'] == '0' and env['INKLING2_SWEEP_EXTRA_DEPTH'] == '0' and env['INKLING2_SWEEP_ROUNDS'] == '3'
    assert env['INKLING2_AB_ENV_ONLY'] == '0' and env['INKLING2_AB_D0'] == '1' and env['INKLING2_ARM_REPS'] == '6' and env['INKLING2_REPS'] == '3' and env['INKLING2_OLD_ENV'] == ''
    assert env['INKLING2_CTX'] == '4096' and env['INKLING2_DEPTH_SWEEP'] == '' and env['INKLING2_SWEEP_EXTRA'] == ''
    assert env['INKLING2_NEW_ENV'] == OLD_NEW_ENV and env['INKLING2_CANDIDATE'] == OLD_CAND and env['INKLING2_PORT'] == OLD_PORT
    patches = env['INKLING2_PATCHES'].split()
    assert len(patches) == 19 and patches[-1] == OLD_LAST and patches[-2] == 'dspark-favec-decode-split.patch' and NEW_PATCH not in patches and patches[-3] == 'dspark-mulmv-shape.patch'
    standing = patches[:18]
    base = tarfile.open(ROOT + '/recovery-src/bundles/58f0be0e2673/BUNDLE.tar.xz', 'r:xz')
    assert [m.name for m in base.getmembers() if m.name.startswith('dspark-') and m.name.endswith('.patch')] == standing, 'the standing 18'
    prev = tarfile.open(ROOT + '/recovery-src/bundles/' + OLD_BID + '/BUNDLE.tar.xz', 'r:xz')
    assert [m.name for m in prev.getmembers() if m.name.startswith('dspark-') and m.name.endswith('.patch')] == standing + [OLD_LAST], 'the standing 19'
    assert digest(chunks_of(env, n_old)) == OLD_BID
    assert digest(chunks) == bid
    n_new = len(chunks)
    exps = dict(line[len('export '):].split('=', 1) for line in src['runtime']['command'].split('\n') if line.startswith('export INKLING2_'))
    assert all(env[k] == v.strip('"') for k, v in exps.items() if k in env), 'a command export differs from the env'
    assert 'C6PROOF' in src['runtime']['command'] and 'C8PROOF' in src['runtime']['command']
    s = copy.deepcopy(src)
    s['name'] = 'skippy-inkling2-fk-r7-m6-' + bid
    s['runtime']['flags']['bundle_digest'] = bid
    s['runtime']['flags']['candidate'] = CAND
    L = s['runtime']['command'].split('\n')
    subs = [('export INKLING2_PORT="%s"' % OLD_PORT, 'export INKLING2_PORT="%s"' % NEW_PORT),
            ('export INKLING2_CANDIDATE="%s"' % OLD_CAND, 'export INKLING2_CANDIDATE="%s"' % CAND),
            ('export INKLING2_PATCHES="%s"' % env['INKLING2_PATCHES'], 'export INKLING2_PATCHES="%s %s"' % (' '.join(standing + [OLD_LAST]), NEW_PATCH)),
            ('export INKLING2_NEW_ENV="%s"' % OLD_NEW_ENV, 'export INKLING2_NEW_ENV="%s"' % NEW_NEW_ENV)]
    for a, b in subs:
        assert sum(l.count(a) for l in L) == 1, a
        L = [l.replace(a, b) if a in l else l for l in L]
    assert 'bash "$WORK/run_ab_sync.sh"' in L and not any('sample' in x or 'WCHK' in x for x in L)
    s['runtime']['command'] = '\n'.join(L)
    e = s['runtime']['env']
    e['INKLING2_PORT'] = NEW_PORT
    e['INKLING2_CANDIDATE'] = CAND
    e['INKLING2_PATCHES'] = ' '.join(standing + [OLD_LAST]) + ' ' + NEW_PATCH
    e['INKLING2_NEW_ENV'] = NEW_NEW_ENV
    for k in [k for k in e if k.startswith('BUNDLE_')]:
        del e[k]
    for i, c in enumerate(chunks, 1):
        e['BUNDLE_%d' % i] = c
    back = copy.deepcopy(s)
    back['name'] = src['name']
    back['runtime']['flags']['bundle_digest'] = OLD_BID
    back['runtime']['flags']['candidate'] = OLD_CAND
    back['runtime']['command'] = src['runtime']['command']
    back['runtime']['env'] = copy.deepcopy(src['runtime']['env'])
    assert json.dumps(back, sort_keys=True) == json.dumps(src, sort_keys=True), 'a sixth difference'
    assert s['budget']['max_duration_s'] == 14400 and s['retries'] == 0
    exps2 = dict(line[len('export '):].split('=', 1) for line in s['runtime']['command'].split('\n') if line.startswith('export INKLING2_'))
    assert all(s['runtime']['env'][k] == v.strip('"') for k, v in exps2.items() if k in s['runtime']['env']), 'the new exports differ from the new env'
    assert {k for k in e if not k.startswith('BUNDLE_')} == {k for k in env if not k.startswith('BUNDLE_')} and {k for k in e if k.startswith('BUNDLE_')} == {'BUNDLE_%d' % i for i in range(1, n_new + 1)}, 'an env key was added or removed'
    assert digest(chunks_of(e, n_new)) == bid and e['INKLING2_PATCHES'].split()[-1] == NEW_PATCH and len(e['INKLING2_PATCHES'].split()) == 20
    assert sorted(v.split(':')[0] for v in NEW_NEW_ENV.split(';')) == ['ctrl', 'tail']
    return s, len(standing) + 2, n_new


def main():
    args = [a for a in sys.argv[1:] if a != '--write']
    assert not args, __doc__
    write = '--write' in sys.argv
    bc = json.load(open(CHUNKS))
    bid, chunks = bc['bundle'], bc['chunks']
    for n, sha in bc['patch_sha256'].items():
        assert hashlib.sha256(open(ROOT + '/recovery-src/bundles/' + bid + '/' + n, 'rb').read()).hexdigest() == sha, 'a bundled patch differs: ' + n
    src = bare(json.load(open(SRC)))
    s, n_patches, n_chunks = derive(src, bid, chunks)
    txt = json.dumps(s, indent=1, sort_keys=True) + '\n'
    sha = hashlib.sha256(txt.encode()).hexdigest()
    if os.path.exists(OUT):
        assert bare(json.load(open(OUT))) == s, 'the existing spec file differs from the derived spec'
    else:
        fd = os.open(OUT, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(txt)
        assert stat.S_IMODE(os.stat(OUT).st_mode) == 0o600 and bare(json.load(open(OUT))) == s
    print('%s | nodes %s | node_hw %s | priority %d | %d patches | bundle %s (%d chunks) | budget %d s | port %s' % (
        s['name'], NODES, s['runtime']['flags']['node_hw'], s['priority'], n_patches, bid, n_chunks, s['budget']['max_duration_s'], NEW_PORT))
    print('spec %s | sha256 %s | arms: 6 x (old-d7, new-ctrl-d7, new-ctrl-d0, new-tail-d7, new-tail-d0, old-d0); '
          'tail vs new-ctrl-d0; switch GGML_METAL_CTRL_TAIL=1; proof = C6PROOF dispatches 3174 -> 2910 (removed 264), chunks 45 -> 44, ids equal' % (
        os.path.basename(OUT), sha[:16]))
    if os.path.exists(REC):
        done = json.load(open(REC))
        assert done.get('job'), 'a submit record without a job id: read it before doing anything'
        print('RECORD EXISTS: %s status %s - never submit a job twice; a re-run is `jy rerun %s`' % (done['job'], done.get('status'), done['job']))
        return 0
    if not write:
        print('dry run OK - nothing submitted; re-run with --write')
        return 0
    tmp = '/tmp/fk-r7-m6-submit.json'
    with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'w') as f:
        json.dump({'spec': s}, f)
    os.chmod(tmp, 0o600)
    assert stat.S_IMODE(os.stat(tmp).st_mode) == 0o600
    log = '/tmp/fk-r7-m6-submit.log'
    with open(log, 'w') as lf:
        os.chmod(log, 0o600)
        home = os.path.expanduser('~')
        r = subprocess.run(['jy', 'submit', tmp], stdout=lf, stderr=subprocess.STDOUT,
                           env=dict(os.environ, PATH='/opt/homebrew/bin:/usr/local/bin:' + home + '/.local/bin:' + home + '/.cargo/bin:' + os.environ.get('PATH', '')))
    out_txt = open(log, errors='replace').read()
    m, stt = LINE.search(out_txt), STATUS.search(out_txt)
    out = {'round': ROUND, 'campaign': 'Inkling 2 Mini (Q4) on M6 - fused-kernel hill climb (CAMPAIGN.md)',
           'candidate': 'round 7: the loop-control mix tail as one kernel (GGML_METAL_CTRL_TAIL=1): 264 dispatches of the local step removed (3174 -> 2910, 45 -> 44 chunks), ids identical; A/B mode, six pairs at depth 0',
           'job': m.group(1) if m else None, 'status': stt.group(1) if stt else None,
           'note_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
           'spec': 'recovery-src/specs/fk-r7-m6.json', 'spec_sha256': sha, 'derived_from': 'recovery-src/specs/fk-r6-m6.json', 'bundle': bid,
           'patch_sha256': bc['patch_sha256'],
           'differences': ['name', 'flags.bundle_digest + BUNDLE_1..%d (the round-7 bundle)' % n_chunks, 'INKLING2_PATCHES (the 19 standing + dspark-ctrl-tail.patch LAST; command and env)',
                           'INKLING2_CANDIDATE', 'INKLING2_NEW_ENV (ctrl, tail variants over the kept env; command and env)', 'INKLING2_PORT']}
    fd = os.open(REC, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w') as f:
        f.write(json.dumps(out, indent=1, sort_keys=True) + '\n')
    assert json.load(open(REC)) == out
    if not m or not stt:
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
