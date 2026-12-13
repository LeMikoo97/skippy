#!/usr/bin/python3
"""Round 34 (climb M3U-NS), climb round c4: the spec of the iq2_xxs MoE gate/up variant sweep (Part A 'Round 34, climb round c4'
of record/FLEET.md, registered 2026-12-13T14:34Z BEFORE the spec and before any submit).

  arms: no A/B and no baseline arm (the harness's depth-sweep mode at depth 0): the warm-up at depth 7, then 3 runs `sweep-d0` of
        the candidate binary with no extra environment (the default cg_oh variant), then the nine `sweep-x-<variant>-d0` arms, each
        with GGML_METAL_IQ2XXS_MV=<variant> at depth 0, two runs each (the harness always runs its extra arms twice, interleaved).

usage: make_m3uns_c4.py [--write]
  dry run by default: every check below runs, nothing is written. --write writes the spec; refuses to overwrite it.
Checks, in order: (1) the c2 bundle dir e56817b4c437 is byte-identical to its tar and holds the fourteen Metal-side patches, the bench,
the collectors and the ROUND-30 harness - c4 carries no harness change and no diagnostic patch, so its harness must be byte-identical to
round 30's and must not mention NODEPROF; (2) the bundle id is the digest of its base64 tar and the spec's chunks are that bundle;
(3) the local gate r34-local/gate-c4sw ran the job's harness in the job's configuration and reads as passed: rc=0, done (failed arms: 0),
no FATAL, the plain arm and both variant arms with one ids value, the plain arm on variant=cg_oh, each variant arm's own firing proof
(IQ2XXS_MV_TUNING variant=<v> selected=1 and MUL_MV_ID_TUNING base=..._<v>); (4) at REV the checkout is main plus the fourteen entries
with the build inputs unchanged (tools/make_prbench.inputs), REV is an ANCESTOR of the review branch's head and of sync-main, the
registered diff (llama_cpp, scripts, evals/inkling2-metal-hillclimb/job) from REV to the head is empty and sync-main is clean;
(5) the prepared tip + the fourteen patches applied in order is the tree c1 measured (07e94090); (6) the spec is the c2 spec with the
name, the candidate label, its environment, INKLING2_SWEEP_EXTRA and the command's candidate line changed - nothing else, and the
bundle chunks stay the c2 bundle's.
No spec content is printed. The spec holds environment values: it is never copied anywhere but recovery-src/specs (mode 600).
"""
import base64
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_prbench as P  # noqa: E402  (the checks round 33 ran on the commit it measured)
import c2_harness as C2H  # noqa: E402  (the c2 harness derivation: round 30's + INKLING2_SWEEP_EXTRA_DEPTH)

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
R30 = os.path.join(ROOT, 'recovery-src/bundles/e2416e016c21')
C2B = os.path.join(ROOT, 'recovery-src/bundles/e56817b4c437')
BID = 'e56817b4c437'
REV = 'c1d8ffcd8c68c0b7666d958433dae934348e8bd9'          # the climb's pinned checkout (every round)
NODE = 'macstudio-4f19n3'
ROUND = 4
CAND = 'm3uns-c%d-m3ultra' % ROUND
GATE = os.path.join(ROOT, 'r34-local/gate-c4sw')
GATE_LOG = os.path.join(GATE, 'correctness.log')
PORTED = ['dspark-opprofile.patch', 'dspark-fusionstats.patch', 'dspark-chunking.patch', 'dspark-unfused.patch',
          'dspark-classrun.patch', 'dspark-fusion3d.patch', 'dspark-widebin.patch', 'dspark-ctltanh.patch',
          'dspark-relbias.patch', 'dspark-mixtail.patch', 'dspark-convstore.patch', 'dspark-iq2kernel-cgoh.patch',
          'dspark-iq2xxs-m1-default.patch', 'dspark-iq2xxs-m2-default.patch']
EXTRAS = ['bench_dspark.py', 'timeline_collect.py', 'class_collect.py', 'cmd_collect.py', 'archive.txt']
VARIANTS = ['off', 'v1', 'r8', 'ru_oh', 'rm_oh', 'f16c_bal', 'mk_bal', 'g64m_oh', 'f4c_oh']
SWEEP_EXTRA = ';'.join('%s:GGML_METAL_IQ2XXS_MV=%s' % (v, v) for v in VARIANTS)
GATE_ARMS = ['sweep-x-v1-d0', 'sweep-x-r8-d0']          # the two arms the local gate ran (the log's first pass)
REF_ID = '280359ac9279c7e0'
SRC_SPEC = os.path.join(ROOT, 'recovery-src/specs/m3uns-c2-m3ultra.json')
OUT_SPEC = os.path.join(ROOT, 'recovery-src/specs/%s.json' % CAND)
PART_A = '2026-12-13T14:34Z'
CHANGED_LEAVES = {'name', 'runtime.command', 'runtime.env.INKLING2_CANDIDATE', 'runtime.env.INKLING2_SWEEP_EXTRA',
                  'runtime.flags.candidate'}
RAW = re.compile(r'^RAWRESULT result-(\S+) INKLING2_RESULT (\{.*\})$')


def git(*args, cwd):
    return subprocess.run(['git', '-C', cwd] + list(args), check=True, capture_output=True, text=True).stdout


def flat(x, pre=''):
    if isinstance(x, dict):
        o = {}
        for k, v in x.items():
            o.update(flat(v, pre + k + '.'))
        return o
    if isinstance(x, list):
        o = {}
        for i, v in enumerate(x):
            o.update(flat(v, pre + '%d.' % i))
        return o
    return {pre[:-1]: x}


def gate_facts(gl):
    """What the c4 gate log must show (every fact read from the log)."""
    lines = gl.split('\n')
    assert lines[-1] == '' and lines[-2].startswith('r34-c4-local-gate: harness rc=0 end '), lines[-2][:140]
    m0 = re.match(r'^r34-c4-local-gate: start (\S+) checkout ([0-9a-f]{40}), harness ([0-9a-f]{64}), depth sweep 0 \+ two IQ2XXS_MV '
                  r'arms at depth 0, one repetition$', lines[0])
    assert m0, lines[0][:300]
    facts = {'start': m0.group(1), 'rev': m0.group(2), 'harness_sha256': m0.group(3)}
    assert 'FATAL' not in gl
    assert sum(1 for s in lines if s.endswith('] done (failed arms: 0)')) == 1
    recs = {}
    for s in lines:
        m = RAW.match(s)
        if m:
            recs[m.group(1)] = json.loads(m.group(2))
    want = ['warmup-sweep', 'sweep-d0'] + GATE_ARMS + [a + '-r2' for a in GATE_ARMS]
    assert sorted(recs) == sorted(want), (sorted(recs), want)
    for t in want:
        assert recs[t].get('ids_sha') == [REF_ID], ('ids of', t, recs[t].get('ids_sha'))
        assert recs[t].get('reps') == 1, ('the gate runs one repetition per run', t)
    proof = {}
    for s in lines:
        m = re.match(r'^GATE_LINE IQ2XXS_MV_TUNING variant=(\S+) smem=\d+ selected=(\d)$', s)
        if m:
            proof.setdefault('iq2', set()).add((m.group(1), m.group(2)))
        m = re.match(r'^GATE_LINE MUL_MV_ID_TUNING base=(\S+) nsg=(\d+) nr0=(\d+) smem=(\d+)$', s)
        if m:
            proof.setdefault('idpath', set()).add((m.group(1), m.group(2), m.group(3)))
    assert ('cg_oh', '1') in proof.get('iq2', set()), ('the plain arm did not print the default variant', proof.get('iq2'))
    for v in ('v1', 'r8'):
        assert (v, '1') in proof.get('iq2', set()), ('no firing proof of', v, proof.get('iq2'))
        assert any(b.endswith('_v2' + v) or b.endswith('_' + v) for b, _, _ in proof.get('idpath', set())), ('no id path proof of', v, proof.get('idpath'))
    facts['proof'] = {k: sorted(v) for k, v in proof.items()}
    return facts


def main():
    write = '--write' in sys.argv
    assert not os.path.exists(OUT_SPEC), 'the spec already exists: ' + OUT_SPEC

    # (1) the c2 bundle: the dir is its tar; the harness is ROUND 30's, unmodified
    with tarfile.open(os.path.join(C2B, 'BUNDLE.tar.xz'), 'r:xz') as tf:
        members = tf.getmembers()
        files = {m.name: (m.mode, m.mtime, tf.extractfile(m).read()) for m in members}
    for name in files:
        p = os.path.join(C2B, name)
        assert os.path.isfile(p) and open(p, 'rb').read() == files[name][2], 'c2 bundle dir != its tar: ' + name
    assert len(files) == 34 and all(n in files for n in PORTED + EXTRAS) and 'run_ab_sync.sh' in files
    harness = files['run_ab_sync.sh'][2]
    assert b'NODEPROF' not in harness and b'GGML_METAL_NODE_PROFILE' not in harness, 'the c2 harness carries the c3 diagnostic'
    with tarfile.open(os.path.join(R30, 'BUNDLE.tar.xz'), 'r:xz') as tf30:
        r30h = {m.name: tf30.extractfile(m).read() for m in tf30.getmembers()}['run_ab_sync.sh']
    assert harness.decode('utf-8') == C2H.derive(r30h.decode('utf-8')), 'the c2 harness is not the round-30 harness + the c2 derivation'
    hsha = hashlib.sha256(harness).hexdigest()
    print('(1) the c2 bundle %s: dir == tar (34 files), the 14 Metal-side patches, the bench, the collectors; its harness is the c2 harness '
          '(round 30\'s + the INKLING2_SWEEP_EXTRA_DEPTH derivation, sha256 %s) and carries no diagnostic - c4 changes no code' % (os.path.basename(C2B), hsha[:16]))

    # (2) the bundle id and its chunks
    b64 = base64.b64encode(open(os.path.join(C2B, 'BUNDLE.tar.xz'), 'rb').read()).decode('ascii')
    bid = hashlib.sha256(b64.encode()).hexdigest()[:12]
    man = json.load(open(os.path.join(C2B, 'MANIFEST.json')))
    assert bid == BID == os.path.basename(C2B), (bid, BID, os.path.basename(C2B))
    assert man['digests']['sha256_b64'][:12] == bid, 'the manifest disagrees with the tar'
    print('(2) bundle id %s: the digest of its base64 tar, equal to the c2 manifest and the directory name' % bid)

    # (3) the local gate
    gl = open(GATE_LOG, errors='replace').read()
    g = gate_facts(gl)
    assert g['harness_sha256'] == hsha, ('the gate ran another harness', g['harness_sha256'][:16], hsha[:16])
    print('(3) the local gate passed in the job\'s configuration (checkout %s, %s, harness %s): rc=0, done (failed arms: 0), no FATAL; '
          'the plain arm and both variant arms at one repetition with ids %s; firing proofs %s'
          % (g['rev'][:8], g['start'], hsha[:16], REF_ID, g['proof']))

    # (4) the checkout at REV
    P.inputs(REV)
    head = git('rev-parse', 'HEAD', cwd=P.SYNC).strip()
    subprocess.run(['git', '-C', P.SYNC, 'merge-base', '--is-ancestor', REV, head], check=True)
    subprocess.run(['git', '-C', P.SYNC, 'merge-base', '--is-ancestor', g['rev'], head], check=True)
    subprocess.run(['git', '-C', P.SYNC, 'diff', '--quiet', REV, head, '--', 'llama_cpp', 'scripts',
                    'evals/inkling2-metal-hillclimb/job'], check=True)
    assert subprocess.run(['git', '-C', P.SYNC, 'status', '--porcelain'], capture_output=True, text=True).stdout.strip() == '', 'sync-main is not clean'
    print('(4) REV %s is an ANCESTOR of sync-main\'s head %s and of the gate\'s checkout; the registered diff from REV to the head is empty; '
          'sync-main is clean' % (REV[:8], head[:8]))

    # (5) the candidate tree
    scratch = os.path.join(P.SYNC, '.deps/m3uns-c4-scratch')
    subprocess.run(['git', '-C', P.LLAMA, 'worktree', 'add', '--detach', scratch, P.NEW_TIP], check=True, capture_output=True)
    try:
        for name in PORTED:
            p = os.path.join(C2B, name)
            subprocess.run(['git', '-C', scratch, 'apply', '--check', p], check=True, capture_output=True)
            subprocess.run(['git', '-C', scratch, 'apply', p], check=True, capture_output=True)
        git('add', '-A', cwd=scratch)
        tree = git('write-tree', cwd=scratch).strip()
    finally:
        subprocess.run(['git', '-C', P.LLAMA, 'worktree', 'remove', '--force', scratch], check=True, capture_output=True)
    want = json.load(open(os.path.join(C2B, 'MANIFEST.json')))['sync_tree']
    assert tree == want == '07e94090b239eec7285cff5b3bf5d3b8e97a3e1e', ('the candidate tree', tree, want)
    print('(5) prepared tip %s + the 14 Metal-side patches in order = tree %s: the tree c1 measured' % (P.NEW_TIP[:8], tree[:12]))

    # (6) the spec: the c2 spec with the name, the candidate label, its environment, the sweep arms and the command's line changed
    old = json.load(open(SRC_SPEC))
    new_spec = json.loads(json.dumps(old))
    nl = old['runtime']['command'].split('\n')
    sets = {'INKLING2_CANDIDATE': CAND, 'INKLING2_SWEEP_EXTRA': SWEEP_EXTRA}
    for k, val in sets.items():
        idx = [j for j, l in enumerate(nl) if l.startswith('export %s=' % k)]
        assert len(idx) == 1, (k, idx)
        nl[idx[0]] = 'export %s="%s"' % (k, val)
    new_spec['runtime']['command'] = '\n'.join(nl)
    env = new_spec['runtime']['env']
    assert env['INKLING2_DEPTH_SWEEP'] == '0' and env['INKLING2_SWEEP'] == '0' and env['INKLING2_AB_D0'] == '1'
    env.update(sets)
    assert env['INKLING2_PATCHES'].split() == PORTED, 'the c2 spec does not carry exactly the fourteen patches'
    new_spec['runtime']['flags']['candidate'] = CAND
    new_spec['name'] = 'skippy-inkling2-%s-%s' % (CAND, bid)
    a, b = flat(old), flat(new_spec)
    bundles = {k for k in set(a) | set(b) if k.startswith('runtime.env.BUNDLE_')}
    assert set(a) - bundles <= set(b), 'a key of the c2 spec is missing'
    assert not (set(b) - set(a) - bundles), sorted(set(b) - set(a) - bundles)
    changed = {k for k in a if k not in bundles and a[k] != b[k]} | {k for k in b if k not in bundles and a.get(k) != b[k]}
    assert changed == CHANGED_LEAVES, sorted(changed ^ CHANGED_LEAVES)
    joined = ''.join(v for _, v in sorted((int(k[19:]), b[k]) for k in bundles if k in b))
    assert hashlib.sha256(joined.encode()).hexdigest()[:12] == bid, 'the chunks are not the bundle'
    assert new_spec['runtime']['flags']['bundle_digest'] == bid, 'the bundle digest moved'
    assert new_spec['runtime']['workspace']['repos'][0]['rev'] == REV and env['JIANYANG_COMMIT'] == REV
    assert env['INKLING2_ARM_REPS'] == '6' and env['INKLING2_REPS'] == '3' and env['INKLING2_CTX'] == '4096'
    assert env['INKLING2_SWEEP_EXTRA_DEPTH'] == '0' and env['INKLING2_NEW_ENV'] == '' and env['INKLING2_OLD_ENV'] == ''
    assert new_spec['target']['nodes'] == [NODE] and new_spec['target']['executor'] == 'lab' and new_spec['target']['num_nodes'] == 1
    assert new_spec['budget']['max_duration_s'] == 14400
    assert new_spec['runtime']['command'].count('read_bundle.sh') == 1 and new_spec['runtime']['command'].count('run_ab_sync.sh') == 1
    print('(6) the spec: the c2 spec with the name, the candidate label, its environment, INKLING2_SWEEP_EXTRA (%d arms: %s) and the '
          'command\'s candidate line changed (%d leaves); the bundle chunks are the c2 bundle\'s (%s); node %s, rev %s, budget %d s'
          % (len(VARIANTS), ','.join(VARIANTS), len(changed), bid, NODE, REV[:8], new_spec['budget']['max_duration_s']))
    print('    %s -> job log job-logs/<job id>.log; read with tools/m3uns_varsweep.py 4' % new_spec['name'])
    if not write:
        print('dry run OK - nothing written; re-run with --write')
        return 0
    json.dump(new_spec, open(OUT_SPEC, 'w'), indent=1, sort_keys=True)
    os.chmod(OUT_SPEC, 0o600)
    man4 = {'bundle': bid, 'round': 'r34-c4', 'derived_from': os.path.basename(SRC_SPEC), 'part_a': PART_A,
            'harness_sha256': hsha, 'gate_log': 'r34-local/gate-c4sw/correctness.log', 'gate_checkout': g['rev'],
            'gate_arms': GATE_ARMS, 'variants': VARIANTS, 'patch_change': 'none', 'harness_change': 'none',
            'rev': REV, 'prepared_llama': P.NEW_TIP, 'sync_tree': want, 'job': None, 'job_name': None}
    open(os.path.join(ROOT, 'recovery-src/%s-manifest.json' % CAND), 'w').write(json.dumps(man4, indent=1, sort_keys=True) + '\n')
    print('    written %s (mode 600) and its manifest' % OUT_SPEC)
    return 0


if __name__ == '__main__':
    sys.exit(main())
