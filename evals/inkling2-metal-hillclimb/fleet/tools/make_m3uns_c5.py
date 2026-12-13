#!/usr/bin/python3
"""Round 34 (climb M3U-NS), climb round c5: the bundle and the spec of the FA vec decode-configuration sweep (Part A 'Round 34,
climb round c5' of record/FLEET.md, registered 2026-12-13T16:07Z BEFORE this spec and before any submit).

  arms: no A/B and no baseline arm (the harness's depth-sweep mode at depth 0): the warm-up at depth 7, then the plain `sweep-d0` arm
        of the candidate binary with no extra environment (the table's decode configuration), then the `sweep-x-ne1-d0`, `-ne2-d0` and
        `-ne4-d0` arms with GGML_METAL_FA_VEC_CFG=1,1 / 1,2 / 1,4 at depth 0, two runs each (the harness runs its extra arms twice).
        `ne4` is the POSITIVE CONTROL: the configuration the table already gives this op, forced through the switch.

usage: make_m3uns_c5.py [--write]
  dry run by default: every check runs, nothing is written. --write writes the bundle directory, the spec (mode 600) and the manifest.
Checks, in order: (1) the c2/c1 bundle dir e56817b4c437 is byte-identical to its tar and holds the fourteen Metal-side patches, the bench,
the collectors and the ROUND-30 harness + the c2 derivation - c5 changes no harness, so its harness is byte-identical to that one;
(2) the c5 candidate patch recovery-src/dspark-favec-knob.patch touches ONE file, applies LAST over the fourteen, and is the artifact the
gate gated (its sha256 is the one the gate log names); (3) the local gate r34-local/gate-c5 ran the job's harness in the job's
configuration and reads as passed: rc=0, done (failed arms: 0), no FATAL, the plain arm and the three knob arms at one repetition with the
ids line, the plain arm's `FA_VEC_PICK ... src=table`, each knob arm's `src=knob` line with its own configuration; (4) at REV the checkout
is main plus the fourteen entries with the build inputs unchanged, REV is an ANCESTOR of the review branch's head and of sync-main, the
registered diff (llama_cpp, scripts, evals/inkling2-metal-hillclimb/job) from REV to the head is empty and sync-main is clean; (5) the
prepared tip + the fourteen patches applied in order is the tree c1 measured (07e94090) and + the c5 patch is the candidate tree;
(6) the bundle: the c2 order (34 files), the c5 patch appended, everything else byte-identical, tar round-trip, bid = digest of the base64
tar; (7) the spec: the c4 spec with the name, the candidate label, INKLING2_CANDIDATE, INKLING2_PATCHES (the fifteen), INKLING2_SWEEP_EXTRA
(the three arms), the command's three export lines, the bundle digest and the bundle chunks changed - nothing else.
No spec content is printed. The spec holds environment values: it is never copied anywhere but recovery-src/specs (mode 600).
"""
import base64
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_prbench as P        # noqa: E402  (the checks round 33 ran on the commit it measured)
import c2_harness as C2H        # noqa: E402  (the c2 harness derivation: round 30's + INKLING2_SWEEP_EXTRA_DEPTH)

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
R30 = os.path.join(ROOT, 'recovery-src/bundles/e2416e016c21')
C2B = os.path.join(ROOT, 'recovery-src/bundles/e56817b4c437')
BID_IN = 'e56817b4c437'
REV = 'c1d8ffcd8c68c0b7666d958433dae934348e8bd9'          # the climb's pinned checkout (every round)
NODE = 'macstudio-4f19n3'
ROUND = 5
CAND = 'm3uns-c%d-m3ultra' % ROUND
GATE = os.path.join(ROOT, 'r34-local/gate-c5')
GATE_LOG = os.path.join(GATE, 'correctness.log')
KNOB = os.path.join(ROOT, 'recovery-src/dspark-favec-knob.patch')
KNOB_SHA = '02f34a604639f3517cb95bd7eee483673954e4f6ca6b97029a7092b93ed9a0b8'
PORTED = ['dspark-opprofile.patch', 'dspark-fusionstats.patch', 'dspark-chunking.patch', 'dspark-unfused.patch',
          'dspark-classrun.patch', 'dspark-fusion3d.patch', 'dspark-widebin.patch', 'dspark-ctltanh.patch',
          'dspark-relbias.patch', 'dspark-mixtail.patch', 'dspark-convstore.patch', 'dspark-iq2kernel-cgoh.patch',
          'dspark-iq2xxs-m1-default.patch', 'dspark-iq2xxs-m2-default.patch']
PATCHES = PORTED + ['dspark-favec-knob.patch']            # the harness applies them in this order: the knob patch LAST
EXTRAS = ['bench_dspark.py', 'timeline_collect.py', 'class_collect.py', 'cmd_collect.py', 'archive.txt']
ARMS = {'ne1': '1,1', 'ne2': '1,2', 'ne4': '1,4'}          # ne4 = the positive control (the table's own decode configuration)
SWEEP_EXTRA = ';'.join('%s:GGML_METAL_FA_VEC_CFG=%s' % (k, v) for k, v in ARMS.items())
GATE_TAGS = ['sweep-d0'] + ['sweep-x-%s-d0' % k for k in ARMS] + ['sweep-x-%s-d0-r2' % k for k in ARMS]
REF_ID = '280359ac9279c7e0'
SRC_SPEC = os.path.join(ROOT, 'recovery-src/specs/m3uns-c4-m3ultra.json')
OUT_SPEC = os.path.join(ROOT, 'recovery-src/specs/%s.json' % CAND)
PART_A = '2026-12-13T16:07Z'
CHANGED_LEAVES = {'name', 'runtime.command', 'runtime.env.INKLING2_CANDIDATE', 'runtime.env.INKLING2_PATCHES',
                  'runtime.env.INKLING2_SWEEP_EXTRA', 'runtime.flags.candidate', 'runtime.flags.bundle_digest'}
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
    """What the c5 gate log must show (every fact read from the log)."""
    lines = gl.split('\n')
    assert lines[-1] == '' and lines[-2].startswith('r34-c5-local-gate: harness rc=0 end '), lines[-2][:140]
    m0 = re.match(r'^r34-c5-local-gate: start (\S+) checkout ([0-9a-f]{40}), harness ([0-9a-f]{64}) patch ([0-9a-f]{64}), depth sweep 0 '
                  r'\+ three FA_VEC arms at depth 0, one repetition$', lines[0])
    assert m0, lines[0][:400]
    facts = {'start': m0.group(1), 'rev': m0.group(2), 'harness_sha256': m0.group(3), 'patch_sha256': m0.group(4)}
    assert 'FATAL' not in gl
    assert sum(1 for s in lines if s.endswith('] done (failed arms: 0)')) == 1
    recs = {}
    for s in lines:
        m = RAW.match(s)
        if m:
            recs[m.group(1)] = json.loads(m.group(2))
    assert sorted(recs) == sorted(GATE_TAGS + ['warmup-sweep']), (sorted(recs), GATE_TAGS)
    for t in recs:
        assert recs[t].get('ids_sha') == [REF_ID], ('ids of', t, recs[t].get('ids_sha'))
        assert recs[t].get('reps') == 1, ('the gate runs one repetition per run', t)
    proof = {}   # tag -> src -> {(ne11_b, ne01_b, cfg)}
    for s in lines:
        m = re.match(r'^GATE_LINE (\S+) FA_VEC_PICK family=(\d+) dtype=(\d+) dk=(\d+) dv=(\d+) ne11_b=(\d+) ne01_b=(\d+) '
                     r'cfg=(\d+,\d+) src=(table|knob)$', s)
        if m:
            run = m.group(1)
            run = run[len('server-'):] if run.startswith('server-') else run
            proof.setdefault(run, {}).setdefault(m.group(9), set()).add((m.group(6), m.group(7), m.group(8)))
    want_tags = ['sweep-d0'] + ['sweep-x-%s-d0%s' % (k, sfx) for k in ARMS for sfx in ('', '-r2')]
    assert sorted(proof) == sorted(want_tags), (sorted(proof), want_tags)
    # the plain arm: the table's own answer, per decode bucket (below 1024 the table is bypassed and the baseline (1,1) runs)
    plain = {(kv, cfg) for (kv, b1, cfg) in proof['sweep-d0'].get('table', set()) if b1 == '0'}
    assert plain == {('0', '1,1'), ('1', '1,4'), ('2', '1,4')}, ('the plain arm did not resolve to the table\'s decode configuration '
                                                                 'per bucket', plain)
    assert 'knob' not in proof['sweep-d0'] or not proof['sweep-d0']['knob'], 'the plain arm is not on the table'
    for k, cfg in ARMS.items():
        for sfx in ('', '-r2'):
            tag = 'sweep-x-%s-d0%s' % (k, sfx)
            rows = proof[tag].get('knob', set())
            assert rows and all(v == cfg for (_kv, _b1, v) in rows) and any(b1 == '0' for (_kv, b1, v) in rows), \
                   ('no decode-bucket proof of', k, tag, rows)
            assert not proof[tag].get('table'), ('a knob arm resolved from the table', tag)
    facts['proof'] = {k: sorted(v) for k, v in proof.items()}
    return facts


def main():
    write = '--write' in sys.argv
    assert not os.path.exists(OUT_SPEC), 'the spec already exists: ' + OUT_SPEC

    # (1) the c2/c1 bundle: the dir is its tar; the harness is the c2 harness, unmodified
    with tarfile.open(os.path.join(C2B, 'BUNDLE.tar.xz'), 'r:xz') as tf:
        members = tf.getmembers()
        files = {m.name: (m.mode, m.mtime, tf.extractfile(m).read()) for m in members}
    for name in files:
        p = os.path.join(C2B, name)
        assert os.path.isfile(p) and open(p, 'rb').read() == files[name][2], 'c2 bundle dir != its tar: ' + name
    assert len(files) == 34 and all(n in files for n in PORTED + EXTRAS) and 'run_ab_sync.sh' in files
    harness = files['run_ab_sync.sh'][2]
    assert b'NODEPROF' not in harness and b'GGML_METAL_NODE_PROFILE' not in harness
    with tarfile.open(os.path.join(R30, 'BUNDLE.tar.xz'), 'r:xz') as tf30:
        r30h = {m.name: tf30.extractfile(m).read() for m in tf30.getmembers()}['run_ab_sync.sh']
    assert harness.decode('utf-8') == C2H.derive(r30h.decode('utf-8')), 'the c2 harness is not the round-30 harness + the c2 derivation'
    hsha = hashlib.sha256(harness).hexdigest()
    print('(1) the c2/c1 bundle %s: dir == tar (34 files), the fourteen Metal-side patches, the bench, the collectors; its harness is the c2 '
          'harness (sha256 %s) - c5 changes no harness' % (BID_IN, hsha[:16]))

    # (2) the candidate patch
    kd = open(KNOB, 'rb').read()
    assert hashlib.sha256(kd).hexdigest() == KNOB_SHA, 'the knob patch is not the gated artifact'
    touched = sorted({l.split(' b/', 1)[1] for l in kd.decode('utf-8').split('\n') if l.startswith('diff --git ')})
    assert touched == ['ggml/src/ggml-metal/ggml-metal-ops.cpp'], touched
    print('(2) the c5 candidate patch %s: sha256 %s, %d lines, touches %s - one helper, one call site, one include'
          % (os.path.basename(KNOB), KNOB_SHA[:16], len(kd.decode().split('\n')), touched[0]))

    # (3) the local gate
    gl = open(GATE_LOG, errors='replace').read()
    g = gate_facts(gl)
    assert g['harness_sha256'] == hsha, ('the gate ran another harness', g['harness_sha256'][:16], hsha[:16])
    assert g['patch_sha256'] == KNOB_SHA, ('the gate gated another patch', g['patch_sha256'][:16])
    print('(3) the local gate passed in the job\'s configuration (checkout %s, %s, harness %s, patch %s): rc=0, done (failed arms: 0), no '
          'FATAL; the plain arm and the three knob arms at one repetition with ids %s; the plain arm resolved cfg=1,4 src=table at decode and '
          'each knob arm printed its own src=knob line (%s)'
          % (g['rev'][:8], g['start'], hsha[:16], KNOB_SHA[:16], REF_ID, ', '.join('%s -> %s' % (k, v) for k, v in ARMS.items())))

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

    # (5) the candidate tree: the kept set's tree first, then the c5 patch on top of it
    scratch = os.path.join(P.SYNC, '.deps/m3uns-c5-scratch')
    subprocess.run(['git', '-C', P.LLAMA, 'worktree', 'add', '--detach', scratch, P.NEW_TIP], check=True, capture_output=True)
    try:
        for name in PORTED:
            p = os.path.join(C2B, name)
            subprocess.run(['git', '-C', scratch, 'apply', '--check', p], check=True, capture_output=True)
            subprocess.run(['git', '-C', scratch, 'apply', p], check=True, capture_output=True)
        git('add', '-A', cwd=scratch)
        tree14 = git('write-tree', cwd=scratch).strip()
        subprocess.run(['git', '-C', scratch, 'apply', '--check', KNOB], check=True, capture_output=True)
        subprocess.run(['git', '-C', scratch, 'apply', KNOB], check=True, capture_output=True)
        git('add', '-A', cwd=scratch)
        tree15 = git('write-tree', cwd=scratch).strip()
    finally:
        subprocess.run(['git', '-C', P.LLAMA, 'worktree', 'remove', '--force', scratch], check=True, capture_output=True)
    want = json.load(open(os.path.join(C2B, 'MANIFEST.json')))['sync_tree']
    assert tree14 == want == '07e94090b239eec7285cff5b3bf5d3b8e97a3e1e', ('the kept set tree', tree14, want)
    assert tree15 != tree14
    print('(5) prepared tip %s + the fourteen patches = tree %s (the tree c1 measured) and + the c5 patch = candidate tree %s'
          % (P.NEW_TIP[:8], tree14[:12], tree15[:12]))

    # (6) the bundle: the c2 order, the c5 patch appended, everything else byte-identical
    with tarfile.open(os.path.join(C2B, 'BUNDLE.tar.xz'), 'r:xz') as tf:
        order = [m.name for m in tf.getmembers()]
    order15 = order + ['dspark-favec-knob.patch']
    content = {n: (files[n][0], files[n][2]) for n in order}
    content['dspark-favec-knob.patch'] = (0o644, kd)
    mt = {n: files[n][1] for n in order}
    mt['dspark-favec-knob.patch'] = int(os.stat(KNOB).st_mtime)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:xz', format=tarfile.USTAR_FORMAT) as tf:
        for name in order15:
            mode, data = content[name]
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            ti.mode = mode
            ti.mtime = mt[name]
            ti.uid = 0
            ti.gid = 0
            ti.uname = ''
            ti.gname = ''
            ti.type = tarfile.REGTYPE
            tf.addfile(ti, io.BytesIO(data))
    tar_bytes = buf.getvalue()
    b64 = base64.b64encode(tar_bytes).decode('ascii')
    bid = hashlib.sha256(b64.encode()).hexdigest()[:12]
    chunks = [b64[i:i + 11000] for i in range(0, len(b64), 11000)]
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode='r:xz') as tf:
        ms = tf.getmembers()
        assert [m.name for m in ms] == order15
        assert all(tf.extractfile(m).read() == content[m.name][1] and m.mode == content[m.name][0] for m in ms)
    assert len(order15) == 35 and bid != BID_IN
    bdir = os.path.join(ROOT, 'recovery-src/bundles', bid)
    assert not os.path.exists(bdir), 'bundle dir already exists: ' + bdir
    name = 'skippy-inkling2-%s-%s' % (CAND, bid)
    print('(6) bundle %s: %d files (the c2 order + the c5 patch last), everything else byte-identical; tar.xz %d B, %d chunks; round-trip '
          'verified' % (bid, len(order15), len(tar_bytes), len(chunks)))

    # (7) the spec: the c4 spec with the name, the candidate, the patches, the arms, the digest and the chunks changed
    old = json.load(open(SRC_SPEC))
    new_spec = json.loads(json.dumps(old))
    nl = old['runtime']['command'].split('\n')
    sets = {'INKLING2_CANDIDATE': CAND, 'INKLING2_PATCHES': ' '.join(PATCHES), 'INKLING2_SWEEP_EXTRA': SWEEP_EXTRA}
    for k, val in sets.items():
        idx = [j for j, l in enumerate(nl) if l.startswith('export %s=' % k)]
        assert len(idx) == 1, (k, idx)
        nl[idx[0]] = 'export %s="%s"' % (k, val)
    new_spec['runtime']['command'] = '\n'.join(nl)
    env = new_spec['runtime']['env']
    assert env['INKLING2_DEPTH_SWEEP'] == '0' and env['INKLING2_SWEEP'] == '0' and env['INKLING2_AB_D0'] == '1'
    assert env['INKLING2_PATCHES'].split() == PORTED, 'the c4 spec does not carry exactly the fourteen patches'
    env.update(sets)
    new_spec['runtime']['flags']['candidate'] = CAND
    new_spec['runtime']['flags']['bundle_digest'] = bid
    new_spec['name'] = name
    for i, c in enumerate(chunks, 1):
        env['BUNDLE_%d' % i] = c
    a, b = flat(old), flat(new_spec)
    bundles = {k for k in set(a) | set(b) if k.startswith('runtime.env.BUNDLE_')}
    assert set(a) - bundles <= set(b), 'a key of the c4 spec is missing'
    assert not (set(b) - set(a) - bundles), sorted(set(b) - set(a) - bundles)
    changed = {k for k in a if k not in bundles and a[k] != b[k]} | {k for k in b if k not in bundles and a.get(k) != b[k]}
    assert changed == CHANGED_LEAVES, sorted(changed ^ CHANGED_LEAVES)
    joined = ''.join(v for _, v in sorted((int(k[19:]), b[k]) for k in bundles if k in b))
    assert hashlib.sha256(joined.encode()).hexdigest()[:12] == bid, 'the chunks are not the bundle'
    assert new_spec['runtime']['workspace']['repos'][0]['rev'] == REV and env['JIANYANG_COMMIT'] == REV
    assert env['INKLING2_ARM_REPS'] == '6' and env['INKLING2_REPS'] == '3' and env['INKLING2_CTX'] == '4096'
    assert env['INKLING2_SWEEP_EXTRA_DEPTH'] == '0' and env['INKLING2_NEW_ENV'] == '' and env['INKLING2_OLD_ENV'] == ''
    assert new_spec['target']['nodes'] == [NODE] and new_spec['target']['executor'] == 'lab' and new_spec['target']['num_nodes'] == 1
    assert new_spec['budget']['max_duration_s'] == 14400
    assert new_spec['runtime']['command'].count('read_bundle.sh') == 1 and new_spec['runtime']['command'].count('run_ab_sync.sh') == 1
    print('(7) the spec: the c4 spec with the name, the candidate label, INKLING2_CANDIDATE, INKLING2_PATCHES (%d), INKLING2_SWEEP_EXTRA (%d arms: '
          '%s), the command\'s three export lines, the bundle digest and %d chunks changed (%d leaves); node %s, rev %s, budget %d s'
          % (len(PATCHES), len(ARMS), ','.join(ARMS), len(chunks), len(changed), NODE, REV[:8], new_spec['budget']['max_duration_s']))
    print('    %s -> job log job-logs/<job id>.log; read with tools/m3uns_fasweep.py 5' % name)
    if not write:
        print('dry run OK - nothing written; re-run with --write')
        return 0
    manifest = {
        'bundle': bid, 'round': 'r34-c5', 'derived_from': os.path.basename(C2B), 'part_a': PART_A,
        'harness_sha256': hsha, 'candidate_patch': os.path.basename(KNOB), 'candidate_patch_sha256': KNOB_SHA,
        'gate_log': 'r34-local/gate-c5/correctness.log', 'gate_checkout': g['rev'], 'gate_arms': list(ARMS),
        'id_check': ['sha256_b64'],
        'digests': {'sha256_b64': hashlib.sha256(b64.encode()).hexdigest(), 'sha1_b64': hashlib.sha1(b64.encode()).hexdigest(),
                    'sha256_xz': hashlib.sha256(tar_bytes).hexdigest(), 'sha1_xz': hashlib.sha1(tar_bytes).hexdigest()},
        'queue_sha256': {n: hashlib.sha256(content[n][1]).hexdigest() for n in order15},
        'files': order15, 'rev': REV, 'prepared_llama': P.NEW_TIP, 'sync_tree': tree14, 'candidate_tree': tree15,
        'patch_change': ['dspark-favec-knob.patch'], 'harness_change': 'none', 'job': None, 'job_name': None,
    }
    os.makedirs(bdir)
    for n in order15:
        p = os.path.join(bdir, n)
        open(p, 'wb').write(content[n][1])
        os.chmod(p, content[n][0])
    open(os.path.join(bdir, 'BUNDLE.tar.xz'), 'wb').write(tar_bytes)
    open(os.path.join(bdir, 'MANIFEST.json'), 'w').write(json.dumps(manifest, indent=1, sort_keys=True) + '\n')
    assert open(os.path.join(bdir, 'BUNDLE.tar.xz'), 'rb').read() == tar_bytes
    assert sorted(os.listdir(bdir)) == sorted(order15 + ['BUNDLE.tar.xz', 'MANIFEST.json'])
    fd = os.open(OUT_SPEC, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w') as f:
        json.dump(new_spec, f, indent=1, sort_keys=True)
    man = {'bundle': bid, 'round': 'r34-c5', 'derived_from': os.path.basename(SRC_SPEC), 'part_a': PART_A,
           'harness_sha256': hsha, 'candidate_patch_sha256': KNOB_SHA, 'gate_log': 'r34-local/gate-c5/correctness.log',
           'gate_checkout': g['rev'], 'gate_arms': list(ARMS), 'arms': SWEEP_EXTRA, 'patch_change': 'dspark-favec-knob.patch',
           'harness_change': 'none', 'rev': REV, 'prepared_llama': P.NEW_TIP, 'sync_tree': tree14, 'candidate_tree': tree15,
           'job': None, 'job_name': None}
    open(os.path.join(ROOT, 'recovery-src/%s-manifest.json' % CAND), 'w').write(json.dumps(man, indent=1, sort_keys=True) + '\n')
    print('WROTE %s (35 files + BUNDLE.tar.xz + MANIFEST.json), %s (mode 600) and its manifest'
          % (os.path.relpath(bdir, ROOT), os.path.relpath(OUT_SPEC, ROOT)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
