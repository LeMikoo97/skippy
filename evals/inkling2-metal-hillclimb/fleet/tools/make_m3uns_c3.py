#!/usr/bin/python3
"""Round 34 (climb M3U-NS), climb round c3: the bundle and the spec of the op-level depth-0 PROFILE job (Part A
'Round 34, climb round c3' of record/FLEET.md, registered 2026-12-12T00:57:38Z BEFORE the harness, the patch and the spec).

  arms: no A/B and no baseline arm (the harness's depth-sweep mode at depth 0): the warm-up at depth 7, then 6 runs `sweep-d0` of
        the candidate binary un-instrumented, then 2 runs `sweep-x-node-d0` (GGML_METAL_NODE_PROFILE=8, one command buffer per
        fusion group; the harness carries a NODEPROF record from the aggregated per-kind aggregation of patch dspark-nodeprof).

usage: make_m3uns_c3.py [--write]
  dry run by default: every check below runs, nothing is written. --write writes the bundle dir and the spec; refuses to overwrite either.
Checks, in order: (1) the c2 bundle dir e56817b4c437 is byte-identical to its tar and holds the fourteen Metal-side patches, the bench,
the collectors and the c2 harness; (2) the c3 harness = the c2 harness + the NODEPROF record (tools/nodeprof_harness.py: asserted
edits, a second derivation equal, bash -n) and the gate ran exactly that file; (3) the local gate r34-local/gate-nodeprof reads as passed
in the job's configuration: rc=0, done (failed arms: 0), no FATAL, the four runs with one ids value, GGML_METAL_NODE_PROFILE=8 on both
node runs, a NODEPROF count and dumps for each of them, a dumped block with a NODEPROF_DUMP header and >= 200 NODEPROF lines whose
counts divide by their dump's computes; (4) at REV the checkout is main plus the fourteen entries with the build inputs unchanged
(tools/make_prbench.inputs), REV is an ANCESTOR of the review branch's head and of sync-main, and the registered diff (llama_cpp,
scripts, evals/inkling2-metal-hillclimb/job) from REV to the head is empty; (5) the prepared tip of the review branch + the fourteen
Metal-side patches applied in order is the tree c1 measured (a scratch worktree of the local clone; removed again); (6) the bundle: the
round-30 file order + dspark-nodeprof.patch, every file byte-identical to round 30 except the harness; deterministic tar; id = digest of
its base64; round-trip; (7) the spec is the c2 spec with the name, the bundle chunks, the candidate label, the candidate's environment,
INKLING2_PATCHES and INKLING2_SWEEP_EXTRA changed - nothing else.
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
import make_prbench as P  # noqa: E402  (the checks round 33 ran on the commit it measured)
import nodeprof_harness as N  # noqa: E402  (the c3 harness derivation)

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
R30 = os.path.join(ROOT, 'recovery-src/bundles/e2416e016c21')
C2B = os.path.join(ROOT, 'recovery-src/bundles/e56817b4c437')
REV = 'c1d8ffcd8c68c0b7666d958433dae934348e8bd9'          # the climb's pinned checkout (every round)
NODE = 'macstudio-4f19n3'
ROUND = 3
CAND = 'm3uns-c%d-m3ultra' % ROUND
GATE = os.path.join(ROOT, 'r34-local/gate-nodeprof')
GATE_LOG = os.path.join(GATE, 'correctness.log')
PORTED = ['dspark-opprofile.patch', 'dspark-fusionstats.patch', 'dspark-chunking.patch', 'dspark-unfused.patch',
          'dspark-classrun.patch', 'dspark-fusion3d.patch', 'dspark-widebin.patch', 'dspark-ctltanh.patch',
          'dspark-relbias.patch', 'dspark-mixtail.patch', 'dspark-convstore.patch', 'dspark-iq2kernel-cgoh.patch',
          'dspark-iq2xxs-m1-default.patch', 'dspark-iq2xxs-m2-default.patch']
DIAG = 'dspark-nodeprof.patch'
DIAG_SRC = os.path.join(ROOT, 'r34-local/nodeprof', DIAG)
EXTRAS = ['bench_dspark.py', 'timeline_collect.py', 'class_collect.py', 'cmd_collect.py', 'archive.txt']
SWEEP_EXTRA = 'node:GGML_METAL_NODE_PROFILE=8'
RUNS = ['warmup-sweep', 'sweep-d0', 'sweep-x-node-d0', 'sweep-x-node-d0-r2']
REF_ID = '280359ac9279c7e0'
SRC_SPEC = os.path.join(ROOT, 'recovery-src/specs/m3uns-c2-m3ultra.json')
OUT_SPEC = os.path.join(ROOT, 'recovery-src/specs/%s.json' % CAND)
CHUNK = 11000
PART_A = '2026-12-12T00:57:38Z'
CHANGED_LEAVES = {'name', 'runtime.command', 'runtime.env.INKLING2_CANDIDATE', 'runtime.env.INKLING2_PATCHES',
                  'runtime.env.INKLING2_SWEEP_EXTRA', 'runtime.flags.candidate', 'runtime.flags.bundle_digest'}
RAW = re.compile(r'^RAWRESULT result-(\S+) INKLING2_RESULT (\{.*\})$')


def git(*args, cwd):
    return subprocess.run(['git', '-C', cwd] + list(args), check=True, capture_output=True, text=True).stdout


def flat(x, pre=''):
    """Every leaf of a JSON value: {path: value}; lists are indexed."""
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
    """What the c3 gate log must show (every fact read from the log, none from this file's expectations)."""
    lines = gl.split('\n')
    assert lines[-1] == '' and lines[-2].startswith('r34-c3-local-gate: harness rc=0 end '), lines[-2][:140]
    m0 = re.match(r'^r34-c3-local-gate: start (\S+) checkout ([0-9a-f]{40}), harness ([0-9a-f]{64}), depth sweep 0 \+ the op-level '
                  r'instrumented arm node at depth 0, one repetition$', lines[0])
    assert m0, lines[0][:260]
    facts = {'start': m0.group(1), 'rev': m0.group(2), 'harness_sha256': m0.group(3)}
    assert 'FATAL' not in gl
    assert sum(1 for s in lines if s.endswith('] done (failed arms: 0)')) == 1
    assert any(s.endswith('] candidate binaries differ from the fixed stack') for s in lines)
    recs = {}
    for s in lines:
        m = RAW.match(s)
        if m:
            recs[m.group(1)] = json.loads(m.group(2))
    assert sorted(recs) == sorted(RUNS), sorted(recs)
    for t in RUNS:
        assert recs[t].get('ids_sha') == [REF_ID], ('ids of', t, recs[t].get('ids_sha'))
        assert recs[t].get('reps') == 1, ('the gate runs one repetition per run', t)
    bench = re.findall(r'^\[\d\d:\d\d:\d\d\] bench (\S+) \((bin-\w+) depth (\d)[ )]', gl, re.M)
    assert [t for t, _, _ in bench] == RUNS, bench          # the arms in the harness's order, each once
    facts['bench'] = sorted(set((t, b, d) for t, b, d in bench))
    env = re.findall(r'^\[\d\d:\d\d:\d\d\] bench (\S+) \(bin-\w+ depth \d+ env ([^)]*)\)', gl, re.M)
    assert sorted(t for t, e in env if 'GGML_METAL_NODE_PROFILE=8' in e) == sorted(RUNS[2:]), env
    counts = {m.group(1) + ' ' + m.group(2): int(m.group(3)) for m in re.finditer(r'^RECORDS (server-\S+) (.+?) count=(\d+)$', gl, re.M)}
    dumps = {m.group(1): int(m.group(3)) for m in re.finditer(r'^GATE_RECORDS (server-\S+) NODEPROF count=(\d+) dumps=(\d+)', gl, re.M)}
    for t in RUNS[2:]:
        assert counts.get('server-' + t + ' NODEPROF', 0) > 0, (t, counts)
        assert dumps.get('server-' + t, 0) > 0, ('no dump in the gate record of', t, dumps)
        blk = re.findall(r'^RECORDS_BEGIN server-' + re.escape(t) + r' NODEPROF\n(.*?)^RECORDS_END server-' + re.escape(t) + ' NODEPROF$',
                         gl, re.M | re.S)
        assert len(blk) == 1, ('NODEPROF blocks of', t, len(blk))
        bl = blk[0].split('\n')
        heads = [i for i, s in enumerate(bl) if s.startswith('NODEPROF_DUMP ')]
        assert heads, ('no NODEPROF_DUMP header in the block of', t)
        assert sum(1 for s in bl if s.startswith('NODEPROF op=')) >= 200, ('NODEPROF lines of', t)
        h = re.match(r'^NODEPROF_DUMP compute=\d+ nodes=(\d+) computes=(\d+) from=(\d+) to=(\d+) groups_per_compute=[\d.]+ us_per_compute=[\d.]+$',
                     bl[heads[-1]])
        assert h, bl[heads[-1]][:200]
        assert int(h.group(4)) - int(h.group(3)) + 1 == int(h.group(2)), ('the dump window is not a run of whole computes', t, h.group(0)[:120])
        bad = 0
        for s in bl[heads[-1] + 1:]:
            m = re.match(r'^NODEPROF op=\S+ grp=\d+ ne=\S+ ty=\S+ s0op=\S+ s0ty=\S+ n=(\d+) ', s)
            if m and int(m.group(1)) % int(h.group(2)) != 0:
                bad += 1
        assert bad == 0, ('kinds whose count does not divide by the computes', t, bad)
        facts.setdefault('nodes', set()).add(int(h.group(1)))
        facts.setdefault('computes', set()).add(int(h.group(2)))
    facts['counts'] = {k: v for k, v in counts.items() if k.endswith(' NODEPROF')}
    facts['dumps'] = {k: v for k, v in dumps.items()}
    return facts


def main():
    write = '--write' in sys.argv
    assert not os.path.exists(OUT_SPEC), 'the spec already exists: ' + OUT_SPEC

    # (1) the c2 bundle: the dir is its tar
    with tarfile.open(os.path.join(C2B, 'BUNDLE.tar.xz'), 'r:xz') as tf:
        members = tf.getmembers()
        c2files = {m.name: (m.mode, m.mtime, tf.extractfile(m).read()) for m in members}
    for name in c2files:
        p = os.path.join(C2B, name)
        assert os.path.isfile(p) and open(p, 'rb').read() == c2files[name][2], 'c2 bundle dir != its tar: ' + name
    assert len(c2files) == 34 and all(n in c2files for n in PORTED + EXTRAS) and 'run_ab_sync.sh' in c2files
    print('(1) the c2 bundle %s: dir == tar (34 files), the 14 Metal-side patches, the bench, the collectors and the c2 harness in it'
          % os.path.basename(C2B))

    # (2) the c3 harness: the c2 harness + the NODEPROF record; the gate ran this file
    new = N.derive(N.c2_harness_text())
    gate_h = open(os.path.join(GATE, 'run_ab_sync.sh'), encoding='utf-8').read()
    assert gate_h == new, 'the gate did not run the derived harness'
    subprocess.run(['bash', '-n', os.path.join(GATE, 'run_ab_sync.sh')], check=True)
    assert os.access(os.path.join(GATE, 'run_ab_sync.sh'), os.X_OK)
    hsha = hashlib.sha256(new.encode('utf-8')).hexdigest()
    print('(2) the c3 harness = the c2 harness + the NODEPROF record (tools/nodeprof_harness.py; a second derivation equal; bash -n '
          'passes); the gate ran this file; sha256 %s' % hsha)

    # (3) the local gate
    gl = open(GATE_LOG, errors='replace').read()
    g = gate_facts(gl)
    assert g['harness_sha256'] == hsha, ('the gate ran another harness', g['harness_sha256'])
    print('(3) the local gate passed in the job\'s configuration (checkout %s, %s): rc=0, done (failed arms: 0), the four runs each with '
          'ids %s at one repetition; GGML_METAL_NODE_PROFILE=8 on both node runs; NODEPROF records > 0: %s; dumps: %s; %s nodes, %s computes per dump'
          % (g['rev'][:8], g['start'], REF_ID, g['counts'] and {k.split()[0]: v for k, v in g['counts'].items()},
             {k: v for k, v in g['dumps'].items()}, sorted(g['nodes']), sorted(g['computes'])))

    # (4) the checkout at REV: main plus the fourteen entries, the build inputs unchanged; REV is an ancestor of the heads
    P.inputs(REV)
    head = git('rev-parse', 'HEAD', cwd=P.SYNC).strip()
    subprocess.run(['git', '-C', P.SYNC, 'merge-base', '--is-ancestor', REV, head], check=True)
    subprocess.run(['git', '-C', P.SYNC, 'merge-base', '--is-ancestor', g['rev'], head], check=True)
    subprocess.run(['git', '-C', P.SYNC, 'diff', '--quiet', REV, head, '--', 'llama_cpp', 'scripts',
                    'evals/inkling2-metal-hillclimb/job'], check=True)
    assert subprocess.run(['git', '-C', P.SYNC, 'status', '--porcelain'], capture_output=True, text=True).stdout.strip() == '', 'sync-main is not clean'
    print('(4) REV %s is an ANCESTOR of the review branch\'s head and of sync-main %s; the registered diff (llama_cpp, scripts, '
          'evals/inkling2-metal-hillclimb/job) from REV to the head is empty; the gate\'s checkout is an ancestor too' % (REV[:8], head[:8]))

    # (5) the candidate tree: the review branch's prepared tip + the 14 patches, in order
    scratch = os.path.join(P.SYNC, '.deps/m3uns-c3-scratch')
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
    print('(5) prepared tip %s (tree %s) + the 14 Metal-side patches applied in order = tree %s: the candidate tree of c1 (the diagnostic '
          'patch rides in the bundle, applied by the harness)' % (P.NEW_TIP[:8], P.NEW_TREE[:12], tree[:12]))

    # (6) the bundle: the round-30 order + the diagnostic patch, every file byte-identical except the harness
    with tarfile.open(os.path.join(R30, 'BUNDLE.tar.xz'), 'r:xz') as tf:
        members = tf.getmembers()
        order = [m.name for m in members]
        r30 = {m.name: (m.mode, m.mtime, tf.extractfile(m).read()) for m in members}
    order = order + [DIAG]
    content = {n: (r30[n][0], r30[n][2]) for n in order if n in r30}
    content['run_ab_sync.sh'] = (r30['run_ab_sync.sh'][0], new.encode('utf-8'))
    diag = open(DIAG_SRC, 'rb').read()
    assert diag and content['run_ab_sync.sh'][1] != r30['run_ab_sync.sh'][2]
    content[DIAG] = (r30['run_ab_sync.sh'][0], diag)      # mode 644 like the other patches; mtime from round 30's harness
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:xz', format=tarfile.USTAR_FORMAT) as tf:
        for name in order:
            mode, data = content[name]
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            ti.mode = mode if name != DIAG else 0o644
            ti.mtime = r30[name][1] if name in r30 else r30['run_ab_sync.sh'][1]
            ti.uid = 0
            ti.gid = 0
            ti.uname = ''
            ti.gname = ''
            ti.type = tarfile.REGTYPE
            tf.addfile(ti, io.BytesIO(data))
    tar_bytes = buf.getvalue()
    b64 = base64.b64encode(tar_bytes).decode('ascii')
    bid = hashlib.sha256(b64.encode()).hexdigest()[:12]
    chunks = [b64[i:i + CHUNK] for i in range(0, len(b64), CHUNK)]
    assert all(chunks) and len(tar_bytes) < len(b64)
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode='r:xz') as tf:
        ms = tf.getmembers()
        assert [m.name for m in ms] == order
        assert all(tf.extractfile(m).read() == content[m.name][1] for m in ms)
    bdir = os.path.join(ROOT, 'recovery-src/bundles', bid)
    name = 'skippy-inkling2-%s-%s' % (CAND, bid)
    assert not os.path.exists(bdir), 'bundle dir already exists: ' + bdir
    print('(6) bundle %s: %d files (the round-30 order + %s, %d B); all byte-identical to round 30 except the harness; tar.xz %d B, '
          '%d chunks; round-trip verified' % (bid, len(order), DIAG, len(diag), len(tar_bytes), len(chunks)))

    # (7) the spec: the c2 spec with the name, the bundle, the candidate label, the candidate's environment and two env leaves
    old = json.load(open(SRC_SPEC))
    new_spec = json.loads(json.dumps(old))
    nl = old['runtime']['command'].split('\n')
    sets = {'INKLING2_CANDIDATE': CAND, 'INKLING2_PATCHES': ' '.join(PORTED + [DIAG]), 'INKLING2_SWEEP_EXTRA': SWEEP_EXTRA}
    for k, val in sets.items():
        idx = [j for j, l in enumerate(nl) if l.startswith('export %s=' % k)]
        assert len(idx) == 1, (k, idx)
        nl[idx[0]] = 'export %s="%s"' % (k, val)
    new_spec['runtime']['command'] = '\n'.join(nl)
    env = new_spec['runtime']['env']
    assert env['INKLING2_DEPTH_SWEEP'] == '0' and env['INKLING2_SWEEP'] == '0' and env['INKLING2_AB_D0'] == '1'
    env.update(sets)
    for k in [k for k in list(env) if k.startswith('BUNDLE_')]:
        del env[k]
    for n, ch in enumerate(chunks, 1):
        env['BUNDLE_%d' % n] = ch
    new_spec['runtime']['flags']['candidate'] = CAND
    new_spec['runtime']['flags']['bundle_digest'] = bid
    new_spec['name'] = name
    a, b = flat(old), flat(new_spec)
    bundles = {k for k in set(a) | set(b) if k.startswith('runtime.env.BUNDLE_')}
    assert set(a) - bundles <= set(b), 'a key of the c2 spec is missing'
    assert not (set(b) - set(a) - bundles), sorted(set(b) - set(a) - bundles)
    changed = {k for k in a if k not in bundles and a[k] != b[k]} | {k for k in b if k not in bundles and a.get(k) != b[k]}
    assert changed == CHANGED_LEAVES, sorted(changed ^ CHANGED_LEAVES)
    assert [t[1][12:] for t in sorted((int(k[19:]), k) for k in bundles if k in b)] == ['BUNDLE_%d' % n for n in range(1, len(chunks) + 1)]
    assert hashlib.sha256(''.join(v for _, v in sorted((int(k[19:]), b[k]) for k in bundles if k in b)).encode()).hexdigest()[:12] == bid, 'the chunks are not the bundle'
    assert new_spec['runtime']['workspace']['repos'][0]['rev'] == REV and env['JIANYANG_COMMIT'] == REV
    assert env['INKLING2_ARM_REPS'] == '6' and env['INKLING2_REPS'] == '3' and env['INKLING2_CTX'] == '4096'
    assert env['INKLING2_SWEEP_EXTRA_DEPTH'] == '0' and env['INKLING2_NEW_ENV'] == '' and env['INKLING2_OLD_ENV'] == ''
    assert new_spec['target']['nodes'] == [NODE] and new_spec['target']['executor'] == 'lab' and new_spec['target']['num_nodes'] == 1
    assert new_spec['budget']['max_duration_s'] == 14400
    assert new_spec['runtime']['command'].count('read_bundle.sh') == 1 and new_spec['runtime']['command'].count('run_ab_sync.sh') == 1
    print('(7) the spec: the c2 spec with the name, the bundle (%d chunks), the candidate label, the candidate\'s environment, '
          'INKLING2_PATCHES (15 files) and INKLING2_SWEEP_EXTRA (%s) changed (%d leaves + the bundle chunks); node %s, rev %s, budget %d s'
          % (len(chunks), SWEEP_EXTRA, len(changed), NODE, REV[:8], new_spec['budget']['max_duration_s']))
    print('    %s -> job log job-logs/<job id>.log; read with tools/m3uns_nodeprof.py 3' % name)
    if not write:
        print('dry run OK - nothing written; re-run with --write')
        return 0
    manifest = {
        'bundle': bid, 'round': 'r34-c3', 'derived_from': os.path.basename(C2B), 'part_a': PART_A,
        'harness_sha256': hsha, 'gate_log': 'r34-local/gate-nodeprof/correctness.log', 'gate_checkout': g['rev'],
        'diagnostic_patch': {'file': DIAG, 'sha256': hashlib.sha256(diag).hexdigest(), 'inactive_unless': 'GGML_METAL_NODE_PROFILE'},
        'id_check': ['sha256_b64'],
        'digests': {'sha256_b64': hashlib.sha256(b64.encode()).hexdigest(), 'sha1_b64': hashlib.sha1(b64.encode()).hexdigest(),
                    'sha256_xz': hashlib.sha256(tar_bytes).hexdigest(), 'sha1_xz': hashlib.sha1(tar_bytes).hexdigest()},
        'queue_sha256': {n: hashlib.sha256(content[n][1]).hexdigest() for n in order},
        'files': order, 'rev': REV, 'prepared_llama': P.NEW_TIP, 'sync_tree': want, 'job': None, 'job_name': None,
    }
    os.makedirs(bdir)
    for n in order:
        p = os.path.join(bdir, n)
        open(p, 'wb').write(content[n][1])
        os.chmod(p, content[n][0] if n != DIAG else 0o644)
    open(os.path.join(bdir, 'BUNDLE.tar.xz'), 'wb').write(tar_bytes)
    open(os.path.join(bdir, 'MANIFEST.json'), 'w').write(json.dumps(manifest, indent=1, sort_keys=True) + '\n')
    assert open(os.path.join(bdir, 'BUNDLE.tar.xz'), 'rb').read() == tar_bytes
    assert sorted(os.listdir(bdir)) == sorted(order + ['BUNDLE.tar.xz', 'MANIFEST.json'])
    fd = os.open(OUT_SPEC, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w') as f:
        f.write(json.dumps(new_spec, indent=1, sort_keys=True) + '\n')
    assert json.load(open(OUT_SPEC)) == new_spec, 'spec read-back'
    assert (os.stat(OUT_SPEC).st_mode & 0o777) == 0o600
    print('WROTE %s (%d files + BUNDLE.tar.xz + MANIFEST.json) and %s (mode 600)' % (os.path.relpath(bdir, ROOT), len(order), os.path.relpath(OUT_SPEC, ROOT)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
