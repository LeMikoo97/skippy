#!/usr/bin/python3
"""Round 34 (climb M3U-NS), climb round c6: the bundle and the spec of the dispatch-class round (Part A 'Round 34, climb round c6' of
record/FLEET.md, registered 2026-12-13T21:18Z, and its ADDENDUM registered 2026-12-13T23:18Z, both BEFORE this spec and before any submit).

  candidate: the pinned tree + the fourteen patches of the kept set + dspark-c6-dispatch.patch LAST (three dormant Metal fusions behind ONE
             switch, GGML_METAL_C6_DISPATCH, and the C6PROOF dispatch line). No harness change.
  arms:     the harness's A/B mode with two variants of the ONE candidate binary: `kept` (no extra environment = the kept tree's dispatches)
             and `c6` (GGML_METAL_C6_DISPATCH=1): per repetition old-d7 | new-kept-d7 | new-kept-d0 | new-c6-d7 | new-c6-d0 | old-d0,
             six repetitions (INKLING2_ARM_REPS=6), three bench repetitions per run. Decided: new-c6-d0 against new-kept-d0.
  proof:    the job's inline dump prints `KNOBPROOF tag=<run> C6PROOF ...` from every server log (the grep gains C6PROOF).

usage: make_m3uns_c6.py [--write]
  dry run by default: every check runs, nothing is written. --write writes the bundle directory, the spec (mode 600) and the manifest.
Checks, in order: (1) the c2/c1 bundle dir e56817b4c437 is byte-identical to its tar and holds the fourteen Metal-side patches, the bench,
the collectors and the ROUND-30 harness + the c2 derivation - c6 changes no harness, so its harness is byte-identical to that one;
(2) the c6 candidate patch recovery-src/dspark-c6-dispatch.patch touches exactly the ten Metal-side files, carries no debug switch, applies
LAST over the fourteen, and is the artifact the gate gated (its sha256 is the one the gate log names); (3) the local gate r34-local/gate-c6
ran the job's harness in the job's configuration and reads as PASSED: rc=0, done (failed arms: 0), no FATAL, the two warm-ups and the six
arms at one repetition with ids 280359ac9279c7e0, exactly ONE C6PROOF line in new-c6-d0 with a positive reduction and none in any other run;
(4) at REV the checkout is main plus the fourteen entries with the build inputs unchanged, REV is an ANCESTOR of the review branch's head and
of sync-main, the registered diff (llama_cpp, scripts, evals/inkling2-metal-hillclimb/job) from REV to the head is empty and sync-main is
clean; (5) the prepared tip + the fourteen patches applied in order is the tree c1 measured (07e94090) and + the c6 patch is the candidate
tree; (6) the bundle: the c2 order (34 files), the c6 patch appended, everything else byte-identical, tar round-trip, bid = digest of the
base64 tar; (7) the spec: the c5b spec with the name, the candidate label, INKLING2_CANDIDATE, INKLING2_PATCHES (the fifteen),
INKLING2_NEW_ENV (the two variants), INKLING2_SWEEP_EXTRA and INKLING2_DEPTH_SWEEP (both empty: the A/B mode), the command's proof `grep`
(which MUST dump the C6PROOF lines), the bundle digest and the bundle chunks changed - nothing else; `bash -n` clean on the command; the
chunks are the bundle; Part A of the round and its addendum sit above Round 36 with their registered times before this write; (8) the EXPECT
row '6' is registered in tools/submit_m3uns.py BEFORE the submit and equals this spec's environment.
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
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_prbench as P        # noqa: E402  (the checks round 33 ran on the commit it measured)
import c2_harness as C2H        # noqa: E402  (the c2 harness derivation: round 30's + INKLING2_SWEEP_EXTRA_DEPTH)
import submit_m3uns as S        # noqa: E402  (the EXPECT table: the environment a round is submitted with)

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
R30 = os.path.join(ROOT, 'recovery-src/bundles/e2416e016c21')
C2B = os.path.join(ROOT, 'recovery-src/bundles/e56817b4c437')
BID_IN = 'e56817b4c437'
REV = 'c1d8ffcd8c68c0b7666d958433dae934348e8bd9'          # the climb's pinned checkout (every round)
NODE = 'macstudio-4f19n3'
ROUND = 6
CAND = 'm3uns-c%d-m3ultra' % ROUND
GATE = os.path.join(ROOT, 'r34-local/gate-c6')
GATE_LOG = os.path.join(GATE, 'correctness.log')
PATCH_NAME = 'dspark-c6-dispatch.patch'
KNOB = os.path.join(ROOT, 'recovery-src', PATCH_NAME)
KNOB_SHA = '3a7766a382192f05591adae802778413393042b6a23d4ba0b692ca85c81b5ef2'
TOUCHED = sorted(['ggml-metal-context.m', 'ggml-metal-device.cpp', 'ggml-metal-device.h', 'ggml-metal-fusion.cpp', 'ggml-metal-fusion.h',
                  'ggml-metal-impl.h', 'ggml-metal-ops.cpp', 'ggml-metal-ops.h', 'kernels/norm.metal', 'kernels/ssm.metal'])
TOUCHED = ['ggml/src/ggml-metal/' + t for t in TOUCHED]
PORTED = ['dspark-opprofile.patch', 'dspark-fusionstats.patch', 'dspark-chunking.patch', 'dspark-unfused.patch',
          'dspark-classrun.patch', 'dspark-fusion3d.patch', 'dspark-widebin.patch', 'dspark-ctltanh.patch',
          'dspark-relbias.patch', 'dspark-mixtail.patch', 'dspark-convstore.patch', 'dspark-iq2kernel-cgoh.patch',
          'dspark-iq2xxs-m1-default.patch', 'dspark-iq2xxs-m2-default.patch']
PATCHES = PORTED + [PATCH_NAME]                            # the harness applies them in this order: the c6 patch LAST
EXTRAS = ['bench_dspark.py', 'timeline_collect.py', 'class_collect.py', 'cmd_collect.py', 'archive.txt']
NEW_ENV = 'kept:;c6:GGML_METAL_C6_DISPATCH=1'              # the two variants of the one candidate binary
VARIANTS = {'kept': '', 'c6': 'GGML_METAL_C6_DISPATCH=1'}
ARMS = ['old-d7', 'new-kept-d7', 'new-kept-d0', 'new-c6-d7', 'new-c6-d0', 'old-d0']
WARM = ['warmup-kept', 'warmup-c6']
REF_ID = '280359ac9279c7e0'
SRC_SPEC = os.path.join(ROOT, 'recovery-src/specs/m3uns-c5b-m3ultra.json')
OUT_SPEC = os.path.join(ROOT, 'recovery-src/specs/%s.json' % CAND)
FLEET = os.path.join(ROOT, 'record/FLEET.md')
PART_A = '2026-12-13T21:18:31Z'
PART_A_ADD = '2026-12-13T23:18:11Z'
PROOF_OLD = "grep -E 'IQ2XXS_MV_TUNING|MUL_MV_ID_TUNING|FA_VEC_PICK'"
PROOF_NEW = "grep -E 'IQ2XXS_MV_TUNING|MUL_MV_ID_TUNING|C6PROOF'"
CHANGED_LEAVES = {'name', 'runtime.command', 'runtime.flags.candidate', 'runtime.flags.bundle_digest',
                  'runtime.env.INKLING2_CANDIDATE', 'runtime.env.INKLING2_PATCHES', 'runtime.env.INKLING2_NEW_ENV',
                  'runtime.env.INKLING2_SWEEP_EXTRA', 'runtime.env.INKLING2_DEPTH_SWEEP'}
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
    """What the c6 gate log must show (every fact read from the log)."""
    lines = gl.split('\n')
    assert lines[-1] == '' and re.fullmatch(r'r34-c6-local-gate: verdict rc=0', lines[-2]), lines[-2][:140]
    assert sum(1 for s in lines if s == 'GATE VERDICT PASS') == 1 and 'GATE VERDICT FAIL' not in gl
    end = [s for s in lines if s.startswith('r34-c6-local-gate: harness rc=0 end ')]
    assert len(end) == 1, end
    m0 = re.match(r'^r34-c6-local-gate: start (\S+) checkout ([0-9a-f]{40}), harness ([0-9a-f]{64}) patch ([0-9a-f]{64}), A/B mode: two '
                  r'variants \(kept, c6\) with the depth-0 arms, one repetition$', lines[0])
    assert m0, lines[0][:400]
    facts = {'start': m0.group(1), 'rev': m0.group(2), 'harness_sha256': m0.group(3), 'patch_sha256': m0.group(4), 'end': end[0][len('r34-c6-local-gate: harness rc=0 end '):]}
    assert 'FATAL' not in gl
    assert sum(1 for s in lines if s.endswith('] done (failed arms: 0)')) == 1
    recs = {}
    for s in lines:
        m = RAW.match(s)
        if m:
            recs[m.group(1)] = json.loads(m.group(2))
    assert sorted(recs) == sorted(ARMS + WARM), (sorted(recs), ARMS + WARM)
    for t, r in recs.items():
        assert r.get('ids_sha') == [REF_ID], ('ids of', t, r.get('ids_sha'))
        assert r.get('reps') == 1 and str(r.get('depth')) == ('0' if t.endswith('-d0') else '7'), ('reps/depth of', t)
    counts = {}
    for s in lines:
        m = re.match(r'^GATE_RECORDS server-(\S+) C6PROOF count=(\d+)$', s)
        if m:
            counts[m.group(1)] = int(m.group(2))
    assert sorted(counts) == sorted(ARMS + WARM), (sorted(counts),)
    assert counts['new-c6-d0'] == 1, ('new-c6-d0 must carry exactly one C6PROOF line', counts)
    assert all(counts[t] == 0 for t in ARMS + WARM if t != 'new-c6-d0'), counts
    pr = [s for s in lines if s.startswith('GATE_LINE server-new-c6-d0 C6PROOF ')]
    assert len(pr) == 1, len(pr)
    m = re.search(r' step_nodes=(\d+) step_dispatches=(\d+) step_elided=(\d+) step_c6_groups=(\d+) step_c6_elided=(\d+) step_chunks=(\d+)$', pr[0])
    assert m, pr[0][-200:]
    d, e, g, ge, c = int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5)), int(m.group(6))
    assert g > 0 and ge > 0 and d > 0 and c > 0, (d, e, g, ge, c)
    assert sum(1 for s in lines if s.startswith('GATE_IDS ') and s.endswith("['%s']" % REF_ID)) == len(ARMS + WARM)
    facts.update({'step_dispatches': d, 'step_elided': e, 'c6_groups': g, 'c6_elided': ge, 'chunks': c})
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
    assert b'NODEPROF' not in harness and b'GGML_METAL_NODE_PROFILE' not in harness and b'C6PROOF' not in harness
    with tarfile.open(os.path.join(R30, 'BUNDLE.tar.xz'), 'r:xz') as tf30:
        r30h = {m.name: tf30.extractfile(m).read() for m in tf30.getmembers()}['run_ab_sync.sh']
    assert harness.decode('utf-8') == C2H.derive(r30h.decode('utf-8')), 'the c2 harness is not the round-30 harness + the c2 derivation'
    hsha = hashlib.sha256(harness).hexdigest()
    print('(1) the c2/c1 bundle %s: dir == tar (34 files), the fourteen Metal-side patches, the bench, the collectors; its harness is the c2 '
          'harness (sha256 %s) - c6 changes no harness' % (BID_IN, hsha[:16]))

    # (2) the candidate patch
    kd = open(KNOB, 'rb').read()
    assert hashlib.sha256(kd).hexdigest() == KNOB_SHA, 'the c6 patch is not the gated artifact'
    kt = kd.decode('utf-8')
    touched = sorted({l.split(' b/', 1)[1] for l in kt.split('\n') if l.startswith('diff --git ')})
    assert touched == TOUCHED, touched
    assert kt.count('TEMP-DEBUG') == 0 and 'SKIPPY_C6_DEBUG' not in kt and 'C6DBG' not in kt and 'PASSTHRU' not in kt, 'debug code in the patch'
    for needle in ['GGML_METAL_C6_DISPATCH', 'C6PROOF compute=', 'kernel_l2_norm_scale_impl', 'ggml_metal_fusion_check_conv_store_plain',
                   'ggml_metal_fusion_check_l2_scale', 'skippy_metal_dispatch_proof']:
        assert needle in kt, needle
    print('(2) the c6 candidate patch %s: sha256 %s, %d lines, touches exactly the %d Metal-side files; one switch, three patterns, '
          'the C6PROOF line; no debug code' % (PATCH_NAME, KNOB_SHA[:16], len(kt.split('\n')), len(touched)))

    # (3) the local gate
    gl = open(GATE_LOG, errors='replace').read()
    g = gate_facts(gl)
    assert g['harness_sha256'] == hsha, ('the gate ran another harness', g['harness_sha256'][:16], hsha[:16])
    assert g['patch_sha256'] == KNOB_SHA, ('the gate gated another patch', g['patch_sha256'][:16])
    print('(3) the local gate PASSED in the job\'s configuration (checkout %s, %s - %s, harness %s, patch %s): rc=0, done (failed arms: 0), no '
          'FATAL; the two warm-ups and the six arms at one repetition with ids %s; ONE C6PROOF line in new-c6-d0 (step_dispatches %d, '
          '%d c6 groups, %d dispatches removed) and none in any other run'
          % (g['rev'][:8], g['start'], g['end'], hsha[:16], KNOB_SHA[:16], REF_ID, g['step_dispatches'], g['c6_groups'], g['c6_elided']))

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

    # (5) the candidate tree: the kept set's tree first, then the c6 patch on top of it
    scratch = os.path.join(P.SYNC, '.deps/m3uns-c6-scratch')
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
        tree16 = git('write-tree', cwd=scratch).strip()
    finally:
        subprocess.run(['git', '-C', P.LLAMA, 'worktree', 'remove', '--force', scratch], check=True, capture_output=True)
    want = json.load(open(os.path.join(C2B, 'MANIFEST.json')))['sync_tree']
    assert tree14 == want == '07e94090b239eec7285cff5b3bf5d3b8e97a3e1e', ('the kept set tree', tree14, want)
    assert tree16 != tree14
    print('(5) prepared tip %s + the fourteen patches = tree %s (the tree c1 measured) and + the c6 patch = candidate tree %s'
          % (P.NEW_TIP[:8], tree14[:12], tree16[:12]))

    # (6) the bundle: the c2 order, the c6 patch appended, everything else byte-identical
    with tarfile.open(os.path.join(C2B, 'BUNDLE.tar.xz'), 'r:xz') as tf:
        order = [m.name for m in tf.getmembers()]
    order16 = order + [PATCH_NAME]
    content = {n: (files[n][0], files[n][2]) for n in order}
    content[PATCH_NAME] = (0o644, kd)
    mt = {n: files[n][1] for n in order}
    mt[PATCH_NAME] = int(os.stat(KNOB).st_mtime)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:xz', format=tarfile.USTAR_FORMAT) as tf:
        for name in order16:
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
        assert [m.name for m in ms] == order16
        assert all(tf.extractfile(m).read() == content[m.name][1] and m.mode == content[m.name][0] for m in ms)
    assert len(order16) == 35 and bid != BID_IN and hashlib.sha256(content[PATCH_NAME][1]).hexdigest() == KNOB_SHA
    bdir = os.path.join(ROOT, 'recovery-src/bundles', bid)
    assert not os.path.exists(bdir), 'bundle dir already exists: ' + bdir
    name = 'skippy-inkling2-%s-%s' % (CAND, bid)
    print('(6) bundle %s: %d files (the c2 order + the c6 patch last), everything else byte-identical; tar.xz %d B, %d chunks; round-trip '
          'verified; the bundle patch is the gated one' % (bid, len(order16), len(tar_bytes), len(chunks)))

    # (7) the spec: the c5b spec with the name, the candidate, the patches, the variants, the proof grep, the digest and the chunks changed
    old = json.load(open(SRC_SPEC))
    new_spec = json.loads(json.dumps(old))
    nl = old['runtime']['command'].split('\n')
    sets = {'INKLING2_CANDIDATE': CAND, 'INKLING2_PATCHES': ' '.join(PATCHES), 'INKLING2_NEW_ENV': NEW_ENV,
            'INKLING2_SWEEP_EXTRA': '', 'INKLING2_DEPTH_SWEEP': ''}
    for k, val in sets.items():
        idx = [j for j, l in enumerate(nl) if l.startswith('export %s=' % k)]
        assert len(idx) == 1, (k, idx)
        nl[idx[0]] = 'export %s="%s"' % (k, val)
    joined = '\n'.join(nl)
    assert joined.count(PROOF_OLD) == 1 and 'C6PROOF' not in joined
    joined = joined.replace(PROOF_OLD, PROOF_NEW)
    new_spec['runtime']['command'] = joined
    env = new_spec['runtime']['env']
    assert env['INKLING2_SWEEP'] == '0' and env['INKLING2_AB_D0'] == '1' and env['INKLING2_AB_ENV_ONLY'] == '0'
    assert env['INKLING2_PATCHES'].split() == PORTED + ['dspark-favec-knob.patch'], 'the c5b spec carries the fourteen patches + the knob patch'
    env.update(sets)
    new_spec['runtime']['flags']['candidate'] = CAND
    new_spec['runtime']['flags']['bundle_digest'] = bid
    new_spec['name'] = name
    for i, c in enumerate(chunks, 1):
        env['BUNDLE_%d' % i] = c
    a, b = flat(old), flat(new_spec)
    bundles = {k for k in set(a) | set(b) if k.startswith('runtime.env.BUNDLE_')}
    assert set(a) - bundles <= set(b), 'a key of the c5b spec is missing'
    assert not (set(b) - set(a) - bundles), sorted(set(b) - set(a) - bundles)
    changed = {k for k in a if k not in bundles and a[k] != b[k]} | {k for k in b if k not in bundles and a.get(k) != b[k]}
    assert changed == CHANGED_LEAVES, sorted(changed ^ CHANGED_LEAVES)
    assert sum(1 for k in b if k.startswith('runtime.env.BUNDLE_')) == len(chunks) and all(k in b for k in bundles if k in a)
    joinedc = ''.join(v for _, v in sorted((int(k[len('runtime.env.BUNDLE_'):]), b[k]) for k in bundles))
    assert hashlib.sha256(joinedc.encode()).hexdigest()[:12] == bid, 'the chunks are not the bundle'
    # WHICH proof lines the command dumps: every server log's C6PROOF lines, one KNOBPROOF line per log
    cmd = new_spec['runtime']['command']
    assert cmd.count(PROOF_NEW) == 1 and cmd.count('KNOBPROOF tag=${t#server-} $(grep -E ') == 1
    kp = [l for l in cmd.split('\n') if 'KNOBPROOF tag=' in l][0]
    assert kp.index('C6PROOF') < kp.index('"$f"') and '"$f" | sort -u | head -12' in kp, kp
    assert [l for l in cmd.split('\n') if l.startswith('for f in "$OUTD"/server-*.log; do')] == ['for f in "$OUTD"/server-*.log; do']
    with tempfile.NamedTemporaryFile('w', suffix='.sh', delete=False) as tf:
        tf.write(cmd)
        tname = tf.name
    try:
        r = subprocess.run(['bash', '-n', tname], capture_output=True, text=True)
    finally:
        os.unlink(tname)
    assert r.returncode == 0 and r.stderr == '', ('bash -n', r.returncode, r.stderr[:200])
    assert new_spec['runtime']['workspace']['repos'][0]['rev'] == REV and env['JIANYANG_COMMIT'] == REV
    assert env['INKLING2_ARM_REPS'] == '6' and env['INKLING2_REPS'] == '3' and env['INKLING2_CTX'] == '4096'
    assert env['INKLING2_SWEEP_EXTRA_DEPTH'] == '0' and env['INKLING2_OLD_ENV'] == '' and env['INKLING2_NEW_ENV'] == NEW_ENV
    assert env['INKLING2_DEPTH_SWEEP'] == '' and env['INKLING2_SWEEP_EXTRA'] == ''
    assert new_spec['target']['nodes'] == [NODE] and new_spec['target']['executor'] == 'lab' and new_spec['target']['num_nodes'] == 1
    assert new_spec['budget']['max_duration_s'] == 14400
    assert cmd.count('read_bundle.sh') == 1 and cmd.count('run_ab_sync.sh') == 1
    # Part A: the round's entry and its addendum sit above Round 36, registered before this write
    fl = open(FLEET).read()
    i_r36 = fl.index('\n## Round 36 - ')
    h_add = [l for l in fl.split('\n') if l.startswith('## Round 34, climb round c6 - ADDENDUM') and ('(registered %s)' % PART_A_ADD) in l]
    h_c6 = [l for l in fl.split('\n') if l.startswith('## Round 34, climb round c6 - the dispatch class') and ('written %s' % PART_A) in l]
    assert len(h_add) == 1 and len(h_c6) == 1, (len(h_add), len(h_c6))
    assert fl.index('\n' + h_c6[0]) < i_r36 and fl.index('\n' + h_add[0]) < i_r36 and fl.index('\n' + h_c6[0]) < fl.index('\n' + h_add[0])
    assert 'new-c6-d0' in fl[fl.index('\n' + h_add[0]):i_r36] and '36 timed records' in fl[fl.index('\n' + h_add[0]):i_r36]
    assert time.strptime(PART_A_ADD, '%Y-%m-%dT%H:%M:%SZ') < time.gmtime(), 'the addendum is not registered before this write'
    print('(7) the spec: the c5b spec with the name, the candidate label, INKLING2_CANDIDATE, INKLING2_PATCHES (%d), INKLING2_NEW_ENV (%s), '
          'INKLING2_SWEEP_EXTRA and INKLING2_DEPTH_SWEEP empty (the A/B mode), the proof grep (dumps C6PROOF per server log), the bundle digest '
          'and %d chunks changed (%d leaves); bash -n clean; node %s, rev %s, budget %d s; Part A %s + addendum %s above Round 36'
          % (len(PATCHES), ','.join(VARIANTS), len(chunks), len(changed), NODE, REV[:8], new_spec['budget']['max_duration_s'], PART_A, PART_A_ADD))
    # (8) the EXPECT row
    assert ROUND in S.EXPECT and {k: env[k] for k in S.EXPECT[ROUND]} == S.EXPECT[ROUND], 'the EXPECT row of round 6 does not equal the spec environment'
    assert 'tools/m3uns_dispatch.py 6' in fl[fl.index('\n' + h_c6[0]):fl.index('\n' + h_add[0])], 'the Part A entry must name the reading tool'
    print('(8) the EXPECT row \'6\' equals the spec\'s environment (INKLING2_NEW_ENV, A/B mode with the depth-0 arms, no sweep); Part A names '
          'tools/m3uns_dispatch.py 6')
    print('    %s -> job log job-logs/<job id>.log; read with tools/m3uns_dispatch.py 6' % name)
    if not write:
        print('dry run OK - nothing written; re-run with --write')
        return 0
    manifest = {
        'bundle': bid, 'round': 'r34-c6', 'derived_from': os.path.basename(C2B), 'part_a': PART_A, 'part_a_addendum': PART_A_ADD,
        'harness_sha256': hsha, 'candidate_patch': PATCH_NAME, 'candidate_patch_sha256': KNOB_SHA,
        'gate_log': 'r34-local/gate-c6/correctness.log', 'gate_checkout': g['rev'], 'gate_start': g['start'], 'gate_end': g['end'],
        'arms': ARMS, 'variants': VARIANTS, 'decision': 'new-c6-d0 vs new-kept-d0', 'proof_line': 'C6PROOF',
        'gate_proof': {k: g[k] for k in ('step_dispatches', 'step_elided', 'c6_groups', 'c6_elided', 'chunks')},
        'id_check': ['sha256_b64'],
        'digests': {'sha256_b64': hashlib.sha256(b64.encode()).hexdigest(), 'sha1_b64': hashlib.sha1(b64.encode()).hexdigest(),
                    'sha256_xz': hashlib.sha256(tar_bytes).hexdigest(), 'sha1_xz': hashlib.sha1(tar_bytes).hexdigest()},
        'queue_sha256': {n: hashlib.sha256(content[n][1]).hexdigest() for n in order16},
        'files': order16, 'rev': REV, 'prepared_llama': P.NEW_TIP, 'sync_tree': tree14, 'candidate_tree': tree16,
        'patch_change': [PATCH_NAME], 'harness_change': 'none', 'job': None, 'job_name': None,
    }
    os.makedirs(bdir)
    for n in order16:
        p = os.path.join(bdir, n)
        open(p, 'wb').write(content[n][1])
        os.chmod(p, content[n][0])
    open(os.path.join(bdir, 'BUNDLE.tar.xz'), 'wb').write(tar_bytes)
    open(os.path.join(bdir, 'MANIFEST.json'), 'w').write(json.dumps(manifest, indent=1, sort_keys=True) + '\n')
    assert open(os.path.join(bdir, 'BUNDLE.tar.xz'), 'rb').read() == tar_bytes
    assert sorted(os.listdir(bdir)) == sorted(order16 + ['BUNDLE.tar.xz', 'MANIFEST.json'])
    fd = os.open(OUT_SPEC, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w') as f:
        json.dump(new_spec, f, indent=1, sort_keys=True)
    man = {'bundle': bid, 'round': 'r34-c6', 'derived_from': os.path.basename(SRC_SPEC), 'part_a': PART_A, 'part_a_addendum': PART_A_ADD,
           'harness_sha256': hsha, 'candidate_patch_sha256': KNOB_SHA, 'gate_log': 'r34-local/gate-c6/correctness.log',
           'gate_checkout': g['rev'], 'gate_start': g['start'], 'gate_end': g['end'], 'arms': ARMS, 'variants': VARIANTS,
           'decision': 'new-c6-d0 vs new-kept-d0', 'proof_line': 'C6PROOF', 'new_env': NEW_ENV,
           'patch_change': PATCH_NAME, 'harness_change': 'none', 'rev': REV, 'prepared_llama': P.NEW_TIP,
           'sync_tree': tree14, 'candidate_tree': tree16, 'job': None, 'job_name': None}
    open(os.path.join(ROOT, 'recovery-src/%s-manifest.json' % CAND), 'w').write(json.dumps(man, indent=1, sort_keys=True) + '\n')
    print('WROTE %s (35 files + BUNDLE.tar.xz + MANIFEST.json), %s (mode 600) and its manifest'
          % (os.path.relpath(bdir, ROOT), os.path.relpath(OUT_SPEC, ROOT)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
