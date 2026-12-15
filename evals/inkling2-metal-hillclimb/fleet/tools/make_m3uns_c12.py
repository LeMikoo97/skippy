#!/usr/bin/python3
"""Round 34 (climb M3U-NS), climb round c12: the bundle and the spec of the tuning-log round (Part A 'Round 34, climb round c12' of
record/FLEET.md, 2026-12-15T02:38:40Z, and its ADDENDUM of 2026-12-15T02:56:36Z), modelled on tools/make_m3uns_c8.py.
  candidate: the pinned tree + the fourteen patches of the kept set + dspark-c6-dispatch.patch + dspark-c12-tuning-log.patch LAST (the Metal
             backend only: the per-lookup MUL_MV_ID_TUNING stderr line is not printed when GGML_METAL_C12_NO_TUNING_LOG is set). No harness change.
  arms:      the harness's A/B mode with two variants of the ONE candidate binary: `kept` (the kept state: the c6 switch set) and `c12` (the c6
             switch and GGML_METAL_C12_NO_TUNING_LOG=1): per repetition old-d7 | new-kept-d7 | new-kept-d0 | new-c12-d7 | new-c12-d0 | old-d0, six
             repetitions (INKLING2_ARM_REPS=6), three bench repetitions per run. Decided: new-c12-d0 against new-kept-d0.
  proof:     the job's inline dump prints `KNOBPROOF tag=<run> ... TUNINGLOG count=<n>` from every server log (n = the number of
             MUL_MV_ID_TUNING lines): 0 in every run with the switch set (new-c12-d0, new-c12-d7, warmup-c12), above 0 in every kept run; the
             old arms carry no claim (the ADDENDUM: the old binary prints no such line - MEASURED on the gate); every kept and c12 depth-0 run
             ONE C6PROOF line with identical step numbers.
usage: make_m3uns_c12.py [--write]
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
import submit_m3uns as S        # noqa: E402  (the EXPECT table: the environment a round is submitted with)

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
C2B = os.path.join(ROOT, 'recovery-src/bundles/e56817b4c437')        # the c2/c1 bundle: the reference harness
C6B = os.path.join(ROOT, 'recovery-src/bundles/1f27d40bb9c0')        # the c6 bundle: the base of this one
BID_IN = '1f27d40bb9c0'
REV = 'c1d8ffcd8c68c0b7666d958433dae934348e8bd9'          # the climb's pinned checkout (every round)
NODE = 'macstudio-4f19n3'
ROUND = 12
CAND = 'm3uns-c%d-m3ultra' % ROUND
GATE = os.path.join(ROOT, 'r34-local/gate-c12')
GATE_LOG = os.path.join(GATE, 'correctness.log')           # the gate's own log: read, never modified
REJUDGE_LOG = os.path.join(GATE, 'verdict-c12.log')        # the re-judgement under the ADDENDUM's proof rule (recovery-src/climb-c12/verdict-c12.py)
PATCH_NAME = 'dspark-c12-tuning-log.patch'
C6_NAME = 'dspark-c6-dispatch.patch'
KNOB = os.path.join(ROOT, 'recovery-src/climb-c12', PATCH_NAME)
KNOB_SHA = 'e16364d1dc5c9dd699dc23c775636c8e4df24f6e4f84d4f1fa32347c16aff96b'
C6_SHA = '3a7766a382192f05591adae802778413393042b6a23d4ba0b692ca85c81b5ef2'
TOUCHED = ['ggml/src/ggml-metal/ggml-metal-device.cpp']    # the Metal backend only
PORTED = ['dspark-opprofile.patch', 'dspark-fusionstats.patch', 'dspark-chunking.patch', 'dspark-unfused.patch',
          'dspark-classrun.patch', 'dspark-fusion3d.patch', 'dspark-widebin.patch', 'dspark-ctltanh.patch',
          'dspark-relbias.patch', 'dspark-mixtail.patch', 'dspark-convstore.patch', 'dspark-iq2kernel-cgoh.patch',
          'dspark-iq2xxs-m1-default.patch', 'dspark-iq2xxs-m2-default.patch']
PATCHES = PORTED + [C6_NAME, PATCH_NAME]                   # the harness applies them in this order: the c12 patch LAST
EXTRAS = ['bench_dspark.py', 'timeline_collect.py', 'class_collect.py', 'cmd_collect.py', 'archive.txt']
SWITCH = 'GGML_METAL_C12_NO_TUNING_LOG'
NEW_ENV = 'kept:GGML_METAL_C6_DISPATCH=1;c12:GGML_METAL_C6_DISPATCH=1 %s=1' % SWITCH     # the two variants of the one candidate binary
VARIANTS = {'kept': 'GGML_METAL_C6_DISPATCH=1', 'c12': 'GGML_METAL_C6_DISPATCH=1 %s=1' % SWITCH}
ARMS = ['old-d7', 'new-kept-d7', 'new-kept-d0', 'new-c12-d7', 'new-c12-d0', 'old-d0']
WARM = ['warmup-kept', 'warmup-c12']
QUIET = ['new-c12-d0', 'new-c12-d7', 'warmup-c12']        # the switch is set: no MUL_MV_ID_TUNING line
LOUD = ['new-kept-d0', 'new-kept-d7', 'warmup-kept']       # the candidate binary without the switch: the line fires
OLD_ARMS = ['old-d0', 'old-d7']                            # not the candidate binary: no claim (the ADDENDUM)
REF_ID = '280359ac9279c7e0'
SRC_SPEC = os.path.join(ROOT, 'recovery-src/specs/m3uns-c6-m3ultra.json')
OUT_SPEC = os.path.join(ROOT, 'recovery-src/specs/%s.json' % CAND)
FLEET = os.path.join(ROOT, 'record/FLEET.md')
PART_A = '2026-12-15T02:38:40Z'
PART_A_ADDENDUM = '2026-12-15T02:56:36Z'
READER = 'tools/m3uns_c12.py 12'
# the job's inline dump of every server log: the c6 proof grep, then the count of MUL_MV_ID_TUNING lines of the same log
PROOF_OLD = r'''$(grep -E 'IQ2XXS_MV_TUNING|MUL_MV_ID_TUNING|C6PROOF' "$f" | sort -u | head -12 | tr '\n' ';' | sed 's/;$/ /; s/;/ ; /g')"'''
PROOF_NEW = PROOF_OLD[:-1] + r''' TUNINGLOG count=$(grep -c '^MUL_MV_ID_TUNING' "$f")"'''
CHANGED_LEAVES = {'name', 'runtime.command', 'runtime.flags.candidate', 'runtime.flags.bundle_digest',
                  'runtime.env.INKLING2_CANDIDATE', 'runtime.env.INKLING2_PATCHES', 'runtime.env.INKLING2_NEW_ENV'}
RAW = re.compile(r'^RAWRESULT result-(\S+) INKLING2_RESULT (\{.*\})$')
OLD_PROBLEM = '%s carries no MUL_MV_ID_TUNING line (the switch is off there: the line must fire)'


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


def gate_facts(gl, vl):
    """What the c12 gate log must show (every fact read from the logs): the harness is clean, the gate's own verdict failed on the two old
    arms ONLY (its rule asked a line where the old binary prints none), and the re-judgement under the ADDENDUM's rule PASSED."""
    lines = gl.split('\n')
    assert lines[-1] == '' and re.fullmatch(r'r34-c12-local-gate: verdict rc=1', lines[-2]), lines[-2][:140]
    fail = [s for s in lines if s.startswith('GATE VERDICT FAIL: ')]
    assert len(fail) == 1 and not any(s.startswith('GATE VERDICT PASS') for s in lines), fail
    probs = sorted(p.strip() for p in fail[0][len('GATE VERDICT FAIL: '):].split(' | '))
    assert probs == sorted(OLD_PROBLEM % t for t in OLD_ARMS), ('the gate verdict failed on more than the two old arms', probs)
    v = vl.split('\n')
    assert v[-1] == '' and v[-2] == ('r34-c12-local-gate: verdict rc=0 (re-judged on the same outputs by '
                                     'recovery-src/climb-c12/verdict-c12.py)'), v[-2][:160]
    assert sum(1 for s in v if s == 'GATE VERDICT PASS') == 1 and not any(s.startswith('GATE VERDICT FAIL') for s in v)
    assert any(s.startswith('REJUDGE rule: the Part A ADDENDUM of %s' % PART_A_ADDENDUM) for s in v), 'the re-judgement names no registered rule'
    end = [s for s in lines if s.startswith('r34-c12-local-gate: harness rc=0 end ')]
    assert len(end) == 1, end
    m0 = re.match(r'^r34-c12-local-gate: start (\S+) checkout ([0-9a-f]{40}), harness ([0-9a-f]{64}) patches c6 ([0-9a-f]{64}) '
                  r'c12 ([0-9a-f]{64}), A/B mode: two variants \(kept, c12\) with the depth-0 arms, one repetition$', lines[0])
    assert m0, lines[0][:400]
    facts = {'start': m0.group(1), 'rev': m0.group(2), 'harness_sha256': m0.group(3), 'c6_sha256': m0.group(4),
             'patch_sha256': m0.group(5), 'end': end[0][len('r34-c12-local-gate: harness rc=0 end '):],
             'own_verdict': 'FAIL on the two old arms only (%s)' % ' | '.join(probs),
             'rejudged': 'GATE VERDICT PASS by recovery-src/climb-c12/verdict-c12.py on the same outputs (rule: the ADDENDUM of %s)' % PART_A_ADDENDUM}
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
    c6c, tlc = {}, {}
    for s in lines:
        m = re.match(r'^GATE_RECORDS server-(\S+) C6PROOF count=(\d+) TUNINGLOG count=(\d+)$', s)
        if m:
            c6c[m.group(1)], tlc[m.group(1)] = int(m.group(2)), int(m.group(3))
    assert sorted(c6c) == sorted(ARMS + WARM), sorted(c6c)
    with6 = ['new-kept-d0', 'new-c12-d0']             # the two arms with the c6 switch on, at depth 0
    assert all(c6c[t] == 1 for t in with6), ('exactly one C6PROOF line in each c6-switch depth-0 arm', c6c)
    assert all(c6c[t] == 0 for t in c6c if t not in with6), c6c
    assert all(tlc[t] == 0 for t in QUIET), ('the c12 runs must carry no MUL_MV_ID_TUNING line', tlc)
    assert all(tlc[t] > 0 for t in LOUD), ('the kept runs must carry MUL_MV_ID_TUNING lines', tlc)
    c6step = {}
    for t in with6:
        pr = [s for s in lines if s.startswith('GATE_LINE server-%s C6PROOF ' % t)]
        assert len(pr) == 1, (t, len(pr))
        m = re.search(r' step_nodes=(\d+) step_dispatches=(\d+) step_elided=(\d+) step_c6_groups=(\d+) step_c6_elided=(\d+) step_chunks=(\d+)$', pr[0])
        assert m, pr[0][-200:]
        c6step[t] = {'step_nodes': int(m.group(1)), 'step_dispatches': int(m.group(2)), 'step_elided': int(m.group(3)),
                     'step_c6_groups': int(m.group(4)), 'step_c6_elided': int(m.group(5)), 'step_chunks': int(m.group(6))}
    # the switch changes no graph: every step number must be identical in the kept and the c12 arm (gate MEASURED: 11473 nodes, 3577
    # dispatches, 2762 elided, 336 groups, 608 c6-elided, 45 chunks)
    assert c6step['new-kept-d0'] == c6step['new-c12-d0'], ('the kept and the c12 step numbers differ', c6step)
    assert c6step['new-c12-d0']['step_c6_groups'] > 0 and c6step['new-c12-d0']['step_c6_elided'] > 0
    assert sum(1 for s in lines if s.startswith('GATE_IDS ') and s.endswith("['%s']" % REF_ID)) == 1
    try:
        r6 = json.load(open(os.path.join(ROOT, 'record/results/m3uns-c6-m3ultra-1f27d40bb9c0.json')))['proof_reduction'][0]
        facts['kept_arm_equals_c6_round'] = all(c6step['new-kept-d0'][k] == r6[k] for k in
                                                ('step_dispatches', 'step_c6_groups', 'step_c6_elided'))
        facts['c6_round'] = {k: r6[k] for k in ('step_dispatches', 'step_c6_groups', 'step_c6_elided')}
    except Exception as ex:
        facts['c6_round_error'] = str(ex)[:160]
    facts.update({'c6_lines': {'kept_arm': c6step['new-kept-d0'], 'c12_arm': c6step['new-c12-d0']},
                  'tuninglog': {t: tlc[t] for t in ARMS + WARM}})
    return facts


def main():
    write = '--write' in sys.argv
    assert not os.path.exists(OUT_SPEC), 'the spec already exists: ' + OUT_SPEC

    # (1) the c6 bundle: the dir is its tar; the harness is the c2 harness, unmodified
    with tarfile.open(os.path.join(C6B, 'BUNDLE.tar.xz'), 'r:xz') as tf:
        members = tf.getmembers()
        files = {m.name: (m.mode, m.mtime, tf.extractfile(m).read()) for m in members}
    for name in files:
        p = os.path.join(C6B, name)
        assert os.path.isfile(p) and open(p, 'rb').read() == files[name][2], 'c6 bundle dir != its tar: ' + name
    assert len(files) == 35 and all(n in files for n in PORTED + EXTRAS + [C6_NAME]) and 'run_ab_sync.sh' in files
    assert hashlib.sha256(files[C6_NAME][2]).hexdigest() == C6_SHA, 'the c6 patch of the c6 bundle is not the kept one'
    harness = files['run_ab_sync.sh'][2]
    assert b'C6PROOF' not in harness and b'C12PROOF' not in harness and b'TUNINGLOG' not in harness
    with tarfile.open(os.path.join(C2B, 'BUNDLE.tar.xz'), 'r:xz') as tf2:
        c2h = {m.name: tf2.extractfile(m).read() for m in tf2.getmembers()}['run_ab_sync.sh']
    assert harness == c2h, 'the harness is not the c2 harness (c6 and c12 change no harness)'
    hsha = hashlib.sha256(harness).hexdigest()
    print('(1) the c6 bundle %s: dir == tar (35 files), the fourteen Metal-side patches, the c6 patch, the bench, the collectors; its harness '
          'is the c2 harness (sha256 %s) - c12 changes no harness' % (BID_IN, hsha[:16]))

    # (2) the candidate patch
    kd = open(KNOB, 'rb').read()
    assert hashlib.sha256(kd).hexdigest() == KNOB_SHA, 'the c12 patch is not the gated artifact'
    kt = kd.decode('utf-8')
    touched = sorted({l.split(' b/', 1)[1] for l in kt.split('\n') if l.startswith('diff --git ')})
    assert touched == TOUCHED, touched
    assert len(kt.split('\n')) == 16 and kt.endswith('\n') and kt.count('\n+') == 4 and kt.count('\n-') == 2, 'the patch is not the ONE gated edit'
    assert kt.count('TEMP-DEBUG') == 0 and 'SKIPPY_C12_DEBUG' not in kt and 'C12DBG' not in kt and 'PASSTHRU' not in kt, 'debug code in the patch'
    for needle in ['%s' % SWITCH, '&& !getenv("%s")' % SWITCH, 'MUL_MV_ID_TUNING',
                   'if ((suffix_buf[0] != 0 || getenv("GGML_METAL_MUL_MV_ID_NSG"))']:
        assert needle in kt, needle
    print('(2) the c12 candidate patch %s: sha256 %s, 16 lines, touches exactly the ONE Metal backend file; one switch on the tuning-log '
          'condition; no debug code' % (PATCH_NAME, KNOB_SHA[:16]))

    # (3) the local gate and its re-judgement
    gl = open(GATE_LOG, errors='replace').read()
    vl = open(REJUDGE_LOG, errors='replace').read()
    g = gate_facts(gl, vl)
    assert g['harness_sha256'] == hsha, ('the gate ran another harness', g['harness_sha256'][:16], hsha[:16])
    assert g['c6_sha256'] == C6_SHA, ('the gate gated another c6 patch', g['c6_sha256'][:16])
    assert g['patch_sha256'] == KNOB_SHA, ('the gate gated another c12 patch', g['patch_sha256'][:16])
    print('(3) the local gate (checkout %s, %s - %s, harness %s, c6 %s, c12 %s): rc=0 of the harness, done (failed arms: 0), no FATAL; the '
          'two warm-ups and the six arms at one repetition with ids %s; TUNINGLOG %s; ONE C6PROOF line in new-kept-d0 and in new-c12-d0 with '
          'identical step numbers (%d nodes, %d dispatches, %d groups, %d elided, %d chunks); its own verdict: %s; %s'
          % (g['rev'][:8], g['start'], g['end'], hsha[:16], C6_SHA[:16], KNOB_SHA[:16], REF_ID, g['tuninglog'],
             g['c6_lines']['kept_arm']['step_nodes'], g['c6_lines']['kept_arm']['step_dispatches'],
             g['c6_lines']['kept_arm']['step_c6_groups'], g['c6_lines']['kept_arm']['step_c6_elided'],
             g['c6_lines']['kept_arm']['step_chunks'], g['own_verdict'], g['rejudged']))
    print('    the kept arm of this binary against the c6 round own proof %s: %s'
          % (g.get('c6_round'), 'EQUAL' if g.get('kept_arm_equals_c6_round') else 'DIFFERENT (reported: the kept arm is not the standing state)'))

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

    # (5) the candidate tree: the kept set's tree first, then the c6 patch, then the c12 patch
    scratch = os.path.join(P.SYNC, '.deps/m3uns-c12-scratch')
    subprocess.run(['git', '-C', P.LLAMA, 'worktree', 'add', '--detach', scratch, P.NEW_TIP], check=True, capture_output=True)
    try:
        for name in PORTED:
            p = os.path.join(C2B, name)
            subprocess.run(['git', '-C', scratch, 'apply', '--check', p], check=True, capture_output=True)
            subprocess.run(['git', '-C', scratch, 'apply', p], check=True, capture_output=True)
        git('add', '-A', cwd=scratch)
        tree14 = git('write-tree', cwd=scratch).strip()
        p6 = os.path.join(C6B, C6_NAME)
        subprocess.run(['git', '-C', scratch, 'apply', '--check', p6], check=True, capture_output=True)
        subprocess.run(['git', '-C', scratch, 'apply', p6], check=True, capture_output=True)
        git('add', '-A', cwd=scratch)
        tree16 = git('write-tree', cwd=scratch).strip()
        subprocess.run(['git', '-C', scratch, 'apply', '--check', KNOB], check=True, capture_output=True)
        subprocess.run(['git', '-C', scratch, 'apply', KNOB], check=True, capture_output=True)
        git('add', '-A', cwd=scratch)
        tree18 = git('write-tree', cwd=scratch).strip()
    finally:
        subprocess.run(['git', '-C', P.LLAMA, 'worktree', 'remove', '--force', scratch], check=True, capture_output=True)
    want = json.load(open(os.path.join(C2B, 'MANIFEST.json')))['sync_tree']
    man6 = json.load(open(os.path.join(C6B, 'MANIFEST.json')))
    assert tree14 == want == '07e94090b239eec7285cff5b3bf5d3b8e97a3e1e', ('the kept set tree', tree14, want)
    assert tree16 == man6['candidate_tree'] == '4c065d3a63d605306eb8be906efa51d99acf1898', ('the c6 candidate tree', tree16, man6['candidate_tree'])
    assert tree18 != tree16
    print('(5) prepared tip %s + the fourteen patches = tree %s (the tree c1 measured), + the c6 patch = the c6 candidate tree %s, + the c12 '
          'patch = candidate tree %s' % (P.NEW_TIP[:8], tree14[:12], tree16[:12], tree18[:12]))

    # (6) the bundle: the c6 order, the c12 patch appended, everything else byte-identical
    with tarfile.open(os.path.join(C6B, 'BUNDLE.tar.xz'), 'r:xz') as tf:
        order = [m.name for m in tf.getmembers()]
    order18 = order + [PATCH_NAME]
    content = {n: (files[n][0], files[n][2]) for n in order}
    content[PATCH_NAME] = (0o644, kd)
    mt = {n: files[n][1] for n in order}
    mt[PATCH_NAME] = int(os.stat(KNOB).st_mtime)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:xz', format=tarfile.USTAR_FORMAT) as tf:
        for name in order18:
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
        assert [m.name for m in ms] == order18
        assert all(tf.extractfile(m).read() == content[m.name][1] and m.mode == content[m.name][0] for m in ms)
    assert len(order18) == 36 and bid != BID_IN and hashlib.sha256(content[PATCH_NAME][1]).hexdigest() == KNOB_SHA
    bdir = os.path.join(ROOT, 'recovery-src/bundles', bid)
    assert not os.path.exists(bdir), 'bundle dir already exists: ' + bdir
    name = 'skippy-inkling2-%s-%s' % (CAND, bid)
    print('(6) bundle %s: %d files (the c6 order + the c12 patch last), everything else byte-identical; tar.xz %d B, %d chunks; round-trip '
          'verified; the bundle patch is the gated one' % (bid, len(order18), len(tar_bytes), len(chunks)))

    # (7) the spec: the c6 spec with the name, the candidate, the patches, the variants, the proof dump (TUNINGLOG count), the digest and the chunks changed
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
    assert joined.count(PROOF_OLD) == 1 and 'TUNINGLOG' not in joined
    joined = joined.replace(PROOF_OLD, PROOF_NEW)
    new_spec['runtime']['command'] = joined
    env = new_spec['runtime']['env']
    assert env['INKLING2_SWEEP'] == '0' and env['INKLING2_AB_D0'] == '1' and env['INKLING2_AB_ENV_ONLY'] == '0'
    assert env['INKLING2_PATCHES'].split() == PORTED + [C6_NAME], 'the c6 spec carries the fourteen patches + the c6 patch'
    env.update(sets)
    new_spec['runtime']['flags']['candidate'] = CAND
    new_spec['runtime']['flags']['bundle_digest'] = bid
    new_spec['name'] = name
    for i, c in enumerate(chunks, 1):
        env['BUNDLE_%d' % i] = c
    a, b = flat(old), flat(new_spec)
    bundles = {k for k in set(a) | set(b) if k.startswith('runtime.env.BUNDLE_')}
    assert set(a) - bundles <= set(b), 'a key of the c6 spec is missing'
    assert not (set(b) - set(a) - bundles), sorted(set(b) - set(a) - bundles)
    changed = {k for k in a if k not in bundles and a[k] != b[k]} | {k for k in b if k not in bundles and a.get(k) != b[k]}
    assert changed == CHANGED_LEAVES, sorted(changed ^ CHANGED_LEAVES)
    assert sum(1 for k in b if k.startswith('runtime.env.BUNDLE_')) == len(chunks) and all(k in b for k in bundles if k in a)
    joinedc = ''.join(v for _, v in sorted((int(k[len('runtime.env.BUNDLE_'):]), b[k]) for k in bundles))
    assert hashlib.sha256(joinedc.encode()).hexdigest()[:12] == bid, 'the chunks are not the bundle'
    cmd = new_spec['runtime']['command']
    assert cmd.count(PROOF_NEW) == 1 and cmd.count('KNOBPROOF tag=${t#server-} $(grep -E ') == 1
    kp = [l for l in cmd.split('\n') if 'KNOBPROOF tag=' in l][0]
    assert kp.index('C6PROOF') < kp.index('"$f"') and '"$f" | sort -u | head -12' in kp, kp
    assert kp.rstrip().endswith(PROOF_NEW) and kp.count("TUNINGLOG count=$(grep -c '^MUL_MV_ID_TUNING' \"$f\")") == 1, kp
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
    # the dump line, on a copy of the gate's own server logs: the count is the number of MUL_MV_ID_TUNING lines
    with tempfile.TemporaryDirectory() as td:
        for t, n in (('new-c12-d0', 0), ('new-kept-d0', 3)):
            open(os.path.join(td, 'server-%s.log' % t), 'w').write(
                'x\n' + 'MUL_MV_ID_TUNING base=k nsg=2 nr0=4 smem=2176\n' * n + 'C6PROOF compute=23\n MUL_MV_ID_TUNING indented\n')
            script = 'cd "$1"; f="server-%s.log"; t="%s"; echo "KNOBPROOF tag=${t#server-} ' % (t, t) + PROOF_NEW
            got = subprocess.run(['bash', '-c', script, 'bash', td], capture_output=True, text=True).stdout
            assert got.startswith('KNOBPROOF tag=%s ' % t) and 'C6PROOF compute=23' in got and got.rstrip('\n').endswith('TUNINGLOG count=%d' % n), (t, got[-90:])
    # Part A: the round's entry and its ADDENDUM sit above Round 38, both registered before this write
    fl = open(FLEET).read()
    i_r38 = fl.index('\n## Round 38 - ')
    h_c12 = [l for l in fl.split('\n') if l.startswith('## Round 34, climb round c12 - the per-lookup') and ('written %s)' % PART_A) in l]
    h_ad = [l for l in fl.split('\n') if l.startswith('## Round 34, climb round c12 - ADDENDUM') and ('written %s,' % PART_A_ADDENDUM) in l]
    assert len(h_c12) == 1 and len(h_ad) == 1, (len(h_c12), len(h_ad))
    i_c12, i_ad = fl.index('\n' + h_c12[0]), fl.index('\n' + h_ad[0])
    assert i_c12 < i_ad < i_r38, (i_c12, i_ad, i_r38)
    entry, addendum = fl[i_c12:i_ad], fl[i_ad:i_r38]
    for needle in ('new-c12-d0', SWITCH, 'before any submit'):
        assert needle in entry, ('the Part A entry does not state it', needle)
    for needle in ('tools/m3uns_c12.py', 'carry NO condition', 'INVALID', 'verdict-c12.py'):
        assert needle in addendum, ('the ADDENDUM does not state it', needle)
    assert time.strptime(PART_A_ADDENDUM, '%Y-%m-%dT%H:%M:%SZ') < time.gmtime(), 'the ADDENDUM is not registered before this write'
    print('(7) the spec: the c6 spec with the name, the candidate label, INKLING2_CANDIDATE, INKLING2_PATCHES (%d), INKLING2_NEW_ENV (%s), '
          'INKLING2_SWEEP_EXTRA and INKLING2_DEPTH_SWEEP empty (the A/B mode), the proof dump with the TUNINGLOG count (checked on copies of '
          'the gate logs), the bundle digest and %d chunks changed (%d leaves); bash -n clean; node %s, rev %s, budget %d s; Part A %s and '
          'its ADDENDUM %s above Round 38' % (len(PATCHES), ','.join(VARIANTS), len(chunks), len(changed), NODE, REV[:8],
                                              new_spec['budget']['max_duration_s'], PART_A, PART_A_ADDENDUM))
    # (8) the EXPECT row
    assert ROUND in S.EXPECT and {k: env[k] for k in S.EXPECT[ROUND]} == S.EXPECT[ROUND], 'the EXPECT row of round 12 does not equal the spec environment'
    assert 'tools/m3uns_c12.py' in addendum, 'the ADDENDUM must name the reading tool'
    print('(8) the EXPECT row \'12\' equals the spec\'s environment (INKLING2_NEW_ENV, INKLING2_PATCHES, the A/B mode with the depth-0 arms, no '
          'sweep); the ADDENDUM names %s' % READER)
    print('    %s -> job log job-logs/<job id>.log; read with %s' % (name, READER))
    if not write:
        print('dry run OK - nothing written; re-run with --write')
        return 0
    manifest = {
        'bundle': bid, 'round': 'r34-c12', 'derived_from': os.path.basename(C6B), 'part_a': PART_A, 'part_a_addendum': PART_A_ADDENDUM,
        'harness_sha256': hsha, 'candidate_patch': PATCH_NAME, 'candidate_patch_sha256': KNOB_SHA, 'c6_patch_sha256': C6_SHA,
        'gate_log': 'r34-local/gate-c12/correctness.log', 'gate_rejudge_log': 'r34-local/gate-c12/verdict-c12.log', 'gate_checkout': g['rev'],
        'gate_start': g['start'], 'gate_end': g['end'],
        'gate_runs_before_pass': ('the ONE gate run (2026-12-15T02:48:19Z to 02:52:05Z) built both servers and ran clean (harness rc=0, failed '
                                  'arms 0); its own verdict failed on the two old arms only - its rule asked a MUL_MV_ID_TUNING line where the old '
                                  'binary prints none (MEASURED); the Part A ADDENDUM of 02:56:36Z withdrew the old arms claim BEFORE the spec; '
                                  'recovery-src/climb-c12/verdict-c12.py re-judged the SAME outputs: GATE VERDICT PASS; the gate log is unmodified'),
        'dormant_when_off': ('with its switch unset the candidate binary is the kept state: the C6PROOF step numbers of the kept and the c12 arm '
                             'are identical on the gate (the switch changes no graph); the reading tool reports the kept runs c6 step against the '
                             'c6 round result file'),
        'arms': ARMS, 'variants': VARIANTS, 'decision': 'new-c12-d0 vs new-kept-d0', 'proof_lines': ['C6PROOF', 'MUL_MV_ID_TUNING'],
        'proof_rule': {'quiet': QUIET, 'loud': LOUD, 'old_arms': 'no condition (recorded only)'},
        'gate_proof': {'c6_lines': g['c6_lines'], 'tuninglog': g['tuninglog'], 'kept_arm_equals_c6_round': g.get('kept_arm_equals_c6_round'),
                       'c6_round': g.get('c6_round')},
        'id_check': ['sha256_b64'],
        'digests': {'sha256_b64': hashlib.sha256(b64.encode()).hexdigest(), 'sha1_b64': hashlib.sha1(b64.encode()).hexdigest(),
                    'sha256_xz': hashlib.sha256(tar_bytes).hexdigest(), 'sha1_xz': hashlib.sha1(tar_bytes).hexdigest()},
        'queue_sha256': {n: hashlib.sha256(content[n][1]).hexdigest() for n in order18},
        'files': order18, 'rev': REV, 'prepared_llama': P.NEW_TIP, 'sync_tree': tree14, 'c6_tree': tree16, 'candidate_tree': tree18,
        'patch_change': [PATCH_NAME], 'harness_change': 'none', 'job': None, 'job_name': None,
    }
    os.makedirs(bdir)
    for n in order18:
        p = os.path.join(bdir, n)
        open(p, 'wb').write(content[n][1])
        os.chmod(p, content[n][0])
    open(os.path.join(bdir, 'BUNDLE.tar.xz'), 'wb').write(tar_bytes)
    open(os.path.join(bdir, 'MANIFEST.json'), 'w').write(json.dumps(manifest, indent=1, sort_keys=True) + '\n')
    assert open(os.path.join(bdir, 'BUNDLE.tar.xz'), 'rb').read() == tar_bytes
    assert sorted(os.listdir(bdir)) == sorted(order18 + ['BUNDLE.tar.xz', 'MANIFEST.json'])
    fd = os.open(OUT_SPEC, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w') as f:
        json.dump(new_spec, f, indent=1, sort_keys=True)
    man = {'bundle': bid, 'round': 'r34-c12', 'derived_from': os.path.basename(SRC_SPEC), 'part_a': PART_A, 'part_a_addendum': PART_A_ADDENDUM,
           'harness_sha256': hsha, 'candidate_patch_sha256': KNOB_SHA, 'c6_patch_sha256': C6_SHA,
           'gate_log': 'r34-local/gate-c12/correctness.log', 'gate_rejudge_log': 'r34-local/gate-c12/verdict-c12.log',
           'gate_checkout': g['rev'], 'gate_start': g['start'], 'gate_end': g['end'], 'arms': ARMS, 'variants': VARIANTS,
           'decision': 'new-c12-d0 vs new-kept-d0', 'proof_lines': ['C6PROOF', 'MUL_MV_ID_TUNING'], 'new_env': NEW_ENV,
           'gate_proof': manifest['gate_proof'],
           'patch_change': PATCH_NAME, 'harness_change': 'none', 'rev': REV, 'prepared_llama': P.NEW_TIP,
           'sync_tree': tree14, 'c6_tree': tree16, 'candidate_tree': tree18, 'job': None, 'job_name': None}
    open(os.path.join(ROOT, 'recovery-src/%s-manifest.json' % CAND), 'w').write(json.dumps(man, indent=1, sort_keys=True) + '\n')
    print('WROTE %s (36 files + BUNDLE.tar.xz + MANIFEST.json), %s (mode 600) and its manifest'
          % (os.path.relpath(bdir, ROOT), os.path.relpath(OUT_SPEC, ROOT)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
