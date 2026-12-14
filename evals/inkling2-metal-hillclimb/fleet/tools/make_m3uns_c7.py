#!/usr/bin/python3
"""Round 34 (climb M3U-NS), climb round c7: the bundle and the spec of the residual-query round (Part A 'Round 34, climb round c7' of
record/FLEET.md, registered 2026-12-14T06:34:27Z, BEFORE this spec and before any submit; no addendum).

  candidate: the pinned tree + the fourteen patches of the kept set + dspark-c6-dispatch.patch + dspark-c7-mix.patch LAST (the tail of the
             model's mix() in ONE Metal dispatch behind ONE switch, GGML_METAL_C7_MIX, and the C7PROOF line). No harness change.
  arms:     the harness's A/B mode with two variants of the ONE candidate binary: `kept` (the kept state: the c6 switch set) and `c7` (the c6
             switch and the c7 switch set): per repetition old-d7 | new-kept-d7 | new-kept-d0 | new-c7-d7 | new-c7-d0 | old-d0, six
             repetitions (INKLING2_ARM_REPS=6), three bench repetitions per run. Decided: new-c7-d0 against new-kept-d0.
  proof:    the job's inline dump prints `KNOBPROOF tag=<run> ...` from every server log (the grep gains C7PROOF; the C6PROOF lines stay:
             one in every kept and c7 depth-0 run); the c7 depth-0 runs carry ONE C7PROOF line with step_rq_elided = 3 x step_rq_groups and
             step_rq_groups >= 96.

usage: make_m3uns_c7.py [--write]
  dry run by default: every check runs, nothing is written. --write writes the bundle directory, the spec (mode 600) and the manifest.
Checks, in order: (1) the c6 bundle dir 1f27d40bb9c0 is byte-identical to its tar (35 files: the fourteen Metal-side patches, the c6 patch, the
bench, the collectors, the harness) and its harness is byte-identical to the c2 harness - c7 changes no harness; (2) the c7 candidate patch
recovery-src/climb-c7/dspark-c7-mix.patch touches exactly the nine Metal-side files, carries no debug switch, applies LAST over the fourteen and
the c6 patch, and is the artifact the gate gated (its sha256 is the one the gate log names); (3) the local gate r34-local/gate-c7 ran the job's
harness with the job's candidate and reads as PASSED: rc=0, done (failed arms: 0), no FATAL, the three warm-ups and the eight arms at one
repetition with ids 280359ac9279c7e0, exactly ONE C7PROOF line in new-c7-d0 with elided = 3 x groups and groups >= 96 and none elsewhere, ONE
C6PROOF line in new-c6-d0 and in new-c7-d0 with the same c6 step numbers and none elsewhere; (4) at REV the checkout is main plus the fourteen
entries with the build inputs unchanged, REV is an ANCESTOR of the review branch's head and of sync-main, the registered diff (llama_cpp,
scripts, evals/inkling2-metal-hillclimb/job) from REV to the head is empty and sync-main is clean; (5) the prepared tip + the fourteen patches
applied in order is the tree c1 measured (07e94090), + the c6 patch is the c6 candidate tree (4c065d3a) and + the c7 patch is the c7 candidate
tree; (6) the bundle: the c6 order (35 files), the c7 patch appended, everything else byte-identical, tar round-trip, bid = digest of the base64
tar; (7) the spec: the c6 spec with the name, the candidate label, INKLING2_CANDIDATE, INKLING2_PATCHES (the sixteen), INKLING2_NEW_ENV (the two
variants), INKLING2_SWEEP_EXTRA and INKLING2_DEPTH_SWEEP (both empty: the A/B mode), the command's proof grep (which MUST dump the C6PROOF and
the C7PROOF lines), the bundle digest and the bundle chunks changed - nothing else; `bash -n` clean on the command; the chunks are the bundle;
Part A of the round sits above Round 36 with its registered time before this write; (8) the EXPECT row '7' is registered in
tools/submit_m3uns.py BEFORE the submit and equals this spec's environment.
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
import submit_m3uns as S        # noqa: E402  (the EXPECT table: the environment a round is submitted with)

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
C2B = os.path.join(ROOT, 'recovery-src/bundles/e56817b4c437')        # the c2/c1 bundle: the reference harness
C6B = os.path.join(ROOT, 'recovery-src/bundles/1f27d40bb9c0')        # the c6 bundle: the base of this one
BID_IN = '1f27d40bb9c0'
REV = 'c1d8ffcd8c68c0b7666d958433dae934348e8bd9'          # the climb's pinned checkout (every round)
NODE = 'macstudio-4f19n3'
ROUND = 7
CAND = 'm3uns-c%d-m3ultra' % ROUND
GATE = os.path.join(ROOT, 'r34-local/gate-c7')
GATE_LOG = os.path.join(GATE, 'correctness.log')
PATCH_NAME = 'dspark-c7-mix.patch'
C6_NAME = 'dspark-c6-dispatch.patch'
KNOB = os.path.join(ROOT, 'recovery-src/climb-c7', PATCH_NAME)
KNOB_SHA = '1b5863bb80b96d72a8a6c170aa22834ac3f0cb9dc6e58bda8cd59096491e4a44'
C6_SHA = '3a7766a382192f05591adae802778413393042b6a23d4ba0b692ca85c81b5ef2'
TOUCHED = sorted(['ggml/src/ggml-metal/' + t for t in [
    'ggml-metal-context.m', 'ggml-metal-device.cpp', 'ggml-metal-device.h', 'ggml-metal-fusion.cpp', 'ggml-metal-fusion.h',
    'ggml-metal-impl.h', 'ggml-metal-ops.cpp', 'ggml-metal-ops.h', 'kernels/softmax.metal']])
PORTED = ['dspark-opprofile.patch', 'dspark-fusionstats.patch', 'dspark-chunking.patch', 'dspark-unfused.patch',
          'dspark-classrun.patch', 'dspark-fusion3d.patch', 'dspark-widebin.patch', 'dspark-ctltanh.patch',
          'dspark-relbias.patch', 'dspark-mixtail.patch', 'dspark-convstore.patch', 'dspark-iq2kernel-cgoh.patch',
          'dspark-iq2xxs-m1-default.patch', 'dspark-iq2xxs-m2-default.patch']
PATCHES = PORTED + [C6_NAME, PATCH_NAME]                   # the harness applies them in this order: the c7 patch LAST
EXTRAS = ['bench_dspark.py', 'timeline_collect.py', 'class_collect.py', 'cmd_collect.py', 'archive.txt']
NEW_ENV = 'kept:GGML_METAL_C6_DISPATCH=1;c7:GGML_METAL_C6_DISPATCH=1 GGML_METAL_C7_MIX=1'     # the two variants of the one candidate binary
VARIANTS = {'kept': 'GGML_METAL_C6_DISPATCH=1', 'c7': 'GGML_METAL_C6_DISPATCH=1 GGML_METAL_C7_MIX=1'}
ARMS = ['old-d7', 'new-kept-d7', 'new-kept-d0', 'new-c7-d7', 'new-c7-d0', 'old-d0']
WARM = ['warmup-kept', 'warmup-c7']
GATE_ARMS = ['old-d7', 'new-kept-d7', 'new-kept-d0', 'new-c6-d7', 'new-c6-d0', 'new-c7-d7', 'new-c7-d0', 'old-d0']
GATE_WARM = ['warmup-kept', 'warmup-c6', 'warmup-c7']
REF_ID = '280359ac9279c7e0'
MIN_GROUPS = 96                                            # the proof rule of Part A: 80 pct of the 120 instances
SRC_SPEC = os.path.join(ROOT, 'recovery-src/specs/m3uns-c6-m3ultra.json')
OUT_SPEC = os.path.join(ROOT, 'recovery-src/specs/%s.json' % CAND)
FLEET = os.path.join(ROOT, 'record/FLEET.md')
PART_A = '2026-12-14T06:34:27Z'
PROOF_OLD = "grep -E 'IQ2XXS_MV_TUNING|MUL_MV_ID_TUNING|C6PROOF'"
PROOF_NEW = "grep -E 'IQ2XXS_MV_TUNING|MUL_MV_ID_TUNING|C6PROOF|C7PROOF'"
# the c6 spec already carries the A/B mode (INKLING2_SWEEP_EXTRA and INKLING2_DEPTH_SWEEP empty): those two leaves do not change here
CHANGED_LEAVES = {'name', 'runtime.command', 'runtime.flags.candidate', 'runtime.flags.bundle_digest',
                  'runtime.env.INKLING2_CANDIDATE', 'runtime.env.INKLING2_PATCHES', 'runtime.env.INKLING2_NEW_ENV'}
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
    """What the c7 gate log must show (every fact read from the log)."""
    lines = gl.split('\n')
    assert lines[-1] == '' and re.fullmatch(r'r34-c7-local-gate: verdict rc=0', lines[-2]), lines[-2][:140]
    assert sum(1 for s in lines if s == 'GATE VERDICT PASS') == 1 and 'GATE VERDICT FAIL' not in gl
    end = [s for s in lines if s.startswith('r34-c7-local-gate: harness rc=0 end ')]
    assert len(end) == 1, end
    m0 = re.match(r'^r34-c7-local-gate: start (\S+) checkout ([0-9a-f]{40}), harness ([0-9a-f]{64}) patches c6 ([0-9a-f]{64}) '
                  r'c7 ([0-9a-f]{64}), A/B mode: three variants \(kept, c6, c7\) with the depth-0 arms, one repetition$', lines[0])
    assert m0, lines[0][:400]
    facts = {'start': m0.group(1), 'rev': m0.group(2), 'harness_sha256': m0.group(3), 'c6_sha256': m0.group(4),
             'patch_sha256': m0.group(5), 'end': end[0][len('r34-c7-local-gate: harness rc=0 end '):]}
    assert 'FATAL' not in gl
    assert sum(1 for s in lines if s.endswith('] done (failed arms: 0)')) == 1
    recs = {}
    for s in lines:
        m = RAW.match(s)
        if m:
            recs[m.group(1)] = json.loads(m.group(2))
    assert sorted(recs) == sorted(GATE_ARMS + GATE_WARM), (sorted(recs), GATE_ARMS + GATE_WARM)
    for t, r in recs.items():
        assert r.get('ids_sha') == [REF_ID], ('ids of', t, r.get('ids_sha'))
        assert r.get('reps') == 1 and str(r.get('depth')) == ('0' if t.endswith('-d0') else '7'), ('reps/depth of', t)
    c6c, c7c = {}, {}
    for s in lines:
        m = re.match(r'^GATE_RECORDS server-(\S+) C6PROOF count=(\d+) C7PROOF count=(\d+)$', s)
        if m:
            c6c[m.group(1)], c7c[m.group(1)] = int(m.group(2)), int(m.group(3))
    assert sorted(c6c) == sorted(GATE_ARMS + GATE_WARM) and sorted(c7c) == sorted(GATE_ARMS + GATE_WARM), (sorted(c6c), sorted(c7c))
    with6 = ('new-c6-d0', 'new-c7-d0')                   # the two arms with the c6 switch on, at depth 0
    assert all(c6c[t] == 1 for t in with6), ('exactly one C6PROOF line in each c6-switch depth-0 arm', c6c)
    assert all(c6c[t] == 0 for t in c6c if t not in with6), c6c
    assert c7c['new-c7-d0'] == 1, ('new-c7-d0 must carry exactly one C7PROOF line', c7c)
    assert all(c7c[t] == 0 for t in c7c if t != 'new-c7-d0'), c7c
    c6step = {}
    for t in with6:
        pr = [s for s in lines if s.startswith('GATE_LINE server-%s C6PROOF ' % t)]
        assert len(pr) == 1, (t, len(pr))
        m = re.search(r' step_nodes=(\d+) step_dispatches=(\d+) step_elided=(\d+) step_c6_groups=(\d+) step_c6_elided=(\d+) step_chunks=(\d+)$', pr[0])
        assert m, pr[0][-200:]
        c6step[t] = {'step_dispatches': int(m.group(2)), 'step_elided': int(m.group(3)), 'step_c6_groups': int(m.group(4)),
                    'step_c6_elided': int(m.group(5)), 'step_chunks': int(m.group(6))}
    for k in ('step_c6_groups', 'step_c6_elided', 'step_chunks'):
        assert c6step['new-c6-d0'][k] == c6step['new-c7-d0'][k], ('the c6 counters differ between the c6 and the c7 arm', c6step)
    assert c6step['new-c6-d0']['step_c6_groups'] > 0 and c6step['new-c6-d0']['step_c6_elided'] > 0
    # what the c7 switch removed on top of the c6 arm of the same binary and run: the counted nodes, and the rest
    facts6 = {'c6_arm': c6step['new-c6-d0'], 'c7_arm_c6_line': c6step['new-c7-d0']}
    pr7 = [s for s in lines if s.startswith('GATE_LINE server-new-c7-d0 C7PROOF ')]
    assert len(pr7) == 1, len(pr7)
    m = re.search(r' step_nodes=(\d+) step_dispatches=(\d+) step_elided=(\d+) step_rq_groups=(\d+) step_rq_elided=(\d+) step_chunks=(\d+)$', pr7[0])
    assert m, pr7[0][-200:]
    d, e, g, ge, c = int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5)), int(m.group(6))
    assert g > 0 and ge == 3 * g and g >= MIN_GROUPS and d > 0 and c > 0, (d, e, g, ge, c)
    # the c7 gate prints ONE summary line of its ids check (every record is asserted above)
    assert sum(1 for s in lines if s.startswith('GATE_IDS ') and s.endswith("['%s']" % REF_ID)) == 1
    delta = c6step['new-c6-d0']['step_dispatches'] - d
    assert delta >= ge, ('the c7 arm did not remove what its proof counts', delta, ge)
    facts6.update({'dispatches_removed': delta, 'beyond_the_proof_count': delta - ge})
    # dormant when off? the c6 arm of this binary against the c6 round's own proof (read from its result file)
    try:
        r6 = json.load(open(os.path.join(ROOT, 'record/results/m3uns-c6-m3ultra-1f27d40bb9c0.json')))['proof_reduction'][0]
        facts6['c6_round'] = {k: r6[k] for k in ('step_dispatches', 'step_c6_groups', 'step_c6_elided')}
        facts6['c6_arm_equals_c6_round'] = (c6step['new-c6-d0']['step_dispatches'] == r6['step_dispatches'] and
                                            c6step['new-c6-d0']['step_c6_groups'] == r6['step_c6_groups'] and
                                            c6step['new-c6-d0']['step_c6_elided'] == r6['step_c6_elided'])
    except Exception as ex:
        facts6['c6_round_error'] = str(ex)[:160]
    facts['c6_lines'] = facts6
    facts.update({'c6_step': c6step['new-c7-d0'], 'c7_step_dispatches': d, 'c7_step_elided': e, 'rq_groups': g, 'rq_elided': ge,
                  'c7_step_chunks': c, 'c7_step_nodes': int(m.group(1))})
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
    assert b'C6PROOF' not in harness and b'C7PROOF' not in harness
    with tarfile.open(os.path.join(C2B, 'BUNDLE.tar.xz'), 'r:xz') as tf2:
        c2h = {m.name: tf2.extractfile(m).read() for m in tf2.getmembers()}['run_ab_sync.sh']
    assert harness == c2h, 'the harness is not the c2 harness (c6 and c7 change no harness)'
    hsha = hashlib.sha256(harness).hexdigest()
    print('(1) the c6 bundle %s: dir == tar (35 files), the fourteen Metal-side patches, the c6 patch, the bench, the collectors; its harness '
          'is the c2 harness (sha256 %s) - c7 changes no harness' % (BID_IN, hsha[:16]))

    # (2) the candidate patch
    kd = open(KNOB, 'rb').read()
    assert hashlib.sha256(kd).hexdigest() == KNOB_SHA, 'the c7 patch is not the gated artifact'
    kt = kd.decode('utf-8')
    touched = sorted({l.split(' b/', 1)[1] for l in kt.split('\n') if l.startswith('diff --git ')})
    assert touched == TOUCHED, touched
    assert kt.count('TEMP-DEBUG') == 0 and 'SKIPPY_C7_DEBUG' not in kt and 'C7DBG' not in kt and 'PASSTHRU' not in kt, 'debug code in the patch'
    for needle in ['GGML_METAL_C7_MIX', 'C7PROOF compute=', 'kernel_res_query_mix_f32', 'ggml_metal_fusion_check_res_query_mix',
                   'skippy_metal_c7_mix_proof', 'GGML_PAD((size_t) (op->src[0]->ne[1]*op->src[1]->ne[0])*sizeof(float), 16)',
                   'if (ctx->use_fusion() && ggml_metal_c7_mix_enabled())']:
        assert needle in kt, needle
    print('(2) the c7 candidate patch %s: sha256 %s, %d lines, touches exactly the %d Metal-side files; one switch, one pattern, the kernel, '
          'the C7PROOF line; no debug code' % (PATCH_NAME, KNOB_SHA[:16], len(kt.split('\n')), len(touched)))

    # (3) the local gate
    gl = open(GATE_LOG, errors='replace').read()
    g = gate_facts(gl)
    assert g['harness_sha256'] == hsha, ('the gate ran another harness', g['harness_sha256'][:16], hsha[:16])
    assert g['c6_sha256'] == C6_SHA, ('the gate gated another c6 patch', g['c6_sha256'][:16])
    assert g['patch_sha256'] == KNOB_SHA, ('the gate gated another c7 patch', g['patch_sha256'][:16])
    print('(3) the local gate PASSED with the job\'s harness (checkout %s, %s - %s, harness %s, c6 %s, c7 %s): rc=0, done (failed arms: 0), '
          'no FATAL; the three warm-ups and the eight arms at one repetition with ids %s; ONE C7PROOF line in new-c7-d0 (c7 step: %d dispatches, '
          '%d residual query groups, %d nodes elided) and none anywhere else; ONE C6PROOF line in new-c6-d0 and in new-c7-d0 with the same c6 '
          'step numbers (%d dispatches, %d groups, %d elided)'
          % (g['rev'][:8], g['start'], g['end'], hsha[:16], C6_SHA[:16], KNOB_SHA[:16], REF_ID, g['c7_step_dispatches'], g['rq_groups'],
             g['rq_elided'], g['c6_lines']['c6_arm']['step_dispatches'], g['c6_lines']['c6_arm']['step_c6_groups'],
             g['c6_lines']['c6_arm']['step_c6_elided']))
    f6 = g['c6_lines']
    print('    the c7 switch removed %d dispatches of the c6 arm of the same run (%d counted by its proof, %d beyond: one rel-bias tail group fused again); '
          'the c6 arm of this binary (the switch off) against the c6 round own proof %s: %s'
          % (f6['dispatches_removed'], g['rq_elided'], f6['beyond_the_proof_count'], f6.get('c6_round'),
             'EQUAL' if f6.get('c6_arm_equals_c6_round') else 'DIFFERENT (reported: the kept arm is not byte-for-byte the standing state)'))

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

    # (5) the candidate tree: the kept set's tree first, then the c6 patch, then the c7 patch
    scratch = os.path.join(P.SYNC, '.deps/m3uns-c7-scratch')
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
        tree17 = git('write-tree', cwd=scratch).strip()
    finally:
        subprocess.run(['git', '-C', P.LLAMA, 'worktree', 'remove', '--force', scratch], check=True, capture_output=True)
    want = json.load(open(os.path.join(C2B, 'MANIFEST.json')))['sync_tree']
    man6 = json.load(open(os.path.join(C6B, 'MANIFEST.json')))
    assert tree14 == want == '07e94090b239eec7285cff5b3bf5d3b8e97a3e1e', ('the kept set tree', tree14, want)
    assert tree16 == man6['candidate_tree'] == '4c065d3a63d605306eb8be906efa51d99acf1898', ('the c6 candidate tree', tree16, man6['candidate_tree'])
    assert tree17 != tree16
    print('(5) prepared tip %s + the fourteen patches = tree %s (the tree c1 measured), + the c6 patch = the c6 candidate tree %s, + the c7 '
          'patch = candidate tree %s' % (P.NEW_TIP[:8], tree14[:12], tree16[:12], tree17[:12]))

    # (6) the bundle: the c6 order, the c7 patch appended, everything else byte-identical
    with tarfile.open(os.path.join(C6B, 'BUNDLE.tar.xz'), 'r:xz') as tf:
        order = [m.name for m in tf.getmembers()]
    order17 = order + [PATCH_NAME]
    content = {n: (files[n][0], files[n][2]) for n in order}
    content[PATCH_NAME] = (0o644, kd)
    mt = {n: files[n][1] for n in order}
    mt[PATCH_NAME] = int(os.stat(KNOB).st_mtime)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:xz', format=tarfile.USTAR_FORMAT) as tf:
        for name in order17:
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
        assert [m.name for m in ms] == order17
        assert all(tf.extractfile(m).read() == content[m.name][1] and m.mode == content[m.name][0] for m in ms)
    assert len(order17) == 36 and bid != BID_IN and hashlib.sha256(content[PATCH_NAME][1]).hexdigest() == KNOB_SHA
    bdir = os.path.join(ROOT, 'recovery-src/bundles', bid)
    assert not os.path.exists(bdir), 'bundle dir already exists: ' + bdir
    name = 'skippy-inkling2-%s-%s' % (CAND, bid)
    print('(6) bundle %s: %d files (the c6 order + the c7 patch last), everything else byte-identical; tar.xz %d B, %d chunks; round-trip '
          'verified; the bundle patch is the gated one' % (bid, len(order17), len(tar_bytes), len(chunks)))

    # (7) the spec: the c6 spec with the name, the candidate, the patches, the variants, the proof grep, the digest and the chunks changed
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
    assert joined.count(PROOF_OLD) == 1 and 'C7PROOF' not in joined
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
    # WHICH proof lines the command dumps: every server log's tuning, C6PROOF and C7PROOF lines, one KNOBPROOF line per log
    cmd = new_spec['runtime']['command']
    assert cmd.count(PROOF_NEW) == 1 and cmd.count('KNOBPROOF tag=${t#server-} $(grep -E ') == 1
    kp = [l for l in cmd.split('\n') if 'KNOBPROOF tag=' in l][0]
    assert kp.index('C6PROOF') < kp.index('"$f"') and kp.index('C7PROOF') < kp.index('"$f"') and '"$f" | sort -u | head -12' in kp, kp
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
    # Part A: the round's entry sits above Round 36, registered before this write (no addendum: the gate fused all 120 instances)
    fl = open(FLEET).read()
    i_r36 = fl.index('\n## Round 36 - ')
    h_c7 = [l for l in fl.split('\n') if l.startswith('## Round 34, climb round c7 - ') and ('written %s)' % PART_A) in l]
    assert len(h_c7) == 1, (len(h_c7),)
    i_c7 = fl.index('\n' + h_c7[0])
    assert i_c7 < i_r36
    entry = fl[i_c7:i_r36]
    for needle in ('new-c7-d0', '36 timed records', 'step_rq_groups >= 96', 'tools/m3uns_dispatch.py 7', 'GGML_METAL_C7_MIX'):
        assert needle in entry, ('the Part A entry does not state it', needle)
    assert 'climb round c7 - ADDENDUM' not in fl, 'an addendum exists: read it before building'
    assert time.strptime(PART_A, '%Y-%m-%dT%H:%M:%SZ') < time.gmtime(), 'Part A is not registered before this write'
    print('(7) the spec: the c6 spec with the name, the candidate label, INKLING2_CANDIDATE, INKLING2_PATCHES (%d), INKLING2_NEW_ENV (%s), '
          'INKLING2_SWEEP_EXTRA and INKLING2_DEPTH_SWEEP empty (the A/B mode), the proof grep (dumps C6PROOF and C7PROOF per server log), the '
          'bundle digest and %d chunks changed (%d leaves); bash -n clean; node %s, rev %s, budget %d s; Part A %s above Round 36, no addendum'
          % (len(PATCHES), ','.join(VARIANTS), len(chunks), len(changed), NODE, REV[:8], new_spec['budget']['max_duration_s'], PART_A))
    # (8) the EXPECT row
    assert ROUND in S.EXPECT and {k: env[k] for k in S.EXPECT[ROUND]} == S.EXPECT[ROUND], 'the EXPECT row of round 7 does not equal the spec environment'
    assert 'tools/m3uns_dispatch.py 7' in entry, 'the Part A entry must name the reading tool'
    print('(8) the EXPECT row \'7\' equals the spec\'s environment (INKLING2_NEW_ENV, A/B mode with the depth-0 arms, no sweep); Part A names '
          'tools/m3uns_dispatch.py 7')
    print('    %s -> job log job-logs/<job id>.log; read with tools/m3uns_dispatch.py 7' % name)
    if not write:
        print('dry run OK - nothing written; re-run with --write')
        return 0
    manifest = {
        'bundle': bid, 'round': 'r34-c7', 'derived_from': os.path.basename(C6B), 'part_a': PART_A, 'part_a_addendum': None,
        'harness_sha256': hsha, 'candidate_patch': PATCH_NAME, 'candidate_patch_sha256': KNOB_SHA, 'c6_patch_sha256': C6_SHA,
        'gate_log': 'r34-local/gate-c7/correctness.log', 'gate_checkout': g['rev'], 'gate_start': g['start'], 'gate_end': g['end'],
        'gate_runs_before_pass': ('run 1 (2026-12-14T07:11:40Z) failed on the shader compile of the first draft and run 2 (07:24:23Z) on the mix '
                                  'kernel threadgroup memory length; both fixed in r34-local/gate-c7/scratch; run 3 (07:28:46Z) passed; then the '
                                  'fusion lookup at a matmul was guarded by the switch (scratch 2e60b66) and run 4 (08:05:50Z) passed - the gated artifact'),
        'dormant_when_off': ('MEASURED on the gate host, counts only (r34-local/count-c7/, 08:03-08:10Z): with its switch off the candidate '
                             'binary dispatches per decode step 3579 nodes where the c6 round binary dispatches 3577 - one rel-bias tail group '
                             '(CONT, ADD, CPY of 4096x1x24x1) is not fused; cause not identified; with the switch on the binary dispatches exactly '
                             '360 fewer than the c6 round binary. The job kept arm therefore carries about 2 dispatches more than the standing state; '
                             'the reading tool reports the kept runs c6 step against the c6 round result file'),
        'arms': ARMS, 'variants': VARIANTS, 'decision': 'new-c7-d0 vs new-kept-d0', 'proof_lines': ['C6PROOF', 'C7PROOF'],
        'gate_proof': {'c6_step_of_the_c7_arm': g['c6_step'], 'c6_lines': g['c6_lines'],
                       'c7_step': {'step_nodes': g['c7_step_nodes'], 'step_dispatches': g['c7_step_dispatches'],
                                   'step_elided': g['c7_step_elided'], 'step_rq_groups': g['rq_groups'], 'step_rq_elided': g['rq_elided'],
                                   'step_chunks': g['c7_step_chunks']}},
        'id_check': ['sha256_b64'],
        'digests': {'sha256_b64': hashlib.sha256(b64.encode()).hexdigest(), 'sha1_b64': hashlib.sha1(b64.encode()).hexdigest(),
                    'sha256_xz': hashlib.sha256(tar_bytes).hexdigest(), 'sha1_xz': hashlib.sha1(tar_bytes).hexdigest()},
        'queue_sha256': {n: hashlib.sha256(content[n][1]).hexdigest() for n in order17},
        'files': order17, 'rev': REV, 'prepared_llama': P.NEW_TIP, 'sync_tree': tree14, 'c6_tree': tree16, 'candidate_tree': tree17,
        'patch_change': [PATCH_NAME], 'harness_change': 'none', 'job': None, 'job_name': None,
    }
    os.makedirs(bdir)
    for n in order17:
        p = os.path.join(bdir, n)
        open(p, 'wb').write(content[n][1])
        os.chmod(p, content[n][0])
    open(os.path.join(bdir, 'BUNDLE.tar.xz'), 'wb').write(tar_bytes)
    open(os.path.join(bdir, 'MANIFEST.json'), 'w').write(json.dumps(manifest, indent=1, sort_keys=True) + '\n')
    assert open(os.path.join(bdir, 'BUNDLE.tar.xz'), 'rb').read() == tar_bytes
    assert sorted(os.listdir(bdir)) == sorted(order17 + ['BUNDLE.tar.xz', 'MANIFEST.json'])
    fd = os.open(OUT_SPEC, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w') as f:
        json.dump(new_spec, f, indent=1, sort_keys=True)
    man = {'bundle': bid, 'round': 'r34-c7', 'derived_from': os.path.basename(SRC_SPEC), 'part_a': PART_A, 'part_a_addendum': None,
           'harness_sha256': hsha, 'candidate_patch_sha256': KNOB_SHA, 'c6_patch_sha256': C6_SHA,
           'gate_log': 'r34-local/gate-c7/correctness.log',
           'gate_checkout': g['rev'], 'gate_start': g['start'], 'gate_end': g['end'], 'arms': ARMS, 'variants': VARIANTS,
           'decision': 'new-c7-d0 vs new-kept-d0', 'proof_lines': ['C6PROOF', 'C7PROOF'], 'new_env': NEW_ENV,
           'gate_proof': manifest['gate_proof'],
           'patch_change': PATCH_NAME, 'harness_change': 'none', 'rev': REV, 'prepared_llama': P.NEW_TIP,
           'sync_tree': tree14, 'c6_tree': tree16, 'candidate_tree': tree17, 'job': None, 'job_name': None}
    open(os.path.join(ROOT, 'recovery-src/%s-manifest.json' % CAND), 'w').write(json.dumps(man, indent=1, sort_keys=True) + '\n')
    print('WROTE %s (36 files + BUNDLE.tar.xz + MANIFEST.json), %s (mode 600) and its manifest'
          % (os.path.relpath(bdir, ROOT), os.path.relpath(OUT_SPEC, ROOT)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
