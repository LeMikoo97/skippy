#!/usr/bin/python3
"""Round 34 (climb M3U-NS), climb round c5b: the spec of the FA vec decode-configuration sweep RE-REGISTERED with the proof line in
the job log (Part A 'Round 34, climb round c5b' of record/FLEET.md, registered 2026-12-13T19:28Z on the operator's word "Rerun it",
BEFORE this spec and before any submit).

The code is c5's: the SAME bundle 8e12995bd9f6 (the fourteen patches plus dspark-favec-knob.patch LAST, the c2 harness unmodified), the
same arms (plain, ne1 GGML_METAL_FA_VEC_CFG=1,1, ne2 1,2, and the positive control ne4 1,4), the same protocol and the same reading
tool, generalised to this round. What changes is ONE line of the job's own inline proof dump in runtime.command: its `grep -E` pattern
gains FA_VEC_PICK, so the job log carries the resolved configuration of every arm - the clause c5's job could not satisfy.

usage: make_m3uns_c5b.py [--write]
  dry run by default: every check runs, nothing is written. --write writes the spec (mode 600) and its manifest.
Checks, in order: (1) the c5 bundle 8e12995bd9f6 is on disk, byte-identical to its tar, 35 files, and the base64 digest is its own name;
(2) its patch is the gated artifact (sha256 02f34a60...) and its harness is the harness the c5 gate logged; (3) Part A of this round is
in record/FLEET.md, with its registered time and its widened-dump clause, above Round 36; (4) at REV sync-main is clean, REV is an
ancestor of its head and the registered diff (llama_cpp, scripts, evals/inkling2-metal-hillclimb/job) is empty; (5) the spec: the c5
spec with EXACTLY FOUR leaves changed - name, runtime.command, env.INKLING2_CANDIDATE, flags.candidate - every bundle chunk and the
digest unchanged, the command's ONLY line difference the widened proof `grep`, `bash -n` clean, the protocol env unchanged; (6) the
EXPECT row '5b' is registered in tools/submit_m3uns.py BEFORE the submit and equals this spec's environment.
No spec content is printed. The spec holds environment values: it is never copied anywhere but recovery-src/specs (mode 600).
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_prbench as P        # noqa: E402  (the git inputs check every round runs)
import submit_m3uns as S        # noqa: E402  (the EXPECT table: the environment a round is submitted with)

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
C5B = os.path.join(ROOT, 'recovery-src/bundles/8e12995bd9f6')
BID = '8e12995bd9f6'
REV = 'c1d8ffcd8c68c0b7666d958433dae934348e8bd9'
NODE = 'macstudio-4f19n3'
ROUND = '5b'
CAND = 'm3uns-c%s-m3ultra' % ROUND
KNOB_SHA = '02f34a604639f3517cb95bd7eee483673954e4f6ca6b97029a7092b93ed9a0b8'
ARMS = {'ne1': '1,1', 'ne2': '1,2', 'ne4': '1,4'}
SWEEP_EXTRA = ';'.join('%s:GGML_METAL_FA_VEC_CFG=%s' % (k, v) for k, v in ARMS.items())
PROOF_OLD = "grep -E 'IQ2XXS_MV_TUNING|MUL_MV_ID_TUNING'"
PROOF_NEW = "grep -E 'IQ2XXS_MV_TUNING|MUL_MV_ID_TUNING|FA_VEC_PICK'"
SRC_SPEC = os.path.join(ROOT, 'recovery-src/specs/m3uns-c5-m3ultra.json')
OUT_SPEC = os.path.join(ROOT, 'recovery-src/specs/%s.json' % CAND)
PART_A = '2026-12-13T19:28Z'
CHANGED_LEAVES = {'name', 'runtime.command', 'runtime.env.INKLING2_CANDIDATE', 'runtime.flags.candidate'}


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


def main():
    write = '--write' in sys.argv
    assert not os.path.exists(OUT_SPEC), 'the spec already exists: ' + OUT_SPEC

    # (1) the c5 bundle: on disk, its tar, its own digest
    tar = os.path.join(C5B, 'BUNDLE.tar.xz')
    raw = open(tar, 'rb').read()
    with tarfile.open(fileobj=__import__('io').BytesIO(raw), mode='r:xz') as tf:
        names = [m.name for m in tf.getmembers()]
        files = {m.name: tf.extractfile(m).read() for m in tf.getmembers()}
    for n in names:
        assert open(os.path.join(C5B, n), 'rb').read() == files[n], 'bundle dir != its tar: ' + n
    assert len(names) == 35 and names[-1] == 'dspark-favec-knob.patch', (len(names), names[-1])
    man = json.load(open(os.path.join(C5B, 'MANIFEST.json')))
    assert man['digests']['sha256_xz'] == hashlib.sha256(raw).hexdigest(), 'the tar is not the manifest\'s'
    assert man['bundle'] == BID, man['bundle']
    print('(1) bundle %s: %d files, dir == tar (sha256 %s), the knob patch LAST; manifest agrees' % (
        BID, len(names), hashlib.sha256(raw).hexdigest()[:16]))

    # (2) the patch and the harness are the artifacts the c5 gate logged
    assert hashlib.sha256(files['dspark-favec-knob.patch']).hexdigest() == KNOB_SHA, 'the bundle patch is not the gated one'
    hsha = hashlib.sha256(files['run_ab_sync.sh']).hexdigest()
    assert hsha == man['harness_sha256'], ('harness', hsha[:16], man['harness_sha256'][:16])
    print('(2) the bundle carries the gated patch (%s) and the gated harness (%s) - c5b changes no code and no harness' % (
        KNOB_SHA[:16], hsha[:16]))

    # (3) Part A of this round
    fleet = open(os.path.join(ROOT, 'record/FLEET.md')).read()
    head = '## Round 34, climb round c5b - the FA vec decode-configuration sweep, re-registered with the proof line in the log'
    assert fleet.count(head) == 1, 'Part A of c5b is not in the record'
    entry = fleet.split(head, 1)[1].split('## Round 36 -')[0]
    assert PART_A in entry and 'FA_VEC_PICK' in entry and 'Rerun it' in entry, 'the Part A entry is not the registered one'
    marker = '# Part A: recovered text'
    assert marker in fleet and fleet.index(head) > fleet.index(marker), 'the c5b entry is not in Part A'
    print('(3) Part A of c5b is in the record above Round 36 (registered %s: the hypothesis restated, the widened dump, V1-V3)' % PART_A)

    # (4) the checkout
    P.inputs(REV)
    h = git('rev-parse', 'HEAD', cwd=P.SYNC).strip()
    subprocess.run(['git', '-C', P.SYNC, 'merge-base', '--is-ancestor', REV, h], check=True)
    subprocess.run(['git', '-C', P.SYNC, 'diff', '--quiet', REV, h, '--', 'llama_cpp', 'scripts',
                    'evals/inkling2-metal-hillclimb/job'], check=True)
    assert subprocess.run(['git', '-C', P.SYNC, 'status', '--porcelain'], capture_output=True, text=True).stdout.strip() == '', \
        'sync-main is not clean'
    print('(4) REV %s is an ancestor of sync-main\'s head %s, the registered diff is empty and sync-main is clean' % (REV[:8], h[:8]))

    # (5) the spec: the c5 spec with four leaves changed, one command line
    old = json.load(open(SRC_SPEC))
    new = json.loads(json.dumps(old))
    nl = old['runtime']['command'].split('\n')
    idx = [i for i, l in enumerate(nl) if PROOF_OLD in l]
    assert len(idx) == 1, ('the c5 command does not carry the one proof-dump line', idx)
    assert nl[idx[0]].count('KNOBPROOF') == 1 and nl[idx[0]].count('FA_VEC_PICK') == 0
    nl[idx[0]] = nl[idx[0]].replace(PROOF_OLD, PROOF_NEW)
    new['runtime']['command'] = '\n'.join(nl)
    env = new['runtime']['env']
    assert {k: env[k] for k in S.EXPECT[5]} == S.EXPECT[5], 'the c5 spec carries the c5 environment'
    env['INKLING2_CANDIDATE'] = CAND
    new['runtime']['flags']['candidate'] = CAND
    new['name'] = 'skippy-inkling2-%s-%s' % (CAND, BID)
    # the whole command must be `bash -n` clean, and the ONLY difference from c5's command is that one line
    tmp = '/tmp/m3uns-c5b-command.sh'
    open(tmp, 'w').write(new['runtime']['command'])
    r = subprocess.run(['bash', '-n', tmp], capture_output=True, text=True)
    assert r.returncode == 0, ('bash -n', r.stderr[:300])
    diff = [(a, b) for a, b in zip(old['runtime']['command'].split('\n'), new['runtime']['command'].split('\n')) if a != b]
    assert len(diff) == 1 and old['runtime']['command'].count('\n') == new['runtime']['command'].count('\n'), diff
    assert '|FA_VEC_PICK' in new['runtime']['command'], 'the widened dump is not in the command'
    a, b = flat(old), flat(new)
    changed = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    assert changed == CHANGED_LEAVES, sorted(changed ^ CHANGED_LEAVES)
    assert b['runtime.flags.bundle_digest'] == BID and b['runtime.env.INKLING2_CANDIDATE'] == CAND
    assert b['runtime.workspace.repos.0.rev'] == REV and b['runtime.env.JIANYANG_COMMIT'] == REV
    assert b['runtime.env.INKLING2_ARM_REPS'] == '6' and b['runtime.env.INKLING2_REPS'] == '3' and b['runtime.env.INKLING2_CTX'] == '4096'
    assert b['runtime.env.INKLING2_SWEEP_EXTRA'] == SWEEP_EXTRA and b['runtime.env.INKLING2_SWEEP_EXTRA_DEPTH'] == '0'
    assert b['runtime.env.INKLING2_DEPTH_SWEEP'] == '0' and b['runtime.env.INKLING2_SWEEP'] == '0' and b['runtime.env.INKLING2_AB_D0'] == '1'
    assert b['target.nodes.0'] == NODE and b['target.executor'] == 'lab' and b['target.num_nodes'] == 1
    assert b['budget.max_duration_s'] == 14400
    assert new['runtime']['command'].count('read_bundle.sh') == 1 and new['runtime']['command'].count('run_ab_sync.sh') == 1
    chunks = {k: v for k, v in b.items() if k.startswith('runtime.env.BUNDLE_')}
    assert chunks and all(chunks[k] == a[k] for k in chunks), 'the bundle chunks moved'
    joined = ''.join(v for _, v in sorted((int(k[len('runtime.env.BUNDLE_'):]), v) for k, v in chunks.items()))
    assert hashlib.sha256(joined.encode()).hexdigest()[:12] == BID, 'the chunks are not bundle ' + BID
    print('(5) the spec: the c5 spec with exactly these leaves changed - %s; every bundle chunk and the digest unchanged; the command is one '
          'line different (the proof `grep` gains FA_VEC_PICK) and `bash -n` clean; arms %s' % (sorted(CHANGED_LEAVES), ','.join(ARMS)))

    # (6) the EXPECT row, registered before the submit
    assert ROUND in S.EXPECT, 'no EXPECT row for round %s in tools/submit_m3uns.py' % ROUND
    want = {k: env[k] for k in S.EXPECT[ROUND]}
    assert want == S.EXPECT[ROUND], ('the spec does not carry the registered environment', sorted(
        k for k in S.EXPECT[ROUND] if env.get(k) != S.EXPECT[ROUND][k]))
    print('(6) EXPECT row %s is registered in tools/submit_m3uns.py and equals this spec\'s environment (%d keys)' % (
        ROUND, len(S.EXPECT[ROUND])))
    print('    %s -> job log job-logs/<job id>.log; read with tools/m3uns_fasweep.py %s' % (new['name'], ROUND))
    if not write:
        print('dry run OK - nothing written; re-run with --write')
        return 0
    fd = os.open(OUT_SPEC, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w') as f:
        json.dump(new, f, indent=1, sort_keys=True)
    m = {'round': 'r34-c5b', 'bundle': BID, 'derived_from': os.path.basename(SRC_SPEC), 'part_a': PART_A,
         'harness_sha256': hsha, 'candidate_patch_sha256': KNOB_SHA, 'arms': SWEEP_EXTRA,
         'changed_leaves': sorted(CHANGED_LEAVES), 'command_line_changed': PROOF_NEW, 'bash_n': 'ok',
         'patch_change': 'none (c5\'s bundle reused byte for byte)', 'harness_change': 'none', 'rev': REV,
         'spec_sha256': hashlib.sha256(open(OUT_SPEC, 'rb').read()).hexdigest() if os.path.exists(OUT_SPEC) else None}
    mp = os.path.join(ROOT, 'recovery-src', '%s-manifest.json' % CAND)
    open(mp, 'w').write(json.dumps(m, indent=1, sort_keys=True) + '\n')
    os.chmod(mp, 0o600)
    print('wrote %s (mode 600) and %s' % (OUT_SPEC, os.path.basename(mp)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
