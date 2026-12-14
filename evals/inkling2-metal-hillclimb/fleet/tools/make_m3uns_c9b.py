#!/usr/bin/python3
"""Round 34 (climb M3U-NS), climb round c9b: c9's spec CORRECTED (Part A ADDENDUM 2 of 2026-12-14T20:04:44Z). The job's inline
command EXPORTS every INKLING2 variable before it starts the harness, so the export lines are rewritten to the registered values as
well, and EVERY `export INKLING2_<X>="..."` line of the new command is asserted to equal runtime.env[INKLING2_<X>] - the check the c9
maker lacked. The first c9 submission (job_y2tt5mp9zqv3mjh) ran the c8 configuration and is HISTORY: never read as a measurement.

Round 34 (climb M3U-NS), climb round c9: the spec of the dispatch-mechanics sweep - the Metal backend's own commit, concurrency and
residency knobs at depth 0, on the kept state (Part A 'Round 34, climb round c9' of record/FLEET.md, registered 2026-12-14T19:22:00Z,
and its ADDENDUM of 19:35:30Z, BEFORE this spec and before any submit).

The code is c8's: the SAME bundle a09550286976 byte for byte (its patch queue; the c8 switch is never set, so the binary's active state
is the kept set + the c6 patch with GGML_METAL_C6_DISPATCH=1), the harness unmodified, no new patch. What changes is the environment -
the sweep mode at depth 0 (the plain arm = the kept state, 16 arms each carrying the kept switch plus its knob) - and ONE line of the
job's own inline proof dump in runtime.command: its `grep -E` gains the backend's init lines and its cap goes from 12 to 24.

usage: make_m3uns_c9.py [--write]
  dry run by default: every check runs, nothing is written. --write writes the spec (mode 600) and its manifest, once.
Checks, in order: (1) the c8 bundle a09550286976 is on disk, byte-identical to its tar, every patch of the spec's queue inside it, and
the base64 digest is its own name; (2) its harness is the harness the manifest names; (3) Part A of this round and its ADDENDUM are in
record/FLEET.md above Round 36; (4) at REV sync-main is clean and REV is an ancestor of its head; (5) the spec: the c8 spec with EXACTLY
SEVEN leaves changed - name, runtime.command, env.INKLING2_CANDIDATE, flags.candidate, env.INKLING2_NEW_ENV, env.INKLING2_DEPTH_SWEEP,
env.INKLING2_SWEEP_EXTRA - every bundle chunk and the digest unchanged, the command's ONLY line difference the dump line, `bash -n` clean,
the protocol variables unchanged; (6) the EXPECT row '9' is registered in tools/submit_m3uns.py BEFORE the submit and equals this spec's
environment. No spec content is printed. The spec holds environment values: it is never copied anywhere but recovery-src/specs (mode 600).
"""
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_prbench as P        # noqa: E402  (the git inputs check every round runs)
import submit_m3uns as S        # noqa: E402  (the EXPECT table: the environment a round is submitted with)

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
BID = 'a09550286976'
BUNDLE = os.path.join(ROOT, 'recovery-src/bundles', BID)
REV = 'c1d8ffcd8c68c0b7666d958433dae934348e8bd9'
NODE = 'macstudio-4f19n3'
ROUND = '9b'
CAND = 'm3uns-c%s-m3ultra' % ROUND
SRC_SPEC = os.path.join(ROOT, 'recovery-src/specs/m3uns-c8-m3ultra.json')
OUT_SPEC = os.path.join(ROOT, 'recovery-src/specs/%s.json' % CAND)
PART_A = '2026-12-14T19:22:00Z'
PART_A_ADD = '2026-12-14T19:35:30Z'
PART_A_ADD2 = '2026-12-14T20:04:44Z'
EXPORTED = ('INKLING2_CANDIDATE', 'INKLING2_NEW_ENV', 'INKLING2_DEPTH_SWEEP', 'INKLING2_SWEEP_EXTRA')
PROOF_OLD = "grep -E 'IQ2XXS_MV_TUNING|MUL_MV_ID_TUNING|C6PROOF|C8PROOF'"
PROOF_NEW = ("grep -E 'IQ2XXS_MV_TUNING|MUL_MV_ID_TUNING|C6PROOF|use concurrency|use residency sets|use shared buffers|"
             "residency set collection|n_cb = '")
HEAD_OLD, HEAD_NEW = 'head -12 |', 'head -24 |'
CHANGED_LEAVES = {'name', 'runtime.command', 'runtime.env.INKLING2_CANDIDATE', 'runtime.flags.candidate',
                  'runtime.env.INKLING2_NEW_ENV', 'runtime.env.INKLING2_DEPTH_SWEEP', 'runtime.env.INKLING2_SWEEP_EXTRA'}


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

    # (1) the c8 bundle: on disk, its tar, its own digest, the spec's patch queue inside it
    raw = open(os.path.join(BUNDLE, 'BUNDLE.tar.xz'), 'rb').read()
    with tarfile.open(fileobj=io.BytesIO(raw), mode='r:xz') as tf:
        names = [m.name for m in tf.getmembers()]
        files = {m.name: tf.extractfile(m).read() for m in tf.getmembers()}
    for n in names:
        assert open(os.path.join(BUNDLE, n), 'rb').read() == files[n], 'bundle dir != its tar: ' + n
    man = json.load(open(os.path.join(BUNDLE, 'MANIFEST.json')))
    assert man['digests']['sha256_xz'] == hashlib.sha256(raw).hexdigest(), 'the tar is not the manifest\'s'
    assert man['bundle'] == BID, man['bundle']
    old = json.load(open(SRC_SPEC))
    queue = old['runtime']['env']['INKLING2_PATCHES'].split()
    assert queue and all(p in names for p in queue), 'a patch of the c8 queue is not in the bundle'
    print('(1) bundle %s: %d files, dir == tar (sha256 %s), the manifest agrees; the c8 queue of %d patches is inside it' % (
        BID, len(names), hashlib.sha256(raw).hexdigest()[:16], len(queue)))

    # (2) the harness is the artifact the manifest names - c9 changes no code and no harness
    hsha = hashlib.sha256(files['run_ab_sync.sh']).hexdigest()
    assert hsha == man['harness_sha256'], ('harness', hsha[:16], man['harness_sha256'][:16])
    print('(2) the bundle carries the manifest\'s harness (%s) - c9 changes no code and no harness' % hsha[:16])

    # (3) Part A of this round and its ADDENDUM
    fleet = open(os.path.join(ROOT, 'record/FLEET.md')).read()
    head = '## Round 34, climb round c9 - the dispatch-mechanics class'
    head_add = '## Round 34, climb round c9 - ADDENDUM: '
    head_add2 = '## Round 34, climb round c9 - ADDENDUM 2'
    assert fleet.count(head) == 1 and fleet.count(head_add) == 1 and fleet.count(head_add2) == 1, 'Part A of c9 (or an ADDENDUM) is not in the record once'
    marker = '# Part A: recovered text'
    for h in (head, head_add, head_add2):
        assert fleet.index(marker) < fleet.index(h) < fleet.index('## Round 36 -'), 'the c9 entries must sit in Part A above Round 36'
    entry = fleet.split(head, 1)[1].split('## Round 36 -')[0] + fleet.split(head_add, 1)[1].split('## Round 36 -')[0]
    assert PART_A in entry and PART_A_ADD in entry and 'observability rule' in entry and 'use concurrency' in entry, 'the registered text'
    assert PART_A_ADD2 in fleet.split(head_add2, 1)[1].split('## Round 36 -')[0] and 'c9b' in fleet.split(head_add2, 1)[1], 'the ADDENDUM 2 text'
    print('(3) Part A of c9 is in the record above Round 36 (registered %s, ADDENDUM %s, ADDENDUM 2 %s: the hypothesis, the 16 arms, '
          'P1/P2, the observability rule, the correction)' % (PART_A, PART_A_ADD, PART_A_ADD2))

    # (4) the checkout
    P.inputs(REV)
    h = subprocess.run(['git', '-C', P.SYNC, 'rev-parse', 'HEAD'], check=True, capture_output=True, text=True).stdout.strip()
    subprocess.run(['git', '-C', P.SYNC, 'merge-base', '--is-ancestor', REV, h], check=True)
    assert subprocess.run(['git', '-C', P.SYNC, 'status', '--porcelain'], capture_output=True, text=True).stdout.strip() == '', \
        'sync-main is not clean'
    print('(4) REV %s is an ancestor of sync-main\'s head %s and sync-main is clean' % (REV[:8], h[:8]))

    # (5) the spec: the c8 spec with seven leaves changed, one command line
    new = json.loads(json.dumps(old))
    nl = old['runtime']['command'].split('\n')
    idx = [i for i, l in enumerate(nl) if PROOF_OLD in l]
    assert len(idx) == 1, ('the c8 command does not carry the one proof-dump line', idx)
    assert nl[idx[0]].count('KNOBPROOF') == 1 and nl[idx[0]].count(HEAD_OLD) == 1 and 'C8PROOF' in nl[idx[0]]
    nl[idx[0]] = nl[idx[0]].replace(PROOF_OLD, PROOF_NEW).replace(HEAD_OLD, HEAD_NEW)
    assert 'C8PROOF' not in nl[idx[0]] and nl[idx[0]].count('n_cb = ') == 1
    new['runtime']['command'] = '\n'.join(nl)
    env = new['runtime']['env']
    assert ROUND in S.EXPECT, 'no EXPECT row for round %s in tools/submit_m3uns.py' % ROUND
    row = S.EXPECT[ROUND]
    assert {k: env[k] for k in row if k not in ('INKLING2_NEW_ENV', 'INKLING2_DEPTH_SWEEP', 'INKLING2_SWEEP_EXTRA')} == {
        k: v for k, v in row.items() if k not in ('INKLING2_NEW_ENV', 'INKLING2_DEPTH_SWEEP', 'INKLING2_SWEEP_EXTRA')}, 'the c8 protocol'
    env.update(row)
    env['INKLING2_CANDIDATE'] = CAND
    # the inline command EXPORTS the environment before it starts the harness (the defect of the first c9 spec): every export line
    # is rewritten from runtime.env, and then every one of them is asserted equal to it
    exported = {}
    for i, l in enumerate(nl):
        if l.startswith('export INKLING2_') and l.endswith('"'):
            k, v = l[len('export '):-1].split('="', 1)
            assert k not in exported, ('exported twice', k)
            exported[k] = (i, v)
    assert sorted(exported) == sorted(k for k in env if k.startswith('INKLING2_')), 'the command and runtime.env must export the same keys'
    for k, (i, v) in exported.items():
        nl[i] = 'export %s="%s"' % (k, env[k])
    new['runtime']['command'] = '\n'.join(nl)
    for l in new['runtime']['command'].split('\n'):
        if l.startswith('export INKLING2_'):
            k, v = l[len('export '):-1].split('="', 1)
            assert v == env[k], ('an export line differs from runtime.env', k)
    print('(5a) every export line of the command equals runtime.env (%d keys; rewritten: %s)' % (len(exported), ', '.join(EXPORTED)))
    arms = row['INKLING2_SWEEP_EXTRA'].split(';')
    assert len(arms) == 16 and arms[0] == 'base:GGML_METAL_C6_DISPATCH=1'
    for a in arms:
        label, pairs = a.split(':', 1)
        assert label and '=' not in label and pairs.split()[0] == 'GGML_METAL_C6_DISPATCH=1' and len(pairs.split()) <= 2, a
    env['INKLING2_CANDIDATE'] = CAND
    new['runtime']['flags']['candidate'] = CAND
    new['name'] = 'skippy-inkling2-%s-%s' % (CAND, BID)
    tmp = '/tmp/m3uns-c9-command.sh'
    open(tmp, 'w').write(new['runtime']['command'])
    r = subprocess.run(['bash', '-n', tmp], capture_output=True, text=True)
    assert r.returncode == 0, ('bash -n', r.stderr[:300])
    assert old['runtime']['command'].count('\n') == new['runtime']['command'].count('\n')
    diff = [(a, b) for a, b in zip(old['runtime']['command'].split('\n'), new['runtime']['command'].split('\n')) if a != b]
    dump_line = next((a for a, _ in diff if PROOF_OLD in a), None)
    assert dump_line is not None and dump_line.replace(PROOF_OLD, PROOF_NEW).replace(HEAD_OLD, HEAD_NEW) == next(b for a, b in diff if a == dump_line)
    others = [(a, b) for a, b in diff if a != dump_line]
    assert len(diff) == 1 + len(EXPORTED) and all(a.startswith('export INKLING2_') for a, _ in others), [a[:40] for a, _ in diff]
    assert sorted(a[len('export '):-1].split('="', 1)[0] for a, _ in others) == sorted(EXPORTED), 'the export lines that changed'
    a, b = flat(old), flat(new)
    changed = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    assert changed == CHANGED_LEAVES, sorted(changed ^ CHANGED_LEAVES)
    assert b['runtime.flags.bundle_digest'] == BID and b['runtime.env.INKLING2_CANDIDATE'] == CAND
    assert b['runtime.workspace.repos.0.rev'] == REV and b['runtime.env.JIANYANG_COMMIT'] == REV
    assert b['runtime.env.INKLING2_ARM_REPS'] == '6' and b['runtime.env.INKLING2_REPS'] == '3' and b['runtime.env.INKLING2_CTX'] == '4096'
    assert b['runtime.env.INKLING2_SWEEP_EXTRA_DEPTH'] == '0' and b['runtime.env.INKLING2_DEPTH_SWEEP'] == '0'
    assert b['runtime.env.INKLING2_SWEEP'] == '0' and b['runtime.env.INKLING2_AB_D0'] == '1' and b['runtime.env.INKLING2_OLD_ENV'] == ''
    assert 'INKLING2_C8_LAYOUT' not in b['runtime.env.INKLING2_NEW_ENV'] and not any('INKLING2_C8_LAYOUT' in x for x in arms), 'the c8 switch must never be set'
    assert b['target.nodes.0'] == NODE and b['target.executor'] == 'lab' and b['target.num_nodes'] == 1
    assert b['budget.max_duration_s'] == 14400
    assert new['runtime']['command'].count('read_bundle.sh') == 1 and new['runtime']['command'].count('run_ab_sync.sh') == 1
    chunks = {k: v for k, v in b.items() if k.startswith('runtime.env.BUNDLE_')}
    assert chunks and all(chunks[k] == a[k] for k in chunks), 'the bundle chunks moved'
    joined = ''.join(v for _, v in sorted((int(k[len('runtime.env.BUNDLE_'):]), v) for k, v in chunks.items()))
    assert hashlib.sha256(joined.encode()).hexdigest()[:12] == BID, 'the chunks are not bundle ' + BID
    print('(5) the spec: the c8 spec with exactly these leaves changed - %s; every bundle chunk and the digest unchanged; the command is '
          'five lines different (the proof dump: the backend init lines, cap 24; four export lines rewritten to the registered values) and '
          '`bash -n` clean; 16 arms on the kept state' % sorted(CHANGED_LEAVES))

    # (6) the EXPECT row, registered before the submit
    assert {k: new['runtime']['env'][k] for k in row} == row, 'the spec does not carry the registered environment'
    assert S.EXPECT['9b'] == S.EXPECT[9], 'the EXPECT rows 9 and 9b must be identical'
    print('(6) EXPECT row %s is registered in tools/submit_m3uns.py and equals this spec\'s environment (%d keys)' % (ROUND, len(row)))
    print('    %s -> job log job-logs/<job id>.log; read with tools/m3uns_c9.py %s' % (new['name'], ROUND))
    if not write:
        print('dry run OK - nothing written; re-run with --write')
        return 0
    fd = os.open(OUT_SPEC, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w') as f:
        json.dump(new, f, indent=1, sort_keys=True)
    m = {'round': 'r34-c9b', 'bundle': BID, 'part_a_addendum2': PART_A_ADD2, 'export_lines_rewritten': list(EXPORTED), 'derived_from': os.path.basename(SRC_SPEC), 'part_a': PART_A, 'part_a_addendum': PART_A_ADD,
         'harness_sha256': hsha, 'arms': row['INKLING2_SWEEP_EXTRA'], 'changed_leaves': sorted(CHANGED_LEAVES),
         'command_line_changed': PROOF_NEW + ' / ' + HEAD_NEW, 'bash_n': 'ok', 'patch_change': 'none (the c8 bundle reused byte for byte; the c8 switch never set)',
         'harness_change': 'none', 'rev': REV, 'spec_sha256': hashlib.sha256(open(OUT_SPEC, 'rb').read()).hexdigest()}
    mp = os.path.join(ROOT, 'recovery-src', '%s-manifest.json' % CAND)
    fdm = os.open(mp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fdm, 'w') as f:
        f.write(json.dumps(m, indent=1, sort_keys=True) + '\n')
    print('wrote %s (mode 600) and %s' % (OUT_SPEC, os.path.basename(mp)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
