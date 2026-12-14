#!/usr/bin/env python3
"""Round 34 c6 - the ONE climb-branch commit of the kept patch, AFTER the verdict.

The kept patch is committed as it was measured: the file of the bundle the job applied, byte for
byte, under evals/inkling2-metal-hillclimb/climb/m3uns-c6/ on inkling2-m3uns-climb, on top of the
kept set's commit, with a MANIFEST.json and a README.md whose numbers are READ from the result file.

The commit is built with git's plumbing on a temporary index: no worktree, no checkout, no local
branch - the main checkout's working tree and branch list are not touched. A copy of the three
committed files is kept in recovery-src/climb-c6/.

usage: climb_commit_c6.py [--preview] [--commit] [--push]
  --preview  check the facts, print them, write the three files to recovery-src/climb-c6/
  --commit   the same, then create the commit object and verify its tree (prints the id)
  --push     push the created commit to refs/heads/inkling2-m3uns-climb and verify the remote
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
REPO = '/Users/jdumay/code/skippy'
BRANCH = 'inkling2-m3uns-climb'
PARENT_PREFIX = '4f6d1159'          # the kept set's commit (m3uns-c1)
C1_DIR = 'evals/inkling2-metal-hillclimb/climb/m3uns-c1'
DIR = 'evals/inkling2-metal-hillclimb/climb/m3uns-c6'
RESULT = 'record/results/m3uns-c6-m3ultra-1f27d40bb9c0.json'
BUNDLE = 'recovery-src/bundles/1f27d40bb9c0'
STAGE = 'recovery-src/climb-c6'
PATCH = 'dspark-c6-dispatch.patch'
PATCH_SHA = '3a7766a382192f05591adae802778413393042b6a23d4ba0b692ca85c81b5ef2'


def git(*args, env=None, inp=None):
    p = subprocess.run(['git', '-C', REPO] + list(args), capture_output=True, env=env, input=inp)
    if p.returncode != 0:
        raise SystemExit('git %s failed: %s' % (args[0], p.stderr.decode(errors='replace')[-400:]))
    return p.stdout.decode()


def build():
    """The three files, from the result file and the bundle. Numbers are never typed by hand."""
    r = json.load(open(os.path.join(ROOT, RESULT)))
    bm = json.load(open(os.path.join(ROOT, BUNDLE, 'MANIFEST.json')))
    patch = open(os.path.join(ROOT, BUNDLE, PATCH), 'rb').read()
    sha = hashlib.sha256(patch).hexdigest()
    assert sha == PATCH_SHA == bm['candidate_patch_sha256'], sha
    assert r['decision'] == 'KEPT' and r['valid'] is True and r['proof_ok'] is True
    assert r['job'] == 'job_bqqv0nm5gjvdptf' and r['job_name'] == 'skippy-inkling2-m3uns-c6-m3ultra-1f27d40bb9c0'
    assert r['decision_pair'] == 'new-c6-d0 vs new-kept-d0'
    m, g, d7, vo = r['means'], r['gain_d0'], r['gain_d7'], r['gain_d0_vs_old']
    pr = r['proof_reduction'][0]
    kept, c6, old = m['kept_d0'], m['c6_d0'], m['old_d0']
    assert bm['candidate_tree'] == '4c065d3a63d605306eb8be906efa51d99acf1898'
    # round zero: the baseline arm of the kept set's job, read from the kept set's MANIFEST on the branch
    c1m = json.loads(git('show', PARENT_PREFIX + ':' + C1_DIR + '/MANIFEST.json'))
    zero = float(c1m['baseline_arm'].split(' ')[0])
    assert c1m['candidate_tree'].split(' ')[0] == bm['sync_tree'], (c1m['candidate_tree'], bm['sync_tree'])
    assert r['v4']['ok'] is True and r['v1'] and all(ok is True for _, ok in r['v1'])

    manifest = {
        'applied': 'AFTER the fourteen files of m3uns-c1 (the kept set, same branch), LAST, by the job harness '
                   '(INKLING2_PATCHES); not a queue entry and not part of any build. Dormant unless the process '
                   'sets GGML_METAL_C6_DISPATCH to a non-zero value (the measured variant sets it to 1)',
        'base': 'the kept set of commit ' + PARENT_PREFIX + ' on this branch: the tree the PR table calls "this change" '
                'plus ../m3uns-c1; this file is applied after it',
        'baseline_arm': '%.3f tok/s (new-kept-d0: the kept set, the switch unset, same job)' % kept,
        'branch': BRANCH,
        'bytes': {PATCH: len(patch)},
        'candidate_tree': bm['candidate_tree'] + ' (llama.cpp: the kept set\'s tree ' + bm['sync_tree'][:12] + ' + this file)',
        'decision': {
            'bar_pct': r['bar_pct'],
            'pair': r['decision_pair'],
            'paired_gain_pct': g['mean_pct'],
            'pairs_in_favour': '%d of %d' % (g['pairs_in_favour'], g['n']),
            'result': 'KEPT',
            'robust_gain_pct': g['robust_gain_pct'],
            'se_pct': g['se_pct'],
            'se_limit_pct': g['se_limit_pct'],
            'state': 'MEASURED AND KEPT (the rule as written)',
        },
        'measured_by': '%s (%s)' % (r['job'], r['job_name']),
        'name': 'm3uns-c6 dispatch class',
        'order': [PATCH],
        'part_a': 'record/FLEET.md, Part A "Round 34, climb round c6" (registered 2026-12-13T21:18:31Z) and its ADDENDUM '
                  '(2026-12-13T23:18:11Z), both before the spec and before the submit',
        'part_b': 'record/FLEET.md, Part B "Round 34 c6" (written after this commit, on the inkling2-fleet-sync branch)',
        'proof': {
            'job_log_per_decode_step': pr,
            'line': 'one C6PROOF line in each new-c6-d0 run, none in any other run',
        },
        'qualification': 'measured on the M3 Ultra only; the other five measurable devices have NOT been measured with this patch',
        'read_at': r['read_at'],
        'references_pct': {
            'against_the_queue_only_same_job': vo['mean_pct'],
            'kept_set_against_the_queue_only_same_job_drift': r['kept_vs_old_d0']['mean_pct'],
            'against_round_zero': round(100.0 * (c6 / zero - 1.0), 3),
            'depth_7_reported_only': d7['mean_pct'],
        },
        'result_file': RESULT,
        'sha256': {PATCH: sha},
        'started_at': r['started_at'],
        'ended_at': r['ended_at'],
        'standing': '%.3f tok/s at depth 0 (%.3f ms per token); round zero %.3f; the target +50 pct = 55.044 is NOT reached'
                    % (c6, 1000.0 / c6, zero),
        'what': 'one patch that adds three Metal fusions behind one switch - the short convolutions with the plain state '
                'store (CONCAT + VIEW + VIEW + CPY + SSM_CONV), and the inkling2 clip chains (L2_NORM + SCALE and '
                'MUL + L2_NORM + SCALE) - and took the M3 Ultra (macstudio-4f19n3) no-speculation depth-0 decode '
                'rate from %.3f to %.3f tok/s (+%.3f pct, paired, %d of %d pairs)'
                % (kept, c6, g['mean_pct'], g['pairs_in_favour'], g['n']),
    }
    manifest = json.dumps(manifest, indent=1, sort_keys=True) + '\n'

    readme = f"""# The M3 Ultra climb (M3U-NS), round c6 - the dispatch class

One patch to `llama.cpp`, measured in one round against the kept set of `{PARENT_PREFIX}` (the
fourteen files of `../m3uns-c1/`, same branch). It is **not** a queue entry and no build applies
it: a job harness applies it after the queue and after the kept set (`INKLING2_PATCHES`). It is
dormant unless the process sets `GGML_METAL_C6_DISPATCH` to a non-zero value; a process without
the variable dispatches exactly as the build without the patch, which is the job's `kept` variant.

Measured (one job, `{r['job']}`, bundle `1f27d40bb9c0`, node `macstudio-4f19n3`): depth-0 decode,
no speculation, Inkling 2 Mini `Inkling-2-Mini-AD-IQ2_M.gguf`, context 4096, 64 greedy tokens,
six repetitions per arm, interleaved.

| arm | tok/s | ms per token |
|---|---:|---:|
| the queue only (the round-zero reference, same job) | {old:.3f} | {1000.0 / old:.3f} |
| the kept set added (`new-kept-d0`, the baseline arm) | {kept:.3f} | {1000.0 / kept:.3f} |
| the kept set + this patch, switch on (`new-c6-d0`) | **{c6:.3f}** | {1000.0 / c6:.3f} |

Paired by repetition against the kept set: **+{g['mean_pct']:.3f} %** (se {g['se_pct']:.3f} %,
{g['pairs_in_favour']} of {g['n']} pairs above zero). Against the queue-only arm of the same job
that is +{vo['mean_pct']:.3f} %; against the climb's round-zero number ({zero:.3f} tok/s) it is
+{100.0 * (c6 / zero - 1.0):.3f} % - the climb's target (+50 %, 55.044 tok/s) is not reached. With
speculation at depth 7 the same job read {m['kept_d7']:.3f} -> {m['c6_d7']:.3f} tok/s
(+{d7['mean_pct']:.3f} %), reported and never decided on: the climb is read on the
no-speculation column.

Result file `record/results/m3uns-c6-m3ultra-1f27d40bb9c0.json`; the rule, the hypothesis and the
decision are Part A / Part B "Round 34 c6" of `record/FLEET.md` on the `inkling2-fleet-sync` branch.

## What is in here

`{PATCH}` (`MANIFEST.json` holds its sha256, the resulting source tree
`{bm['candidate_tree'][:12]}` and the decision). The patch adds three Metal fusions behind the one
switch, for chains the kept tree dispatched node by node:

- `CONV_STORE_PLAIN`: the short convolution with the plain state store of the single-token path
  (`CONCAT + VIEW + VIEW + CPY + SSM_CONV`);
- `L2_SCALE`: the clip of `k` (`L2_NORM + SCALE`);
- `MUL_L2_SCALE`: the clip of `q` and `r` with the per-head weight (`MUL + L2_NORM + SCALE`).

It touches ten files of `ggml/src/ggml-metal` (`ggml-metal-context.m`, `-device.cpp/.h`,
`-fusion.cpp/.h`, `-impl.h`, `-ops.cpp/.h`, `kernels/norm.metal`, `kernels/ssm.metal`). The job's
proof line counted, per decode step, {pr['step_dispatches']} kernel dispatches with
{pr['step_c6_groups']} fused groups eliding {pr['step_c6_elided']} of {pr['step_nodes']} nodes
({pr['step_chunks']} command buffers); on the gate host the same count went from 4197 to 3577
dispatches per decode compute before the job (counts on an M5 Max - never tokens/s).

## Scope and open questions

- Measured on the M3 Ultra only, with the switch on. The other five measurable devices have
  **not** been measured with this patch, and the M1 Ultra is not measurable under the climb's rule
  at all; nothing here is claimed for them.
- The gain is inside the bound the round registered (+7 to +17 pct, inferred before the job from
  620 fewer dispatches per compute) but at its low end: the {pr['step_c6_elided']} elided nodes are
  {100.0 * pr['step_c6_elided'] / pr['step_nodes']:.1f} pct of the graph, and the dispatch count is
  not the whole of the time the round aimed at (inferred, not measured).
- Like the kept set this is a bare diff; whether it becomes a queue entry is a review decision,
  deliberately left out.
- Nothing here is merged into the PR's branch.
"""
    return {DIR + '/' + PATCH: patch, DIR + '/MANIFEST.json': manifest.encode(), DIR + '/README.md': readme.encode()}


def stage(files):
    os.makedirs(os.path.join(ROOT, STAGE), mode=0o700, exist_ok=True)
    for path, data in files.items():
        out = os.path.join(ROOT, STAGE, os.path.basename(path))
        if os.path.exists(out):
            assert open(out, 'rb').read() == data, 'staged file differs: ' + out
        else:
            open(out, 'xb').close()
            open(out, 'wb').write(data)
            os.chmod(out, 0o644)


def create(files):
    git('fetch', 'origin', BRANCH)
    parent = git('rev-parse', 'FETCH_HEAD').strip()
    assert parent.startswith(PARENT_PREFIX), parent
    assert git('ls-tree', '--name-only', parent, C1_DIR).strip(), 'the kept set is not on the parent'
    assert not git('ls-tree', '--name-only', parent, DIR).strip(), 'm3uns-c6 is already committed'
    fd, idx = tempfile.mkstemp(prefix='c6-index-')
    os.close(fd)
    os.unlink(idx)
    env = dict(os.environ, GIT_INDEX_FILE=idx)
    try:
        git('read-tree', parent, env=env)
        blobs = {}
        for path, data in files.items():
            blob = git('hash-object', '-w', '--stdin', inp=data).strip()
            git('update-index', '--add', '--cacheinfo', '100644,%s,%s' % (blob, path), env=env)
            blobs[path] = (blob, hashlib.sha256(data).hexdigest())
        tree = git('write-tree', env=env).strip()
        changed = sorted(git('diff-tree', '-r', '--name-status', parent, tree).splitlines())
        assert changed == sorted('A\t' + p for p in files), changed
        msg = message(files)
        with tempfile.NamedTemporaryFile('w', prefix='c6-msg-', delete=False, suffix='.txt') as f:
            f.write(msg)
            msgfile = f.name
        try:
            commit = git('commit-tree', tree, '-p', parent, '-F', msgfile).strip()
        finally:
            os.unlink(msgfile)
    finally:
        if os.path.exists(idx):
            os.unlink(idx)
    listed = {}
    for line in git('ls-tree', '-r', commit, DIR).splitlines():
        meta, path = line.split('\t')
        listed[path] = meta.split()[2]
    assert listed == {p: b for p, (b, _) in blobs.items()}, listed
    for path, (blob, sha) in blobs.items():
        assert hashlib.sha256(subprocess.run(['git', '-C', REPO, 'cat-file', 'blob', blob], capture_output=True).stdout).hexdigest() == sha
    assert git('rev-parse', commit + '^').strip() == parent
    assert git('rev-list', '--count', parent + '..' + commit).strip() == '1'
    return parent, commit, msg


def message(files):
    r = json.load(open(os.path.join(ROOT, RESULT)))
    m, g, d7, vo = r['means'], r['gain_d0'], r['gain_d7'], r['gain_d0_vs_old']
    c1m = json.loads(git('show', PARENT_PREFIX + ':' + C1_DIR + '/MANIFEST.json'))
    zero = float(c1m['baseline_arm'].split(' ')[0])
    kept, c6, old = m['kept_d0'], m['c6_d0'], m['old_d0']
    pr = r['proof_reduction'][0]
    return f"""perf(llama) metal: the M3 Ultra climb's round c6 - the dispatch class, +{g['mean_pct']:.3f} pct at depth 0

Measured, not estimated: one job ({r['job']}, bundle 1f27d40bb9c0, node
macstudio-4f19n3) took the no-speculation depth-0 decode rate of Inkling 2 Mini on Apple Metal
from {kept:.3f} to {c6:.3f} tok/s when one patch is applied after the kept set of {PARENT_PREFIX} and the
process sets GGML_METAL_C6_DISPATCH=1: paired by repetition +{g['mean_pct']:.3f} pct, se {g['se_pct']:.3f} pct,
{g['pairs_in_favour']} of {g['n']} pairs, {1000.0 / kept:.3f} -> {1000.0 / c6:.3f} ms per token. Against the
tree the repository's queue produces ({old:.3f} tok/s in the same job) that is +{vo['mean_pct']:.3f} pct; the
climb's round-zero number was {zero:.3f} tok/s and its standing number is now {c6:.3f} tok/s, short of
the +50 pct target. The same job read +{d7['mean_pct']:.3f} pct at depth 7 with speculation; that number
is reported and never decided on.

The patch adds three Metal fusions behind one switch read once per process - the short
convolution with the plain state store (CONCAT + VIEW + VIEW + CPY + SSM_CONV), and the
inkling2 clip chains L2_NORM + SCALE and MUL + L2_NORM + SCALE. The job's proof line counted,
per decode step, {pr['step_dispatches']} dispatches with {pr['step_c6_groups']} fused groups eliding
{pr['step_c6_elided']} of {pr['step_nodes']} nodes. Without the variable the binary dispatches exactly as
the build without the patch.

The file in evals/inkling2-metal-hillclimb/climb/m3uns-c6/ is the patch exactly as the job
applied it, after the fourteen files of m3uns-c1 (MANIFEST.json holds its sha256, the resulting
source tree 4c065d3a63d605306eb8be906efa51d99acf1898 and the decision). Like the kept set it is
kept out of llama_cpp/patches/: a bare diff, not a queue entry. No build applies it; the job
harness does, after the queue.

Scope: the M3 Ultra only. The other five measurable devices have not been measured with this
patch and nothing is claimed for them.

Rule, hypothesis and decision: Part A and Part B "Round 34 c6" of record/FLEET.md on the
inkling2-fleet-sync branch; result file
record/results/m3uns-c6-m3ultra-1f27d40bb9c0.json.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preview', action='store_true')
    ap.add_argument('--commit', action='store_true')
    ap.add_argument('--push', action='store_true')
    a = ap.parse_args()
    files = build()
    for path, data in sorted(files.items()):
        print('%-62s %6d bytes sha256 %s' % (path, len(data), hashlib.sha256(data).hexdigest()[:16]))
    hp = subprocess.run(['git', '-C', REPO, 'config', '--get', 'core.hooksPath'], capture_output=True).stdout.decode().strip()
    hd = hp if hp else subprocess.run(
        ['git', '-C', REPO, 'rev-parse', '--git-path', 'hooks'], capture_output=True).stdout.decode().strip()
    active = sorted(f for f in os.listdir(hd) if not f.endswith('.sample')) if os.path.isdir(hd) else []
    print('active git hooks:', active or 'none')
    if not (a.preview or a.commit or a.push):
        return 0
    stage(files)
    print('staged in', STAGE)
    if not (a.commit or a.push):
        return 0
    parent, commit, msg = create(files)
    print(msg.splitlines()[0])
    print('parent', parent[:8], '-> commit', commit)
    state = os.path.join(ROOT, STAGE, 'COMMIT.txt')
    if not os.path.exists(state):
        open(state, 'x').write(commit + ' ' + PARENT_PREFIX + '\n')
    if a.push:
        git('push', 'origin', commit + ':refs/heads/' + BRANCH)
        remote = git('ls-remote', 'origin', 'refs/heads/' + BRANCH).split()[0]
        assert remote == commit, remote
        print('pushed: origin/%s = %s' % (BRANCH, remote))
    return 0


if __name__ == '__main__':
    sys.exit(main())
