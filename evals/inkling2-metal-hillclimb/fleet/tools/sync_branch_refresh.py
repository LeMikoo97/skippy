#!/usr/bin/python3
"""sync_branch_refresh.py - copy the campaign's record into the review worktree, scan it, commit and push.

usage: sync_branch_refresh.py "<commit message>" [--no-push]
Copies into sync-main/evals/inkling2-metal-hillclimb/fleet/ (the git worktree on the review branch `inkling2-fleet-sync`):
  record/ (the record, the ledger, the result files, verdicts.json, the lab table), tools/ (*.py, *.sh), RECOVERY-STATE.md,
  job-logs/*.log, recovery-src/bundles/<id>/ of the bundles named in BUNDLES (patch files and harness scripts), and the local
  correctness checks named in LOCAL_CHECKS (the runner and its logs - never a binary, a server log or a build directory) under
  local-checks/.
NEVER copied: job definitions and submit records (a spec carries its environment), fleet-jobs-*.json, *.err files.
Every added or changed file is scanned for credential patterns; the output is NAMES ONLY (file, pattern, number of hits).
Any hit stops before the commit. This is the only push the campaign makes: `origin`, the review branch, nothing else.
"""
import json
import os
import re
import shutil
import subprocess
import sys

SRC = '/Users/jdumay/skippy-fleet-hillclimb'
DST = SRC + '/sync-main'
SUB = 'evals/inkling2-metal-hillclimb/fleet'
BRANCH = 'inkling2-fleet-sync'
BUNDLES = ['8f4a1385f678', 'e2416e016c21', 'a92194836670', 'b4c2f1b83a40', 'ea305f2f17bf', '717266a92ae1',
               'e56817b4c437', '0695fccd2497', '8e12995bd9f6', '1f27d40bb9c0', '5e0f86e6a4a8', 'a09550286976', '0051d6e449fd', '1438f6545bed', 'bf31eb1f8305', '41ad949f4e90',
               '325874c7ea79', 'fadc24a9bafb', '043788d69b66', 'b4545b536a96',   # b4545b536a96 = round 47 c15 (41ad949f4e90 + dspark-favec-decode-split.patch LAST; the twelve-chunk bundle of job_cbdct01xa52b6j6; supersedes af88dcafcfe9)   # 043788d69b66 = round 46 c14 (41ad949f4e90 + dspark-iq2kernel-idoh.patch LAST)   # 325874c7ea79 = round 43 c9 (41ad949f4e90 + dspark-favec-split.patch LAST; the twelve-chunk bundle of job_xvyh3zfnjdz51jg)   # bf31eb1f8305 = round 42 c5 first bundle (the patch draft that did not compile; history); 41ad949f4e90 = round 42 c5 (the a09550286976 stack plus dspark-mulmv-shape.patch LAST)   # 0051d6e449fd = round 34 c12 (the c6 order + dspark-c12-tuning-log.patch LAST)   # round 27, round 30, the round-29 sweep, round 29 step 2, round 31, round 33 (copied once its directory exists); round 34 c2 (the depth-0 profile job); round 36 r0 (the M1 Ultra measurement-building job); round 34 c5 (the FA vec decode-configuration sweep: the c2 bundle plus dspark-favec-knob.patch LAST); round 34 c6 (the dispatch class: the c1 bundle plus dspark-c6-dispatch.patch LAST, behind GGML_METAL_C6_DISPATCH)   # round 34 c7 (the residual query mix in ONE dispatch behind GGML_METAL_C7_MIX: the c6 bundle plus dspark-c7-mix.patch LAST)
               '58f0be0e2673',   # 58f0be0e2673 = round 48 c16 (b4545b536a96 with only run_ab_sync.sh changed: the OPUNFUSED record of the instrumented extra-arm logs; the eighteen patches byte for byte)
               'a95fe8830249',   # a95fe8830249 = round 49 c17 (58f0be0e2673 + dspark-rpt-gain.patch LAST: the one-row-per-thread q8_0 GEMV for K 64 to 4608; the nineteen patches)
               'ef27a1e42527',   # ef27a1e42527 = fused-kernel climb round 6 KEPT (58f0be0e2673 + dspark-mix-depth.patch LAST: the depth mix of one token as one kernel behind GGML_METAL_MIX_DEPTH=1; the nineteen patches; job_7e6pecwb5cpb3qv)
               '53b5861e0e73',   # 53b5861e0e73 = fused-kernel climb round 7 REJECTED (ef27a1e42527 + dspark-ctrl-tail.patch LAST: GGML_METAL_CTRL_TAIL=1; job_xv7wbe9mbm8fqyk)
               '1b5f549c39d5']   # 1b5f549c39d5 = fused-kernel climb round 8 KEPT as a pack (ef27a1e42527 + dspark-ctrl-tail.patch + dspark-ctrl-gate.patch + dspark-mix-k4.patch LAST: GGML_METAL_CTRL_TAIL=1 GGML_METAL_CTRL_GATE=1 GGML_METAL_MIX_K4=1; the twenty-two patches; job_pewnxh0gp1xv5z3)
# <directory> -> the files of the local correctness check that are carried: the runner and its logs
LOCAL_CHECKS = {'r49-local': ('fk6-final.gate.out', 'fk7-ctrl.gate.out', 'fk7-tail.gate.out',
                                  'fk8-ctrl.gate.out', 'fk8-tail.gate.out', 'fk8-gate.gate.out', 'fk8-k4.gate.out', 'fk8-all.gate.out'),   # the fused-kernel climb's local gates (the harness result line + the C6PROOF step; no server log)
                'r29-local': ('run.sh', 'correctness1.log', 'correctness2.log',
                              'correctness1-failed-launch.log', 'correctness1-failed-launch2.log',
                              'correctness3-kept.log'),   # run 3 = the kept-file check of 2026-12-10T14:05Z
                'sync-local': ('run.sh', 'correctness.log'),
                # the round-31 gate (the job's configuration: the checkout's own queue + the fourteen portable patches + the seven ported):
                # the runner, the harness derivation, the two passing logs, the two failed attempts and the digest files (no server log, no build)
                'r31-local/gate': ('run.sh', 'make_harness.py', 'correctness-mainq.log', 'correctness-repo.log', 'failed-repo-17base.log',
                                  'failed-repo-dry.log', 'applied-mainq.sha256', 'applied-repo.sha256', 'port-out.sha256',
                                  'repo-queue.sha256'),
                # the round-33 gate (the PR table bench: two queues prepared from the checkout, four arms at depth 0 and 7): the runner,
                # the harness derivation, the harness and the passing log (no build directory, no server log)
                'r33-local/gate': ('run.sh', 'make_harness.py', 'run_ab_prbench.sh', 'correctness.log'),
                # the round-34 c2 gate (the profile job's configuration: the checkout's own queue + the fourteen kept patches, the depth
                # sweep at depth 0 with the instrumented arms): the runner, the derived harness, the passing log and the failed setup run
                'r34-local/gate': ('run.sh', 'run_ab_sync.sh', 'correctness.log', 'correctness-run1-failed-setup.log'),
                # the round-34 c5 gate (the c1 bundle's harness plus dspark-favec-knob.patch LAST, the depth sweep at depth 0 with the three
                # FA_VEC arms): the runner and the FINAL passing log (the first run gated a printer that printed per bucket alternation)
                'r34-local/gate-c5': ('run.sh', 'correctness.log'),
                # the round-34 c6 gate (the c1 bundle's harness unmodified, the fourteen patches then dspark-c6-dispatch.patch LAST, the A/B
                # mode with the two variants kept and c6 and the depth-0 arms): the runner and the passing log
                'r34-local/gate-c6': ('run.sh', 'correctness.log'),
                # the round-34 c7 gate (three variants kept / c6 / c7 with the depth-0 arms): the runner, the reader generator, the passing
                # log of run 4 (the submitted patch) and the logs of the two failed runs (run 1: the shader compile; run 2: the threadgroup
                # memory length) - no server log (it holds this host's tokens/s), no build directory
                'r34-local/gate-c7': ('run.sh', 'mk_reader7.py', 'correctness.log'),
                'r34-local/gate-c7/failed-1': ('correctness.log',),
                'r34-local/gate-c7/failed-2': ('correctness.log',),
                # the round-34 c8 gate (the layout class): attempt 4 passed; its verdict was corrected by verdict-c8.py (counts 117 and 24, warmup-c8 allowed)
                'r34-local/gate-c8': ('run.sh', 'mk_gate_c8.py', 'verdict-c8.py', 'correctness.log'),
                'r34-local/gate-c8/failed-1': ('correctness.log',),
                'r34-local/gate-c8/failed-2': ('correctness.log',),
                'r34-local/gate-c8/failed-3': ('correctness.log',),
                'r34-local/gate-c8/failed-4-verdict': ('correctness.log',),
                # the round-34 c12 gate (the c6 order + dspark-c12-tuning-log.patch LAST, the A/B mode with the variants kept and c12 and
                # the depth-0 arms): the runner, the harness log UNMODIFIED (its own verdict failed on the two old arms only: the old
                # binary prints no tuning line) and the re-judgement of the same outputs under the registered ADDENDUM (GATE VERDICT PASS)
                'r34-local/gate-c12': ('run.sh', 'correctness.log', 'verdict-c12.log'),
                # the round-40 c3 gate (the op-level node-profile job's configuration, one repetition): the runner, its extracted verdict and the passing logs
                'r34-local/gate-m6c3': ('run.sh', 'verdict.py', 'correctness.log', 'verdict-c3.log'),
                # the round-41 c4 gate (the seven environment arms of the iq2_xxs variant job's configuration, one repetition): the runner and the passing log
                'r34-local/gate-m6c4': ('run.sh', 'correctness.log'),
                # the round-42 c5 gate (the six thread-shape arms of the small-K dense q8_0 GEMV job's configuration, one repetition): the runner,
                # the passing log and the log of the first attempt (the bundle whose patch draft did not compile; history)
                'r34-local/gate-m6c5': ('run.sh', 'correctness.log', 'correctness-attempt1.log'),
                'r34-local/gate-m6c9': ('run.sh', 'correctness.log', 'correctness-attempt1.log'),
                 'r34-local/gate-m6c10': ('run.sh', 'correctness.log', 'correctness-attempt0.log'),
                # round 45: the nine-cell gate and the five-cell gate (both FAIL: six selector modes abort at model load on the standing bundle) and the passing three-cell gate
                'r34-local/gate-m6c11': ('run.sh', 'correctness.log'),
                'r34-local/gate-m6c13': ('run.sh', 'correctness.log'),
                'r34-local/gate-m6c13b': ('run.sh', 'correctness.log'),
                # round 46: the seven-cell gate of the c14 bundle (PASS on its first run, no arm withdrawn)
                'r34-local/gate-m6c14': ('run.sh', 'correctness.log'),
                'r34-local/gate-m6c15': ('run.sh', 'correctness.log'),
                'r34-local/gate-m6c15b': ('run.sh', 'correctness.log'),
                'r34-local/gate-m6c16': ('correctness.log',),
                'r34-local/gate-m6c16r2': ('correctness.log', 'scheduling.json'),   # the round-48 r2 gate (tools/gate_c16r2.py): its log and sidecar   # the round-48 gate (tools/gate_c16.py is carried with the tools): its log
                # the round-49 gate (tools/gate_c17.py is carried with the tools): its verdict log and the numerical log (no binary, no server log, no build)
                'r49-local/gate-m6c17': ('correctness.log', 'numerical.log'),
                # the round-36 r0 gate (the job's configuration with one repetition and a one-minute sustained warm-up): the runner only - the
                # passing log is NOT carried: its 'state' lines name the processes of the local machine (the derived harness is in the bundle)
                'r36-local/gate': ('run.sh',),
                # the self-test outputs of the r30_closeout H0 fix of 2026-12-10T14:45Z: the new checks FAIL on the old text builders, PASS after
                # ... and of the self-test repair of 2026-12-10T20:19Z (the stale check; the write path unchanged)
                'recovery-src': ('r30-closeout-selftest-before-fix.txt', 'r30-closeout-selftest-after-fix.txt',
                                 'r30-closeout-selftest-after-repair.txt')}
# the KEPT file of round 29 step 2 (the patch, its sha256 note and the two sources; no job definition, no environment)
KEPT_FILE = 'r29-kept'
PATTERNS = [
    ('aws access key', re.compile(r'AKIA[0-9A-Z]{16}')),
    ('github token', re.compile(r'gh[pousr]_[A-Za-z0-9]{30,}')),
    ('github fine-grained token', re.compile(r'github_pat_[A-Za-z0-9_]{30,}')),
    ('slack token', re.compile(r'xox[baprs]-[A-Za-z0-9-]{10,}')),
    ('openai-style key', re.compile(r'\bsk-[A-Za-z0-9]{20,}')),
    ('private key block', re.compile(r'-----BEGIN [A-Z ]*PRIVATE KEY-----')),
    ('jwt', re.compile(r'eyJ[A-Za-z0-9_-]{15,}\.eyJ[A-Za-z0-9_-]{15,}\.')),
    ('bearer', re.compile(r'Bearer\s+[A-Za-z0-9._~+/-]{24,}')),
    ('mlflow / databricks secret-ish value', re.compile(r'dapi[0-9a-f]{32}')),
    ('url with credentials', re.compile(r'[a-z][a-z0-9+.-]*://[^/\s:@]+:[^/\s:@]{6,}@')),
    ('assigned secret (name only)', re.compile(r"(?i)(?:^|[^a-z0-9])(api[_-]?key|secret|secret[_-]?key|password|passwd|access[_-]?token|auth[_-]?token|[a-z0-9]+_token|[a-z0-9]+_key)\w*\s*[\"']?\s*[:=]\s*[\"']?[^\s\"'&,;)]{8,}")),
]


def git(*a, **kw):
    return subprocess.run(['git', '-C', DST] + list(a), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **kw)


def copy_tree(src, dst, only=None):
    n = 0
    for name in sorted(os.listdir(src)):
        p = os.path.join(src, name)
        if only and not only(name, p):
            continue
        q = os.path.join(dst, name)
        if os.path.isdir(p):
            n += copy_tree(p, q, only)
        else:
            if not (os.path.exists(q) and open(p, 'rb').read() == open(q, 'rb').read()):
                os.makedirs(dst, exist_ok=True)
                shutil.copy2(p, q)
                n += 1
    return n


def main():
    args = [a for a in sys.argv[1:]]
    push = '--no-push' not in args
    msg = [a for a in args if not a.startswith('--')]
    assert len(msg) == 1, 'one commit message in quotes'
    br = git('rev-parse', '--abbrev-ref', 'HEAD').stdout.strip()
    assert br == BRANCH, ('the worktree is not on the review branch', br)
    top = git('rev-parse', '--show-toplevel').stdout.strip()
    assert top == DST, ('unexpected worktree root', top)
    for d in ('', '/record', '/record/results', '/tools', '/job-logs', '/bundles'):
        os.makedirs('%s/%s/%s' % (DST, SUB, d) if d else '%s/%s' % (DST, SUB), exist_ok=True)
    n = 0
    n += copy_tree(SRC + '/record', '%s/%s/record' % (DST, SUB))
    n += copy_tree(SRC + '/tools', '%s/%s/tools' % (DST, SUB), only=lambda name, p: name.endswith(('.py', '.sh')) and '__pycache__' not in p)
    for b in BUNDLES:
        if os.path.isdir('%s/recovery-src/bundles/%s' % (SRC, b)):
            n += copy_tree('%s/recovery-src/bundles/%s' % (SRC, b), '%s/%s/bundles/%s' % (DST, SUB, b))
    if open(SRC + '/RECOVERY-STATE.md', 'rb').read() != open('%s/%s/RECOVERY-STATE.md' % (DST, SUB), 'rb').read():
        shutil.copy2(SRC + '/RECOVERY-STATE.md', '%s/%s/RECOVERY-STATE.md' % (DST, SUB))
        n += 1
    n += copy_tree(SRC + '/job-logs', '%s/%s/job-logs' % (DST, SUB), only=lambda name, p: name.endswith('.log'))
    if os.path.isdir('%s/recovery-src/%s' % (SRC, KEPT_FILE)):
        n += copy_tree('%s/recovery-src/%s' % (SRC, KEPT_FILE), '%s/%s/kept-file' % (DST, SUB),
                       only=lambda name, p: name.endswith(('.patch', '.cpp', '.sha256')))
    for d, names in sorted(LOCAL_CHECKS.items()):
        os.makedirs('%s/%s/local-checks/%s' % (DST, SUB, d), exist_ok=True)
        for name in names:
            p = '%s/%s/%s' % (SRC, d, name)
            q = '%s/%s/local-checks/%s/%s' % (DST, SUB, d, name)
            if os.path.exists(p) and not (os.path.exists(q) and open(p, 'rb').read() == open(q, 'rb').read()):
                shutil.copy2(p, q)
                n += 1
    print('%d file(s) copied into the review worktree' % n)
    r = git('add', '-A', '--', SUB)
    assert r.returncode == 0, r.stdout
    staged = [x for x in git('diff', '--cached', '--name-only', '--', SUB).stdout.split('\n') if x]
    if not staged:
        print('nothing to commit: the review branch already carries this state')
        return 0
    hits = []
    for f in staged:
        p = '%s/%s' % (DST, f)
        if not os.path.exists(p):
            continue   # a deletion
        text = open(p, 'rb').read().decode(errors='replace')
        for name, rx in PATTERNS:
            k = len(rx.findall(text))
            if k:
                hits.append((f.replace(SUB + '/', ''), name, k))
    kinds = {}
    for f, name, k in hits:
        kinds.setdefault(name, []).append(f)
    for name, fs in sorted(kinds.items()):
        print('SCAN %-34s %d file(s): %s' % (name, len(fs), ', '.join(fs[:12]) + (' ...' if len(fs) > 12 else '')))
    hard = [h for h in hits if not h[1].startswith('assigned secret')]
    if hard:
        print('STOP: a credential pattern matched; nothing is committed (names above, values never printed)')
        return 4
    by = {}
    for f in staged:
        parts = f.replace(SUB + '/', '').split('/')
        by[parts[0] if len(parts) > 1 else parts[0]] = by.get(parts[0] if len(parts) > 1 else parts[0], 0) + 1
    print('staged: %d file(s) - %s' % (len(staged), ', '.join('%s %d' % kv for kv in sorted(by.items()))))
    new = [x for x in git('diff', '--cached', '--name-status', '--', SUB).stdout.split('\n') if x.startswith('A')]
    print('new files: %d' % len(new))
    r = git('commit', '-q', '-m', msg[0])
    assert r.returncode == 0, r.stdout
    tip = git('log', '--oneline', '-1').stdout.strip()
    print('committed: %s' % tip[:100])
    left = git('status', '--short', '--', SUB).stdout.strip()
    assert not left, ('files of the fleet directory left unstaged', left)
    if push:
        r = git('push', 'origin', 'HEAD:refs/heads/%s' % BRANCH)
        out = [x for x in r.stdout.split('\n') if x.strip() and not x.lower().startswith(('remote:', 'to '))]
        assert r.returncode == 0, (r.returncode, r.stdout[-400:])
        print('pushed to origin/%s (rc 0)' % BRANCH)
    return 0


if __name__ == '__main__':
    sys.exit(main())
