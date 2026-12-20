#!/usr/bin/python3
"""branch_checks.py - the build-free local checks of the review branch `inkling2-fleet-sync` (the PR's validation list).

usage: branch_checks.py [<base>=origin/main]
Runs against the review worktree (sync-main/) and reads every file from HEAD (`git show`), never the working tree:
  1. queue: the core patches are numbered 0001..N without a gap or a duplicate; model_support/series and generated/series are
     contiguous and each exactly covers its directory (the rules scripts/prepare-llama.sh enforces);
  2. `bash -n` on every *.sh the branch adds or changes against the base;
  3. python3 (ast.parse) on every *.py the branch adds or changes against the base;
  4. every *.json and *.jsonl added or changed parses (a .jsonl holds one object per non-empty line);
  5. scope: the branch differs from the base only under evals/inkling2-metal-hillclimb/, llama_cpp/patches/, and the two lab
     scripts job/read_bundle.sh and scripts/bootstrap_tools.sh, plus the native recipe of the queue and the fifteen serving
     files of PR #570's serving commits (PR570_SERVING); nothing under .github/, skippy-api-rs/, skippy_api/.
Reads only. Prints one line per check; exit 0 when every check passes, 1 otherwise.
"""
import ast
import json
import re
import subprocess
import sys

DST = '/Users/jdumay/skippy-fleet-hillclimb/sync-main'
ALLOWED = ('evals/inkling2-metal-hillclimb/', 'llama_cpp/patches/', 'evals/inkling2-metal-hillclimb/job/read_bundle.sh',
           'scripts/bootstrap_tools.sh', 'crates/skippy-api/src/native-recipe.json')   # the recipe digest of the queue (1619c004)
# PR #570's six serving commits (DFlash drafter), cherry-picked at aba4cac5: every file they touch, by name
PR570_SERVING = (
    'crates/llama-spec-bench/src/dflash.rs', 'crates/llama-spec-bench/src/main.rs',
    'crates/skippy-runtime/src/config.rs', 'crates/skippy-runtime/src/dflash.rs', 'crates/skippy-runtime/src/dflash/readout.rs',
    'crates/skippy-runtime/src/logging.rs', 'crates/skippy-runtime/src/logging/tests/aggregator.rs',
    'crates/skippy-serving/src/frontend/local_generation.rs', 'crates/skippy-serving/src/frontend/local_generation/dflash_block_size.rs',
    'crates/skippy-serving/src/frontend/local_generation/dflash_decode.rs', 'crates/skippy-serving/src/frontend/local_generation/dflash_verify_rows.rs',
    'crates/skippy-serving/src/frontend/speculative.rs', 'crates/skippy-serving/src/runtime_state/frame_operations.rs',
    'docs/SERVING_SETTINGS.md',
)


def git(*a, inp=None):
    return subprocess.run(['git', '-C', DST] + list(a), stdout=subprocess.PIPE, stderr=subprocess.PIPE, input=inp)


def out(*a):
    r = git(*a)
    assert r.returncode == 0, (a, r.stderr.decode(errors='replace')[-300:])
    return r.stdout


def changed(base):
    files = []
    for line in out('diff', '--name-status', '%s...HEAD' % base).decode().splitlines():
        st, _, path = line.partition('\t')
        if st != 'D':
            files.append(path)
    return files


def listing(prefix):
    return [prefix + '/' + n.decode() for n in out('ls-tree', '--name-only', 'HEAD:' + prefix).split(b'\n') if n]


def numbered(paths, rx):
    nums = []
    for p in paths:
        m = re.match(rx, p.rsplit('/', 1)[-1])
        if not m:
            return 'invalid patch file name %s' % p.rsplit('/', 1)[-1]
        nums.append(int(m.group(1)))
    if nums != list(range(1, len(nums) + 1)):
        return 'not contiguous: %s' % [('%04d' % n) for n in nums]
    return None


def series(dirpath, rx):
    sp = dirpath + '/series'
    listed = [l.strip() for l in out('show', 'HEAD:' + sp).decode().splitlines() if l.strip()]
    present = sorted(p.rsplit('/', 1)[-1] for p in listing(dirpath) if p.endswith('.patch'))
    if sorted(listed) != present:
        return 'the series does not exactly cover its directory (%d listed, %d present)' % (len(listed), len(present))
    err = numbered([dirpath + '/' + n for n in listed], rx)
    if err:
        return err
    if any(not (dirpath + '/' + n) in listing(dirpath) for n in listed):
        return 'a patch listed by the series is missing'
    return None


def main():
    base = sys.argv[1] if len(sys.argv) > 1 else 'origin/main'
    head = out('rev-parse', '--short', 'HEAD').decode().strip()
    files = changed(base)
    print('review branch HEAD %s against %s (%s): %d file(s) added or changed' % (
        head, base, out('rev-parse', '--short', base).decode().strip(), len(files)))
    ok = True
    core = [p for p in listing('llama_cpp/patches') if p.endswith('.patch')]
    err = numbered(core, r'^([0-9]{4})-.+\.patch$') or series('llama_cpp/patches/model_support', r'^([0-9]{4})-[a-z0-9][a-z0-9.-]*\.patch$') \
        or series('llama_cpp/patches/generated', r'^([0-9]{4})-family-[a-z0-9.-]+\.patch$')
    n_ms = sum(p.endswith('.patch') for p in listing('llama_cpp/patches/model_support'))
    n_gen = sum(p.endswith('.patch') for p in listing('llama_cpp/patches/generated'))
    print('1 queue numbering       %s - core %d (0001-%04d), model_support %d, generated %d%s' % (
        'PASS' if not err else 'FAIL', len(core), len(core), n_ms, n_gen, '' if not err else ': ' + err))
    ok &= not err
    sh = [f for f in files if f.endswith('.sh')]
    bad = [f for f in sh if subprocess.run(['bash', '-n'], input=out('show', 'HEAD:' + f)).returncode != 0]
    print('2 bash -n               %s - %d shell file(s)%s' % ('PASS' if not bad else 'FAIL', len(sh), '' if not bad else ': ' + ', '.join(bad[:5])))
    ok &= not bad
    py = [f for f in files if f.endswith('.py')]
    bad = []
    for f in py:
        try:
            ast.parse(out('show', 'HEAD:' + f).decode('utf-8'))
        except (SyntaxError, UnicodeDecodeError) as e:
            bad.append('%s (%s)' % (f, type(e).__name__))
    print('3 python syntax         %s - %d python file(s)%s' % ('PASS' if not bad else 'FAIL', len(py), '' if not bad else ': ' + ', '.join(bad[:5])))
    ok &= not bad
    js = [f for f in files if f.endswith(('.json', '.jsonl'))]
    bad = []
    for f in js:
        text = out('show', 'HEAD:' + f).decode('utf-8')
        try:
            if f.endswith('.jsonl'):
                for line in text.splitlines():
                    if line.strip():
                        json.loads(line)
            else:
                json.loads(text)
        except ValueError as e:
            bad.append('%s (%s)' % (f, str(e)[:60]))
    print('4 json / jsonl parse    %s - %d file(s) (%d jsonl)%s' % (
        'PASS' if not bad else 'FAIL', len(js), sum(f.endswith('.jsonl') for f in js), '' if not bad else ': ' + ', '.join(bad[:5])))
    ok &= not bad
    outside = sorted(f for f in files if not f.startswith(ALLOWED) and f not in PR570_SERVING)
    err = None
    if outside:
        err = 'outside the allowed paths: ' + ', '.join(outside[:6])
    print('5 scope                 %s - %d file(s) under evals/inkling2-metal-hillclimb/, %d under llama_cpp/patches/, the two lab scripts%s' % (
        'PASS' if not err else 'FAIL', sum(f.startswith('evals/') for f in files), sum(f.startswith('llama_cpp/') for f in files),
        '' if not err else ': ' + err))
    ok &= not err
    print('BRANCH CHECKS %s' % ('PASSED' if ok else 'FAILED'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
