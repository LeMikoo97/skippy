#!/usr/bin/python3
"""Round 34 (climb M3U-NS), climb round c11: the spec of the host-side call-stack profile of the kept state at depth 0 - WHERE the
encode time of a decode step goes (Part A 'Round 34, climb round c11' of record/FLEET.md, registered 2026-12-14T23:04:19Z, with
its ADDENDUM, BEFORE this spec and before any submit).

The code is c10's: the SAME bundle a09550286976 byte for byte, the harness unmodified, the c9b proof dump, no new patch. The plain
arm is the kept state (6 runs, unsampled: the neutrality control against the c10 plain arm 42.38 tok/s) and `base` the repeatability
control (2 runs). What changes is the job's command line: a WATCHER (a background subshell started on the line before the harness,
never an export line) polls the server's /slots endpoint and, at the first decode of a plain run, takes ONE host call-stack sample
of that server process with the macOS `sample` tool (1 second); one sample in each of three plain runs. After the harness the command
prints each sample's "Sort by top of stack" section between SAMPLE BEGIN / SAMPLE END lines, the sampler's own log, and the count.
The sampler reads stacks from outside: the server is never signalled, stopped or changed (proof P3 of Part A guards the plain arm).

usage: make_m3uns_c11.py [--write]
  dry run by default: every check runs, nothing is written. --write writes the spec (mode 600) and its manifest, once.
Checks, in order: (1) the bundle a09550286976 is on disk, byte-identical to its tar, every patch of the spec's queue inside it, and
the base64 digest is its own name; (2) its harness is the harness the manifest names; (3) Part A of this round (with its ADDENDUM)
is in record/FLEET.md above Round 36; (4) at REV sync-main is clean and REV is an ancestor of its head; (5) the spec: the c10 spec
with EXACTLY these leaves changed - name, runtime.command (two export lines plus the two watcher blocks), env.INKLING2_CANDIDATE,
flags.candidate, env.INKLING2_SWEEP_EXTRA - every bundle chunk and the digest unchanged, every export line equal to runtime.env, the
command without its two watcher blocks different from c10's in the export lines only, `bash -n` clean, the protocol variables
unchanged; (6) the EXPECT row 11 is registered in tools/submit_m3uns.py BEFORE the submit and equals this spec's environment.
No spec content is printed. The spec holds environment values: it is never copied anywhere but recovery-src/specs (mode 600).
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
ROUND = '11'
CAND = 'm3uns-c%s-m3ultra' % ROUND
SRC_SPEC = os.path.join(ROOT, 'recovery-src/specs/m3uns-c10-m3ultra.json')
OUT_SPEC = os.path.join(ROOT, 'recovery-src/specs/%s.json' % CAND)
PART_A = '2026-12-14T23:04:19Z'
EXPORTED = ('INKLING2_CANDIDATE', 'INKLING2_SWEEP_EXTRA')
DUMP_KEEP = "use concurrency|use residency sets|use shared buffers|"
CHANGED_LEAVES = {'name', 'runtime.command', 'runtime.env.INKLING2_CANDIDATE', 'runtime.flags.candidate',
                  'runtime.env.INKLING2_SWEEP_EXTRA'}


# the watcher: inserted before the harness line (PRE) and before the `ab rc` line (POST); never an export line
WATCH_PRE = [
    'OUTD="${JIANYANG_ARTIFACT_DIR:-$PWD/target/inkling2-ab}"',
    'SD="$OUTD/samples"',
    'mkdir -p "$SD"',
    'WURL="http://127.0.0.1:${INKLING2_PORT:-19581}/slots"',
    "WCHK='import json,sys,urllib.request",
    'd = json.load(urllib.request.urlopen(sys.argv[1], timeout = 2))',
    'sys.exit(0 if any(s.get("is_processing") and s.get("n_prompt_tokens", 0) > 0 and s.get("n_prompt_tokens_processed", 0) >= s.get("n_prompt_tokens", 1) for s in d) else 3)\'',
    '(',
    '  n=0',
    '  end=$((SECONDS + 12000))',
    '  while [ "$SECONDS" -lt "$end" ] && [ "$n" -lt 3 ]; do',
    '    f="$(ls -t "$OUTD"/server-sweep-d0*.log 2>/dev/null | head -1)"',
    '    if [ -n "$f" ]; then',
    '      t="$(basename "$f" .log)"',
    '      if [ ! -f "$SD/$t.started" ]; then',
    '        pid=""',
    '        for p in $(/usr/sbin/lsof -t -- "$f" 2>/dev/null); do',
    '          case "$(ps -o comm= -p "$p" 2>/dev/null)" in *llama-server) pid="$p" ;; esac',
    '        done',
    '        if [ -n "$pid" ]; then',
    '          if python3 -c "$WCHK" "$WURL" 2>/dev/null; then',
    '            touch "$SD/$t.started"',
    '            echo "SAMPLE START $t pid=$pid at=$SECONDS"',
    '            echo "SAMPLE PROC $t pid=$pid comm=$(ps -o comm= -p "$pid" 2>/dev/null)"',
    '            /usr/bin/sample "$pid" 1 -file "$SD/$t.sample.txt" > "$SD/$t.sample.log" 2>&1',
    '            n=$((n + 1))',
    '          fi',
    '        fi',
    '      fi',
    '    fi',
    '    sleep 0.25',
    '  done',
    '  echo "WATCHER DONE samples=$n"',
    ') &',
]
WATCH_POST = [
    'sleep 2',
    'for f in "$SD"/*.sample.txt; do',
    '  [ -f "$f" ] || continue',
    '  t="$(basename "$f" .sample.txt)"',
    '  echo "SAMPLE BEGIN $t $(grep -m1 -E \'^Sampling process [0-9]+ for\' "$f" | cut -c1-90)"',
    '  sed -n \'/^Sort by top of stack/,/^$/p\' "$f" | cut -c1-170 | head -220',
    '  echo "SAMPLE END $t"',
    'done',
    'for f in "$SD"/*.sample.log; do',
    '  [ -f "$f" ] || continue',
    '  echo "SAMPLE TOOLLOG $(basename "$f") $(wc -c < "$f" | tr -d \' \') bytes: $(head -c 300 "$f" | tr \'\\n\' \' \')"',
    'done',
    'echo "samples taken: $(ls "$SD"/*.sample.txt 2>/dev/null | wc -l | tr -d \' \')"',
]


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

    # (1) the bundle: on disk, its tar, its own digest, the spec's patch queue inside it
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
    assert queue and all(p in names for p in queue), 'a patch of the queue is not in the bundle'
    print('(1) bundle %s: %d files, dir == tar (sha256 %s), the manifest agrees; the queue of %d patches is inside it' % (
        BID, len(names), hashlib.sha256(raw).hexdigest()[:16], len(queue)))

    # (2) the harness is the artifact the manifest names - c11 changes no code and no harness
    hsha = hashlib.sha256(files['run_ab_sync.sh']).hexdigest()
    assert hsha == man['harness_sha256'], ('harness', hsha[:16], man['harness_sha256'][:16])
    print('(2) the bundle carries the manifest\'s harness (%s) - c11 changes no code and no harness' % hsha[:16])

    # (3) Part A of this round, with its ADDENDUM
    fleet = open(os.path.join(ROOT, 'record/FLEET.md')).read()
    head = '## Round 34, climb round c11 - where the encode time of a decode step goes'
    assert fleet.count(head) == 1, 'Part A of c11 is not in the record once'
    marker = '# Part A: recovered text'
    assert fleet.index(marker) < fleet.index(head) < fleet.index('## Round 36 -'), 'the c11 entry must sit in Part A above Round 36'
    entry = fleet.split(head, 1)[1].split('## Round 36 -')[0]
    assert PART_A in entry and 'sample' in entry and 'encode' in entry and 'ADDENDUM to Round 34, climb round c11' in entry and '42.38 tok/s' in entry, 'the registered text'
    print('(3) Part A of c11 with its ADDENDUM is in the record above Round 36 (registered %s: the profile round, the sampler, P1-P3)' % PART_A)

    # (4) the checkout
    P.inputs(REV)
    h = subprocess.run(['git', '-C', P.SYNC, 'rev-parse', 'HEAD'], check=True, capture_output=True, text=True).stdout.strip()
    subprocess.run(['git', '-C', P.SYNC, 'merge-base', '--is-ancestor', REV, h], check=True)
    assert subprocess.run(['git', '-C', P.SYNC, 'status', '--porcelain'], capture_output=True, text=True).stdout.strip() == '', \
        'sync-main is not clean'
    print('(4) REV %s is an ancestor of sync-main\'s head %s and sync-main is clean' % (REV[:8], h[:8]))

    # (5) the spec: the c10 spec with five leaves changed (the two export lines, the two watcher blocks, the names)
    new = json.loads(json.dumps(old))
    nl = old['runtime']['command'].split('\n')
    idx = [i for i, l in enumerate(nl) if 'KNOBPROOF' in l]
    assert len(idx) == 1 and DUMP_KEEP in nl[idx[0]] and nl[idx[0]].count('head -24 |') == 1 and 'C8PROOF' not in nl[idx[0]], 'the c10 proof-dump line'
    env = new['runtime']['env']
    assert int(ROUND) in S.EXPECT, 'no EXPECT row for round %s in tools/submit_m3uns.py' % ROUND
    row = S.EXPECT[int(ROUND)]
    assert {k: env[k] for k in row if k not in ('INKLING2_NEW_ENV', 'INKLING2_DEPTH_SWEEP', 'INKLING2_SWEEP_EXTRA')} == {
        k: v for k, v in row.items() if k not in ('INKLING2_NEW_ENV', 'INKLING2_DEPTH_SWEEP', 'INKLING2_SWEEP_EXTRA')}, 'the protocol variables'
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
    # the two watcher blocks: before the harness line and before the `ab rc` line
    i_run = [q for q, l in enumerate(nl) if l == 'bash "$WORK/run_ab_sync.sh"']
    i_ab = [q for q, l in enumerate(nl) if l == 'echo "ab rc=$rc"']
    assert len(i_run) == 1 and len(i_ab) == 1 and i_run[0] < i_ab[0], 'the harness and ab rc lines'
    i_run, i_ab = i_run[0], i_ab[0]
    assert not any(l.startswith('export ') for l in WATCH_PRE + WATCH_POST), 'the watcher must never export'
    assert any('/usr/bin/sample' in l for l in WATCH_PRE) and any('SAMPLE BEGIN' in l for l in WATCH_POST)
    plain = '\n'.join(nl)
    nl2 = nl[:i_run] + WATCH_PRE + nl[i_run:i_ab] + WATCH_POST + nl[i_ab:]
    np_, na = len(WATCH_PRE), len(WATCH_POST)
    assert nl2[:i_run] == nl[:i_run] and nl2[i_run:i_run + np_] == WATCH_PRE
    assert nl2[i_run + np_:i_run + np_ + (i_ab - i_run)] == nl[i_run:i_ab]
    assert nl2[i_run + np_ + (i_ab - i_run):i_run + np_ + (i_ab - i_run) + na] == WATCH_POST
    assert nl2[i_run + np_ + (i_ab - i_run) + na:] == nl[i_ab:]
    assert nl2.index('bash "$WORK/run_ab_sync.sh"') == i_run + np_ and nl2.index('echo "ab rc=$rc"') == i_run + np_ + (i_ab - i_run) + na
    new['runtime']['command'] = '\n'.join(nl2)
    for l in new['runtime']['command'].split('\n'):
        if l.startswith('export INKLING2_'):
            k, v = l[len('export '):-1].split('="', 1)
            assert v == env[k], ('an export line differs from runtime.env', k)
    print('(5a) every export line of the command equals runtime.env (%d keys; rewritten: %s)' % (len(exported), ', '.join(EXPORTED)))
    arms = row['INKLING2_SWEEP_EXTRA'].split(';')
    assert len(arms) == 1 and arms[0] == 'base:GGML_METAL_C6_DISPATCH=1'
    for a in arms:
        label, pairs = a.split(':', 1)
        assert label and '=' not in label and pairs.split()[0] == 'GGML_METAL_C6_DISPATCH=1' and len(pairs.split()) <= 2, a
    env['INKLING2_CANDIDATE'] = CAND
    new['runtime']['flags']['candidate'] = CAND
    new['name'] = 'skippy-inkling2-%s-%s' % (CAND, BID)
    tmp = '/tmp/m3uns-c11-command.sh'
    open(tmp, 'w').write(new['runtime']['command'])
    r = subprocess.run(['bash', '-n', tmp], capture_output=True, text=True)
    assert r.returncode == 0, ('bash -n', r.stderr[:300])
    assert new['runtime']['command'].count('\n') == old['runtime']['command'].count('\n') + np_ + na
    diff = [(a, b) for a, b in zip(old['runtime']['command'].split('\n'), plain.split('\n')) if a != b]
    assert len(diff) == len(EXPORTED) and all(a.startswith('export INKLING2_') for a, _ in diff), [a[:40] for a, _ in diff]
    assert sorted(a[len('export '):-1].split('="', 1)[0] for a, _ in diff) == sorted(EXPORTED), 'the export lines that changed'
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
    print('(5) the spec: the c10 spec with exactly these leaves changed - %s; every bundle chunk and the digest unchanged; the command is '
          'different in the two export lines plus the two watcher blocks (%d + %d lines; the rest identical line for line) and '
          '`bash -n` clean; the plain arm and base on the kept state' % (sorted(CHANGED_LEAVES), np_, na))

    # (6) the EXPECT row, registered before the submit
    assert {k: new['runtime']['env'][k] for k in row} == row, 'the spec does not carry the registered environment'
    assert len(row['INKLING2_SWEEP_EXTRA'].split(';')) == 1, 'the EXPECT row must carry the base control only'
    print('(6) EXPECT row %s is registered in tools/submit_m3uns.py and equals this spec\'s environment (%d keys)' % (ROUND, len(row)))
    print('    %s -> job log job-logs/<job id>.log; read with tools/m3uns_c11.py %s' % (new['name'], ROUND))
    if not write:
        print('dry run OK - nothing written; re-run with --write')
        return 0
    fd = os.open(OUT_SPEC, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w') as f:
        json.dump(new, f, indent=1, sort_keys=True)
    m = {'round': 'r34-c11', 'bundle': BID, 'export_lines_rewritten': list(EXPORTED), 'derived_from': os.path.basename(SRC_SPEC), 'part_a': PART_A,
         'harness_sha256': hsha, 'arms': row['INKLING2_SWEEP_EXTRA'], 'changed_leaves': sorted(CHANGED_LEAVES),
         'command_line_changed': 'the two export lines plus the watcher blocks (before the harness line and before the ab rc line)', 'watcher_lines': [np_, na], 'bash_n': 'ok', 'patch_change': 'none (the c8 bundle reused byte for byte; the c8 switch never set)',
         'harness_change': 'none', 'rev': REV, 'spec_sha256': hashlib.sha256(open(OUT_SPEC, 'rb').read()).hexdigest()}
    mp = os.path.join(ROOT, 'recovery-src', '%s-manifest.json' % CAND)
    fdm = os.open(mp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fdm, 'w') as f:
        f.write(json.dumps(m, indent=1, sort_keys=True) + '\n')
    print('wrote %s (mode 600) and %s' % (OUT_SPEC, os.path.basename(mp)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
