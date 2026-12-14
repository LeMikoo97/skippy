#!/usr/bin/python3
"""edit_pr404_c6.py [--write] - PR #404's description: the climb section gets the round c6 result (the description only; nothing merged).

The live body is fetched with gh (never printed whole), the climb section is patched at three unique anchors with numbers read from
the two result files, and the patched body is pushed back with `gh pr edit 404 --body-file`. A copy of the body written is kept in
recovery-src/pr-body-fleet-sync-c6.md (mode 600). Dry run by default.
"""
import json
import os
import re
import stat
import subprocess
import sys
import time

D = '/Users/jdumay/skippy-fleet-hillclimb'
REPO = D + '/sync-main'
KEEP = D + '/recovery-src/pr-body-fleet-sync-c6.md'
write = '--write' in sys.argv

r = json.load(open(D + '/record/results/m3uns-c6-m3ultra-1f27d40bb9c0.json'))
assert r['decision'] == 'KEPT' and r['valid'] is True
m, g, d7, vo = r['means'], r['gain_d0'], r['gain_d7'], r['gain_d0_vs_old']
kept, c6, old = m['kept_d0'], m['c6_d0'], m['old_d0']
zero = 36.696                                   # the round zero of the climb (the c1 job's old-d0 arm: table row above the patch)
commit = open(D + '/recovery-src/climb-c6/COMMIT.txt').read().split()[0][:8]

body = subprocess.run(['gh', 'pr', 'view', '404', '--json', 'body', '-q', '.body'], cwd=REPO, capture_output=True, text=True)
assert body.returncode == 0, 'gh pr view failed'
src = body.stdout
assert '## The M3 Ultra climb - a separate branch, not this PR\'s code' in src
out = src
n = 0


def rep(a, b):
    global out, n
    assert src.count(a) == 1, ('anchor count in the live body', src.count(a), a[:80])
    out = out.replace(a, b)
    n += 1


A1 = "reported and not decided on.\n\nThe patches are on the branch `inkling2-m3uns-climb`, under\n`evals/inkling2-metal-hillclimb/climb/m3uns-c1/`, exactly as the job applied them (each file's\nsha256 and the resulting source tree are in its `MANIFEST.json`)."
B1 = ("reported and not decided on.\n\n"
      "Round c6 of the climb (2026-12-14) added one patch on top of that set - three Metal fusions behind the\n"
      "switch `GGML_METAL_C6_DISPATCH` - and measured it the same way in a second job: %.3f -> **%.3f** tok/s paired by\n"
      "repetition (+%.3f %%, se %.3f %%, %d of %d pairs; `%s`, bundle `1f27d40bb9c0`, same node; the\n"
      "queue-only arm of that job read %.3f tok/s). Against the climb's round zero the standing number is now %.3f tok/s\n"
      "(+%.3f %%); the climb's +50 %% target (55.044 tok/s) is not reached. The same job read +%.3f %% at depth 7 with\n"
      "speculation, reported only.\n\n"
      "The patches are on the branch `inkling2-m3uns-climb`, exactly as the jobs applied them: the fourteen under\n"
      "`evals/inkling2-metal-hillclimb/climb/m3uns-c1/` (commit `4f6d1159`) and the round c6 patch under\n"
      "`evals/inkling2-metal-hillclimb/climb/m3uns-c6/` (commit `%s`; each file's sha256 and the resulting source tree are in\n"
      "the `MANIFEST.json` of its directory)."
      % (kept, c6, g['mean_pct'], g['se_pct'], g['pairs_in_favour'], g['n'], r['job'], old, c6, 100.0 * (c6 / zero - 1.0), d7['mean_pct'], commit))
rep(A1, B1)

A2 = "deliberately not queue entries; no build applies them, and nothing of them is in this PR's diff.\nThat set is measured on the M3 Ultra only - the other five devices have not been measured with it\n- so no cell of the table above changes and the M1 Ultra row stays empty."
B2 = "deliberately not queue entries; no build applies them, and nothing of them is in this PR's diff.\nBoth are measured on the M3 Ultra only - the other five devices have not been measured with them\n- so no cell of the table above changes and the M1 Ultra row stays empty."
rep(A2, B2)
print('replacements', n, '| bytes', len(src), '->', len(out))
if not write:
    sys.exit(0)
fd = os.open(KEEP, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
os.write(fd, out.encode())
os.close(fd)
assert stat.S_IMODE(os.stat(KEEP).st_mode) == 0o600
p = subprocess.run(['gh', 'pr', 'edit', '404', '--body-file', KEEP], cwd=REPO, capture_output=True, text=True)
print('gh pr edit rc', p.returncode, (p.stdout.strip() or p.stderr.strip())[-120:])
again = subprocess.run(['gh', 'pr', 'view', '404', '--json', 'body', '-q', '.body'], cwd=REPO, capture_output=True, text=True).stdout
assert again.rstrip('\n') == out.rstrip('\n'), 'the live body does not read back as written'
print('written at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), '- the live body reads back equal; copy in', KEEP)
