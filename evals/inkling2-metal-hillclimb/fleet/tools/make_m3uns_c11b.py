#!/usr/bin/python3
"""Round 34 (climb M3U-NS), climb round c11b: the spec of the ONE repeat of c11 - c11's spec with the CORRECTED WATCHER
(ADDENDUM 3 of Part A, record/FLEET.md, written before this spec): the host-side call-stack profile of the kept state at
depth 0, unchanged hypothesis, arms, proofs and rule.

usage: make_m3uns_c11b.py [--write]          (dry run by default; refuses to overwrite the spec)

The source is recovery-src/specs/m3uns-c11-m3ultra.json (c11 spec v2). Exactly these leaves differ, each asserted:
  name; runtime.env.INKLING2_CANDIDATE (a label) and its export line in the command; runtime.flags.candidate; the watcher
  block of the command (the lines of recovery-src/watcher-test/watcher.sh) and ONE line 'touch "$SD/.harness-done"' inserted
  before the post block. Everything else is byte-equal. The watcher sits in the command line, never in an export.
"""
import hashlib
import json
import os
import sys

os.umask(0o077)
ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
SRC = ROOT + '/recovery-src/specs/m3uns-c11-m3ultra.json'
OUT_SPEC = ROOT + '/recovery-src/specs/m3uns-c11b-m3ultra.json'
OUT_MAN = ROOT + '/recovery-src/m3uns-c11b-m3ultra-manifest.json'
WATCHER = ROOT + '/recovery-src/watcher-test/watcher.sh'
BID = 'a09550286976'
SRC_SHA = '49cd30f783c4e909'          # sha256 of the c11 spec v2, first 16 hex
OLD_CAND = 'm3uns-c11-m3ultra'
NEW_CAND = 'm3uns-c11b-m3ultra'
N_WATCH_OLD = 34                       # the c11 watcher block: OUTD=... through ') &'


def main():
    write = '--write' in sys.argv
    assert not os.path.exists(OUT_SPEC), 'the spec already exists: ' + OUT_SPEC
    raw = open(SRC, 'rb').read()
    assert hashlib.sha256(raw).hexdigest().startswith(SRC_SHA), 'the c11 spec is not the recorded v2'
    old = json.loads(raw)

    # (1) Part A carries ADDENDUM 3 before this spec
    fleet = open(ROOT + '/record/FLEET.md').read()
    head = '## Round 34, climb round c11 - where the encode time of a decode step goes'
    entry = fleet.split(head, 1)[1].split('## Round 36 -')[0]
    assert entry.count('### ADDENDUM 3 to Round 34, climb round c11') == 1 and 'c11b' in entry and 'jy rerun' in entry, 'ADDENDUM 3'
    print('(1) Part A carries ADDENDUM 3 (the repeat by the corrected spec c11b, never by jy rerun)')

    # (2) the watcher text: the tested file, no export, the exit marker, the sample call
    w = open(WATCHER).read().rstrip('\n').split('\n')
    assert not any(l.startswith('export ') for l in w), 'the watcher must never export'
    assert any('/usr/bin/sample' in l for l in w) and any('.harness-done' in l for l in w) and any('/usr/bin/curl' in l for l in w)
    assert not any('lsof' in l for l in w), 'no lsof in the corrected watcher'
    assert w[0].startswith('OUTD=') and w[-1] == ') &', (w[0][:30], w[-1])
    print('(2) the watcher is the tested file: %d lines, no export, no lsof, curl poll, sample 1 s, the .harness-done exit' % len(w))

    # (3) the spec: the c11 command lines with the two watcher places and the label changed
    new = json.loads(json.dumps(old))
    nl = old['runtime']['command'].split('\n')
    i_run = [i for i, l in enumerate(nl) if l == 'bash "$WORK/run_ab_sync.sh"']
    assert len(i_run) == 1 and nl[i_run[0] + 1] == 'rc=$?', 'the harness call'
    i_run = i_run[0]
    assert nl[i_run - N_WATCH_OLD].startswith('OUTD=') and nl[i_run - 1] == ') &', 'the c11 watcher block'
    assert any('lsof' in l for l in nl[i_run - N_WATCH_OLD:i_run]), 'the old block is the lsof watcher'
    assert nl[i_run + 2].startswith('OUTD=') and nl[-4].startswith('echo "samples taken:') and nl[-2] == 'exit $rc', 'the post block'
    nl2 = nl[:i_run - N_WATCH_OLD] + w + nl[i_run:i_run + 2] + ['touch "$SD/.harness-done"'] + nl[i_run + 2:]
    exp_old = 'export INKLING2_CANDIDATE="%s"' % OLD_CAND
    assert nl2.count(exp_old) == 1, 'the candidate export line'
    nl2 = [l.replace(exp_old, 'export INKLING2_CANDIDATE="%s"' % NEW_CAND) for l in nl2]
    new['runtime']['command'] = '\n'.join(nl2)
    assert new['runtime']['env']['INKLING2_CANDIDATE'] == OLD_CAND
    new['runtime']['env']['INKLING2_CANDIDATE'] = NEW_CAND
    assert new['runtime']['flags']['candidate'] == OLD_CAND
    new['runtime']['flags']['candidate'] = NEW_CAND
    assert new['name'] == 'skippy-inkling2-%s-%s' % (OLD_CAND, BID)
    new['name'] = 'skippy-inkling2-%s-%s' % (NEW_CAND, BID)
    # the back-check: reverting the five leaves gives the c11 spec byte for byte (as JSON)
    back = json.loads(json.dumps(new))
    back['name'] = old['name']; back['runtime']['flags']['candidate'] = OLD_CAND; back['runtime']['env']['INKLING2_CANDIDATE'] = OLD_CAND
    b = back['runtime']['command'].split('\n')
    j = [i for i, l in enumerate(b) if l == 'bash "$WORK/run_ab_sync.sh"'][0]
    b = b[:j - len(w)] + nl[i_run - N_WATCH_OLD:i_run] + b[j:j + 2] + b[j + 3:]
    b = [l.replace('export INKLING2_CANDIDATE="%s"' % NEW_CAND, exp_old) for l in b]
    back['runtime']['command'] = '\n'.join(b)
    assert back == old, 'the back-check: only the five leaves and the watcher places differ'
    env = new['runtime']['env']
    for l in nl2:
        if l.startswith('export INKLING2_') and l.endswith('"'):
            k, v = l[len('export '):-1].split('="', 1)
            assert env.get(k) == v, ('an export line differs from runtime.env', k)
    assert new['target'] == old['target'] and new['runtime']['flags']['bundle_digest'] == BID
    print('(3) %d command lines (c11: %d): the watcher block %d -> %d lines, +1 marker line; the label %s -> %s in the name, the env, its export line and flags.candidate; all else equal (back-check ok)' % (
        len(nl2), len(nl), N_WATCH_OLD, len(w), OLD_CAND, NEW_CAND))
    if not write:
        print('dry run: nothing written (use --write)')
        return 0
    fd = os.open(OUT_SPEC, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w') as f:
        f.write(json.dumps(new, indent=1) + '\n')
    man = {'round': 'r34-c11b', 'bundle': BID, 'derived_from': os.path.basename(SRC), 'src_sha256_16': SRC_SHA,
           'addendum': 'ADDENDUM 3 to Round 34, climb round c11', 'watcher': 'recovery-src/watcher-test/watcher.sh',
           'watcher_sha256_16': hashlib.sha256(open(WATCHER, 'rb').read()).hexdigest()[:16],
           'spec_sha256_16': hashlib.sha256(open(OUT_SPEC, 'rb').read()).hexdigest()[:16], 'command_lines': len(nl2)}
    with open(OUT_MAN, 'w') as f:
        f.write(json.dumps(man, indent=1, sort_keys=True) + '\n')
    print('wrote %s (%d bytes) and %s' % (OUT_SPEC, os.path.getsize(OUT_SPEC), os.path.basename(OUT_MAN)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
