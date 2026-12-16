#!/usr/bin/python3
"""submit_m6bns_c16r2.py [--write] - derive (and with --write submit ONCE) the REVISED round-48 r2 job (M6B-NS c16 r2) on the two M6 nodes.
Part A: the round-48 registration of 13:07:07Z Dec 16 and its AMENDMENT registered 2026-12-16T14:36:29Z before this spec and before any submit.
Gate: tools/gate_c16r2.py, r34-local/gate-m6c16r2/correctness.log GATE VERDICT PASS 2026-12-16T14:35:19Z (10 checks, 0 failed) - it proves
BEHAVIOURALLY that the harness schedules the unf arm under the r2 env and not under the first spec's env (the fault of job_cq8ejt68qhkq13k).

The spec is derived from recovery-src/specs/m6bns-c16-m6b.json with ONE difference, asserted: runtime.env INKLING2_DEPTH_SWEEP '' -> '0' and the
command's export line `export INKLING2_DEPTH_SWEEP=""` -> `export INKLING2_DEPTH_SWEEP="0"`. Everything else is asserted equal (the name, the
bundle and its chunks, the patches, the unf arm, the port, both M6 nodes, node_hw, priority, budget, retries, the launcher keys). The gate sidecar
r34-local/gate-m6c16r2/scheduling.json must hold the written spec's values (the tested INKLING2_DEPTH_SWEEP, the sha256 of INKLING2_SWEEP_EXTRA,
the tested depth). The spec is written once to recovery-src/specs/m6bns-c16-m6b-r2.json (mode 600). Dry run by default (no env value is printed).
--write submits it once with `jy submit`, parses only the job id and status lines, records them in
recovery-src/m6bns-c16-m6b-r2-submit.json and appends the id to recovery-src/job-ids-from-page.json. A submit record with a job id stops every
later --write: never submit a job twice."""
import copy
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import time

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
SRC = ROOT + '/recovery-src/specs/m6bns-c16-m6b.json'
OUT = ROOT + '/recovery-src/specs/m6bns-c16-m6b-r2.json'
REC = ROOT + '/recovery-src/m6bns-c16-m6b-r2-submit.json'
IDS = ROOT + '/recovery-src/job-ids-from-page.json'
GATE = ROOT + '/r34-local/gate-m6c16r2/correctness.log'
SIDE = ROOT + '/r34-local/gate-m6c16r2/scheduling.json'
RECORD = ROOT + '/record/FLEET.md'
BID, FIRST = '58f0be0e2673', 'job_cq8ejt68qhkq13k'
AMEND = '## Round 48 (AMENDMENT, registered before any spec and before any submit, written 2026-12-16T14:36:29Z)'
LINE, STATUS = re.compile(r'^job\s+(job_[a-z0-9]+)\s*$'), re.compile(r'^status\s+(\w+)\s*$')   # compiled (the first --write crashed on plain strings AFTER the submit; the record below was completed by hand at 14:39Z from the submit log and the lab)
OLD_EXP, NEW_EXP = 'export INKLING2_DEPTH_SWEEP=""', 'export INKLING2_DEPTH_SWEEP="0"'


def main():
    write = '--write' in sys.argv
    if os.path.exists(REC):
        old = json.load(open(REC))
        assert not old.get('job'), 'a submit record with a job id exists: never submit twice (%s)' % old.get('job')
    src = json.load(open(SRC))
    s = copy.deepcopy(src)
    assert s['name'] == 'skippy-inkling2-m6bns-c16-m6b-' + BID and s['priority'] == 50 and s['retries'] == 0
    assert s['budget']['max_duration_s'] == 14400 and len(s['target']['nodes']) == 2 and s['target']['num_nodes'] == 1
    rt = s['runtime']
    env = rt['env']
    assert env['INKLING2_DEPTH_SWEEP'] == '' and env['INKLING2_SWEEP_EXTRA_DEPTH'] == '0' and env['INKLING2_SWEEP'] == '0'
    assert env['INKLING2_SWEEP_EXTRA'].startswith('unf:') and env['INKLING2_PORT'] == '19599' and env['INKLING2_CANDIDATE'] == 'm6bns-c16-m6b'
    assert env['CMAKE_C_COMPILER_LAUNCHER'] == '/usr/bin/env' and env['CMAKE_CXX_COMPILER_LAUNCHER'] == '/usr/bin/env' and env['SCCACHE_DISABLE'] == '1'
    assert rt['flags']['bundle_digest'] == BID and rt['flags']['candidate'] == 'm6bns-c16-m6b' and rt['flags']['node_hw'] == 'M6-24GB'
    cmd = rt['command']
    assert cmd.count(OLD_EXP) == 1 and NEW_EXP not in cmd
    # the SINGLE difference
    env['INKLING2_DEPTH_SWEEP'] = '0'
    rt['command'] = cmd.replace(OLD_EXP, NEW_EXP)
    # everything else equal: revert the two fields and compare
    back = copy.deepcopy(s)
    back['runtime']['env']['INKLING2_DEPTH_SWEEP'] = ''
    back['runtime']['command'] = rt['command'].replace(NEW_EXP, OLD_EXP)
    assert back == src, 'a field other than INKLING2_DEPTH_SWEEP changed'
    # the command's exports agree with the env
    assert 'export INKLING2_DEPTH_SWEEP="0"' in rt['command']
    # the gate: PASS, and its sidecar holds THIS spec's values
    gate = open(GATE).read().rstrip('\n').split('\n')
    assert gate[-3].startswith('r48-c16r2-local-gate: verdict rc=0') and gate[-2].startswith('GATE VERDICT PASS') and gate[-1].startswith('GATE_RUN_EXIT 0 '), 'the r2 gate must have passed'
    side = json.load(open(SIDE))
    assert side['INKLING2_DEPTH_SWEEP'] == env['INKLING2_DEPTH_SWEEP'] == '0'
    assert side['INKLING2_SWEEP_EXTRA_DEPTH'] == env['INKLING2_SWEEP_EXTRA_DEPTH']
    assert side['sweep_extra_sha256'] == hashlib.sha256(env['INKLING2_SWEEP_EXTRA'].encode()).hexdigest(), 'the gate did not test this SWEEP_EXTRA'
    assert set(side['switches']) == {'SKIPPY_PIPELAT=1', 'SKIPPY_OPUNFUSED=1'}
    # Part A: the registration and its amendment, each once
    rec = open(RECORD).read()
    assert rec.count(AMEND) == 1 and rec.count('## Round 48 - the M6 no-speculation climb (M6B-NS), round c16:') == 1
    assert not os.path.exists(ROOT + '/record/results/m6bns-c16-m6b-' + BID + '.json')
    sha = hashlib.sha256(json.dumps(s, sort_keys=True).encode()).hexdigest()
    print('dry run OK: the r2 spec differs from recovery-src/specs/m6bns-c16-m6b.json by INKLING2_DEPTH_SWEEP (env and export line) only; '
          'sha256 %s; name %s; both M6 nodes; priority 50' % (sha[:16], s['name']))
    if not write:
        return 0
    assert not os.path.exists(OUT), 'the spec is written once'
    fd = os.open(OUT, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w') as f:
        f.write(json.dumps(s, indent=1, sort_keys=True) + '\n')
    assert stat.S_IMODE(os.stat(OUT).st_mode) == 0o600 and json.load(open(OUT)) == s
    tmp = '/tmp/m6bns-c16-m6b-r2-submit.json'
    with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'w') as f:
        json.dump({'spec': s}, f)
    os.chmod(tmp, 0o600)
    assert stat.S_IMODE(os.stat(tmp).st_mode) == 0o600
    log = '/tmp/m6bns-c16-m6b-r2-submit.log'
    with open(log, 'w') as lf:
        os.chmod(log, 0o600)
        home = os.path.expanduser('~')
        r = subprocess.run(['jy', 'submit', tmp], stdout=lf, stderr=subprocess.STDOUT,
                           env=dict(os.environ, PATH='/opt/homebrew/bin:/usr/local/bin:' + home + '/.local/bin:' + home + '.cargo/bin:' + os.environ.get('PATH', '')))
    out_txt = open(log, errors='replace').read()
    m, st = LINE.search(out_txt), STATUS.search(out_txt)
    if not (m and st):
        jm = re.search(r'"id"\s*:\s*"(job_[a-z0-9]+)"', out_txt)
        js = re.search(r'"status"\s*:\s*"(\w+)"', out_txt)
        m, st = (jm, js) if (jm and js) else (m, st)
    out = {'round': 48, 'campaign': 'M6B-NS', 'revision': 'r2',
           'candidate': 'round 48 c16 r2: the unfused-dispatch structure profile of the standing state at depth 0 (a PROFILE round: no patch, '
                        'no verdict) - the REVISED spec after the first job ran no instrumented arm',
           'job': m.group(1) if m else None, 'status': st.group(1) if st else None,
           'note_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
           'spec': 'recovery-src/specs/m6bns-c16-m6b-r2.json', 'spec_sha256': sha, 'derived_from': 'recovery-src/specs/m6bns-c16-m6b.json', 'bundle': BID,
           'gate': 'r34-local/gate-m6c16r2/correctness.log: GATE VERDICT PASS 2026-12-16T14:35:19Z (10 checks, 0 failed)',
           'part_a': 'record/FLEET.md: round 48 registered 13:07:07Z Dec 16, AMENDMENT registered 2026-12-16T14:36:29Z',
           'first_job': FIRST + ' (INVALID, not measured; its registered jy rerun NOT spent - see the amendment)',
           'differences': ['runtime.env INKLING2_DEPTH_SWEEP: empty -> 0', 'the command export line: export INKLING2_DEPTH_SWEEP="" -> export INKLING2_DEPTH_SWEEP="0"',
                           'nothing else (asserted)']}
    fd = os.open(REC, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w') as f:
        f.write(json.dumps(out, indent=1, sort_keys=True) + '\n')
    assert json.load(open(REC)) == out
    if not m or not st:
        err = re.search(r'(validation_failed|Error[^\n]{0,160})', out_txt)
        print('SUBMIT FAILED rc=%d: %s - recorded; read the lab before any other submit' % (r.returncode, err.group(1) if err else 'no job line'))
        return 1
    ids = json.load(open(IDS))
    before = len(ids)
    if out['job'] not in ids:
        ids.append(out['job'])
    open(IDS, 'w').write(json.dumps(ids, indent=1) + '\n')
    assert json.load(open(IDS)) == ids
    print('%s  status %s  (record %s; id list %d -> %d)' % (out['job'], out['status'], os.path.basename(REC), before, len(ids)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
