#!/usr/bin/python3
"""make_m6bns_c3.py [--write] [--submit] - the round-40 (M6B-NS c3) bundle, its spec and the ONE submit.

Round 40: the op-level depth-0 profile on the M6 (which ops take the matmul class) - a PROFILE round: the node-profile
instrumentation patch, no performance patch, no verdict. Part A of record/FLEET.md ("Round 40 ... round c3") is registered
BEFORE the spec; the local gate r34-local/gate-m6c3 passed first (the patch compiles on top of the c6 patch; the NODEPROF
records reach the job log).

The bundle: the standing bundle a09550286976 (the dir is its tar: 36 files) + dspark-nodeprof.patch LAST (the patch of the
op-level bundle e00741379c76; sha256 asserted) + the run_ab_sync.sh of e00741379c76 (= the a09550286976 harness plus exactly
the two NODEPROF dump lines, asserted line by line). Everything else byte-identical. The tar.xz is rebuilt (USTAR, regular
files), base64, chunks of 11000 chars; the bundle id = sha256(b64)[:12]; round-trip verified.
The spec: the round-39 spec (recovery-src/specs/m6bns-c2-m6b.json) with exactly these differences, each asserted: the name,
flags.candidate, flags.bundle_digest, INKLING2_CANDIDATE, INKLING2_SWEEP_EXTRA (the node arm, command and env),
INKLING2_PATCHES (+ dspark-nodeprof.patch, command and env), the BUNDLE chunks. Both M6 nodes (tools/m6_target.py), node_hw M6-24GB.
Dry run by default: builds in memory, prints the bundle id and the facts, writes nothing (no env value is printed).
--write: the bundle dir recovery-src/bundles/<id>/ (with BUNDLE.tar.xz and MANIFEST.json) and the spec ONCE (mode 600).
--submit: submits the spec ONCE with `jy submit`, records recovery-src/m6bns-c3-m6b-submit.json, appends the id to
recovery-src/job-ids-from-page.json. Refuses to run again once the submit record holds a job (never submit a job twice).
"""
import base64
import copy
import hashlib
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from submit_m3uns import IDS, LINE, STATUS   # noqa: E402
import m6_target   # noqa: E402

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
BASE, ESRC = 'a09550286976', 'e00741379c76'
B = os.path.join(ROOT, 'recovery-src/bundles', BASE)
E = os.path.join(ROOT, 'recovery-src/bundles', ESRC)
NP = 'dspark-nodeprof.patch'
NP_SHA = 'a942c5ff59133367aeb407d308c84976175f0ca367e3d8e40713539978b26c26'
GATE = os.path.join(ROOT, 'r34-local/gate-m6c3')
REV = 'c1d8ffcd8c68c0b7666d958433dae934348e8bd9'
CAND = 'm6bns-c3-m6b'
SRC_SPEC = os.path.join(ROOT, 'recovery-src/specs/m6bns-c2-m6b.json')
OUT_SPEC = os.path.join(ROOT, 'recovery-src/specs/m6bns-c3-m6b.json')
REC = os.path.join(ROOT, 'recovery-src/m6bns-c3-m6b-submit.json')
PART_A_HEAD = '## Round 40 - the M6 no-speculation climb (M6B-NS), round c3'
HW = 'M6-24GB'
NODES = m6_target.target_nodes()
X_ENV = 'node:GGML_METAL_C6_DISPATCH=1 GGML_METAL_NODE_PROFILE=8'
DUMP_LINES = ['    echo "RECORDS $b NODEPROF count=$(grep -c "^NODEPROF" "$f" || true)"\n',
              "    dump_tail 'NODEPROF' 700\n"]
EXTRAS = ('run_ab_sync.sh', 'bench_dspark.py', 'timeline_collect.py', 'class_collect.py', 'cmd_collect.py', 'archive.txt')


def bare(d):
    return d['spec'] if isinstance(d, dict) and set(d) == {'spec'} else d


def flat(x, pre=''):
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            out.update(flat(v, pre + k + '.'))
        return out
    return {pre[:-1]: json.dumps(x, sort_keys=True) if isinstance(x, list) else x}


def build():
    """The new bundle in memory; every input asserted. Returns a dict."""
    # (1) the standing bundle: the dir is its tar
    with tarfile.open(os.path.join(B, 'BUNDLE.tar.xz'), 'r:xz') as tf:
        members = tf.getmembers()
        files = {m.name: (m.mode, m.mtime, tf.extractfile(m).read()) for m in members}
        order = [m.name for m in members]
    assert len(order) == len(files) == 36 and all(m.isfile() for m in members), len(files)
    for name in files:
        p = os.path.join(B, name)
        assert os.path.isfile(p) and open(p, 'rb').read() == files[name][2], 'the base bundle dir differs from its tar: ' + name
    ds = [n for n in order if n.startswith('dspark-')]
    assert len(ds) == 16 and ds[-2:] == ['dspark-c6-dispatch.patch', 'dspark-c8-layout.patch'] and NP not in files
    assert all(n in files for n in EXTRAS) and sum(1 for n in order if n[:4].isdigit()) == 14
    assert hashlib.sha256(files['dspark-c6-dispatch.patch'][2]).hexdigest()[:16] == '3a7766a382192f05'
    # (2) the harness of the op-level bundle: the base harness plus exactly the two NODEPROF dump lines
    with tarfile.open(os.path.join(E, 'BUNDLE.tar.xz'), 'r:xz') as tf:
        ef = {m.name: tf.extractfile(m).read() for m in tf.getmembers()}
    eh = open(os.path.join(E, 'run_ab_sync.sh'), 'rb').read()
    assert eh == ef['run_ab_sync.sh'], 'the e00741379c76 harness on disk differs from its tar'
    hl = eh.decode('utf-8').splitlines(keepends=True)
    assert all(hl.count(d) == 1 for d in DUMP_LINES), 'the two NODEPROF dump lines'
    stripped = ''.join(l for l in hl if l not in DUMP_LINES).encode('utf-8')
    assert stripped == files['run_ab_sync.sh'][2], 'the harness differs by more than the two NODEPROF dump lines'
    assert all(ef[n] == files[n][2] for n in EXTRAS if n != 'run_ab_sync.sh'), 'the bench or a collector differs'
    # (3) the patch
    nd = open(os.path.join(E, NP), 'rb').read()
    assert nd == ef[NP] and hashlib.sha256(nd).hexdigest() == NP_SHA, 'the node-profile patch is not the gated one'
    nt = nd.decode('utf-8')
    touched = sorted({l.split(' b/', 1)[1] for l in nt.split('\n') if l.startswith('diff --git ')})
    assert touched == ['ggml/src/ggml-metal/ggml-metal-context.m'], touched
    assert sum(1 for l in nt.split('\n') if l.startswith('@@ ')) == 3, 'the patch is not the three hunks'
    assert 'GGML_METAL_NODE_PROFILE' in nt and 'NODEPROF_DUMP' in nt and 'TEMP-DEBUG' not in nt and nt.endswith('\n')
    # (4) the gate: the same harness and the same patch; the harness rc=0; the verdict PASS (its own log)
    gl = open(os.path.join(GATE, 'correctness.log'), errors='replace').read()
    vl = open(os.path.join(GATE, 'verdict-c3.log'), errors='replace').read()
    hsha = hashlib.sha256(eh).hexdigest()
    start = [l for l in gl.split('\n') if l.startswith('r40-c3-local-gate: start ')]
    assert len(start) == 1 and ('harness %s' % hsha) in start[0] and ('nodeprof %s' % NP_SHA) in start[0] and 'patches: 17' in start[0], 'the gate start line'
    ends = re.findall(r'r40-c3-local-gate: harness rc=(\d+) end (\S+)', gl)
    assert len(ends) == 1 and ends[0][0] == '0' and gl.count('] done (failed arms: 0)') == 1, 'the harness run'
    assert vl.count('GATE VERDICT PASS') == 1 and vl.rstrip().endswith('verdict rc=0') and 'FATAL' not in vl, 'the verdict log'
    gstart = re.search(r'start (\S+)', start[0]).group(1)
    # (5) the new tar: the base order, the node-profile patch appended
    order2 = order + [NP]
    content = {n: (files[n][0], files[n][2]) for n in order}
    content['run_ab_sync.sh'] = (files['run_ab_sync.sh'][0], eh)
    content[NP] = (0o644, nd)
    mt = {n: files[n][1] for n in order}
    mt[NP] = int(os.stat(os.path.join(E, NP)).st_mtime)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:xz', format=tarfile.USTAR_FORMAT) as tf:
        for name in order2:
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
        assert [m.name for m in ms] == order2
        assert all(tf.extractfile(m).read() == content[m.name][1] and m.mode == content[m.name][0] for m in ms)
    assert len(order2) == 37 and bid not in (BASE, ESRC, '1f27d40bb9c0', 'e56817b4c437')
    return dict(order=order, order2=order2, content=content, tar_bytes=tar_bytes, bid=bid, chunks=chunks, hsha=hsha,
                gstart=gstart, gend=ends[0][1], last=len(chunks[-1]))


def derive_spec(src, bb):
    assert src['name'] == 'skippy-inkling2-m6bns-c2-m6b-' + BASE and src['priority'] == 50 and src['retries'] == 0
    assert src['target'] == {'executor': 'lab', 'nodes': list(NODES), 'num_nodes': 1, 'spot': False}
    assert src['budget']['max_duration_s'] == 14400
    fl = src['runtime']['flags']
    assert fl['node_hw'] == HW and fl['bundle_digest'] == BASE and fl['candidate'] == 'm6bns-c2-m6b'
    env = src['runtime']['env']
    rev = src['runtime']['workspace']['repos'][0]['rev']
    assert rev == REV and env['JIANYANG_COMMIT'] == rev
    pl_old = env['INKLING2_PATCHES'].split()
    assert len(pl_old) == 16 and len(set(pl_old)) == 16 and pl_old[-2:] == ['dspark-c6-dispatch.patch', 'dspark-c8-layout.patch']
    chunks = sorted((int(k[7:]), v) for k, v in env.items() if k.startswith('BUNDLE_'))
    assert [i for i, _ in chunks] == list(range(1, 12)) and hashlib.sha256(''.join(v for _, v in chunks).encode()).hexdigest()[:12] == BASE
    assert env['INKLING2_NEW_ENV'] == 'kept:GGML_METAL_C6_DISPATCH=1' and env['INKLING2_OLD_ENV'] == '' and env['INKLING2_AB_ENV_ONLY'] == '0'
    assert env['INKLING2_DEPTH_SWEEP'] == '0' and env['INKLING2_SWEEP'] == '0' and env['INKLING2_AB_D0'] == '1'
    assert env['INKLING2_SWEEP_EXTRA_DEPTH'] == '0' and env['INKLING2_SWEEP_ROUNDS'] == '3' and env['INKLING2_REPS'] == '3'
    assert env['INKLING2_ARM_REPS'] == '6' and env['INKLING2_CTX'] == '4096'
    assert all(n in env['INKLING2_PATCHES'] for n in bb['order2'] if n.startswith('dspark-') and n != NP), 'the spec patch list differs from the bundle'
    s = copy.deepcopy(src)
    s['name'] = 'skippy-inkling2-%s-%s' % (CAND, bb['bid'])
    s['runtime']['flags']['candidate'] = CAND
    s['runtime']['flags']['bundle_digest'] = bb['bid']
    L = s['runtime']['command'].split('\n')

    def setline(key, val):
        idx = [j for j, l in enumerate(L) if l.startswith('export %s=' % key)]
        assert len(idx) == 1, (key, idx)
        L[idx[0]] = 'export %s="%s"' % (key, val)

    pl = env['INKLING2_PATCHES'] + ' ' + NP
    setline('INKLING2_CANDIDATE', CAND)
    setline('INKLING2_SWEEP_EXTRA', X_ENV)
    setline('INKLING2_PATCHES', pl)
    rest = [l for l in L if not l.startswith('export INKLING2_')]
    assert not any(('BUNDLE' in l) or (BASE in l) or ('cls:' in l) or ('pipe:' in l) or ('m6bns-c2' in l) for l in rest), 'a non-export command line names the old bundle, arms or candidate'
    assert L.count('bash "$WORK/run_ab_sync.sh"') == 1 and L[-2:] == ['exit $rc', '']   # the command ends with one newline
    s['runtime']['command'] = '\n'.join(L)
    e = s['runtime']['env']
    for k in list(e):
        if k.startswith('BUNDLE_'):
            del e[k]
    for i, c in enumerate(bb['chunks'], 1):
        e['BUNDLE_%d' % i] = c
    e['INKLING2_CANDIDATE'] = CAND
    e['INKLING2_SWEEP_EXTRA'] = X_ENV
    e['INKLING2_PATCHES'] = pl
    exps = dict(line[len('export '):].split('=', 1) for line in s['runtime']['command'].split('\n') if line.startswith('export INKLING2_'))
    assert all(e[k] == v.strip('"') for k, v in exps.items() if k in e), 'the new exports differ from the new env'
    a, b = flat(src), flat(s)
    bundles = {k for k in set(a) | set(b) if k.startswith('runtime.env.BUNDLE_')}
    assert set(a) - bundles <= set(b) and not (set(b) - set(a) - bundles), sorted(set(b) - set(a) - bundles)
    changed = {k for k in a if k not in bundles and a[k] != b[k]} | {k for k in b if k not in bundles and a.get(k) != b[k]}
    want = {'name', 'runtime.command', 'runtime.flags.candidate', 'runtime.flags.bundle_digest', 'runtime.env.INKLING2_CANDIDATE',
            'runtime.env.INKLING2_SWEEP_EXTRA', 'runtime.env.INKLING2_PATCHES'}
    assert changed == want, sorted(changed ^ want)
    joined = ''.join(v for _, v in sorted((int(k[len('runtime.env.BUNDLE_'):]), b[k]) for k in bundles if k in b))
    assert hashlib.sha256(joined.encode()).hexdigest()[:12] == bb['bid'] and sum(1 for k in b if k.startswith('runtime.env.BUNDLE_')) == len(bb['chunks']), 'the chunks are not the bundle'
    with tempfile.NamedTemporaryFile('w', suffix='.sh', delete=False) as tf:
        tf.write(s['runtime']['command'])
        tname = tf.name
    try:
        r = subprocess.run(['bash', '-n', tname], capture_output=True, text=True)
    finally:
        os.unlink(tname)
    assert r.returncode == 0 and r.stderr == '', ('bash -n', r.returncode, r.stderr[:200])
    return s


def write_bundle(bb, s):
    bdir = os.path.join(ROOT, 'recovery-src/bundles', bb['bid'])
    assert not os.path.exists(bdir), 'bundle dir already exists: ' + bdir
    os.mkdir(bdir, 0o700)
    for n in os.listdir(B):
        if n in ('BUNDLE.tar.xz', 'MANIFEST.json'):
            continue
        assert os.path.isfile(os.path.join(B, n)), n
        shutil.copy2(os.path.join(B, n), os.path.join(bdir, n))
    shutil.copy2(os.path.join(E, 'run_ab_sync.sh'), os.path.join(bdir, 'run_ab_sync.sh'))
    shutil.copy2(os.path.join(E, NP), os.path.join(bdir, NP))
    with open(os.path.join(bdir, 'BUNDLE.tar.xz'), 'wb') as f:
        f.write(bb['tar_bytes'])
    tb = open(os.path.join(bdir, 'BUNDLE.tar.xz'), 'rb').read()
    assert tb == bb['tar_bytes'] and hashlib.sha256(base64.b64encode(tb)).hexdigest()[:12] == bb['bid']
    with tarfile.open(fileobj=io.BytesIO(tb), mode='r:xz') as tf:
        for m in tf.getmembers():
            assert open(os.path.join(bdir, m.name), 'rb').read() == tf.extractfile(m).read(), 'the new dir differs from its tar: ' + m.name
    man = {
        'bundle': bb['bid'], 'derived_from': BASE, 'round': 'm6bns-c3', 'candidate': CAND, 'job_name': s['name'], 'job': None,
        'patch_change': [NP], 'nodeprof_patch_sha256': NP_SHA, 'patch_hunks': 3, 'patch_file': 'ggml/src/ggml-metal/ggml-metal-context.m',
        'harness_change': 'the run_ab_sync.sh of e00741379c76: the a09550286976 harness plus exactly the two NODEPROF dump lines (RECORDS NODEPROF count, dump_tail NODEPROF 700)',
        'harness_sha256': bb['hsha'], 'base_harness_sha256': hashlib.sha256(bb['content']['run_ab_sync.sh'][1]).hexdigest(),
        'files': bb['order2'], 'digests': {'sha256_b64': hashlib.sha256(bb['b64'].encode()).hexdigest() if 'b64' in bb else None,
                                           'sha256_xz': hashlib.sha256(tb).hexdigest()},
        'chunks': len(bb['chunks']), 'queue_sha256': {n: hashlib.sha256(bb['content'][n][1]).hexdigest() for n in bb['order2']},
        'gate_log': 'r34-local/gate-m6c3/correctness.log', 'gate_verdict_log': 'r34-local/gate-m6c3/verdict-c3.log',
        'gate_start': bb['gstart'], 'gate_end': bb['gend'], 'gate_checkout': '3a2869ed4302202e4014206653fa051091a9fd1b',
        'gate_note': 'the harness ran once; its first verdict run crashed on three defects of the verdict script itself (fixed in run.sh and the standalone verdict.py) and the verdict was re-run from the same files',
        'rev': REV, 'part_a_heading': PART_A_HEAD, 'env_arm': X_ENV, 'new_env': 'kept:GGML_METAL_C6_DISPATCH=1',
        'reading_tool': 'tools/m6bns_nodeprof.py 3', 'profile_round': 'no performance patch, no verdict; the standing number does not move',
    }
    man['digests']['sha256_b64'] = hashlib.sha256(base64.b64encode(tb)).hexdigest()
    with open(os.path.join(bdir, 'MANIFEST.json'), 'w') as f:
        f.write(json.dumps(man, indent=1, sort_keys=True) + '\n')
    assert json.load(open(os.path.join(bdir, 'MANIFEST.json')))['bundle'] == bb['bid']
    assert sorted(os.listdir(bdir)) == sorted(bb['order2'] + ['BUNDLE.tar.xz', 'MANIFEST.json'])
    return bdir


def main():
    args = [a for a in sys.argv[1:] if a in ('--write', '--submit')]
    assert args == [] or args == ['--write'] or args == ['--submit'] or args == ['--write', '--submit'], __doc__
    write, submit = '--write' in args, '--submit' in args
    bb = build()
    src = bare(json.load(open(SRC_SPEC)))
    s = derive_spec(src, bb)
    txt = json.dumps(s, indent=1, sort_keys=True) + '\n'
    sha = hashlib.sha256(txt.encode()).hexdigest()
    fle = open(ROOT + '/record/FLEET.md', encoding='utf-8').read()
    print('bundle %s: %d files (the a09550286976 order + dspark-nodeprof.patch last; harness sha256 %s = the base harness + the two NODEPROF dump lines); '
          'tar.xz %d B, %d chunks (last %d); gate %s - %s, verdict PASS; spec %s sha256 %s | %s | nodes %s | node_hw %s | priority %d | rev %s | 17 patches'
          % (bb['bid'], len(bb['order2']), bb['hsha'][:16], len(bb['tar_bytes']), len(bb['chunks']), bb['last'], bb['gstart'], bb['gend'],
             os.path.basename(OUT_SPEC), sha[:16], s['name'], NODES, HW, s['priority'], REV[:8]))
    if not write and not submit:
        print('dry run OK - nothing written (Part A "Round 40" registered: %s); re-run with --write, then --submit'
              % (fle.count(PART_A_HEAD) == 1))
        return 0
    assert fle.count(PART_A_HEAD) == 1, 'Part A "Round 40" must be registered first'
    bdir = os.path.join(ROOT, 'recovery-src/bundles', bb['bid'])
    if write:
        if not os.path.exists(bdir):
            write_bundle(bb, s)
        else:
            assert sorted(os.listdir(bdir)) == sorted(bb['order2'] + ['BUNDLE.tar.xz', 'MANIFEST.json']), 'the bundle dir differs'
            assert hashlib.sha256(base64.b64encode(open(os.path.join(bdir, 'BUNDLE.tar.xz'), 'rb').read())).hexdigest()[:12] == bb['bid']
        if os.path.exists(OUT_SPEC):
            assert bare(json.load(open(OUT_SPEC))) == s, 'the existing spec file differs from the derived spec'
        else:
            fd = os.open(OUT_SPEC, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, 'w', encoding='utf-8') as f:
                f.write(txt)
            assert stat.S_IMODE(os.stat(OUT_SPEC).st_mode) == 0o600 and bare(json.load(open(OUT_SPEC))) == s
        print('written: bundle dir %s | spec %s (mode 600) | command %d lines | seven differences from the round-39 spec, asserted'
              % (os.path.relpath(bdir, ROOT), os.path.basename(OUT_SPEC), len(s['runtime']['command'].split('\n'))))
    if not submit:
        return 0
    assert os.path.exists(OUT_SPEC) and bare(json.load(open(OUT_SPEC))) == s, 'the spec file must exist and equal the derived spec'
    if os.path.exists(REC):
        done = json.load(open(REC))
        assert done.get('job'), 'a submit record without a job id: read it before doing anything'
        print('RECORD EXISTS: %s status %s - never submit a job twice; a re-run is `jy rerun %s`' % (done['job'], done.get('status'), done['job']))
        return 0
    tmp = '/tmp/m6bns-c3-m6b-submit.json'
    with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'w') as f:
        json.dump({'spec': s}, f)
    os.chmod(tmp, 0o600)
    assert stat.S_IMODE(os.stat(tmp).st_mode) == 0o600
    log = '/tmp/m6bns-c3-m6b-submit.log'
    with open(log, 'w') as lf:
        os.chmod(log, 0o600)
        home = os.path.expanduser('~')
        r = subprocess.run(['jy', 'submit', tmp], stdout=lf, stderr=subprocess.STDOUT,
                           env=dict(os.environ, PATH='/opt/homebrew/bin:/usr/local/bin:' + home + '/.local/bin:' + home + '/.cargo/bin:' + os.environ.get('PATH', '')))
    out_txt = open(log, errors='replace').read()
    m, st = LINE.search(out_txt), STATUS.search(out_txt)
    out = {'round': 40, 'campaign': 'M6B-NS', 'candidate': 'round 40 c3: the op-level depth-0 PROFILE on the M6 (the node-profile instrumentation; no performance patch, no verdict)',
           'job': m.group(1) if m else None, 'status': st.group(1) if st else None,
           'note_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
           'spec': 'recovery-src/specs/m6bns-c3-m6b.json', 'spec_sha256': sha, 'derived_from': 'recovery-src/specs/m6bns-c2-m6b.json',
           'bundle': bb['bid'], 'bundle_dir': 'recovery-src/bundles/' + bb['bid'], 'harness_sha256': bb['hsha'], 'nodeprof_patch_sha256': NP_SHA,
           'differences': ['name', 'INKLING2_CANDIDATE', 'INKLING2_SWEEP_EXTRA (command and env)', 'INKLING2_PATCHES (command and env)',
                           'the BUNDLE chunks', 'flags.candidate', 'flags.bundle_digest'],
           'reading_tool': 'tools/m6bns_nodeprof.py 3'}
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
