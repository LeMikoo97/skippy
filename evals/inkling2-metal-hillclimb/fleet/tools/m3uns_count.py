#!/usr/bin/python3
"""m3uns_count.py - reduce a server log that carries the kept set's own counting switch (SKIPPY_OPUNFUSED=1,
dspark-unfused.patch) to PER-COMPUTE dispatch counts: per op and per shape.

usage: m3uns_count.py <server log> [--shapes OP,OP,...] [--json <out file>] [--quiet]
The Metal backend prints one CUMULATIVE line per compute:  `OPUNFUSED | <OP>=<total> [a x b x c x d]=<count> ...`.
Every op that reached its own dispatch (res == 1 in ggml_metal_op_encode; noops excluded by the counter itself)
adds one to its op and its shape. This tool diffs consecutive lines, so each compute becomes one step with its own
per-op / per-shape counts, groups the steps by signature (the decode steps of one graph share one signature) and
prints the signatures largest-first. Graph facts only: nothing here is a timing measurement.
Self-test: m3uns_count.py --self-test
"""
import collections
import hashlib
import json
import re
import sys

LINE = re.compile(r'^OPUNFUSED \| (.*)$')
ITEM = re.compile(r'([A-Z_0-9]+)=(\d+)((?: \[\d+x\d+x\d+x\d+\]=\d+)*)')
SHAPE = re.compile(r' \[(\d+x\d+x\d+x\d+)\]=(\d+)')


def parse(line):
    """'CPY=337 [2x1x1x1]=64 ... | CONCAT=...' -> {op: [total, {shape: count}]} or None for a non-count line."""
    m = LINE.match(line.rstrip('\n'))
    if not m:
        return None
    ops = {}
    for op, total, shapes in ITEM.findall(m.group(1)):
        sh = {s: int(c) for s, c in SHAPE.findall(shapes)}
        ops[op] = [int(total), sh]
    return ops


def diff(prev, cur):
    """Per-op / per-shape increments of one compute (prev may be None for the first compute)."""
    out = {}
    for op, (total, sh) in cur.items():
        pt, psh = (prev or {}).get(op, [0, {}])
        dt = total - pt
        d = {s: c - psh.get(s, 0) for s, c in sh.items() if c - psh.get(s, 0)}
        if dt < 0 or any(v < 0 for v in d.values()) or sum(d.values()) != dt:
            raise SystemExit('non-cumulative or inconsistent OPUNFUSED line for %s (total delta %d, shapes %r)' % (op, dt, d))
        if dt:
            out[op] = [dt, d]
    return out


def steps(path):
    st, prev = [], None
    with open(path, errors='replace') as f:
        for n, line in enumerate(f, 1):
            cur = parse(line)
            if cur is None:
                continue
            st.append((n, diff(prev, cur)))
            prev = cur
    return st


def signature(step):
    return ' ; '.join('%s=%d%s' % (op, t, ''.join('[%s]=%d' % (s, c) for s, c in sorted(sh.items()))) for op, (t, sh) in sorted(step.items()))


def reduce_log(path):
    st = steps(path)
    groups = collections.OrderedDict()   # signature -> [first line, count, step]
    for n, s in st:
        k = signature(s)
        g = groups.setdefault(k, [n, 0, s])
        g[1] += 1
    return st, groups


def show(path, shapes, quiet):
    st, groups = reduce_log(path)
    print('computes %d, distinct signatures %d' % (len(st), len(groups)))
    order = sorted(groups.values(), key=lambda g: -g[1])
    for rank, (first, count, s) in enumerate(order[:6], 1):
        tot = sum(t for t, _ in s.values())
        print('signature %d: %d computes (first at log line %d), %d dispatched ops per compute, %d ops' % (rank, count, first, tot, len(s)))
        if quiet:
            continue
        for op, (t, sh) in sorted(s.items(), key=lambda kv: -kv[1][0]):
            nsh = len(sh)
            print('  %-22s %5d  %2d shape%s' % (op, t, nsh, '' if nsh == 1 else 's'))
            if op in shapes or '*' in shapes:
                for k, c in sorted(sh.items(), key=lambda kv: -kv[1]):
                    print('      %-26s %4d' % (k, c))
    return st, groups


def main(argv):
    if '--self-test' in argv:
        return self_test()
    if len(argv) < 2:
        print(__doc__)
        return 2
    shapes = set()
    quiet = '--quiet' in argv
    jout = None
    a = argv[1:]
    while a:
        x = a.pop(0)
        if x == '--shapes':
            shapes = set(a.pop(0).split(','))
        elif x == '--json':
            jout = a.pop(0)
    st, groups = show(argv[1], shapes, quiet)
    if jout:
        order = sorted(groups.values(), key=lambda g: -g[1])
        json.dump({'source_sha256': hashlib.sha256(open(argv[1], 'rb').read()).hexdigest(), 'computes': len(st),
                   'signatures': [{'computes': c, 'first_log_line': n, 'per_op': {op: [t, sh] for op, (t, sh) in s.items()}}
                                  for n, c, s in order]}, open(jout, 'w'), indent=1, sort_keys=True)
        print('json written: %s' % jout)
    return 0


def self_test():
    log = [
        'load: model bytes 1\n',
        'OPUNFUSED | MUL_MAT=3 [64x1x1x1]=3\n',
        'OPUNFUSED | MUL_MAT=6 [64x1x1x1]=6 | CPY=2 [8x1x1x1]=2\n',        # compute 2: +3 MM, +2 CPY
        'OPUNFUSED | MUL_MAT=10 [64x1x1x1]=9 [1024x1x1x1]=1 | CPY=3 [8x1x1x1]=2 [4x1x1x1]=1\n',  # compute 3: a new MM shape
        'OPUNFUSED | MUL_MAT=14 [64x1x1x1]=12 [1024x1x1x1]=2 | CPY=4 [8x1x1x1]=2 [4x1x1x1]=2\n',
        'OPUNFUSED | MUL_MAT=18 [64x1x1x1]=15 [1024x1x1x1]=3 | CPY=5 [8x1x1x1]=2 [4x1x1x1]=3\n',
    ]
    import tempfile, os
    fd, p = tempfile.mkstemp(suffix='.log')
    with os.fdopen(fd, 'w') as f:
        f.writelines(log)
    try:
        st, groups = reduce_log(p)
        assert len(st) == 5 and [sum(t for t, _ in s.values()) for _, s in st] == [3, 5, 5, 5, 5], [signature(s) for _, s in st]
        assert [g[1] for g in groups.values()] == [1, 1, 3], 'the three identical decode steps must share one signature'
        top = max(groups.values(), key=lambda g: g[1])
        assert top[2] == {'MUL_MAT': [4, {'64x1x1x1': 3, '1024x1x1x1': 1}], 'CPY': [1, {'4x1x1x1': 1}]}, top[2]
        bad = tempfile.mkstemp(suffix='.log')[1]
        open(bad, 'w').write('OPUNFUSED | CPY=5 [8x1x1x1]=5\nOPUNFUSED | CPY=4 [8x1x1x1]=4\n')
        try:
            reduce_log(bad)
            raise AssertionError('a shrinking cumulative line must be refused')
        except SystemExit as e:
            assert 'non-cumulative' in str(e)
    finally:
        os.unlink(p)
        os.unlink(bad)
    print('m3uns_count.py self-test: 4 cases pass')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
