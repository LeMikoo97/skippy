#!/usr/bin/python3
"""m3uns_chain_census.py - a POSITIONAL chain census of the decode graph listing (graph facts only, no timing).

usage: m3uns_chain_census.py <decode-graph.txt> [--ops OP,OP,...] [--top N] [--json <out file>] [--self-test]
The listing (the server's graph dump) prints one line per Metal node `idx | OP | name (size) | backend | <- source : op | ...`
and lists no view, reshape or permute node: those appear only as a type name in another line. So a node's producer is the
nearest earlier listed row its first source names (by name prefix; the dump truncates names), its reader the nearest later
listed row that names it - both within an idx window, since a listed idx steps by two when one view sits between.
For every node whose op is in --ops (default: the small ops of the c6-ON table) the triple (producer op, op, reader op)
is counted; a producer or reader not found in the window is 'none'. Heuristic by construction: it finds the DOMINANT
neighbourhoods to choose a fusion family, it is not a proof of the graph's edges.
Self-test: m3uns_chain_census.py --self-test
"""
import collections
import hashlib
import json
import re
import sys

ROW = re.compile(r'^\s*(\d+) \| ([A-Z_0-9]+)\s+\| (.*?) \| (\S+) \| <- (.*)$')
SIZE = re.compile(r'^(.*?)\s*\((\d+K?)\)$')
DEFAULT = ('CONT', 'CONCAT', 'ADD', 'MUL', 'RMS_NORM', 'SOFT_MAX', 'CPY', 'PAD', 'SUB', 'GET_ROWS', 'SCALE')
WINDOW = 5      # idx distance within which a producer or reader is looked for
PREFIX = 9      # characters of a truncated name that must agree


def parse(path):
    rows = []
    with open(path, errors='replace') as f:
        for line in f:
            m = ROW.match(line.rstrip('\n'))
            if not m:
                continue
            nm = SIZE.match(m.group(3).strip())
            name = (nm.group(1) if nm else m.group(3)).strip()
            srcs = [s.strip().split(' : ')[0].strip() for s in m.group(5).split('|')]
            rows.append((int(m.group(1)), m.group(2), name, srcs))
    return rows


def find(rows, k, name, step):
    """The row at k +- step*i whose name agrees with `name` (prefix), while the idx stays within WINDOW of rows[k]."""
    i = k
    while True:
        i += step
        if i < 0 or i >= len(rows):
            return None
        if abs(rows[i][0] - rows[k][0]) > WINDOW:
            return None
        n = min(PREFIX, len(name), len(rows[i][2]))
        if n >= 4 and name[:n] == rows[i][2][:n]:
            return rows[i]


def producer(rows, k):
    """The row that produced rows[k]'s first source, else the nearest earlier row in the window."""
    r = rows[k]
    if r[3]:
        s = find(rows, k, r[3][0], -1)
        if s is not None and s is not r:
            return s
    return rows[k - 1] if k > 0 and r[0] - rows[k - 1][0] <= WINDOW else None


def reader(rows, k):
    """The nearest later row in the window that names rows[k] among its sources, else None."""
    r = rows[k]
    i = k
    while True:
        i += 1
        if i >= len(rows) or rows[i][0] - r[0] > WINDOW:
            return None
        for s in rows[i][3]:
            n = min(PREFIX, len(s), len(r[2]))
            if n >= 4 and s[:n] == r[2][:n]:
                return rows[i]


def census(rows, ops):
    trip = collections.Counter()
    detail = collections.Counter()
    for k, r in enumerate(rows):
        if r[1] not in ops:
            continue
        p, q = producer(rows, k), reader(rows, k)
        key = ((p[1] if p else 'none'), r[1], (q[1] if q else 'none'))
        trip[key] += 1
        size = re.search(r'\((\d+K?)\)', '')  # placeholder: the size is read again below
        detail[(key, r[2][:12])] += 1
    return trip, detail


def self_test():
    import os
    import tempfile
    log = [
        '# idx | op | name (size) | backend | <- sources (name : op)',
        '  193 | MUL_MAT      | node_193 (0K) | MTL0 | <- node_192 : CONCAT | blk.1.attn_res_query : ?',
        '  194 | SOFT_MAX     | node_194 (0K) | MTL0 | <- node_193 : MUL_MAT',
        '  196 | CONT         | (transposed) (cont) (18K) | MTL0 | <- (transposed) : CONT',
        '  197 | MUL_MAT      | node_197 (9K) | MTL0 | <- node_194 : SOFT_MAX | (transposed) (cont : CONT',
        '  199 | CONT         | (view) (cont) (9K) | MTL0 | <- (view) : CONT',
        '  201 | RMS_NORM     | norm-1 (9K) | MTL0 | <- (view) (cont) (resh : ?',
        '  202 | MUL          | node_202 (9K) | MTL0 | <- norm-1 : RMS_NORM | blk.1.attn_norm.weig : ?',
        '',
    ]
    fd, p = tempfile.mkstemp(suffix='.txt')
    with os.fdopen(fd, 'w') as f:
        f.write('\n'.join(log))
    try:
        rows = parse(p)
        assert [r[0] for r in rows] == [193, 194, 196, 197, 199, 201, 202], rows
        assert rows[3][2] == 'node_197' and rows[3][3] == ['node_194', '(transposed) (cont'], rows[3]
        k = [i for i, r in enumerate(rows) if r[0] == 199][0]
        assert producer(rows, k)[0] == 197, producer(rows, k)
        assert reader(rows, k)[0] == 201, reader(rows, k)
        k = [i for i, r in enumerate(rows) if r[0] == 196][0]
        assert reader(rows, k)[0] == 197, reader(rows, k)
        trip, _ = census(rows, DEFAULT)
        assert trip[('MUL_MAT', 'CONT', 'RMS_NORM')] == 1 and trip[('MUL_MAT', 'SOFT_MAX', 'MUL_MAT')] == 1, trip
    finally:
        os.unlink(p)
    print('m3uns_chain_census.py: self-test OK')
    return 0


def main(argv):
    if '--self-test' in argv:
        return self_test()
    if len(argv) < 2:
        print(__doc__)
        return 2
    a = argv[1:]
    ops, top, jout = set(DEFAULT), 30, None
    while a:
        x = a.pop(0)
        if x == '--ops':
            ops = set(a.pop(0).split(','))
        elif x == '--top':
            top = int(a.pop(0))
        elif x == '--json':
            jout = a.pop(0)
    rows = parse(argv[1])
    trip, detail = census(rows, ops)
    print('listed rows %d; census of %d node(s) in %s' % (len(rows), sum(trip.values()), ','.join(sorted(ops))))
    for (p, o, q), c in trip.most_common(top):
        names = collections.Counter({d[1]: n for d, n in detail.items() if d[0] == (p, o, q)}).most_common(2)
        print('%5d  %-10s -> %-9s -> %-10s   names: %s' % (c, p, o, q, ', '.join('%s x%d' % x for x in names)))
    if jout:
        json.dump({'source_sha256': hashlib.sha256(open(argv[1], 'rb').read()).hexdigest(), 'listed_rows': len(rows),
                   'ops': sorted(ops), 'window': WINDOW, 'prefix': PREFIX,
                   'triples': [{'producer': p, 'op': o, 'reader': q, 'count': c} for (p, o, q), c in trip.most_common()]},
                  open(jout, 'w'), indent=1)
        print('json written: %s' % jout)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
