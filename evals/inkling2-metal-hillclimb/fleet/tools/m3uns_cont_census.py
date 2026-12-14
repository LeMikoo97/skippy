#!/usr/bin/python3
"""m3uns_cont_census.py - per CONT node of ONE decode step, whether its source is already contiguous (a no-op copy) or strided.

Reads a server log written with GGML_METAL_GRAPH_DEBUG=2 (the Metal encoder prints one line per encoded node, then the type,
shape and strides of every source; the number after the strides IS ggml_is_contiguous(src) - printed by the backend itself).
usage: m3uns_cont_census.py <server log> [--step last] [--json <out file>] [--detail]
A decode step starts at a `node[0]` line whose op is GET_ROWS (the embedding lookup is node 0 of the decode graph); the
census reads ONE step (default: the last). Graph facts only: nothing here is a timing. Prints counts, never a tokens/s.
Self-test: m3uns_cont_census.py --self-test
"""
import collections
import json
import re
import sys

NODE = re.compile(r'node\[\s*(\d+)\] - (\S+)\s+(.*?)\s*$')
SRC = re.compile(r'(src[0-3]|node) -\s+(\S+) \[([^\]]*)\] \[([^\]]*)\], (\d), ?(.*)$')


def nums(s):
    return [int(x) for x in s.split(',')]


def parse(lines):
    """-> list of steps; a step is a list of nodes {idx, op, name, src0: {type, ne, nb, contig, name} | None, node_ne}"""
    steps, cur, last = [], None, None
    for ln, raw in enumerate(lines, 1):
        m = re.search(r'ggml_metal_op_encode_impl: (.*)$', raw)
        if not m:
            continue
        s = m.group(1)
        mn = NODE.match(s)
        if mn:
            idx, op, name = int(mn.group(1)), mn.group(2), mn.group(3).replace('(concurrent)', '').strip()
            if idx == 0 and op == 'GET_ROWS':
                cur = []
                steps.append(cur)
            if cur is None:
                continue
            last = {'idx': idx, 'op': op, 'name': name, 'src0': None, 'node_ne': None}
            cur.append(last)
            continue
        ms = SRC.match(s)
        if ms and last is not None:
            kind, typ, ne, nb, cg, name = ms.groups()
            d = {'type': typ, 'ne': nums(ne), 'nb': nums(nb), 'contig': int(cg), 'name': name}
            if kind == 'node':
                last['node_ne'] = d['ne']
            elif kind == 'src0':
                last['src0'] = d
    return steps


def census(step):
    out = {'nodes': len(step), 'ops': dict(collections.Counter(n['op'] for n in step)), 'cont': []}
    for n in step:
        if n['op'] != 'CONT':
            continue
        s0 = n['src0']
        if s0 is None:
            out['cont'].append({'name': n['name'], 'size': None, 'contig': None, 'src': None})
            continue
        ne = s0['ne']
        nel = ne[0] * ne[1] * (ne[2] if len(ne) > 2 else 1) * (ne[3] if len(ne) > 3 else 1)
        out['cont'].append({'name': n['name'], 'size': nel, 'contig': s0['contig'], 'src': s0['name'], 'src_ne': ne, 'src_nb': s0['nb'],
                            'dst_ne': n['node_ne']})
    return out


def main():
    if '--self-test' in sys.argv:
        lines = ['x D ggml_metal_op_encode_impl: node[    0] - GET_ROWS     embd (concurrent)',
                 'x D ggml_metal_op_encode_impl: src0 -  f32 [    3,  2304,     1,     1] [ 9216,     4, 27648, 27648], 0,  (transposed)',
                 'x D ggml_metal_op_encode_impl: node[   46] - CONT          (transposed) (cont) (concurrent)',
                 'x D ggml_metal_op_encode_impl: src0 -  f32 [    3,  2304,     1,     1] [ 9216,     4, 27648, 27648], 0,  (transposed)',
                 'x D ggml_metal_op_encode_impl: node -  f32 [    3,  2304,     1,     1] [    4,    12, 27648, 27648], 1,  (transposed) (cont)',
                 'x D ggml_metal_op_encode_impl: node[   48] - CONT          (view) (cont) ',
                 'x D ggml_metal_op_encode_impl: src0 -  f32 [    1,  2304,     1,     1] [    4,     4,  9216,  9216], 1,  (view)',
                 'x D ggml_metal_op_encode_impl: node[    0] - GET_ROWS     embd (concurrent)',
                 'x D ggml_metal_op_encode_impl: node[    0] - RMS_NORM     node_1   (concurrent)',
                 'junk', 'x I something else']
        steps = parse(lines)
        ok = len(steps) == 2 and [len(s) for s in steps] == [3, 2]
        c = census(steps[0])
        ok = ok and c['cont'][0] == {'name': '(transposed) (cont)', 'size': 3 * 2304, 'contig': 0, 'src': '(transposed)', 'src_ne': [3, 2304, 1, 1],
                                     'src_nb': [9216, 4, 27648, 27648], 'dst_ne': [3, 2304, 1, 1]}
        ok = ok and c['cont'][1]['contig'] == 1 and c['cont'][1]['size'] == 2304 and c['ops'] == {'GET_ROWS': 1, 'CONT': 2}
        print('self-test', 'OK' if ok else 'FAIL', 4, 'checks')
        sys.exit(0 if ok else 1)
    path = sys.argv[1]
    steps = parse(open(path, encoding='utf-8', errors='replace').read().split('\n'))
    which = sys.argv.index('--step') + 1 if '--step' in sys.argv else None
    st = steps[-1] if which is None or sys.argv[which] == 'last' else steps[int(sys.argv[which])]
    c = census(st)
    print('steps found', len(steps), '| step read: nodes', c['nodes'], '| CONT nodes', len(c['cont']))
    by = collections.Counter()
    for r in c['cont']:
        by[(r['size'], r['contig'])] += 1
    for (size, cg), n in sorted(by.items(), key=lambda kv: -kv[1]):
        print('  CONT src size %s floats x %d | source contiguous = %s' % (size, n, {1: 'YES (a no-op copy)', 0: 'no (strided)', None: '?'}[cg]))
    noop = sum(n for (size, cg), n in by.items() if cg == 1)
    print('no-op copies (source already contiguous):', noop, '| strided copies:', sum(n for (size, cg), n in by.items() if cg == 0), '| unknown:', sum(n for (size, cg), n in by.items() if cg is None))
    if '--detail' in sys.argv:
        det = collections.Counter((r['name'][:22], r['size'], r['contig'], tuple(r['src_ne']) if r['src_ne'] else None, tuple(r['src_nb']) if r['src_ne'] else None, (r['src'] or '')[:22]) for r in c['cont'])
        for k, n in det.most_common(40):
            print('   %4d x %s' % (n, k))
    if '--json' in sys.argv:
        json.dump({'step_nodes': c['nodes'], 'ops': c['ops'], 'cont': c['cont']}, open(sys.argv[sys.argv.index('--json') + 1], 'w'), indent=1)


if __name__ == '__main__':
    main()
