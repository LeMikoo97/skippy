#!/usr/bin/python3
"""m3uns_graph.py - reduce a server log that carries the scheduler's assignment dump (GGML_SCHED_DEBUG=2 with the
server at -lv 5) to the node listing of ONE graph (default: the LAST graph in the log = the decode graph).

usage: m3uns_graph.py <server log> [--graph last|<n>] [--list <out file>] [--ops CPY,CONT,CONCAT] [--depth N]
Each dumped line is  `<log time> D node #<idx> (<OP>): <name> (<size>) [<backend>] use=<u>,c=<c>: <src name> (<size>) [<backend>] ...`
(the sources are separated by the log-time prefixes). --list writes `idx op name size <- src names` for every node;
--ops prints, for the listed ops, a table of (op, name pattern, source op/name pattern) -> count over one layer's
worth of the graph (--depth N: the N most frequent patterns). Names carry a `-<layer>` or `.<layer>.` index: it is
replaced by `-L` / `.L.` so that the per-layer pattern is visible. Graph facts only: nothing here is a timing.
Self-test: m3uns_graph.py --self-test
"""
import collections
import re
import sys

TIME = re.compile(r'(?:(?<![\w.])\d+\.\d+\.\d+\.\d+ [DIWE] )')
HEAD = re.compile(r'^## SPLIT #0: ')
NODE = re.compile(r'^node #\s*(\d+) \(\s*([A-Z_0-9]+)\):\s*(.*?) \(\s*([\d.]+[KMG]?B?)\s*\) \[\s*(\S+)\s*\] use=(\d+),c=(\d+):(.*)$', re.S)
SRC = re.compile(r'\s*(.*?) \(\s*[\d.]+[KMG]?B?\s*\) \[\s*\S+\s*\]')


def graphs(path):
    """[[node dict, ...], ...] - one list per `## SPLIT #0` heading, nodes of every split in index order."""
    out, cur = [], None
    with open(path, errors='replace') as f:
        for line in f:
            line = line.rstrip('\n')
            if HEAD.match(line):
                cur = []
                out.append(cur)
                continue
            if cur is None or ' node #' not in line:
                continue
            m = NODE.match(TIME.sub('', line))
            if not m:
                continue
            idx, op, name, size, backend, use, compute, rest = m.groups()
            srcs = [s.strip() for s in SRC.findall(TIME.sub(' ', rest)) if s.strip()]
            cur.append({'idx': int(idx), 'op': op, 'name': name.strip(), 'size': size, 'backend': backend.strip(),
                        'use': int(use), 'compute': int(compute), 'srcs': srcs})
    return out


def pattern(name):
    """A tensor name with its layer index generalised: node_123 -> node_, blk.7.x -> blk.L.x, x-7 -> x-L, x-7-3 -> x-L."""
    name = re.sub(r'^(node_|cache_r_l|result-)\d+', r'\1', name)
    name = re.sub(r'\.\d+\.', '.L.', name)
    name = re.sub(r'-\d+(-shrink)?(?=(\.|$))', '-L', name)
    return re.sub(r'-(\d+)-', '-L-', name)


def pick(gs, which):
    if which == 'last':
        return gs[-1]
    return gs[int(which)]


def main(argv):
    if '--self-test' in argv:
        return self_test()
    a = argv[1:]
    if not a:
        print(__doc__)
        return 2
    path, which, list_out, ops, depth = a.pop(0), 'last', None, ('CPY', 'CONT', 'CONCAT'), 14
    while a:
        x = a.pop(0)
        if x == '--graph':
            which = a.pop(0)
        elif x == '--list':
            list_out = a.pop(0)
        elif x == '--ops':
            ops = tuple(a.pop(0).split(','))
        elif x == '--depth':
            depth = int(a.pop(0))
    gs = graphs(path)
    g = pick(gs, which)
    print('graphs %d; graph %s: %d listed nodes (views are not listed), ops: %s' % (
        len(gs), which, len(g), ', '.join('%s %d' % kv for kv in sorted(collections.Counter(n['op'] for n in g).items(), key=lambda kv: -kv[1]))))
    by_name = collections.defaultdict(list)
    for n in g:
        by_name[n['name']].append(n)
    if list_out:
        with open(list_out, 'w') as f:
            f.write('# idx | op | name (size) | backend | <- sources (name : op)\n')
            for n in g:
                s = []
                for sr in n['srcs']:
                    cands = by_name.get(sr) or [x for nm, xs in by_name.items() if nm.startswith(sr) for x in xs]
                    s.append('%s : %s' % (sr, cands[0]['op'] if len(cands) >= 1 else '?'))
                f.write('%5d | %-12s | %s (%s) | %s | <- %s\n' % (n['idx'], n['op'], n['name'], n['size'], n['backend'], ' | '.join(s)))
        print('listing written: %s (%d lines)' % (list_out, len(g) + 1))
    for op in ops:
        c = collections.Counter()
        for n in g:
            if n['op'] != op:
                continue
            srcs = []
            for sr in n['srcs']:
                cands = by_name.get(sr) or [x for nm, xs in by_name.items() if nm.startswith(sr) for x in xs]
                srcs.append('%s:%s' % (cands[0]['op'] if len(cands) >= 1 else '?', pattern(sr)))
            c[(pattern(n['name']), ' <- '.join(srcs), n['size'])] += 1
        tot = sum(c.values())
        print('%s: %d nodes, %d patterns' % (op, tot, len(c)))
        for (nm, sr, size), k in c.most_common(depth):
            print('  %4d  %-44s (%s)  <- %s' % (k, nm[:44], size, sr[:150]))
    return 0


def self_test():
    import tempfile, os
    log = [
        '## SPLIT #0: CPU # 0 inputs\n',
        '0.1.2.3 D node #  3 (      FILL): cache_r_l0 (   0K) [ MTL0 ] use=0,c=1:\n',
        '## SPLIT #0: CPU # 0 inputs\n',
        '0.1.2.4 D node #  7 (       CPY): cache_r_l0 (view) (c (  12K) [ MTL0   ] use=0,c=1:        (view) (  15K) [ MTL0 ]  cache_r_l0 (view) (  12K) [ MTL0 ]\n',
        '0.1.2.5 D node #  9 (    CONCAT):              node_9 (  16K) [ MTL0   ] use=2,c=1:  cache_r_l0 (reshaped (  12K) [ MTL0 ]   (reshaped) (transpo (   4K) [ MTL0 ]\n',
        '0.1.2.6 D node # 10 (    CONCAT):              node_10 (  16K) [ MTL0   ] use=2,c=1:  cache_r_l0 (reshaped (  12K) [ MTL0 ]   (reshaped) (transpo (   4K) [ MTL0 ]\n',
        '0.1.2.7 D node # 11 (  RMS_NORM):            norm-3 (   9K) [ MTL0   ] use=1,c=1:  node_10 (  16K) [ MTL0 ]\n',
    ]
    fd, p = tempfile.mkstemp(suffix='.log')
    with os.fdopen(fd, 'w') as f:
        f.writelines(log)
    try:
        gs = graphs(p)
        assert [len(x) for x in gs] == [1, 4], [len(x) for x in gs]
        g = gs[-1]
        assert g[0]['op'] == 'CPY' and g[0]['srcs'] == ['(view)', 'cache_r_l0 (view)'], g[0]
        assert g[1]['srcs'] == ['cache_r_l0 (reshaped', '(reshaped) (transpo'], g[1]
        assert pattern('node_9') == 'node_' and pattern('blk.7.attn_norm.weight') == 'blk.L.attn_norm.weight' \
            and pattern('norm-3') == 'norm-L' and pattern('ffn_moe_gate_up-12') == 'ffn_moe_gate_up-L', 'layer generalisation'
    finally:
        os.unlink(p)
    print('m3uns_graph.py self-test: 4 cases pass')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
