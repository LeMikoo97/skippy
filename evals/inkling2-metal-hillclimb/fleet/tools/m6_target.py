#!/usr/bin/python3
"""m6_target.py - the M6 targeting rule of the campaign (operator word 2026-12-14T12:26Z: "Just target whatever m6 is available").

    tools/m6_target.py                     -> the target list every M6 spec uses
    tools/m6_target.py <lab view json>     -> per M6 node: what runs or waits there now (whitelisted fields only)
    tools/m6_target.py --selftest

target.nodes is an ANY-OF list in the lab scheduler (pilot/api/src/core/scheduler.ts line 157:
`if (spec.target.nodes?.length && !spec.target.nodes.includes(agent.node)) return false;` - read in the source checkout,
INFERRED to be the deployed behaviour): a spec that lists BOTH M6 nodes is dispatched to whichever M6 node is free first.
The order of the list does not matter to the scheduler; the M6 b stays first for the record's continuity.
The co-tenant of the M6 a (a resident colima VM of another workstream) is never touched; a busy node is the reading's
own V3/V4 business. Every job carries its own old-d0 arm, so a node's numbers are self-contained.
"""
import json
from pathlib import Path
import sys
import tempfile

M6_NODES = ['macmini-2x4jx1', 'macmini-gq7vhw']       # the M6 b first (round 33, 37), then the M6 a
M6_HW = 'M6-24GB'                                     # both are Mac mini Mac18,5 with 24 GB
OLD_RULE_NODES = ['macmini-2x4jx1']                   # before the operator's word of 12:26Z: the M6 b only


def target_nodes():
    return list(M6_NODES)


def node_rows(path):
    """{node: [(id, status, started_at, name)]} for rows whose machine_node is an M6 node - names cut to 60 characters."""
    d = json.load(open(path))
    rows = d if isinstance(d, list) else (d.get('jobs') or d.get('items') or d.get('data') or [])
    out = {n: [] for n in M6_NODES}
    for r in rows:
        n = r.get('machine_node')
        if n in out:
            out[n].append((r.get('id'), r.get('status'), (r.get('started_at') or '-')[:19], (r.get('name') or '')[:60]))
    return out


def selftest():
    ok = 0
    assert target_nodes() == M6_NODES and target_nodes() is not M6_NODES, 'a copy of the list'
    assert len(set(M6_NODES)) == 2 and OLD_RULE_NODES == M6_NODES[:1], 'two M6 nodes, the M6 b first'
    view = {'jobs': [{'id': 'job_a', 'status': 'running', 'machine_node': 'macmini-gq7vhw', 'started_at': '2026-12-14T11:45:50.1Z', 'name': 'CI x' * 30, 'env': {'SECRET': 'x'}},
                     {'id': 'job_b', 'status': 'queued', 'machine_node': None, 'name': 'unplaced'},
                     {'id': 'job_c', 'status': 'running', 'machine_node': 'macmini-2x4jx1', 'started_at': '2026-12-14T11:46:18.9Z', 'name': 'skippy-inkling2-m6bns-c7-m6b'}]}
    with tempfile.TemporaryDirectory() as directory:
        p = Path(directory) / 'view.json'
        p.write_text(json.dumps(view), encoding='utf-8')
        rows = node_rows(p)
    assert [n for n in rows if rows[n]] == M6_NODES and [r[0] for r in rows['macmini-gq7vhw']] == ['job_a'], 'one row per M6 node'
    assert len(rows['macmini-gq7vhw'][0][3]) == 60 and rows['macmini-2x4jx1'][0][2] == '2026-12-14T11:46:18', 'name cut, time cut'
    assert all(len(r) == 4 for n in rows for r in rows[n]), 'whitelisted fields only'
    ok += 4
    print('m6_target selftest: %d checks OK' % ok)


def main():
    a = sys.argv[1:]
    if a[:1] == ['--selftest']:
        return selftest()
    if not a:
        print(json.dumps({'target_nodes': target_nodes(), 'node_hw': M6_HW}))
        return
    rows = node_rows(a[0])
    busy = {n: sum(1 for r in rows[n] if r[1] == 'running') for n in M6_NODES}
    for n in M6_NODES:
        print('%s: %d running, %d rows%s' % (n, busy[n], len(rows[n]), ' - BUSY at this read' if busy[n] else ' - no running row at this read'))
        for r in rows[n]:
            print('   %s %s started %s | %s' % r)
    print('target list for the next M6 spec: %s (any of them)' % json.dumps(target_nodes()))


if __name__ == '__main__':
    main()
