#!/usr/bin/env python3
"""Tables from run_rowprof.sh profiles: op class x rows -> GPU us and encode calls per graph.
  rowprof_table.py OUT "A B" "1024 4096" "1 2 3 4 6 8"
A class is the op of the first node of an encode call plus the type of its first source. Also
lists, per depth, the profile keys that differ most between the two smallest row counts."""
import re, sys, collections
out, arms, depths, rows = sys.argv[1], sys.argv[2].split(), sys.argv[3].split(), sys.argv[4].split()
def load(p):
    keys = {}; total = 0.0
    try: lines = open(p).read().splitlines()
    except OSError: return keys, 0, 0.0
    graphs = 0
    for l in lines:
        m = re.match(r"GI_PROF graphs=(\d+) total_gpu_ms_per_graph=([\d.]+)", l)
        if m: graphs = int(m.group(1)); total = float(m.group(2)); continue
        m = re.match(r"GI_PROF\s+([\d.]+)us/graph\s+[\d.]+% n/graph=\s*([\d.]+)\s+(.*)", l)
        if m: keys[m.group(3)] = (float(m.group(1)), float(m.group(2)))
    return keys, graphs, total
def cls(key):
    m = re.match(r"(\S+)( (\S+))? src0=", key)
    return f"{m.group(1)}/{m.group(3) or '-'}" if m else key
for arm in arms:
    for d in depths:
        data = {}; tot = {}
        for k in rows:
            keys, graphs, total = load(f"{out}/opprof_{arm}_d{d}_r{k}.txt")
            c = collections.defaultdict(lambda: [0.0, 0.0])
            for key, (us, n) in keys.items(): c[cls(key)][0] += us; c[cls(key)][1] += n
            data[k] = c; tot[k] = (total, graphs, sum(v[1] for v in c.values()))
        print(f"ROWPROF_TOTAL arm={arm} depth={d} " + " ".join(f"r{k}={tot[k][0]:.2f}ms/{tot[k][2]:.0f}calls/{tot[k][1]}graphs" for k in rows))
        names = sorted({n for k in rows for n in data[k]}, key=lambda n: -max(data[k][n][0] for k in rows))
        for n in names:
            if max(data[k][n][0] for k in rows) < 15 and len({data[k][n][1] for k in rows}) == 1: continue
            print(f"ROWPROF arm={arm} depth={d} {n:28s} " + " ".join(f"r{k}={data[k][n][0]:.0f}us/{data[k][n][1]:g}" for k in rows))
        # exact keys: the two smallest row counts side by side, dims that hold the row count masked
        a, b = rows[0], rows[1]
        ka, _, _ = load(f"{out}/opprof_{arm}_d{d}_r{a}.txt"); kb, _, _ = load(f"{out}/opprof_{arm}_d{d}_r{b}.txt")
        for tag, keys in ((a, ka), (b, kb)):
            for key, (us, n) in sorted(keys.items(), key=lambda kv: -kv[1][0])[:70]:
                print(f"ROWPROF_KEY arm={arm} depth={d} rows={tag} us={us:.1f} n={n:g} {key}")
