#!/usr/bin/env python3
"""By-class profile from a cmd arm's server log (SKIPPY_OPPROFILE=1 GGML_METAL_OP_PROFILE=1): the OPPROFILE dump is
cumulative, so the per-compute cost of a class is the exec growth over the last window of computes divided by the
computes advanced (the census driver's nonzero-delta method). The context with the larger node count per compute is the
target (verify ~12k nodes), the other is the draft (~0.4k). usage: python3 class_collect.py <server-log> [window=8]"""
import json, re, sys

path = sys.argv[1]
window = int(sys.argv[2]) if len(sys.argv) > 2 else 8
FIELD = re.compile(
    r"OPPROFILE ctx=(\d+) computes=(\d+) class=(\w+) commands=(\d+) nodes=(\d+) "
    r"bytes=(\d+) exec_ms=([\d.]+) exec_ms_per_compute=([\d.]+) encode_ms=([\d.]+) gbs=([\d.]+)")
series = {}
fusion = []
try:
    fh = open(path, errors="replace")
except OSError as exc:
    print(json.dumps({"error": str(exc)}))
    raise SystemExit(0)
with fh:
    for l in fh:
        m = FIELD.match(l)
        if m:
            series.setdefault((int(m.group(1)), m.group(3)), []).append(
                {"computes": int(m.group(2)), "commands": int(m.group(4)), "nodes": int(m.group(5)), "bytes": int(m.group(6)),
                 "exec_ms": float(m.group(7)), "encode_ms": float(m.group(9))})
        elif l.startswith("OPFUSION "):
            fusion.append(l.rstrip())


def steady(s, n):
    last_by_comp = {}
    for e in s:
        last_by_comp[e["computes"]] = e
    comps = sorted(last_by_comp)
    if len(comps) < 3:
        return None
    tail = comps[-(n + 1):]
    a, b = tail[0], tail[-1]
    n_c = b - a
    if n_c <= 0:
        return None
    ea, ba, na, ca = last_by_comp[a]["exec_ms"], last_by_comp[a]["bytes"], last_by_comp[a]["nodes"], last_by_comp[a]["commands"]
    eb, bb, nb, cb = last_by_comp[b]["exec_ms"], last_by_comp[b]["bytes"], last_by_comp[b]["nodes"], last_by_comp[b]["commands"]
    return {"exec_ms_per_compute": round((eb - ea) / n_c, 4), "bytes_per_compute_MB": round((bb - ba) / n_c / 1e6, 2),
            "gbs": round((bb - ba) / ((eb - ea) * 1e6), 1) if eb > ea else None,
            "nodes_per_compute": round((nb - na) / n_c, 1), "commands_per_compute": round((cb - ca) / n_c, 1),
            "window_computes": n_c, "computes_total": int(b)}


ctx_nodes = {}
for (ctx, cls), s in series.items():
    last = s[-1]
    ctx_nodes[ctx] = max(ctx_nodes.get(ctx, 0), last["nodes"] / max(1, last["computes"]))
roles = {}
if ctx_nodes:
    target = max(ctx_nodes, key=ctx_nodes.get)
    roles[target] = "target"
    for c in ctx_nodes:
        roles.setdefault(c, "draft")
out = {"log": path, "window": window, "contexts": {}, "fusion_lines": len(fusion)}
for (ctx, cls), s in sorted(series.items()):
    st = steady(s, window)
    if st is None:
        continue
    out["contexts"].setdefault(str(roles.get(ctx, "draft")), {})[cls] = st
for role, classes in out["contexts"].items():
    tot = sum(c["exec_ms_per_compute"] for c in classes.values())
    for c in classes.values():
        c["share_pct"] = round(100.0 * c["exec_ms_per_compute"] / tot, 1) if tot else None
    out["contexts"][role]["_sum_serialized_ms_per_compute"] = round(tot, 3)
# the fusion counters: the last line per counter name, as plain text (format: OPFUSION <name> ...)
last_fusion = {}
for l in fusion:
    parts = l.split()
    if len(parts) >= 3:
        last_fusion[parts[1]] = " ".join(parts[2:])
out["fusion_last"] = last_fusion
out["fusion_tail"] = fusion[-40:]
print("CLASS_BEGIN")
print(json.dumps(out, indent=1))
print("CLASS_END")
