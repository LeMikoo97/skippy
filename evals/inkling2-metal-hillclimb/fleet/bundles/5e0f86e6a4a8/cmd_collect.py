#!/usr/bin/env python3
"""Per-command aggregates from a cmd arm's server log (SKIPPY_OPPROFILE=1 GGML_METAL_OP_PROFILE=1 SKIPPY_OPCMD_MIN=<ms>):
one OPCMD line per command whose execute time reached the threshold. Commands are grouped by signature (class, node
count, moved bytes) over the last complete computes of each context; the context with more records per compute is the
target (verify, ~12k nodes), any other the draft. The same binary and graph run on every device, so a signature names
the same command(s) everywhere: this is the per-generation kernel table. Streaming: the server log can be tens of MB.
usage: python3 cmd_collect.py <server-log> [computes=4] [top=24]"""
import json, re, sys

path = sys.argv[1]
n_comp = int(sys.argv[2]) if len(sys.argv) > 2 else 4
n_top = int(sys.argv[3]) if len(sys.argv) > 3 else 24
LINE = re.compile(r"OPCMD ctx=(\d+) compute=(\d+) cmd=(\d+)/(\d+) class=(\S+) nodes=(\d+) bytes=(\d+) "
                  r"exec_ms=([\d.]+) encode_ms=([\d.]+) layer=(-?\d+)")
PFIELD = re.compile(r"OPPROFILE ctx=(\d+) computes=(\d+) class=(\w+) commands=(\d+) nodes=(\d+) bytes=(\d+) exec_ms=([\d.]+) ")

cur, closed, profiles, lines = {}, {}, {}, {"OPCMD": 0, "OPPROFILE": 0, "unparsed": 0, "late": 0}


def start(ctx, comp, count):
    return {"comp": comp, "count": count, "last": 0, "recs": 0, "ms": 0.0, "enc": 0.0, "sigs": {}}


def close(ctx, c):
    c.setdefault("closed_by", "next compute")
    closed.setdefault(ctx, []).append(c)
    if len(closed[ctx]) > n_comp:
        del closed[ctx][0]


try:
    fh = open(path, errors="replace")
except OSError as exc:
    print(json.dumps({"error": str(exc)}))
    raise SystemExit(0)
with fh:
    for l in fh:
        if l.startswith("OPCMD "):
            lines["OPCMD"] += 1
            m = LINE.match(l)
            if not m:
                lines["unparsed"] += 1
                continue
            ctx, comp = int(m.group(1)), int(m.group(2))
            c = cur.get(ctx)
            if c is None:
                c = cur[ctx] = start(ctx, comp, int(m.group(4)))
            elif comp != c["comp"]:
                if comp < c["comp"]:          # a late record of a compute already closed: not expected, counted only
                    lines["late"] += 1
                    continue
                close(ctx, c)
                c = cur[ctx] = start(ctx, comp, int(m.group(4)))
            sig = (m.group(5), int(m.group(6)), int(m.group(7)))
            s = c["sigs"].setdefault(sig, [0, 0.0, 0.0])
            s[0] += 1
            s[1] += float(m.group(8))
            s[2] += float(m.group(9))
            c["recs"] += 1
            c["ms"] += float(m.group(8))
            c["enc"] += float(m.group(9))
            c["last"] = max(c["last"], int(m.group(3)))
        elif l.startswith("OPPROFILE ctx="):
            lines["OPPROFILE"] += 1
            m = PFIELD.match(l)
            if m:
                profiles.setdefault((int(m.group(1)), m.group(3)), []).append((int(m.group(2)), float(m.group(7))))
for ctx, c in cur.items():
    if c["last"] == c["count"]:      # the final compute: complete when its last command was dumped
        c["closed_by"] = "last command seen"
        close(ctx, c)


def steady(s, n=8):   # exec growth per compute over the last window of profile dumps (the class collector's method)
    last = {}
    for comp, e in s:
        last[comp] = e
    comps = sorted(last)
    tail = comps[-(n + 1):]
    if len(tail) < 2 or tail[-1] <= tail[0]:
        return None
    return (last[tail[-1]] - last[tail[0]]) / (tail[-1] - tail[0])


dens = {ctx: sum(c["recs"] for c in cs) / float(max(1, len(cs))) for ctx, cs in closed.items()}
target = max(dens, key=dens.get) if dens else None
out = {"log": path, "computes_used": n_comp, "line_counts": lines, "contexts": {}}
for ctx, cs in sorted(closed.items()):
    role = "target" if ctx == target else "draft"
    n = len(cs)
    sigs = {}
    for c in cs:
        for sig, (cnt, ms, enc) in c["sigs"].items():
            a = sigs.setdefault(sig, [0, 0.0, 0.0])
            a[0] += cnt
            a[1] += ms
            a[2] += enc
    rows = [{"class": sig[0], "nodes": sig[1], "bytes_MB": round(sig[2] / 1e6, 2), "count_per_compute": round(v[0] / float(n), 2),
             "ms_per_compute": round(v[1] / n, 4), "ms_each": round(v[1] / v[0], 4) if v[0] else None,
             "encode_us_each": round(v[2] / v[0] * 1000.0, 1) if v[0] else None,
             "gbs": round(sig[2] / (v[1] / v[0] * 1e6), 1) if v[0] and v[1] else None}
            for sig, v in sigs.items()]
    tot = sum(r["ms_per_compute"] for r in rows)
    for r in rows:
        r["share_of_captured_pct"] = round(100.0 * r["ms_per_compute"] / tot, 2) if tot else None
    rows.sort(key=lambda r: -r["ms_per_compute"])
    by_class = {}
    for r in rows:
        a = by_class.setdefault(r["class"], {"captured_ms_per_compute": 0.0, "captured_commands_per_compute": 0.0})
        a["captured_ms_per_compute"] += r["ms_per_compute"]
        a["captured_commands_per_compute"] += r["count_per_compute"]
    for cls, a in by_class.items():
        st = steady(profiles.get((ctx, cls), []))
        a["profile_ms_per_compute"] = round(st, 4) if st is not None else None
        a["coverage_pct"] = round(100.0 * a["captured_ms_per_compute"] / st, 1) if st else None
        a["captured_ms_per_compute"] = round(a["captured_ms_per_compute"], 4)
        a["captured_commands_per_compute"] = round(a["captured_commands_per_compute"], 2)
    all_st = {cls: steady(profiles.get((ctx, cls), [])) for cls in ("matmul", "attention", "other", "recurrent", "kv_write")}
    all_st = {k: round(v, 4) for k, v in all_st.items() if v is not None}
    captured = sum(a["captured_ms_per_compute"] for a in by_class.values())
    out["contexts"][role] = {
        "ctx": ctx, "computes_analyzed": n, "compute_indexes": [c["comp"] for c in cs],
        "records_per_compute": round(sum(c["recs"] for c in cs) / float(n), 1),
        "commands_per_compute_last": cs[-1]["count"],
        "captured_ms_per_compute": round(captured, 4),
        "profile_ms_per_compute_all_classes": round(sum(all_st.values()), 4) if all_st else None,
        "captured_share_of_profile_pct": round(100.0 * captured / sum(all_st.values()), 1) if all_st and sum(all_st.values()) else None,
        "profile_by_class_ms_per_compute": all_st, "by_class": by_class, "top": rows[:n_top], "distinct_signatures": len(rows)}
print("CMD_BEGIN")
print(json.dumps(out, indent=1))
print("CMD_END")
