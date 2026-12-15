#!/usr/bin/env python3
"""Step timeline from a pipe arm's server log (SKIPPY_PIPELAT=1 SKIPPY_HOSTMARK=1): OPPIPE (abs) + HOSTMARK -> the step
budget with every gap named. Extracted from job/run_census_r14.sh (same regexes and arithmetic) so the fleet jobs print the
same TIMELINE summary into the job log. usage: python3 timeline_collect.py <server-log> [window=8]"""
import json, re, statistics, sys

path = sys.argv[1]
PIPE = re.compile(r"OPPIPE ctx=(\d+) compute=(\d+) n_cb=(-?\d+) nodes=(\d+) since_wake=(-?[\d.]+) (.*) \| wake=([\d.]+) \| abs=([\d.]+)")
BUF = re.compile(r"b(\d+) nodes=(\d+) enc=([\d.]+)-([\d.]+) commit=([\d.]+) gpu=([\d.]+)-([\d.]+)")
MARK = re.compile(r"HOSTMARK (\w+) abs=([\d.]+)")

events = []
try:
    fh = open(path, errors="replace")
except OSError as exc:
    print(json.dumps({"error": str(exc)}))
    raise SystemExit(0)
with fh:
    for l in fh:
        m = PIPE.match(l)
        if m:
            bufs = [{"k": int(b[0]), "nodes": int(b[1]), "enc0": float(b[2]), "enc1": float(b[3]), "commit": float(b[4]),
                     "g0": float(b[5]), "g1": float(b[6])} for b in BUF.findall(m.group(6))]
            bufs.sort(key=lambda b: b["k"])
            t0 = float(m.group(8))
            wake = float(m.group(7))
            events.append(("pipe", t0, {
                "ctx": int(m.group(1)), "compute": int(m.group(2)), "nodes": int(m.group(4)), "since_wake": float(m.group(5)),
                "t0": t0, "wake_abs": t0 + wake / 1000.0, "wake_ms": wake,
                "gpu_busy_ms": sum(b["g1"] - b["g0"] for b in bufs),   # OPPIPE fields are ms
                "first_gpu_start_ms": bufs[0]["g0"] if bufs else None,
                "last_gpu_end_ms": bufs[-1]["g1"] if bufs else None,
                "host_encode_ms": sum(b["enc1"] - b["enc0"] for b in bufs),
                "n_buf": len(bufs)}))
            continue
        m = MARK.match(l)
        if m:
            events.append(("mark", float(m.group(2)), {"phase": m.group(1)}))
events.sort(key=lambda e: e[1])


def shape_of(e):
    n = e["nodes"]
    return "verify" if n >= 2000 else "draft" if n >= 100 else "small"


idx_verify = [i for i, e in enumerate(events) if e[0] == "pipe" and shape_of(e[2]) == "verify"]
steps = []
for a, b in zip(idx_verify, idx_verify[1:]):
    seq = events[a:b]                      # verify a ... up to (not including) verify b
    v = seq[0][2]
    nxt = events[b][2]
    small = [e[2] for e in seq[1:] if e[0] == "pipe" and shape_of(e[2]) == "small"]
    draft = [e[2] for e in seq[1:] if e[0] == "pipe" and shape_of(e[2]) == "draft"]
    marks = [(e[2]["phase"], e[1]) for e in seq[1:] if e[0] == "mark"]
    st = {"verify_t0": v["t0"], "verify_wake_abs": v["wake_abs"], "next_verify_t0": nxt["t0"],
          "verify_wake_ms": v["wake_ms"], "verify_gpu_busy_ms": v["gpu_busy_ms"],
          "verify_first_gpu_start_ms": v["first_gpu_start_ms"], "verify_host_encode_ms": v["host_encode_ms"],
          "verify_since_wake_ms": v["since_wake"],
          "n_small": len(small), "n_draft": len(draft), "step_ms": (nxt["t0"] - v["t0"]) * 1000.0}
    if small and draft and len(small) == 1 and len(draft) == 1:
        s, d = small[0], draft[0]
        st.update({
            "h0_verify_wake_to_inject_t0": (s["t0"] - v["wake_abs"]) * 1000.0,
            "small_wake_ms": s["wake_ms"], "small_gpu_busy_ms": s["gpu_busy_ms"], "small_first_gpu_start_ms": s["first_gpu_start_ms"],
            "g1_inject_wake_to_draft_t0": (d["t0"] - s["wake_abs"]) * 1000.0,
            "draft_wake_ms": d["wake_ms"], "draft_gpu_busy_ms": d["gpu_busy_ms"], "draft_first_gpu_start_ms": d["first_gpu_start_ms"],
            "h1_draft_wake_to_next_verify_t0": (nxt["t0"] - d["wake_abs"]) * 1000.0,
            "draft_nodes": d["nodes"], "small_nodes": s["nodes"], "draft_n_buf": d["n_buf"],
        })
        mk = [(p, t) for p, t in marks if v["wake_abs"] <= t <= nxt["t0"]]
        st["marks_ms"] = {p: round((t - v["t0"]) * 1000.0, 3) for p, t in mk}

        def m_t(phase):
            r = [t for p, t in mk if p == phase]
            return r[0] if r else None
        sp = {}
        # a compute's wake (OPPIPE) is the sync that observes its completion: the verify's is the
        # server's llama_synchronize right after llama_process, the inject's and the draft's are
        # later reads of their outputs, so "llama_process returned" (inject_done / draft_decoded)
        # precedes those wakes
        pairs = [("verify_wake", "process_enter"), ("process_enter", "inject_batch"), ("inject_batch", "inject_t0"),
                 ("inject_t0", "inject_done"), ("inject_done", "inject_wake"), ("inject_wake", "inject_stored"),
                 ("inject_stored", "draft_enter"), ("draft_enter", "draft_batch"), ("draft_batch", "draft_t0"),
                 ("draft_t0", "draft_decoded"), ("draft_decoded", "draft_wake"), ("draft_wake", "draft_sampled"),
                 ("draft_sampled", "next_verify_t0")]
        special = {"verify_wake": v["wake_abs"], "inject_t0": s["t0"], "inject_wake": s["wake_abs"], "draft_t0": d["t0"],
                   "draft_wake": d["wake_abs"], "next_verify_t0": nxt["t0"]}
        for p0, p1 in pairs:
            t0 = special.get(p0) or m_t(p0); t1 = special.get(p1) or m_t(p1)
            sp[f"{p0}__to__{p1}"] = round((t1 - t0) * 1000.0, 3) if (t0 is not None and t1 is not None) else None
        st["split_ms"] = sp
    else:
        st["irregular"] = True
    steps.append(st)

regular = [s for s in steps if not s.get("irregular")]
med = statistics.median([s["step_ms"] for s in regular]) if regular else None
clean = [s for s in regular if med and s["step_ms"] < 1.5 * med][-8:]


def avg(key):
    vals = [s[key] for s in clean if s.get(key) is not None]
    return round(sum(vals) / len(vals), 3) if vals else None


keys = ("step_ms", "verify_wake_ms", "verify_gpu_busy_ms", "verify_first_gpu_start_ms", "verify_host_encode_ms", "verify_since_wake_ms",
        "h0_verify_wake_to_inject_t0", "small_wake_ms", "small_gpu_busy_ms", "small_first_gpu_start_ms",
        "g1_inject_wake_to_draft_t0", "draft_wake_ms", "draft_gpu_busy_ms", "draft_first_gpu_start_ms",
        "h1_draft_wake_to_next_verify_t0", "draft_nodes", "small_nodes", "draft_n_buf")
summary = {"log": path, "steps_parsed": len(steps), "steps_regular": len(regular), "steps_used": len(clean),
           "avg": {k: avg(k) for k in keys}, "last_step": clean[-1] if clean else None}
if clean and avg("step_ms"):
    a = summary["avg"]
    a["tps_from_steps"] = round(8000.0 / a["step_ms"], 2)
    a["gpu_idle_ms"] = round(a["step_ms"] - (a["verify_gpu_busy_ms"] + a["small_gpu_busy_ms"] + a["draft_gpu_busy_ms"]), 3)
    a["gpu_idle_share_pct"] = round(100.0 * a["gpu_idle_ms"] / a["step_ms"], 1)
    a["since_wake_check_ms"] = round(a["h0_verify_wake_to_inject_t0"] + a["small_wake_ms"] + a["g1_inject_wake_to_draft_t0"] + a["draft_wake_ms"] + a["h1_draft_wake_to_next_verify_t0"], 3)
splits = {}
for s in clean:
    for k, v in (s.get("split_ms") or {}).items():
        if v is not None:
            splits.setdefault(k, []).append(v)
summary["split_avg_ms"] = {k: round(sum(v) / len(v), 3) for k, v in splits.items()}
summary["last_step_marks_ms"] = (clean[-1].get("marks_ms") if clean else None)
print("TIMELINE_BEGIN")
print(json.dumps(summary, indent=1))
print("TIMELINE_END")
