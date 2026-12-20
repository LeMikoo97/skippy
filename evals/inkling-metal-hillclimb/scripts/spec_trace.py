#!/usr/bin/env python3
"""Step mix of one server's SKIPPY_DFLASH_TRACE, per config of the spec_bench.py run beside it.
  spec_trace.py TRACE BENCH.jsonl TAG
Prints SPEC_TRACE_MIX per config: steps, share of plain steps (no draft), of drafted-but-unverified
steps, rows histogram of the windows, accepted-draft histogram, zero-accept windows, tokens per
step, and mean draft / verify-by-rows / plain-step milliseconds."""
import gzip, json, statistics, sys
from collections import Counter, defaultdict

trace, bench, tag = sys.argv[1:4]
opener = gzip.open if trace.endswith(".gz") else open
reqs = []
for line in opener(trace, "rt"):
    ts, kind, rest = line.rstrip("\n").split(" ", 2)
    kv = dict(x.split("=", 1) for x in rest.split() if "=" in x)
    if kind == "request":
        reqs.append([]); continue
    if reqs:
        reqs[-1].append((int(ts), kind, rest.split()[0], kv))
client = [json.loads(l) for l in open(bench)]
reqs = reqs[len(reqs) - len(client):]  # warm-up requests come first
groups = defaultdict(list)
for events, c in zip(reqs, client):
    groups[(c["case"], c["mode"])].append(events)
for (case, mode), runs in groups.items():
    kinds = Counter(); rows = Counter(); acc = Counter(); tokens = 0; steps = 0; zero = 0
    draft = []; verify = defaultdict(list); plain = []
    for events in runs:
        prev = None
        for ts, kind, sub, kv in events:
            steps += 1
            if kind == "window":
                kinds["window"] += 1; r = int(kv["drafts"]) + 1; a = int(kv["accepted"])
                rows[r] += 1; acc[a] += 1; zero += a == 0; tokens += int(kv["committed"])
                draft.append(float(kv["draft_us"])); verify[r].append(float(kv["verify_us"]))
            else:
                kinds["declined" if sub in ("no-rows", "no-draft") else "plain"] += 1; tokens += 1
                if "draft_us" in kv: draft.append(float(kv["draft_us"]))
            if prev is not None and prev[1] == "serial" and prev[2] in ("chosen", "backoff") and kind == "serial":
                plain.append(ts - prev[0])
            prev = (ts, kind, sub)
    w = kinds["window"]; ms = lambda xs: round(statistics.median(xs) / 1000, 2) if xs else None
    print("SPEC_TRACE_MIX " + json.dumps({"tag": tag, "case": case, "mode": mode, "steps": steps, "tokens": tokens,
          "tokens_per_step": round(tokens / steps, 3) if steps else None,
          "plain_share": round(kinds["plain"] / steps, 3) if steps else None,
          "declined_share": round(kinds["declined"] / steps, 3) if steps else None,
          "window_share": round(w / steps, 3) if steps else None,
          "rows": dict(sorted(rows.items())), "accepted": dict(sorted(acc.items())),
          "zero_accept_windows": zero, "zero_accept_share_of_windows": round(zero / w, 3) if w else None,
          "draft_ms": ms(draft), "plain_ms": ms(plain), "verify_ms_by_rows": {r: ms(v) for r, v in sorted(verify.items())}}))
