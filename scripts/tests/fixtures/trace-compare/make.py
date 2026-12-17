"""Write the synthetic trace fixtures: python3 make.py OUTPUT_DIRECTORY.

Two small runs of one load point (4 lanes, 12 requests) whose step times follow
COST exactly, plus a fixed pseudo-random wobble. `base` mixes one prompt chunk into
each decode step; `candidate` serves all waiting prompts together in prompt-only steps
and reuses a cached prefix for some requests.
"""

import json
import sys
from pathlib import Path

COST = dict(fixed=12.0, per_row=1.0, per_row_per_1k_context=0.08, per_prompt_token=0.02,
            per_prompt=3.0, mixed=-2.0, mixed_per_row=0.5, per_extra_microbatch=4.0)
LANES, REQUESTS, OUTPUT_TOKENS, MICROBATCH = 4, 12, 24, 512
PROMPTS = (600, 900, 1500, 600)
SUFFIX_ON_HIT = 128
T0 = 1_000_000.0


def wobble(k):
    return ((k * 7919) % 31 - 15) / 100.0


def step_cost(rows, context, prompts, tokens):
    mixed = 1 if prompts and rows else 0
    extra = max(-(-(rows + tokens) // MICROBATCH) - 1, 0)
    return (COST["fixed"] + COST["per_row"] * rows
            + COST["per_row_per_1k_context"] * rows * context / 1000
            + COST["per_prompt_token"] * tokens + COST["per_prompt"] * prompts
            + mixed * (COST["mixed"] + COST["mixed_per_row"] * rows)
            + COST["per_extra_microbatch"] * extra)


def simulate(policy):
    reqs = [dict(rid=f"r{i}", pt=PROMPTS[i % len(PROMPTS)], arrival=None, left=None, n=0,
                 tokens=[], ft=None, hit=policy == "candidate" and i >= LANES and i % 2 == 0)
            for i in range(REQUESTS)]
    for r in reqs:
        r["left"] = SUFFIX_ON_HIT if r["hit"] else r["pt"]
    t, steps, nxt = 0.0, [], 0
    for r in reqs[:LANES]:
        r["arrival"] = 0.0
    nxt = LANES
    while any(r["arrival"] is None or r["tokens"] == [] or len(r["tokens"]) < OUTPUT_TOKENS
              for r in reqs):
        waiting = [r for r in reqs if r["arrival"] is not None and r["left"] > 0]
        gens = [r for r in reqs if r["arrival"] is not None and r["left"] == 0
                and len(r["tokens"]) < OUTPUT_TOKENS and r["ft"] is not None and r["ft"] <= t]
        chunk = 512 if policy == "candidate" else 256
        picked = (waiting if policy == "candidate" else waiting[:1])
        rows = [] if (policy == "candidate" and picked) else gens
        context = sum(r["pt"] + 1 + r["n"] for r in rows) / len(rows) if rows else 0.0
        sizes = [min(r["left"], chunk) for r in picked]
        wall = step_cost(len(rows), context, len(picked), sum(sizes)) + wobble(len(steps))
        steps.append(dict(s=t, e=t + wall, D=len(rows), P=len(picked), PT=sum(sizes),
                          rids=[r["rid"] for r in picked + rows]))
        for r, size in zip(picked, sizes):
            r["left"] -= size
            if r["left"] == 0:
                r["ft"] = t + wall
        for r in rows:
            r["n"] += 1
            r["tokens"].append(t + wall)
            if len(r["tokens"]) == OUTPUT_TOKENS and nxt < REQUESTS:
                reqs[nxt]["arrival"] = t + wall
                nxt += 1
        t += wall + 0.3
    return steps, reqs


def span(name, start, end, span_id=None, parent_span_id=None, links=(), **attributes):
    def value(v):
        return {"intValue": str(v)} if isinstance(v, int) else {"doubleValue": v} if isinstance(v, float) else {"stringValue": v}
    item = {"name": name, "startTimeUnixNano": str(int((T0 + start) * 1e6)),
            "endTimeUnixNano": str(int((T0 + end) * 1e6)),
            "attributes": [{"key": k, "value": value(v)} for k, v in attributes.items()]}
    if span_id is not None:
        item["spanId"] = span_id
    if parent_span_id is not None:
        item["parentSpanId"] = parent_span_id
    if links:
        item["links"] = [{"spanId": sid} for sid in links]
    return item


def spans(policy):
    steps, reqs = simulate(policy)
    req_span_id = {r["rid"]: f"{i + 1:016x}" for i, r in enumerate(reqs)}
    out = []
    for s in steps:
        gpu = round((s["e"] - s["s"]) * 0.75, 3)
        out += [span("stage.scheduler_feature_iteration", s["s"], s["e"],
                     links=[req_span_id[rid] for rid in s["rids"]],
                     **{"skippy.scheduler.decode_requests": s["D"],
                        "skippy.scheduler.prefill_requests": s["P"],
                        "skippy.scheduler.prefill_tokens": s["PT"]}),
                span("cuda.command_buffer", s["s"] + 1.0, s["s"] + 1.0 + gpu,
                     **{"skippy.gpu.execute_ms": gpu}),
                span("llama.graph_compute", s["s"] + 0.5, s["e"] - 0.5)]
    for r in reqs:
        end = r["tokens"][-1]
        out += [span("stage.openai_generation_admit", r["arrival"], r["arrival"] + 0.2,
                     **{"skippy.request_id": r["rid"]}),
                span("stage.openai_generation_summary", r["arrival"], end,
                     span_id=req_span_id[r["rid"]],
                     **{"skippy.request_id": r["rid"], "llama_stage.first_token_ms": r["ft"] - r["arrival"],
                        "llama_stage.prompt_token_count": r["pt"],
                        "llama_stage.completion_token_count": OUTPUT_TOKENS,
                        "skippy.kv.hit_kind": "resident_prefix" if r["hit"] else "none",
                        "skippy.kv.matched_prefix_tokens": r["pt"] - SUFFIX_ON_HIT if r["hit"] else 0})]
        out += [span("stage.openai_decode_token", t - 0.1, t, **{"skippy.request_id": r["rid"]})
                for t in r["tokens"]]
    return out


def write(path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    batches = [items[i:i + 40] for i in range(0, len(items), 40)]
    lines = [json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": b}]}]}, separators=(",", ":"))
             for b in batches]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make(directory):
    directory = Path(directory)
    write(directory / "base" / "lanes4.otlp.jsonl", spans("base"))
    write(directory / "candidate" / "lanes4-arrival.otlp.jsonl", spans("candidate"))


if __name__ == "__main__":
    make(sys.argv[1])
