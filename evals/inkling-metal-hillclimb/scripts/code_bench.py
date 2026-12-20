#!/usr/bin/env python3
"""8 greedy coding (or, with CODE_BENCH_SET=prose, prose) prompts against a running OpenAI-compatible server (Skippy or llama-server).
Prints one INKLING_CODE line per prompt and a INKLING_CODE_SUMMARY line, and writes each completion
to OUT_DIR/<tag>-<i>.txt so two arms can be compared for identical greedy text.
  python3 code_bench.py BASE_URL MODEL_ID TAG OUT_DIR [EXTRA_BODY_JSON]"""
import json, os, pathlib, sys, time, urllib.request
base, model, tag, out = sys.argv[1], sys.argv[2], sys.argv[3], pathlib.Path(sys.argv[4])
extra = json.loads(sys.argv[5]) if len(sys.argv) > 5 else {}
out.mkdir(parents=True, exist_ok=True)
PROMPTS = [
    "Write a Python function that merges overlapping intervals in a list of [start, end] pairs. Include type hints and a docstring.",
    "Implement an LRU cache class in TypeScript with get and put in O(1). Explain the data structures briefly.",
    "Write a Rust function that parses a semantic version string like 1.2.3-beta.1 into a struct, returning a Result with a custom error type.",
    "Refactor this to be more idiomatic Python:\n\ndef f(l):\n    r = []\n    for i in range(len(l)):\n        if l[i] % 2 == 0:\n            r.append(l[i] * l[i])\n    return r",
    "Write a bash script that finds the 10 largest files under a directory, skipping .git folders, and prints human-readable sizes.",
    "Explain what a race condition is and show a Go example with a data race, then fix it with a mutex.",
    "Write a SQL query that returns, for each customer, their most recent order and its total, given tables customers(id, name) and orders(id, customer_id, created_at, total).",
    "Write unit tests with pytest for a function slugify(text: str) -> str that lowercases, strips accents, and replaces non-alphanumerics with single hyphens.",
]
PROSE = [
    "Write a short story about a lighthouse keeper who finds a message in a bottle. About 400 words.",
    "Explain to a curious teenager why the sky is blue and sunsets are red, in plain conversational language.",
    "Write a warm, slightly funny wedding toast from a best friend who has known the groom since primary school.",
    "Describe a walk through an old city market at dawn, with attention to sounds and smells.",
    "Give a balanced overview of the causes of the First World War for a general reader.",
    "Write a letter from a grandmother to her grandchild about what she learned from growing a garden.",
    "Summarise the plot of a made-up detective novel set in a small coastal town, including the twist.",
    "Write a reflective essay on why people keep diaries, and what is lost when they stop.",
]
# CODE_BENCH_SET=prose swaps the coding prompts for prose ones of the same count.
if os.environ.get("CODE_BENCH_SET") == "prose":
    PROMPTS = PROSE
def chat(prompt, max_tokens):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0, "seed": 1, "stream": False, **extra}
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"content-type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=1800))
chat("Say hi.", 16)
tok = sec = dn = da = 0
# speculation detail a server may report: windows verified and their time, blocks drafted and their time
DETAIL = ("speculative_windows", "verify_window_verify_elapsed_ms", "speculative_draft_blocks", "speculative_draft_propose_ms")
detail = dict.fromkeys(DETAIL, 0)
NP = int(os.environ.get("CODE_BENCH_PROMPTS", len(PROMPTS))); NT = int(os.environ.get("CODE_BENCH_TOKENS", 512))
for i, p in enumerate(PROMPTS[:NP]):
    t = time.time(); r = chat(p, NT); wall = time.time() - t
    tm = r.get("timings", {}); msg = r["choices"][0]["message"]
    text = (msg.get("reasoning_content") or "") + "\n<<content>>\n" + (msg.get("content") or "")
    (out / f"{tag}-{i}.txt").write_text(text)
    n = tm.get("predicted_n") or r.get("usage", {}).get("completion_tokens") or 0
    ms = tm.get("predicted_ms") or 0
    row = {"tag": tag, "prompt": i, "n": n, "decode_tps": round(n / ms * 1000, 2) if ms else None, "wall_s": round(wall, 2),
           "draft_n": tm.get("draft_n"), "draft_accepted": tm.get("draft_n_accepted")}
    print("INKLING_CODE " + json.dumps(row), flush=True)
    tok += n; sec += ms / 1000; dn += tm.get("draft_n") or 0; da += tm.get("draft_n_accepted") or 0
    for k in DETAIL: detail[k] += tm.get(k) or 0
print("INKLING_CODE_SUMMARY " + json.dumps({"tag": tag, "tokens": tok, "decode_tps": round(tok / sec, 2) if sec else None,
      "draft_n": dn, "draft_accepted": da, "acceptance": round(da / dn, 3) if dn else None,
      **{k: round(v, 1) for k, v in detail.items() if v}}), flush=True)
