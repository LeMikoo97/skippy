#!/usr/bin/env python3
"""Streamed chat requests against a Skippy server for the speculative-decode arms.
  spec_bench.py BASE MODEL OUT.jsonl CASE(short|long) MODE(default|greedy) MAXTOK TAG
short: eight everyday prompts behind a one-line system prompt with a fresh nonce (no prefix reuse).
long: five of them behind a generated system prompt with tool definitions, about 4.7K tokens
(SPEC_BENCH_TOOLS sets how many tools). default sends no temperature; greedy sends temperature 0.
Appends one JSON line per request and prints SPEC_BENCH_SUMMARY with token-weighted decode tok/s
(tokens after the first over first-to-last chunk time)."""
import json, os, sys, time, urllib.request

BASE, MODEL, OUT, CASE, MODE, MAXTOK, TAG = sys.argv[1:8]
MAXTOK = int(MAXTOK)
SHORT = [
    "Write a short paragraph about why rivers meander.",
    "Explain the difference between a mutex and a semaphore, briefly.",
    "Draft a two-line reply declining a meeting on Friday.",
    "List five things to check before shipping a release.",
    "Write a Python function that merges two sorted lists, with a docstring.",
    "Summarise the trade-offs between SQLite and Postgres for a small team tool.",
    "Explain how a hash map handles collisions, with a small example.",
    "Give me a week-long plan to learn the basics of Rust ownership.",
]
LONG = [SHORT[1], SHORT[0], SHORT[3], SHORT[4], SHORT[5]]

AREAS = ["calendar", "mail", "notes", "files", "tasks", "contacts", "browser", "terminal", "reminders", "documents"]
VERBS = [("search", "Search {a} for entries matching a query and return the best matches with their identifiers, titles and a short excerpt of each."),
         ("read", "Read one {a} entry in full by identifier, including its metadata, body text and any attachments listed by name and size."),
         ("create", "Create a new {a} entry from the given fields. Ask the person before creating anything they did not request explicitly."),
         ("update", "Update fields of an existing {a} entry. Only the fields given are changed; everything else is left as it was.")]


def tools(count):
    out = []
    for i in range(count):
        area = AREAS[i % len(AREAS)]
        verb, text = VERBS[(i // len(AREAS)) % len(VERBS)]
        props = {
            "query": {"type": "string", "description": f"What to look for in {area}; plain words, no special syntax."},
            "id": {"type": "string", "description": f"Identifier of the {area} entry, as returned by a search."},
            "limit": {"type": "integer", "description": "Largest number of results to return, between 1 and 50.", "minimum": 1, "maximum": 50},
            "since": {"type": "string", "description": "Only entries changed at or after this ISO 8601 time."},
            "fields": {"type": "object", "description": "Field names and their new values.", "additionalProperties": {"type": "string"}},
        }
        out.append({"type": "function", "function": {
            "name": f"{area}_{verb}", "description": text.format(a=area) + " Times are ISO 8601 in the person's time zone. Results are ordered newest first unless a query ranks them.",
            "parameters": {"type": "object", "properties": props, "required": ["query"] if verb == "search" else ["id"] if verb != "create" else ["fields"]}}})
    return out


SYSTEM_LONG = " ".join([
    "You are a careful personal assistant working on the person's own computer.",
    "Answer directly when you already know the answer; use a tool only when the answer depends on the person's own data.",
    "Before any action that changes data, say what you are about to do in one sentence.",
    "Keep answers short and concrete, prefer lists for steps, and never invent identifiers, dates or names.",
    "If a tool fails, say so plainly and suggest one alternative. Do not retry the same call more than once.",
    "When the request is ambiguous, ask one clarifying question instead of guessing.",
] * 4)

rows = []
for i, prompt in enumerate(SHORT if CASE == "short" else LONG):
    system = SYSTEM_LONG if CASE == "long" else f"[{os.urandom(6).hex()}] You are a helpful assistant."
    body = {"model": MODEL, "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "max_tokens": MAXTOK, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": True}}
    if CASE == "long":
        body["tools"] = tools(int(os.environ.get("SPEC_BENCH_TOOLS", "14")))
    if MODE == "greedy":
        body["temperature"] = 0
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time(); stamps = []; usage = {}; text = []
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            for line in r:
                line = line.decode().strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                data = json.loads(line[5:]); usage = data.get("usage") or usage
                for c in data.get("choices", []):
                    d = c.get("delta", {})
                    if d.get("content") or d.get("reasoning_content") or d.get("tool_calls"):
                        stamps.append(time.time())
                        text.append((d.get("reasoning_content") or "") + (d.get("content") or "") + json.dumps(d.get("tool_calls") or ""))
    except Exception as e:  # a failed request is recorded, not fatal
        print(f"SPEC_BENCH_ERROR {TAG} {CASE} {MODE} {i}: {e}", flush=True)
        rows.append({"tag": TAG, "case": CASE, "mode": MODE, "i": i, "error": str(e)})
        continue
    n = usage.get("completion_tokens", len(stamps))
    span = stamps[-1] - stamps[0] if len(stamps) > 1 else 0.0
    rows.append({"tag": TAG, "case": CASE, "mode": MODE, "i": i, "prompt_tokens": usage.get("prompt_tokens"), "n": n,
                 "chunks": len(stamps), "ttft": (stamps[0] - t0) if stamps else None, "span": span,
                 "rate": (n - 1) / span if span > 0 else None, "text": "".join(text)})
with open(OUT, "a") as f:
    for row in rows:
        f.write(json.dumps(row) + "\n")
ok = [r for r in rows if r.get("rate")]
tokens = sum(r["n"] - 1 for r in ok); span = sum(r["span"] for r in ok)
print("SPEC_BENCH_SUMMARY " + json.dumps({"tag": TAG, "case": CASE, "mode": MODE, "requests": len(ok), "failed": len(rows) - len(ok),
      "tokens": tokens, "decode_tps": round(tokens / span, 2) if span else None,
      "prompt_tokens": [r["prompt_tokens"] for r in ok][:2], "per_request": [round(r["rate"], 1) for r in ok]}), flush=True)
