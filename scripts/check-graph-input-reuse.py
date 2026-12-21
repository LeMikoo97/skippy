#!/usr/bin/env python3
"""Fail when a graph input class can never be reused.

llama.cpp reuses a decode graph only when every input's can_reuse() says
so, and llm_graph_input_i defaults to false. An input class that forgets to
override it is still correct, but the whole graph is rebuilt on the CPU for
every token (Inkling lost most of its decode time this way). This scans the
prepared llama.cpp tree and requires each input class to define can_reuse
or inherit one, unless it is listed below with a reason.
"""

import os
import re
import sys
from pathlib import Path

# Inputs that never sit on a steady decode path, so rebuilding is fine.
ALLOWED = {
    "llm_graph_input_pos_bucket": "encoder-only relative position buckets",
    "llm_graph_input_pos_bucket_kv": "T5 decoder buckets, upstream",
    "llm_graph_input_mean": "embedding pooling",
    "llm_graph_input_cls": "embedding pooling",
    "llm_graph_input_cross_embd": "encoder-decoder cross attention, upstream",
    "llm_graph_input_attn_no_cache": "cache-less (embedding/prefill) attention",
    "llm_graph_input_attn_cross": "encoder-decoder cross attention, upstream",
    "llm_graph_input_k_shift": "one-off KV shift graph",
    "llm_graph_input_attn_clef": "cache-less embedding attention",
    "llm_graph_input_attn_media": "cache-less media prefill attention",
}

CLASS = re.compile(
    r"\b(?P<kind>class|struct)\s+(?P<name>\w+(?:::\w+)*)\s*(?:final\s*)?:\s*(?P<bases>[^{;]*)\{"
)
BASE = re.compile(
    r"\b(?:(?P<access>public|protected|private)\s+)?(?:virtual\s+)?(?:\w+::)*(?P<name>llm_graph_input_\w+)"
)


# Comments, string literals and character literals, matched in one pass so a
# "//" inside a string is not taken for a comment. The first alternative is a
# raw string literal, which may hold both quotes and slashes. A digit
# separator (1'000, 0xAB'CD) comes before a character literal so it is not taken
# for one.
IGNORED = re.compile(
    r"""R"([^ ()\\\t\n]{0,16})\(.*?\)\1"|//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\w(?:'\w)+|'(?:\\.|[^'\\])*'""",
    re.S,
)


def code(text):
    """Drop comments and the contents of string and character literals."""
    return IGNORED.sub("", text)


def graph_input_base(kind, bases):
    # A struct inherits publicly by default; a class must say `public`.
    for access, name in BASE.findall(bases):
        if access == "public" or (access == "" and kind == "struct"):
            return name
    return None


def direct(body):
    """Keep only a class body's top level, without nested classes or function bodies."""
    kept, depth = [], 0
    for char in body:
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
        elif depth == 0:
            kept.append(char)
    return "".join(kept)


def classes(root):
    found = {}
    for path in sorted(list(root.glob("src/*.[ch]*")) + list(root.glob("src/models/*.[ch]*"))):
        text = code(path.read_text(errors="replace"))
        for match in CLASS.finditer(text):
            base = graph_input_base(match.group("kind"), match.group("bases"))
            if base is None:
                continue
            depth, end = 1, match.end()
            while depth and end < len(text):
                depth += {"{": 1, "}": -1}.get(text[end], 0)
                end += 1
            body = text[match.end():end]
            found[match.group("name")] = (base, re.search(r"\bbool\s+can_reuse\s*\(", direct(body)) is not None, path.relative_to(root))
    return found


def reusable(name, found, seen=()):
    if name == "llm_graph_input_i" or name not in found or name in seen:
        return False
    base, own, _ = found[name]
    return own or reusable(base, found, seen + (name,))


def main():
    root = Path(os.environ.get("LLAMA_WORKDIR") or Path(__file__).resolve().parent.parent / ".deps/llama.cpp")
    if not (root / "src/llama-graph.h").is_file():
        print(f"missing prepared llama.cpp at {root}; run scripts/prepare-llama.sh", file=sys.stderr)
        return 1
    found = classes(root)
    missing = [
        (name, path)
        for name, (_, _, path) in sorted(found.items())
        if name not in ALLOWED and not reusable(name, found)
    ]
    for name, path in missing:
        print(f"{path}: {name} has no can_reuse(); every decode would rebuild the graph", file=sys.stderr)
    stale = sorted(name for name in ALLOWED if name not in found)
    for name in stale:
        print(f"allowlisted graph input {name} no longer exists; drop it", file=sys.stderr)
    return 1 if missing or stale else 0


if __name__ == "__main__":
    sys.exit(main())
