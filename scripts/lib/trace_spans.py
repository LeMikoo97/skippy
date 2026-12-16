"""Read OpenTelemetry trace exports from serving runs into steps and requests."""

import bisect
import io
import json
import tarfile
from dataclasses import dataclass, field
from pathlib import Path

STEP = "stage.scheduler_feature_iteration"
GPU_BUFFERS = ("cuda.command_buffer", "mtl.command_buffer")
GPU_IDLE = ("cuda.idle", "mtl.idle")
GAPS = ("stage.scheduler_coalesce", "stage.scheduler_idle")
REQUEST_SPANS = (
    "stage.openai_generation_summary",
    "stage.openai_generation_admit",
    "stage.openai_generation_token_admit",
    "stage.openai_decode_token",
)
DECODE_SPANS = (
    "stage.openai_decode",
    "stage.openai_decode_token",
    "stage.openai_decode_summary",
)
HOST_PREFIXES = ("llama.", "skippy.", "native.", "ggml.", "stage.scheduler_",
                 "stage.runtime_", "cuda.", "mtl.", "ane.")
SUFFIX = ".otlp.jsonl"


@dataclass
class Step:
    start: float
    end: float
    decode_rows: int
    prompts: int
    prompt_tokens: int
    gpu_attr_ms: float
    gpu_ms: float = 0.0
    context: float | None = None
    host: dict = field(default_factory=dict)
    links: tuple = ()
    requests: frozenset = field(default_factory=frozenset)
    prefill_requests: frozenset = field(default_factory=frozenset)

    @property
    def wall_ms(self):
        return self.end - self.start

    @property
    def kind(self):
        if self.prompts > 0 and self.decode_rows > 0:
            return "mixed"
        return "prompt-only" if self.prompts > 0 else "decode-only"


@dataclass
class Request:
    rid: str
    start: float
    end: float
    first_token_ms: float
    prompt_tokens: int
    output_tokens: int
    hit_kind: str | None
    matched_tokens: int
    admit_start: float | None = None
    admit_ms: float | None = None
    tokens: list = field(default_factory=list)

    @property
    def arrival(self):
        return min(self.start, self.admit_start) if self.admit_start is not None else self.start

    @property
    def first_token(self):
        return self.start + self.first_token_ms

    @property
    def hit(self):
        return self.hit_kind not in (None, "", "none")


@dataclass
class Trace:
    label: str
    steps: list
    requests: list
    ane_spans: dict = field(default_factory=dict)


def attribute(value):
    kind, raw = next(iter(value.items()))
    return int(raw) if kind == "intValue" else raw


def millis(span, key):
    return int(span[key]) / 1e6


def attrs(span):
    return {a["key"]: attribute(a["value"]) for a in span.get("attributes", [])}


def number(attributes, key, default=0.0):
    value = attributes.get(key)
    return default if value is None else float(value)


def read_spans(lines):
    for line in lines:
        if not line.strip():
            continue
        for resource in json.loads(line).get("resourceSpans", []):
            for scope in resource.get("scopeSpans", []):
                yield from scope.get("spans", [])


def is_host(name):
    return name.startswith(HOST_PREFIXES) and name not in (STEP, *GPU_BUFFERS, *GPU_IDLE, *GAPS)


def step_from(span):
    a = attrs(span)
    links = tuple(link["spanId"] for link in span.get("links", []) if link.get("spanId"))
    return Step(millis(span, "startTimeUnixNano"), millis(span, "endTimeUnixNano"),
                int(number(a, "skippy.scheduler.decode_requests")),
                int(number(a, "skippy.scheduler.prefill_requests")),
                int(number(a, "skippy.scheduler.prefill_tokens")),
                number(a, "skippy.span.gpu_execute_ms"),
                links=links)


def request_from(span):
    a = attrs(span)
    return Request(str(a.get("skippy.request_id")), millis(span, "startTimeUnixNano"),
                   millis(span, "endTimeUnixNano"), number(a, "llama_stage.first_token_ms"),
                   int(number(a, "llama_stage.prompt_token_count")),
                   int(number(a, "llama_stage.completion_token_count")),
                   a.get("skippy.kv.hit_kind"),
                   int(number(a, "skippy.kv.matched_prefix_tokens")))


def build(label, spans):
    steps, buffers, hosts, ane_spans, requests, admits, tokens = [], [], [], {}, {}, {}, {}
    parent_of, span_rid, span_name = {}, {}, {}
    for span in spans:
        name = span["name"]
        sid = span.get("spanId")
        parent = span.get("parentSpanId")
        if sid:
            span_name[sid] = name
            if parent:
                parent_of[sid] = parent
        a = attrs(span)
        rid_attr = a.get("skippy.request_id")
        if sid and rid_attr is not None:
            span_rid[sid] = str(rid_attr)
        start, end = millis(span, "startTimeUnixNano"), millis(span, "endTimeUnixNano")
        if name.startswith("ane."):
            ane_spans.setdefault(name, []).append(max(0.0, end - start))
        if name == STEP:
            steps.append(step_from(span))
        elif name in GPU_BUFFERS:
            buffers.append((start, number(a, "skippy.gpu.execute_ms")))
        elif is_host(name):
            hosts.append((start, end, name))
        elif name == "stage.openai_generation_summary":
            request = request_from(span)
            requests[request.rid] = request
        elif name == "stage.openai_generation_admit":
            rid = str(rid_attr)
            admits[rid] = (start, end - start)
        elif name == "stage.openai_decode_token":
            tokens.setdefault(str(rid_attr), []).append(end)
    steps.sort(key=lambda s: s.start)
    attach_children(steps, buffers, hosts)
    attach_step_requests(steps, parent_of, span_rid, span_name)
    for rid, request in requests.items():
        request.tokens = sorted(tokens.get(rid, []))
        request.admit_start, request.admit_ms = admits.get(rid, (None, None))
    attach_context(steps, list(requests.values()))
    return Trace(label, steps, sorted(requests.values(), key=lambda r: r.start), ane_spans)


def resolve_span_request(span_id, parent_of, span_rid, span_name):
    seen = set()
    cur = span_id
    is_decode = False
    while cur and cur not in seen:
        if span_name.get(cur) in DECODE_SPANS:
            is_decode = True
        if cur in span_rid:
            return span_rid[cur], is_decode
        seen.add(cur)
        cur = parent_of.get(cur)
    return None, False


def attach_step_requests(steps, parent_of, span_rid, span_name):
    for step in steps:
        if not step.links:
            continue
        rids, prefill_rids = set(), set()
        for sid in step.links:
            rid, is_decode = resolve_span_request(sid, parent_of, span_rid, span_name)
            if rid is not None:
                rids.add(rid)
                if not is_decode:
                    prefill_rids.add(rid)
        step.requests = frozenset(rids)
        step.prefill_requests = frozenset(prefill_rids)


def owner(starts, steps, t):
    k = bisect.bisect_right(starts, t) - 1
    return k if k >= 0 and t <= steps[k].end + 0.5 else None


def attach_children(steps, buffers, hosts):
    starts = [s.start for s in steps]
    seen = set()
    for t, execute in buffers:
        k = owner(starts, steps, t)
        if k is not None:
            steps[k].gpu_ms += execute
            seen.add(k)
    for k, step in enumerate(steps):
        if k not in seen:
            step.gpu_ms = step.gpu_attr_ms
    for start, end, name in hosts:
        k = owner(starts, steps, start)
        if k is not None:
            steps[k].host[name] = steps[k].host.get(name, 0.0) + end - start


def attach_context(steps, requests):
    live = [r for r in requests if r.tokens]
    for step in steps:
        depth = [r.prompt_tokens + 1 + bisect.bisect_right(r.tokens, step.start)
                 for r in live if r.first_token <= step.start < r.tokens[-1]]
        step.context = sum(depth) / len(depth) if depth else None


def trace_files(path):
    path = Path(path)
    if path.is_dir():
        return sorted(path.rglob("*" + SUFFIX))
    return [path]


def label_of(name):
    name = Path(name).name
    return name[: -len(SUFFIX)] if name.endswith(SUFFIX) else name


def load(path, points=()):
    """Return {load point label: Trace} for a file, a directory or a .tar.gz of exports.

    With `points`, only those load points are read.
    """
    path = Path(path)
    if path.name.endswith((".tar.gz", ".tgz")):
        return load_tar(path, points)
    return {label_of(f): read_file(f) for f in trace_files(path)
            if not points or label_of(f) in points}


def read_file(path):
    with open(path, encoding="utf-8") as lines:
        return build(label_of(path), read_spans(lines))


def load_tar(path, points=()):
    out = {}
    with tarfile.open(path) as archive:
        for member in archive:
            if member.isfile() and member.name.endswith(SUFFIX) \
                    and (not points or label_of(member.name) in points):
                text = io.TextIOWrapper(archive.extractfile(member), encoding="utf-8")
                out[label_of(member.name)] = build(label_of(member.name), read_spans(text))
    return out
