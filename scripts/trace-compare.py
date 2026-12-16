#!/usr/bin/env python3
"""Read serving-run traces: step cost model, per-request timelines, two runs side by side.

A trace is an OpenTelemetry export (`*.otlp.jsonl`). A run is a file, a directory
holding such files, or a `.tar.gz` of them; each file is one load point, named by
its file name without `.otlp.jsonl`.

  steps     per-step table by kind, rows, prompts, prompt tokens and context depth;
            host span time against GPU time; a fitted step cost model
  requests  per-request admission wait, stall while generating, first token, cache hits
  compare   two runs, load point by load point (same file name, or the second run's
            name with --suffix-b added)
"""

import argparse
import json
import sys

from lib.trace_render import compare_report, requests_report, steps_report
from lib.trace_requests import profiled, request_table, summary
from lib.trace_spans import load
from lib.trace_steps import ane_span_table, fit, host_span_table, kind_table, step_table


def selected(run, points):
    return {k: v for k, v in sorted(run.items()) if not points or k in points}


def run_steps(args):
    out, data = [], {}
    for label, trace in selected(load(args.run, args.point), args.point).items():
        _, steps = profiled(trace, args.skip_requests)
        steps = [s for s in steps if args.max_step_ms is None or s.wall_ms <= args.max_step_ms]
        kinds, groups = kind_table(steps), step_table(steps)
        model, spans = fit(steps, args.microbatch), host_span_table(steps)
        entry = dict(kinds=kinds, groups=groups, model=model)
        ane_rows = ane_span_table(trace.ane_spans)
        if ane_rows:
            entry["ane_spans"] = ane_rows
        data[label] = entry
        out.append(steps_report(label, steps, kinds, groups, model, spans, args.limit, ane_rows))
    return data, out


def run_requests(args):
    out, data = [], {}
    for label, trace in selected(load(args.run, args.point), args.point).items():
        rows, stats = request_table(trace, args.skip_requests), summary(trace, args.skip_requests)
        data[label] = dict(summary=stats, requests=rows)
        out.append(requests_report(label, stats, rows, args.limit))
    return data, out


def run_compare(args):
    run_a = load(args.a, args.point)
    run_b = load(args.b, [p + args.suffix_b for p in args.point])
    out, data = [], {}
    for label, trace_a in selected(run_a, args.point).items():
        trace_b = run_b.get(label + args.suffix_b)
        if trace_b is None:
            out.append(f"## {label}\n\nNo load point named {label + args.suffix_b} in the second run.\n")
            continue
        _, steps_a = profiled(trace_a, args.skip_requests)
        _, steps_b = profiled(trace_b, args.skip_requests)
        a, b = summary(trace_a, args.skip_requests), summary(trace_b, args.skip_requests)
        models = (fit(steps_a, args.microbatch), fit(steps_b, args.microbatch))
        data[label] = dict(a=a, b=b, models=models)
        out.append(compare_report(label, args.name_a, args.name_b, a, b,
                                  kind_table(steps_a), kind_table(steps_b), models))
    return data, out


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--point", action="append", default=[],
                        help="only this load point (repeatable)")
    common.add_argument("--skip-requests", type=int, default=2,
                        help="warm-up requests to leave out per load point (default 2)")
    common.add_argument("--microbatch", type=int, default=512,
                        help="micro-batch size in tokens for the micro-batch term (default 512)")
    common.add_argument("--limit", type=int, default=25, help="rows per table (default 25)")
    common.add_argument("--json", action="store_true", help="print JSON instead of Markdown")
    steps = sub.add_parser("steps", parents=[common], help="step table and step cost model")
    steps.add_argument("run")
    steps.add_argument("--max-step-ms", type=float, default=None,
                       help="leave out steps longer than this (default: keep all)")
    steps.set_defaults(func=run_steps)
    reqs = sub.add_parser("requests", parents=[common], help="per-request timeline")
    reqs.add_argument("run")
    reqs.set_defaults(func=run_requests)
    cmp = sub.add_parser("compare", parents=[common], help="two runs side by side")
    cmp.add_argument("a")
    cmp.add_argument("b")
    cmp.add_argument("--suffix-b", default="", help="added to a load point's name to find it in the second run")
    cmp.add_argument("--name-a", default="A")
    cmp.add_argument("--name-b", default="B")
    cmp.set_defaults(func=run_compare)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        data, text = args.func(args)
    except (OSError, KeyError, ValueError) as error:
        sys.exit(f"trace-compare: {error}")
    if not data and not text:
        sys.exit("trace-compare: no trace files (*.otlp.jsonl) found")
    print(json.dumps(data, indent=1) if args.json else "\n".join(text))


if __name__ == "__main__":
    main()
