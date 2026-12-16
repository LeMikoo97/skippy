"""Markdown tables for the trace comparison tool."""

from .trace_steps import TERMS


def cell(value, digits=1):
    if value is None:
        return "-"
    return f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def steps_report(label, steps, kinds, groups, model, spans, limit, ane_rows=()):
    out = [f"## {label}", "", f"{len(steps)} steps in the profiled window.", "",
           "Step kinds (milliseconds; rows, prompts and tokens are medians):", "",
           table(["kind", "steps", "wall p50", "wall p95", "gpu p50", "rows", "prompts",
                  "prompt tokens", "share of wall %"],
                 [[k, v["steps"], v["wall_p50"], v["wall_p95"], v["gpu_p50"], v["rows"],
                   v["prompts"], v["tokens"], v["share"]] for k, v in kinds.items()]), ""]
    out += ["Step groups, most frequent first:", "",
            table(["kind", "rows", "prompts", "prompt tokens", "depth", "steps", "wall p50",
                   "wall p95", "gpu p50", "host p50", "share %"],
                  [[g["kind"], g["rows"], g["prompts"], g["tokens"], g["depth"], g["steps"],
                    g["wall_p50"], g["wall_p95"], g["gpu_p50"], g["host_p50"], g["share"]]
                   for g in groups[:limit]]), ""]
    out += model_lines(model) + span_lines(spans) + ane_span_lines(ane_rows)
    return "\n".join(out)


def model_lines(model):
    if model is None:
        return ["Step cost model: too few steps to fit.", ""]
    rows = [[t, "not estimated" if c is None else f"{c:.3f}"] for t, c in model["terms"].items()]
    return ["Step cost model, wall milliseconds per step = sum of term x count:", "",
            table(["term", "ms"], rows), "",
            f"Fit over {model['steps']} steps; residual p50 {cell(model['residual_p50'], 2)} ms, "
            f"p95 {cell(model['residual_p95'], 2)} ms; steps with more than one prompt: "
            f"{model['multi_prompt_steps']}.", ""]


def span_lines(spans):
    out = ["Host spans, mean ms per step (spans nest: do not add rows):", ""]
    for kind, rows in spans.items():
        if rows:
            out += [f"{kind}: " + "; ".join(f"{n} {v:.2f}" for n, v in rows), ""]
    return out


def ane_span_lines(ane_rows):
    if not ane_rows:
        return []
    return [
        "ANE spans (ms):",
        "",
        table(
            ["span", "count", "total ms", "p50 ms", "p95 ms"],
            [
                [
                    row["name"],
                    row["count"],
                    cell(row["total_ms"], 2),
                    cell(row["p50_ms"], 2),
                    cell(row["p95_ms"], 2),
                ]
                for row in ane_rows
            ],
        ),
        "",
    ]


def requests_report(label, summary, rows, limit):
    out = [f"## {label}", ""]
    if not rows:
        return "\n".join(out + ["No requests with tokens in this trace.", ""])
    linked = summary.get("attribution") == "linked"
    if not linked:
        out += ["Note: this trace has no per-request step links; window columns count any "
                "prompt-bearing step between arrival and first token and can include other "
                "concurrent requests.", ""]
    wait_col, wait_key = ("wait ms", "wait_ms") if linked else ("window wait est ms", "window_wait_est_ms")
    steps_col, steps_key = ("prompt steps", "prompt_steps") if linked else ("window prompt steps (est)", "window_prompt_steps")
    out += [table(["metric", "value"], [[k, v] for k, v in summary.items()]), "",
            table(["request", "prompt tokens", "admission span ms", wait_col, steps_col,
                   "stall ms", "longest gap ms", "first token ms", "total ms", "cache hit",
                   "matched tokens"],
                  [[r["rid"], r["prompt_tokens"], r["admit_ms"], r[wait_key], r[steps_key],
                    r["stall_ms"], r["longest_gap_ms"], r["first_token_ms"], r["total_ms"],
                    r["hit"], r["matched_tokens"]] for r in rows[:limit]]), ""]
    return "\n".join(out)


COMPARED = (("tokens_per_s", "tokens per second", 1), ("first_token_p50", "first token p50 ms", 1),
            ("first_token_p95", "first token p95 ms", 1),
            ("between_tokens_p50", "between tokens p50 ms", 1),
            ("admit_mean", "admission span, mean ms", 1),
            ("stall_mean", "stall while generating, mean ms", 1),
            ("longest_gap_mean", "longest gap between tokens, mean ms", 1))
COMPARED_LINKED = (("wait_mean", "wait before first prompt step, mean ms", 1),
                   ("prompt_steps_mean", "prompt steps before first token, mean", 1))
COMPARED_WINDOW = (("window_wait_est_mean", "window wait before prompt step (est), mean ms", 1),
                   ("window_prompt_steps_mean", "window prompt steps before first token (est), mean", 1))


def change(a, b):
    if a in (None, 0) or b is None:
        return None
    return f"{100 * (b - a) / a:+.1f}%"


def compare_report(label, name_a, name_b, a, b, kinds_a, kinds_b, models):
    metrics = list(COMPARED[:4])
    if a.get("attribution") == "linked" or b.get("attribution") == "linked":
        metrics.extend(COMPARED_LINKED)
    if a.get("attribution") == "window_estimate" or b.get("attribution") == "window_estimate":
        metrics.extend(COMPARED_WINDOW)
    metrics.extend(COMPARED[4:])
    rows = [[title, a.get(key), b.get(key), change(a.get(key), b.get(key))]
            for key, title, _ in metrics]
    rows.append(["requests", a.get("requests"), b.get("requests"), None])
    rows.append(["cache hits", f"{a.get('hits')} of {a.get('requests')}",
                 f"{b.get('hits')} of {b.get('requests')}", None])
    out = [f"## {label}", "", table(["", name_a, name_b, "change"], rows), "",
           "Step kinds (count; wall p50 ms; share of wall %):", "",
           table(["kind", name_a, name_b],
                 [[k, kind_text(kinds_a[k]), kind_text(kinds_b[k])] for k in kinds_a]), ""]
    if all(models):
        out += ["Step cost model terms (ms):", "",
                table(["term", name_a, name_b],
                      [[t, term_text(models[0], t), term_text(models[1], t)] for t in TERMS]), ""]
    return "\n".join(out)


def kind_text(k):
    if not k["steps"]:
        return "none"
    return f"{k['steps']}; {k['wall_p50']:.1f}; {k['share']:.0f}"


def term_text(model, term):
    value = model["terms"][term]
    return "not estimated" if value is None else f"{value:.3f}"
