"""Per-step tables and a fitted step cost model from scheduler step spans."""

import math
import statistics

TERMS = ("fixed", "per_row", "per_row_per_1k_context", "per_prompt_token", "per_prompt",
         "mixed", "mixed_per_row", "per_extra_microbatch")


def percentile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    k = (len(ordered) - 1) * p / 100
    low = int(k)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (k - low)


def median(values):
    return float(statistics.median(values)) if values else None


def bucket(n, edges):
    return next((label for limit, label in edges if n <= limit), edges[-1][1])


ROWS = ((0, "0"), (1, "1"), (4, "2-4"), (8, "5-8"), (16, "9-16"), (math.inf, "17+"))
PROMPTS = ((0, "0"), (1, "1"), (2, "2"), (4, "3-4"), (math.inf, "5+"))
TOKENS = ((0, "0"), (63, "1-63"), (255, "64-255"), (511, "256-511"), (1023, "512-1023"),
          (2048, "1024-2048"), (math.inf, ">2048"))
DEPTH = ((999.999, "<1k"), (4000, "1k-4k"), (math.inf, ">4k"))


def depth_label(step):
    return "n/a" if step.context is None else bucket(step.context, DEPTH)


def group_key(step):
    return (step.kind, bucket(step.decode_rows, ROWS), bucket(step.prompts, PROMPTS),
            bucket(step.prompt_tokens, TOKENS), depth_label(step))


def microbatches(step, microbatch):
    return math.ceil((step.decode_rows + step.prompt_tokens) / microbatch)


def step_table(steps):
    """Rows of one group per (kind, rows, prompts, prompt tokens, depth), by step count."""
    groups = {}
    for step in steps:
        groups.setdefault(group_key(step), []).append(step)
    total = sum(s.wall_ms for s in steps) or 1.0
    rows = []
    for key, members in groups.items():
        wall = [s.wall_ms for s in members]
        gpu = [s.gpu_ms for s in members]
        rows.append(dict(zip(("kind", "rows", "prompts", "tokens", "depth"), key),
                         steps=len(members), wall_p50=median(wall), wall_p95=percentile(wall, 95),
                         gpu_p50=median(gpu), host_p50=median([s.wall_ms - s.gpu_ms for s in members]),
                         share=100 * sum(wall) / total))
    return sorted(rows, key=lambda r: -r["steps"])


def kind_table(steps):
    total = sum(s.wall_ms for s in steps) or 1.0
    out = {}
    for kind in ("decode-only", "mixed", "prompt-only"):
        members = [s for s in steps if s.kind == kind]
        wall = [s.wall_ms for s in members]
        out[kind] = dict(steps=len(members), wall_p50=median(wall), wall_p95=percentile(wall, 95),
                         rows=median([s.decode_rows for s in members]),
                         prompts=median([s.prompts for s in members]),
                         tokens=median([s.prompt_tokens for s in members]),
                         gpu_p50=median([s.gpu_ms for s in members]),
                         share=100 * sum(wall) / total)
    return out


def host_span_table(steps, top=8):
    """Mean milliseconds per step of each host span, by step kind. Spans nest: do not add rows."""
    out = {}
    for kind in ("decode-only", "mixed", "prompt-only"):
        members = [s for s in steps if s.kind == kind]
        names = {n for s in members for n in s.host}
        means = {n: sum(s.host.get(n, 0.0) for s in members) / len(members) for n in names}
        out[kind] = sorted(means.items(), key=lambda kv: -kv[1])[:top]
    return out


def ane_span_table(ane_spans):
    """Summary rows for ANE spans in milliseconds, ordered by total time descending."""
    rows = [
        dict(
            name=name,
            count=len(durations),
            total_ms=sum(durations),
            p50_ms=median(durations),
            p95_ms=percentile(durations, 95),
        )
        for name, durations in ane_spans.items()
        if durations
    ]
    return sorted(rows, key=lambda r: (-r["total_ms"], r["name"]))


def features(step, microbatch):
    rows = step.decode_rows
    context = (step.context or 0.0) if rows > 0 else 0.0
    mixed = 1 if step.kind == "mixed" else 0
    return [1.0, rows, rows * context / 1000, step.prompt_tokens, step.prompts, mixed,
            mixed * rows, max(microbatches(step, microbatch) - 1, 0)]


def solve(matrix, vector):
    """Gaussian elimination with partial pivoting; None when singular."""
    n = len(vector)
    a = [row[:] + [v] for row, v in zip(matrix, vector)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[pivot][col]) < 1e-9:
            return None
        a[col], a[pivot] = a[pivot], a[col]
        for r in range(col + 1, n):
            factor = a[r][col] / a[col][col]
            a[r] = [x - factor * y for x, y in zip(a[r], a[col])]
    x = [0.0] * n
    for r in reversed(range(n)):
        x[r] = (a[r][n] - sum(a[r][c] * x[c] for c in range(r + 1, n))) / a[r][r]
    return x


def least_squares(rows, y):
    """Fit y = rows . c on the columns that vary; returns (coefficients, dropped columns)."""
    width = len(rows[0])
    keep = [j for j in range(width) if any(r[j] != 0 for r in rows)]
    while keep:
        scale = [max(abs(r[j]) for r in rows) for j in keep]
        x = [[r[j] / s for j, s in zip(keep, scale)] for r in rows]
        gram = [[sum(a * b for a, b in zip(ci, cj)) for cj in zip(*x)] for ci in zip(*x)]
        moment = [sum(a * b for a, b in zip(ci, y)) for ci in zip(*x)]
        solution = solve(gram, moment)
        if solution is not None:
            coef = [0.0] * width
            for j, c, s in zip(keep, solution, scale):
                coef[j] = c / s
            return coef, [j for j in range(width) if j not in keep]
        keep.pop()
    return [0.0] * width, list(range(width))


def fit(steps, microbatch=512, key=lambda s: s.wall_ms):
    """Least-squares step cost model; terms with no variation in the data are reported as None."""
    if len(steps) < 2:
        return None
    rows = [features(s, microbatch) for s in steps]
    y = [key(s) for s in steps]
    coef, dropped = least_squares(rows, y)
    residual = [abs(v - sum(c * f for c, f in zip(coef, r))) for v, r in zip(y, rows)]
    terms = {t: (None if j in dropped else round(c, 4)) for j, (t, c) in enumerate(zip(TERMS, coef))}
    return dict(terms=terms, steps=len(steps), residual_p50=median(residual),
                residual_p95=percentile(residual, 95),
                multi_prompt_steps=sum(1 for s in steps if s.prompts > 1))


def predict(model, step, microbatch=512):
    coef = [model["terms"][t] or 0.0 for t in TERMS]
    return sum(c * f for c, f in zip(coef, features(step, microbatch)))
