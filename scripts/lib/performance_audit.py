"""Check that a finished performance job is the measurement its plan admitted."""

from .performance_arms import may_reject
from .performance_plan import scenario


def audit(plan, record, node, *, hardware=None):
    """What keeps `record` from being the measurement `plan` admitted, one sentence each; none
    when it held. A job that succeeded can still have run an arm without a setting, cut its
    output short or lost a metric, and its cells are then not like for like."""
    shape = scenario(plan.get("servers"))
    points = {(server["id"], point["id"]): (server, point)
              for server in shape["servers"] for point in server["points"]}
    kinds = {arm["label"]: arm["kind"] for arm in plan["arms"]}
    samples = record["samples"]
    cells = len(points) * len(plan["models"])
    expected = cells * len(plan["arms"]) * plan["rounds"]
    host = record.get("host") or {}
    ran_on = host.get("node")
    # a dict keeps each sentence once, in the order found: the rounds repeat the same fault
    found = {}
    if isinstance(node, str):
        if ran_on != node:
            found[f"it ran on {ran_on}, not the pinned {node}"] = None
    elif node is not None:
        allowed = list(node)
        if len(allowed) == 1:
            if ran_on != allowed[0]:
                found[f"it ran on {ran_on}, not the pinned {allowed[0]}"] = None
        elif allowed and ran_on not in allowed:
            found[f"it ran on {ran_on}, not in the allowed pool ({', '.join(allowed)})"] = None
    if hardware is not None:
        actual_hw = host.get("gpu") or host.get("chip")
        if actual_hw != hardware:
            found[f"it ran on {actual_hw or 'unknown hardware'}, not the required {hardware}"] = None
    if plan.get("split") and not host.get("split"):
        found["split plan evidence is missing split host metadata"] = None
    if len(samples) != expected:
        found[f"{len(samples)} measured samples, not the {expected} its arms, points and rounds make"] = None
    traced = len((record.get("diagnostic") or {}).get("samples") or [])
    if plan["trace"] and traced != cells:
        found[f"{traced} traced samples, not one for each of its {cells} points"] = None
    for sample in samples:
        where = f'{sample["arm"]} at {sample["point"]}'
        known = points.get((sample["server"], sample["point"]))
        if known is None or sample["arm"] not in kinds or sample["model"] not in plan["models"]:
            found[f"{where} is not a cell of the plan"] = None
            continue
        server, point = known
        for flag in sample["unsupported"]:
            found[f'{sample["arm"]} ran without {flag}'] = None
        if sample["rejected"] is not None:
            if not may_reject({"kind": kinds[sample["arm"]]}, server, point):
                found[f"{where} failed requests its pool could hold"] = None
            continue
        metrics = sample["metrics"]
        if any(value is None for value in metrics.values()):
            found[f"{where} is missing a metric"] = None
        if "output_tokens" in point and metrics.get("output_tokens_mean") != point["output_tokens"]:
            found[f'{where} wrote {metrics.get("output_tokens_mean")} tokens a request, '
                  f'not the {point["output_tokens"]} asked for'] = None
    return list(found)
