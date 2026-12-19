"""Plan a same-host performance comparison: its arms, rounds and the JY jobs that run them."""

import json
import math
import re
import shlex
from pathlib import Path

from .ci_artifacts import digest, read_json
from .inference_inputs import fixture
from .performance_backends import BACKENDS
from .performance_load import AIPERF_VERSION, DATASETS, dataset, request_rate

ROOT = Path(__file__).resolve().parents[2]
SCENARIO = ROOT / "ci/inference-performance.json"
SKIPPY = "https://github.com/Mesh-LLM/skippy.git"
LLAMA = "https://github.com/ggml-org/llama.cpp.git"
SHA = re.compile(r"[0-9a-f]{40}")
PULL_REQUEST = re.compile(r"pr:([1-9][0-9]{0,6})")
BRANCH = re.compile(r"branch:([A-Za-z0-9._/-]{1,200})")
COMPONENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
NODE = re.compile(r"[A-Za-z0-9._-]{1,64}")
MAX_ROUNDS = 9
# What JY gives one job, before its grace period.
JOB_SECONDS = 18000
POINT_FIELDS = {"id", "concurrency", "depth", "input_tokens", "output_tokens", "requests"}
SERVER_FIELDS = {"id", "lanes", "pool_tokens", "points"}
# A conversation point's run is long enough to replay whole conversations, and ends well
# inside the time AIPerf is given.
DURATION_S = range(60, 3601)
SKIPPY_FLAG = re.compile(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*")
FLAG_VALUE = re.compile(r"[A-Za-z0-9._,:-]{1,64}")
# server_args sets these on every Skippy arm, so a variant's own flags cannot change them
HARNESS_FLAGS = {"startup-timeout-secs", "ctx-size", "n-gpu-layers", "bind-addr", "model-path", "model-id",
                 "generation-concurrency", "speculative-strategy", "kv-pool-tokens", "kv-cache-disk-dir",
                 "debug", "telemetry-level"}
CACHE_BUST_MODES = ("first-turn-prefix", "none")
# What a step is expected to take, in minutes, so the job's progress follows time rather than step count.
BUILD_MINUTES = {"skippy": 15, "llama-server": 5}
NOTE = re.compile(r"[A-Za-z0-9 ._:+-]{1,59}")
PROGRESS = ("progress() { printf '%s%% %s\\n' \"$1\" \"$2\" > \"$JIANYANG_PROGRESS_PATH\"; "
            "echo \"PROGRESS ${JIANYANG_NODE:-?} $(date +%T) $1% $2\"; }")
# A step of at least TICK_MINUTES reports a tick a minute between its start and end, so a watcher sees
# a 15-minute build or a 12-minute replay move. A failed step names itself and exits, since the ERR trap
# would only see the function's return.
TICK_MINUTES = 2
TICKED = ("ticked() { local start=$1 end=$2 minutes=$3 note=$4 ticker status=0; shift 4; "
          "( for i in $(seq 1 \"$minutes\"); do sleep 60; "
          "progress $(( start + (end - start) * i / (minutes + 1) )) \"$i min toward $note\"; done ) & ticker=$!; "
          "\"$@\" || status=$?; kill \"$ticker\" 2>/dev/null || true; wait \"$ticker\" 2>/dev/null || true; "
          "if [ \"$status\" -ne 0 ]; then echo \"inference performance stopped at: $*\" >&2; exit \"$status\"; fi; }")


def count(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    return value


def skippy_flags(server):
    """A variant server's own Skippy flags: names without the dashes, positive counts or short words."""
    flags = server["skippy_flags"]
    if type(flags) is not dict or not flags:
        raise ValueError(f'{server["id"]}: skippy_flags must name at least one flag')
    for name, value in flags.items():
        if not SKIPPY_FLAG.fullmatch(name) or name in HARNESS_FLAGS:
            raise ValueError(f'{server["id"]}: --{name} is not a flag a variant may set')
        if not (type(value) is int and value >= 1 or type(value) is str and FLAG_VALUE.fullmatch(value)):
            raise ValueError(f'{server["id"]}: --{name} needs a positive integer or a short word')
    return flags


def rates(point):
    """A point's per-backend arrivals per second, each a positive number for a backend in the table."""
    value = point["request_rate"]
    if (type(value) is not dict or not value or not set(value) <= set(BACKENDS)
            or not all(type(rate) in {int, float} and 0 < rate <= 100 for rate in value.values())):
        raise ValueError(f'{point["id"]}: request_rate maps backends to positive arrivals per second')
    return value


def lane_context(shape, server):
    """A server's context per lane: its own, for conversations that outgrow the scenario's."""
    return server.get("context_per_lane", shape["context_per_lane"])


def model_context(shape, server, trained):
    """The lane a model is served with: the server's, cut to what the model was trained on.
    Past that it has never seen a position, so it writes nonsense, and a mixture of experts
    routes nonsense through other experts than real text would."""
    return min(lane_context(shape, server), trained)


def conversations_fit(key, trained, shape):
    """Every conversation point in `shape` must hold its dataset's shortest conversation in the
    context `key` serves a lane, or AIPerf would load the dataset and find nothing to replay."""
    for server in shape["servers"]:
        context = model_context(shape, server, trained)
        for point in server["points"]:
            smallest = (dataset(point) or {}).get("smallest_tokens")
            if smallest is not None and context < smallest:
                raise ValueError(f'{key} serves {context} tokens a lane, fewer than the shortest '
                                 f'{point["dataset"]} conversation ({smallest}): leave {server["id"]} out')


def request_tokens(point):
    """What one request of generated prompts holds at its longest: prefix, prompt and output."""
    return point["depth"] + point["input_tokens"] + point["output_tokens"]


def _point_lifecycle(point, index):
    if "restart_before" in point:
        if type(point["restart_before"]) is not bool:
            raise ValueError(f'{point["id"]}: restart_before must be true or false')
        if point["restart_before"] and index == 0:
            raise ValueError(f'{point["id"]}: restart_before cannot be set on a server\'s first point')
    if "warmup_requests" in point:
        count(point["warmup_requests"], f'{point["id"]} warmup_requests', 0)


def generated_point(point, context, index=0):
    """A point of generated prompts: its request shape, which one lane must hold whole."""
    if set(point) - {"request_rate", "prefix_pool_size", "restart_before", "warmup_requests"} != POINT_FIELDS:
        raise ValueError("invalid or duplicate performance point")
    _point_lifecycle(point, index)
    if "request_rate" in point:
        rates(point)
    for field in ("concurrency", "input_tokens", "output_tokens", "requests"):
        count(point[field], f'{point["id"]} {field}')
    depth = count(point["depth"], f'{point["id"]} depth', 0)
    if "prefix_pool_size" in point:
        if depth == 0:
            raise ValueError(f'{point["id"]}: prefix_pool_size requires depth > 0')
        count(point["prefix_pool_size"], f'{point["id"]} prefix_pool_size')
    if request_tokens(point) > context:
        raise ValueError(f'{point["id"]}: one request exceeds a lane\'s context')


def conversation_point(point, context, pool, index=0):
    """A point replaying a pinned dataset, with only the bound its dataset runs to. A
    conversation grows toward a lane's context, so the pool must hold a full lane for each one
    in flight: a failed request is then a fault on every arm, never a pool `llama-server`
    could not fit."""
    entry = DATASETS.get(point["dataset"]) if type(point["dataset"]) is str else None
    optional = {"cache_bust", "restart_before", "warmup_requests"}
    if entry is None or set(point) - optional != {"id", "dataset", "concurrency", entry["bound"]}:
        raise ValueError(f'{point["id"]}: a conversation point names one of {", ".join(DATASETS)} '
                         "and the bound it runs to")
    _point_lifecycle(point, index)
    if "cache_bust" in point:
        if point["dataset"] != "agentx" or point["cache_bust"] not in CACHE_BUST_MODES:
            raise ValueError(f'{point["id"]}: cache_bust is only valid on agentx ({", ".join(CACHE_BUST_MODES)})')
    concurrency = count(point["concurrency"], f'{point["id"]} concurrency')
    bound = count(point[entry["bound"]], f'{point["id"]} {entry["bound"]}')
    if entry["bound"] == "duration_s" and bound not in DURATION_S:
        raise ValueError(f'{point["id"]}: duration_s must be {DURATION_S.start} to {DURATION_S.stop - 1}')
    if pool is not None and pool < concurrency * context:
        raise ValueError(f'{point["id"]}: the pool must hold a full lane for every conversation in flight')


def scenario(named=None):
    """The checked scenario; with `named`, only those servers and their points, to rerun one
    workload without the rest. A server with its own `skippy_flags` is a variant of another,
    and one that replays conversations takes minutes a point: both run only when named, so a
    campaign keeps the same cells and about the same time."""
    value = read_json(SCENARIO)
    if (set(value) != {"schema_version", "context_per_lane", "warmup_requests", "servers"}
            or value["schema_version"] != 1 or not value["servers"]):
        raise ValueError("invalid performance scenario")
    count(value["context_per_lane"], "context_per_lane")
    count(value["warmup_requests"], "warmup_requests", 0)
    servers, points, named_only = set(), set(), set()
    for server in value["servers"]:
        if set(server) - {"skippy_flags", "context_per_lane"} != SERVER_FIELDS or not server["points"]:
            raise ValueError("invalid performance server")
        if not isinstance(server["id"], str) or not COMPONENT.fullmatch(server["id"]):
            raise ValueError("server id must be one safe path component")
        if "skippy_flags" in server:
            skippy_flags(server)
            named_only.add(server["id"])
        if server["id"].lower() in servers:
            raise ValueError(f'duplicate performance server: {server["id"]}')
        servers.add(server["id"].lower())
        lanes = count(server["lanes"], f'{server["id"]} lanes')
        context = count(lane_context(value, server), f'{server["id"]} context_per_lane')
        if server["pool_tokens"] is not None and count(server["pool_tokens"], "pool_tokens") < context:
            raise ValueError(f'{server["id"]}: a KV pool must hold at least one lane\'s context')
        for point_index, point in enumerate(server["points"]):
            if (type(point) is not dict or not isinstance(point.get("id"), str)
                    or not COMPONENT.fullmatch(point["id"]) or point["id"].lower() in points):
                raise ValueError("invalid or duplicate performance point")
            points.add(point["id"].lower())
            if "dataset" in point:
                conversation_point(point, context, server["pool_tokens"], point_index)
                named_only.add(server["id"])
            else:
                generated_point(point, context, point_index)
                if any(field in point for field in ("prefix_pool_size", "restart_before", "warmup_requests")):
                    named_only.add(server["id"])
            if point["concurrency"] > lanes:
                raise ValueError(f'{point["id"]}: concurrency exceeds the server\'s lanes')
    if named is None:
        return {**value, "servers": [server for server in value["servers"] if server["id"] not in named_only]}
    unknown = set(named) - {server["id"] for server in value["servers"]}
    if not named or unknown:
        raise ValueError(f"unknown performance servers: {', '.join(sorted(unknown)) or 'none named'}")
    return {**value, "servers": [server for server in value["servers"] if server["id"] in named]}


def pull_request_number(ref):
    """`pr:N` names the head of pull request N; any other ref names a commit on main."""
    match = PULL_REQUEST.fullmatch(ref)
    return int(match[1]) if match else None


def branch_name(ref):
    """`branch:NAME` names the head of a branch of this repository, measured as off main."""
    match = BRANCH.fullmatch(ref)
    return match[1] if match else None


def pull_request_head(pull, repository):
    """The head of an open pull request from this repository: a fork's code never runs on the lab."""
    if pull.get("state") != "open" or (pull.get("head", {}).get("repo") or {}).get("full_name") != repository:
        raise ValueError(f'#{pull.get("number")} is not an open pull request from {repository}')
    return pull["head"]["sha"]


def arms(candidate, baseline, reference, baseline_reference=None):
    """Candidate and baseline are Skippy commits; reference is llama.cpp's own server at the candidate's
    pin. A baseline on another pin adds llama.cpp at that pin as baseline-reference, so a change that
    moves the pin shows whether llama.cpp moved as well as whether Skippy did. Without a baseline the
    plan compares the candidate's servers with each other instead: see `comparison`."""
    commits = {"candidate": candidate} if baseline is None else {"candidate": candidate, "baseline": baseline}
    if not all(SHA.fullmatch(sha) for sha in commits.values()):
        raise ValueError("arms must be immutable 40-digit commit SHAs")
    result = [{"label": label, "kind": "skippy", "sha": sha, "path": label} for label, sha in commits.items()]
    pins = [("reference", reference)]
    if baseline_reference not in (None, reference):
        if reference is None or baseline is None:
            raise ValueError("a baseline reference needs the baseline and reference arms")
        pins.append(("baseline-reference", baseline_reference))
    for label, pin in pins:
        if pin is None:
            continue
        if not SHA.fullmatch(pin):
            raise ValueError(f"the {label} pin must be a 40-digit llama.cpp commit")
        result.append({"label": label, "kind": "llama-server", "sha": pin, "path": label})
    return result


def comparison(arm_list, servers):
    """What a plan compares: the candidate with the baseline commit on every server, or, without a
    baseline, the candidate's named servers with each other. Those must differ in their
    `skippy_flags` and nothing else, so whatever changes between them is the flags'."""
    if any(arm["label"] == "baseline" for arm in arm_list):
        return "commits"
    shape = scenario(servers) if servers else None
    if shape is None or len(shape["servers"]) < 2:
        raise ValueError("a plan without a baseline compares servers, so it must name at least two")

    def setup(server):
        return (server["lanes"], server["pool_tokens"], lane_context(shape, server),
                [{key: value for key, value in point.items() if key != "id"} for point in server["points"]])

    first, *rest = shape["servers"]
    # As the launcher passes them: 2048 and "2048" are one setting.
    flags = [json.dumps({name: str(value) for name, value in server.get("skippy_flags", {}).items()},
                        sort_keys=True) for server in shape["servers"]]
    if any(setup(server) != setup(first) for server in rest) or len(set(flags)) != len(flags):
        raise ValueError("servers compared with each other must differ in their skippy_flags and nothing else")
    return "servers"


def round_order(arm_list, index):
    """Each round starts one arm later, so no arm always runs first on a cold or hot machine."""
    shift = index % len(arm_list)
    return arm_list[shift:] + arm_list[:shift]


def measure_minutes(server, backend):
    """A server's start and its points' requests: about two seconds each when kept in flight,
    and as long as their arrivals take at a point's own rate. A conversation point loads its
    dataset for about two minutes, then runs its own time or about four seconds a turn."""
    def seconds(point):
        restart = 30 if point.get("restart_before") else 0
        entry = dataset(point)
        if entry is not None:
            return restart + 120 + (point["duration_s"] if entry["bound"] == "duration_s" else point["requests"] * 4)
        rate = request_rate(point, backend)
        return restart + (point["requests"] * 2 if rate is None else point["requests"] / rate + 10)
    return 0.5 + sum(seconds(point) for point in server["points"]) / 60


def job_steps(arm_list, keys, rounds, servers, trace, backend):
    """The job's commands in the order they run: each a `just` recipe and its arguments, what it
    finishes, and the minutes it is expected to take."""
    steps = [(["inference-performance-toolcheck"], "tools checked", 0.2)]
    steps += [(["inference-performance-build-arm", arm["label"]], f'{arm["label"]} built',
               BUILD_MINUTES[arm["kind"]]) for arm in arm_list]
    steps.append((["inference-performance-step", "start"], "measurement ready", 0.3))
    for key in keys:
        steps.append((["inference-performance-step", "model", key], f"{key} admitted", 1))
        for index in range(rounds):
            for arm in round_order(arm_list, index):
                steps += [(["inference-performance-step", "measure", key, str(index + 1), arm["label"],
                            server["id"]], f'r{index + 1} {arm["label"]} {server["id"]}',
                           measure_minutes(server, backend)) for server in servers]
        if trace:
            steps += [(["inference-performance-step", "trace", key, server["id"]], f'trace {server["id"]}',
                       measure_minutes(server, backend) * 1.5) for server in servers]
    steps.append((["inference-performance-step", "finish"], "evidence archived", 0.5))
    return steps


def job_command(steps):
    """A shell script that runs `steps` from the harness checkout and reports progress after each:
    the percent of the expected time spent, never falling, and 100 only once all have run; a long
    step ticks once a minute on its way. A failure names the command that stopped it and still
    archives what was measured."""
    total = sum(minutes for _, _, minutes in steps)
    lines = ["set -euo pipefail", PROGRESS, TICKED,
             "trap 'echo \"inference performance stopped at: $BASH_COMMAND\" >&2' ERR",
             "trap 'status=$?; if [ \"$status\" -ne 0 ]; then just inference-performance-step finish "
             ">/dev/null 2>&1 || true; fi' EXIT",
             'progress 0 "starting"', "cd harness"]
    spent = 0
    for args, note, minutes in steps:
        note = note[:59]
        if not NOTE.fullmatch(note):
            raise ValueError(f"progress note {note!r} needs letters, digits and . _ : + - only")
        start = min(99, math.floor(spent / total * 100))
        spent += minutes
        end = min(99, math.floor(spent / total * 100))
        run = shlex.join(["just", *args])
        if minutes >= TICK_MINUTES and end > start:
            # the note leaves room for "NN min toward " within the 59 characters a note may take
            run = f"ticked {start} {end} {math.floor(minutes)} {shlex.quote(note[:45])} {run}"
        lines += [run, f'progress {end} "{note}"']
    lines.append('progress 100 "done"')
    return "\n".join(lines) + "\n"


def models(keys):
    # any pinned model, not only the CI ladder's, so a comparison can cover other families
    known = set(read_json(ROOT / "ci/inference-artifacts.json"))
    if not keys or len(set(keys)) != len(keys) or not set(keys) <= known:
        raise ValueError(f"models must be distinct pinned models from: {', '.join(sorted(known))}")
    return keys


def nodes(values):
    if len(set(values)) != len(values) or not all(NODE.fullmatch(value) for value in values):
        raise ValueError("nodes must be distinct JY node names")
    return values


def split_pairs(values):
    """Parse `leader:worker` node pairs for two-machine split formations."""
    if not values:
        raise ValueError("split formations require at least one leader:worker node pair in NODES")
    pairs, seen = [], set()
    for item in values:
        parts = item.split(":")
        if len(parts) != 2 or not all(NODE.fullmatch(part) for part in parts):
            raise ValueError(f"split node pair must be leader:worker of valid JY node names: {item!r}")
        leader, worker = parts
        if leader == worker:
            raise ValueError(f"split formation requires two distinct nodes, got {item!r}")
        if leader in seen or worker in seen:
            raise ValueError(f"split node pairs must not reuse a node: {item!r}")
        seen.update((leader, worker))
        pairs.append((leader, worker))
    return pairs


def _validate_campaign(arm_list, keys, rounds, trace, backend, servers):
    count(rounds, "rounds")
    if type(trace) is not bool:
        raise ValueError("trace must be true or false")
    if rounds > MAX_ROUNDS:
        raise ValueError(f"at most {MAX_ROUNDS} rounds fit the job's time budget")
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r}; the table holds {', '.join(sorted(BACKENDS))}")
    shape = scenario(servers)
    compared = comparison(arm_list, servers)
    for server in shape["servers"]:
        for point in server["points"]:
            request_rate(point, backend)
    for key in keys:
        conversations_fit(key, fixture(key)["trained_context"], shape)
    return shape, compared


def _campaign_runtime_and_harness(harness, arm_list, keys, rounds, shape, trace, backend, servers, *, split=False):
    entry = BACKENDS[backend]
    repos = [{"url": SKIPPY, "rev": harness, "path": "harness"}] + [
        {"url": SKIPPY if arm["kind"] == "skippy" else LLAMA, "rev": arm["sha"], "path": arm["path"]}
        for arm in arm_list]
    plan = {"harness": harness, "backend": backend, "arms": arm_list, "models": keys,
            "rounds": rounds, "trace": trace}
    if servers is not None:
        plan["servers"] = servers
    if split:
        plan["split"] = True
    points = [point for server in shape["servers"] for point in server["points"]]
    runs = rounds * len(arm_list) * len(keys)
    request_trace = {"kind": "file" if any(dataset(point) for point in points) else "synthetic",
                     "ref": f"ci/inference-performance.json@{harness}", "sha256": digest(SCENARIO)}
    bounds = {"request_count": sum(point.get("requests", 0) for point in points) * runs,
              "duration_s": sum(point.get("duration_s", 0) for point in points) * runs}
    timed = bounds["duration_s"] + (sum(point.get("duration_s", 0) for point in points) * len(keys) if trace else 0)
    if timed > JOB_SECONDS:
        raise ValueError(f"the timed points alone run {timed} s, past the job's {JOB_SECONDS} s: "
                         "run fewer rounds, arms, models or timed servers")
    runtime = {
        "model_package": {"ref": "skippy://inference-performance/" + "+".join(keys),
                          "sha256": fixture(keys[0])["files"][0]["sha256"], "egress": "lab_only"},
        "workspace": {"repos": repos, "retain": "on_failure"},
        "env": {"SKIPPY_PERFORMANCE_PLAN": json.dumps(plan, separators=(",", ":")),
                **entry["env"]},
        "command": job_command(job_steps(arm_list, keys, rounds, shape["servers"], trace, backend)),
    }
    harness_spec = {
        "name": "custom", "version": f"aiperf-{AIPERF_VERSION}", "trace": request_trace,
        "seed": 42, "warmup_requests": shape["warmup_requests"],
        "concurrency": sorted({point["concurrency"] for point in points}),
        **{name: value for name, value in bounds.items() if value},
    }
    return runtime, harness_spec


def job_spec(harness, arm_list, keys, rounds, node, label, *, trace=False, backend="metal", servers=None):
    """`trace` adds one diagnostic pass of the candidate with debug telemetry, kept out
    of the measurements: tracing costs time, so a traced arm is not a comparable one."""
    shape, compared = _validate_campaign(arm_list, keys, rounds, trace, backend, servers)
    entry = BACKENDS[backend]
    if isinstance(node, (list, tuple)):
        pins = nodes(list(node))
        if not pins:
            raise ValueError("node pool must name at least one JY node")
    elif node is not None:
        pins = nodes([node])
    else:
        pins = None
    if entry["pin_required"] and not pins:
        raise ValueError(f"a {backend} plan must name exactly one node: its GPUs differ between hosts")
    largest = max(sum(file["size"] for file in fixture(key)["files"]) for key in keys)
    if entry["selector"]:
        selector = {key: value for key, value in entry["selector"].items() if key != "memory"}
        selector["memory"] = {
            entry["memory_key"]: {
                "min": math.ceil(largest / 1024**3) + entry["reserve_gib"] + entry.get("selector_headroom_gib", 0),
            },
            **entry["selector"].get("memory", {}),
        }
        target = {"executor": "lab", "num_nodes": 1, "selector": selector}
    else:
        # An entry with no selector targets its pinned node bare: the selector's
        # os and accelerator facts are exactly what some lab agents never report.
        target = {"executor": "lab", "num_nodes": 1}
    if pins is not None:
        target["nodes"] = list(pins)
    runtime, harness_spec = _campaign_runtime_and_harness(
        harness, arm_list, keys, rounds, shape, trace, backend, servers, split=False)
    return {
        "name": f"skippy-inference-performance-{label}",
        "description": entry["description"] + " of " + ", ".join(
            f'{arm["label"]} {arm["sha"][:12]}' for arm in arm_list)
            + (f" across {', '.join(servers)}" if compared == "servers" else "") + f" on {', '.join(keys)}.",
        "priority": 50,
        "target": target,
        "runtime": runtime,
        "harness": harness_spec,
        "budget": {"max_usd": 0, "max_duration_s": JOB_SECONDS, "grace_s": 300},
    }


def formation_spec(harness, arm_list, keys, rounds, pair, label, *, trace=False, backend="cuda", servers=None):
    """Two-machine JY lab FormationSpec for matched pipeline-split Skippy comparisons."""
    if backend != "cuda":
        raise ValueError(f"split formations support the cuda backend only, got {backend!r}")
    if any(arm["kind"] != "skippy" for arm in arm_list):
        raise ValueError("split formations support Skippy arms only; disable llama-server reference")
    leader, worker = pair
    if leader == worker or not NODE.fullmatch(leader) or not NODE.fullmatch(worker):
        raise ValueError(f"split formation requires two distinct valid JY nodes, got {pair!r}")
    shape, compared = _validate_campaign(arm_list, keys, rounds, trace, backend, servers)
    entry = BACKENDS[backend]
    runtime, harness_spec = _campaign_runtime_and_harness(
        harness, arm_list, keys, rounds, shape, trace, backend, servers, split=True)
    return {
        "name": f"skippy-inference-performance-split-{label}",
        "description": f'Split {entry["description"]} ({leader} + {worker}) of ' + ", ".join(
            f'{arm["label"]} {arm["sha"][:12]}' for arm in arm_list)
            + (f" across {', '.join(servers)}" if compared == "servers" else "") + f" on {', '.join(keys)}.",
        "priority": 50,
        "executor": "lab",
        "roles": [
            {"name": "leader", "count": 1, "nodes": [leader]},
            {"name": "worker", "count": 1, "nodes": [worker]},
        ],
        "rendezvous": {"mode": "peers", "leader_role": "leader", "leader_port": 9400},
        "runtime": runtime,
        "harness": harness_spec,
        "budget": {"max_usd": 0, "max_duration_s": JOB_SECONDS, "grace_s": 300},
        "on_member_failure": "teardown",
    }
