#!/usr/bin/env python3
"""Make a jy spec for an Inkling hill-climb kit run.
  mkspec.py NAME NODE REV SCRIPT [ENV=VAL ...] > spec.json
SCRIPT is a kit script name (run_baseline.sh, run_skip.sh). The job builds Skippy at REV of
Mesh-LLM/skippy with `just build backend=metal`, then runs the script; ENV pairs are exported."""
import json, sys
name, node, rev, script = sys.argv[1:5]
env = dict(a.split("=", 1) for a in sys.argv[5:])
cmd = f"""set +e
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"
# the job work dir is deep: sccache sockets under it exceed the macOS socket path limit
export TMPDIR=/tmp SKIPPY_USE_SCCACHE=0
unset RUSTC_WRAPPER
cd skippy || exit 1
A="${{JIANYANG_ARTIFACT_DIR:-/tmp}}"
git rev-parse HEAD
bash evals/inkling-metal-hillclimb/scripts/preflight.sh > "$A/preflight.txt" 2>&1
bash evals/inkling-metal-hillclimb/scripts/bootstrap_tools.sh > "$A/bootstrap.log" 2>&1 || {{ tail -n 30 "$A/bootstrap.log"; exit 1; }}
export PATH="$(dirname "$(rustup which cargo)"):$PATH"
just build backend="metal" > "$A/just-build.log" 2>&1 || {{ grep -E "error" "$A/just-build.log" | head -n 20; tail -n 30 "$A/just-build.log"; exit 1; }}
bash evals/inkling-metal-hillclimb/scripts/{script}
"""
spec = {"spec": {
    "name": name, "description": f"Inkling 2 Mini Metal hill-climb {script} at {rev[:8]}",
    "target": {"executor": "lab", "nodes": [node], "num_nodes": 1, "os": "macos"},
    "runtime": {"model_package": {"ref": "none", "egress": "lab_only"},
                "env": {"GIT_TERMINAL_PROMPT": "0", **env}, "command": cmd, "volumes": [],
                "flags": {"benchmark": False, "purpose": "inkling-metal-hillclimb"},
                "workspace": {"repos": [{"url": "https://github.com/Mesh-LLM/skippy.git", "rev": rev,
                                          "path": "skippy", "submodules": False}], "retain": "on_failure"}},
    "budget": {"max_usd": 0, "max_duration_s": 3 * 3600, "grace_s": 60},
    "priority": 5, "retries": 0, "labels": {"campaign": "inkling-metal"},
    "harness": {"args": {}, "concurrency": [1], "name": "custom", "percentiles": [50, 90, 95, 99],
                "request_count": 1, "seed": 0, "trace": {"kind": "synthetic", "ref": "none"},
                "version": "adhoc", "warmup_requests": 0}}}
print(json.dumps(spec, indent=1))
