#!/usr/bin/env python3
"""jy spec for one serve-decode bisect point: Skippy at REV beside this kit at KIT_REV.
  mkbisect.py NAME NODE REV KIT_REV [ENV=VAL ...] > spec.json
A REV older than the Metal cooperative-tensor fix gets that fix added (M5 GPUs cannot
build the tensor kernels without it) and its native recipe digest refreshed."""
import json, sys
name, node, rev, kit = sys.argv[1:5]
env = dict(a.split("=", 1) for a in sys.argv[5:])
FIX = "5354a40731f86f0512ae11d88cc17f091a8dad89"
cmd = f"""set +e
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"
# the job work dir is deep: sccache sockets under it exceed the macOS socket path limit
export TMPDIR=/tmp SKIPPY_USE_SCCACHE=0
unset RUSTC_WRAPPER
A="${{JIANYANG_ARTIFACT_DIR:-/tmp}}"
K="$PWD/kit/evals/inkling-metal-hillclimb/scripts"
cd skippy || exit 1
echo "BISECT_POINT $(git rev-parse HEAD)"
P=llama_cpp/patches/0098-ggml-metal-template-keyword-cooperative-tensor.patch
if [ ! -f "$P" ]; then
  git cat-file -e {FIX} 2>/dev/null || git fetch -q origin {FIX} || exit 1
  git show {FIX}:$P > "$P" || exit 1
  python3 -c "import pathlib, sys; sys.path.insert(0, 'scripts'); from lib.native_recipe import write_native_recipe; write_native_recipe(pathlib.Path('.'))" || exit 1
  echo "BISECT_FIX added patch 0098 from {FIX[:8]}"
fi
fi
bash "$K/bootstrap_tools.sh" > "$A/bootstrap.log" 2>&1 || {{ tail -n 30 "$A/bootstrap.log"; exit 1; }}
export PATH="$(dirname "$(rustup which cargo)"):$PATH"
just build backend="metal" > "$A/just-build.log" 2>&1 || {{ grep -E "error" "$A/just-build.log" | head -n 20; tail -n 30 "$A/just-build.log"; exit 1; }}
SKIPPY_REPO="$PWD" bash "$K/run_serve_ab.sh"
"""
spec = {"spec": {
    "name": name, "description": f"Inkling serve decode DFlash2 on/off at Skippy {rev[:8]}",
    "target": {"executor": "lab", "nodes": [node], "num_nodes": 1, "os": "macos"},
    "runtime": {"model_package": {"ref": "none", "egress": "lab_only"},
                "env": {"GIT_TERMINAL_PROMPT": "0", **env}, "command": cmd, "volumes": [],
                "flags": {"benchmark": False, "purpose": "inkling-dflash-bisect"},
                "workspace": {"repos": [
                    {"url": "https://github.com/Mesh-LLM/skippy.git", "rev": rev, "path": "skippy", "submodules": False},
                    {"url": "https://github.com/Mesh-LLM/skippy.git", "rev": kit, "path": "kit", "submodules": False}],
                    "retain": "on_failure"}},
    "budget": {"max_usd": 0, "max_duration_s": 3 * 3600, "grace_s": 60},
    "priority": 5, "retries": 0, "labels": {"campaign": "inkling-metal"},
    "harness": {"args": {}, "concurrency": [1], "name": "custom", "percentiles": [50, 90, 95, 99],
                "request_count": 1, "seed": 0, "trace": {"kind": "synthetic", "ref": "none"},
                "version": "adhoc", "warmup_requests": 0}}}
print(json.dumps(spec, indent=1))
