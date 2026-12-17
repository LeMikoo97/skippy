# Qualification controller and execution recipes. Changes select inference
# qualification, without rebuilding the separately packaged runtimes.

[positional-arguments]
inference-plan profile source output="target/ci-evidence/inference-plan.json":
    @"{{ automation_python }}" scripts/inference-plan.py plan "$@"

[positional-arguments]
inference-dispatch profile source output="target/ci-evidence/inference" *configuration:
    @"{{ automation_python }}" scripts/inference-dispatch.py dispatch "$@"

[positional-arguments]
inference-execute profile model mode backend="cuda":
    @"{{ automation_python }}" scripts/inference-execute.py "$@"

[positional-arguments]
inference-cancel ledger="target/ci-evidence/inference/jobs.json":
    @"{{ automation_python }}" scripts/inference-dispatch.py cancel "$@"

[positional-arguments]
inference-build backend="cuda":
    @"{{ automation_python }}" scripts/inference-build.py "$@"

[positional-arguments]
inference-build-uncached backend="cuda":
    #!/usr/bin/env bash
    set -euo pipefail
    command -v hf
    command -v uv
    case "$1" in
        cuda) command -v nvidia-smi; export LLAMA_STAGE_CUDA_ARCHITECTURES=121 ;;
        metal) xcrun --find swift ;;
        *) exit 2 ;;
    esac
    export LLAMA_STAGE_BACKEND="$1" LLAMA_STAGE_LINK_MODE=static SCCACHE_BASEDIRS="$PWD"
    just llama-build
    cargo build --locked -p skippy-cli -p skippy-correctness

[positional-arguments]
inference-performance-admit evidence="target/ci-evidence/inference-performance":
    @"{{ automation_python }}" scripts/inference-performance.py admit "$@"

[positional-arguments]
inference-performance-dispatch evidence="target/ci-evidence/inference-performance":
    @"{{ automation_python }}" scripts/inference-performance.py dispatch "$@"

[positional-arguments]
inference-performance-cancel ledger="target/ci-evidence/inference-performance/jobs.json":
    @"{{ automation_python }}" scripts/inference-performance.py cancel "$@"

# The steps of a performance job, in the order its command runs them.
inference-performance-toolcheck:
    @for tool in hf uv cmake ninja cargo; do command -v "$tool" >/dev/null || { echo "missing required tool: $tool" >&2; exit 1; }; done
    @"{{ automation_python }}" scripts/inference-performance.py toolcheck

[positional-arguments]
inference-performance-build-arm arm:
    @"{{ automation_python }}" scripts/inference-performance.py build "$@"

[positional-arguments]
inference-performance-step +args:
    @"{{ automation_python }}" scripts/inference-performance.py step "$@"
