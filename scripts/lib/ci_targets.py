"""Load the validated target matrix and bind jobs to their declared host."""

import json
import platform
import shutil

from .ci_artifacts import read_json
from .ci_process import command


def targets():
    # Windows resolves a bare bash to the system WSL launcher before PATH.
    bash = shutil.which("bash") if platform.system() == "Windows" else "bash"
    if not bash:
        raise ValueError("target planning requires Git Bash on Windows")
    # Workflow routing chooses the jobs. A selected package can be a full
    # target even when the rest of the workflow uses the PR profile.
    plan = json.loads(command([bash, "scripts/ci-plan.sh"], capture_stdout=True,
                              overrides={"SKIPPY_CI_PROFILE": "full"}))
    return (
        {row["id"]: row for row in plan["hosts"]["include"]},
        {row["id"]: row for row in plan["runtimes"]["include"]},
    )


def require_host(host):
    operating_system = {"Darwin": "macos", "Linux": "linux", "Windows": "windows"}.get(
        platform.system(), platform.system()
    )
    machine = platform.machine().lower()
    architecture = {"amd64": "x86_64", "arm64": "aarch64"}.get(machine, machine)
    if (operating_system, architecture) != (host["os"], host["arch"]):
        raise ValueError(
            f'{host["id"]} requires {host["os"]}/{host["arch"]}, '
            f'running {operating_system}/{architecture}'
        )


def validate_native_identity(directory, host, runtime, expected_arches=None):
    manifest = read_json(directory / "manifest.json")["runtime"]
    platform_value, backend = manifest["platform"], manifest["backend"]
    if (
        (platform_value["os"], platform_value["arch"], backend["kind"])
        != (host["os"], host["arch"], runtime["backend"])
    ):
        raise ValueError("native manifest platform/backend does not match matrix row")
    if runtime["backend"] == "cuda":
        major = backend["cuda"]["toolkit_major"]
        if type(major) is not int or major != int(runtime["toolkit"].split(".")[0]):
            raise ValueError("CUDA manifest toolkit mismatch")
        if expected_arches is not None and backend["cuda"]["gpu_arches"] != expected_arches.split(";"):
            raise ValueError(f"CUDA manifest architectures differ from {expected_arches}")
    elif runtime["backend"] == "rocm":
        rocm = backend["rocm"]
        if rocm["version"] != runtime["toolkit"]:
            raise ValueError("ROCm manifest toolkit mismatch")
        if rocm["gpu_arches"] != runtime["gpu_architectures"].split(";"):
            raise ValueError("ROCm manifest architectures differ from the matrix")
    elif runtime["backend"] == "vulkan":
        toolchain = read_json(directory / "vulkan-toolchain.json")
        if toolchain.get("sdk_version") != runtime["toolkit"]:
            raise ValueError("Vulkan SDK toolkit mismatch")
