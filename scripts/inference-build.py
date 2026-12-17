#!/usr/bin/env python3
"""Build and cache the exact-source inference executables on the JY host."""

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from lib.ci_artifacts import digest, read_json, write_json
from lib.ci_process import cancel_on_signal, capture, command
from lib.inference_cache import (
    build_max_entries,
    cargo_max_entries,
    min_free_bytes,
    prune_cache,
    remove_legacy_dirs,
    touch,
)
from lib.inference_inputs import BINARIES, BUILD_IDENTITY, DEBUG_DIR, check_executables, identity, lock


def cache_key(inputs):
    data = json.dumps(inputs, separators=(",", ":"), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def native_inputs():
    # Bind Cargo's bundled archives and compiler outputs to the same source recipe.
    # Git tree entries include paths and blob identities, including removed patches.
    paths = ["llama_cpp", "Justfile", "ci/inference.just", "crates/skippy-ffi", "scripts/build-llama.sh",
             "scripts/prepare-llama.sh", "scripts/prepare-whisper.sh", "scripts/lib/cuda-toolkit.sh",
             "scripts/inference-build.py"]
    return hashlib.sha256(capture(["git", "ls-tree", "-r", "HEAD", "--", *paths]).encode()).hexdigest()


def dependency_key(inputs):
    return cache_key({name: value for name, value in inputs.items() if name != "source"})


def source_inputs(sha, backend):
    environment = {
        name: value for name, value in os.environ.items()
        if name.startswith(("LLAMA_", "SKIPPY_")) or name in {
            "CC", "CXX", "CUDACXX", "CFLAGS", "CXXFLAGS", "RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS"
        }
    }
    inputs = {
        "schema": 2, "native_inputs_sha256": native_inputs(), "source": sha,
        "os": platform.system().lower(), "arch": platform.machine(),
        "compiler_extra_files": {path: digest(Path(path)) for path in
                                 filter(None, os.environ.get("SCCACHE_EXTRAFILES", "").split(os.pathsep))},
        "cargo_lock_sha256": digest(Path("Cargo.lock")), "rust": capture(["rustc", "-vV"]),
        "cxx": capture(["c++", "--version"]), "cmake": capture(["cmake", "--version"]),
        "backend": backend,
        "link": "static", "debug": 0, "environment": environment,
    }
    if backend == "cuda":
        inputs.update(cuda=capture(["nvcc", "--version"]), architectures="121")
    else:
        inputs["macos_sdk"] = capture(["xcrun", "--sdk", "macosx", "--show-sdk-version"]).strip()
    return inputs


def install_binaries(directory):
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    for name in BINARIES:
        shutil.copy(directory / name, DEBUG_DIR / name)


def prune_build_caches(root, *, keep_build=(), keep_cargo=()):
    remove_legacy_dirs(root.parent, ("inference-build-v1", "cargo-v1"))
    free_floor = min_free_bytes()
    prune_cache(root, keep=keep_build, max_entries=build_max_entries(), min_free_bytes=free_floor)
    prune_cache(root.parent / "cargo-v2", keep=keep_cargo, max_entries=cargo_max_entries(), min_free_bytes=free_floor)


def build(sha, root, inputs, key, cached):
    dependencies = dependency_key(inputs)
    cargo_root = root.parent / "cargo-v2"
    cargo_root.mkdir(parents=True, exist_ok=True)
    prune_build_caches(root, keep_build={key}, keep_cargo={dependencies})
    with lock(cargo_root / f"{dependencies}.lock"):
        cargo_target = cargo_root / dependencies
        native_identity = Path("target/inference-native-inputs.json").resolve()
        native_identity.parent.mkdir(parents=True, exist_ok=True)
        write_json(native_identity, {"schema": 2, "native_inputs_sha256": inputs["native_inputs_sha256"]})
        extra_files = [*filter(None, os.environ.get("SCCACHE_EXTRAFILES", "").split(os.pathsep)),
                       str(native_identity)]
        environment = {
            "CARGO_TARGET_DIR": str(cargo_target), "SCCACHE_DIR": str(root.parent / "compiler"),
            "SCCACHE_BASEDIRS": str(Path.cwd()), "CARGO_INCREMENTAL": "0", "SCCACHE_SERVER_PORT": "4227",
            "SCCACHE_CACHE_SIZE": "20G", "CARGO_PROFILE_DEV_DEBUG": "0",
            "SCCACHE_EXTRAFILES": os.pathsep.join(extra_files),
        }
        sccache = shutil.which("sccache")
        if sccache:
            environment["RUSTC_WRAPPER"] = "sccache"
            try:
                command([sccache, "--stop-server"], overrides=environment, timeout=30)
            except subprocess.CalledProcessError:
                pass
            command([sccache, "--start-server"], overrides=environment, timeout=30)
        backend = inputs["backend"]
        command(["just", "inference-build-uncached", backend], overrides=environment, timeout=7200)
        install_binaries(cargo_target / "debug")
        build_id = identity(sha, backend)
        build_id.update(cache_key=key, dependency_cache_key=dependencies, build_inputs=inputs, cache_hit=False)
        write_json(BUILD_IDENTITY, build_id)
        with tempfile.TemporaryDirectory(dir=root, prefix="publish-") as tmp:
            stage = Path(tmp) / "entry"
            stage.mkdir()
            for name in BINARIES:
                shutil.copy(DEBUG_DIR / name, stage / name)
            write_json(stage / "identity.json", build_id)
            stage.rename(cached)
        touch(cargo_target)
        touch(cached)
        if sccache:
            command([sccache, "--show-stats"], overrides=environment, timeout=30)
    prune_build_caches(root, keep_build={key}, keep_cargo={dependencies})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("cuda", "metal"), nargs="?", default="cuda")
    args = parser.parse_args()
    sha = os.environ["JIANYANG_COMMIT"]
    if not re.fullmatch(r"[0-9a-f]{40}", sha) or capture(["git", "rev-parse", "HEAD"]).strip() != sha:
        raise ValueError("build source differs from admitted JY commit")
    command(["git", "diff", "--exit-code", "HEAD"], timeout=30)
    inputs = source_inputs(sha, args.backend)
    key = cache_key(inputs)
    root = Path(os.environ["HOME"]) / ".cache/skippy/inference-build-v2"
    root.mkdir(parents=True, exist_ok=True)
    cached = root / key
    with lock(root / f"{key}.lock"):
        if cached.exists():
            try:
                build_id = read_json(cached / "identity.json")
                if build_id.get("cache_key") != key:
                    raise ValueError("cache source or toolchain key mismatch")
                check_executables(cached, build_id, sha)
            except (OSError, ValueError, KeyError) as error:
                print(f"Rejecting invalid inference cache entry: {error}", file=sys.stderr)
                shutil.rmtree(cached)
            else:
                touch(cached)
                install_binaries(cached)
                write_json(BUILD_IDENTITY, dict(build_id, cache_hit=True))
                print(f"Inference executable cache HIT: {key}")
                prune_build_caches(root, keep_build={key}, keep_cargo={dependency_key(inputs)})
                return
        print(f"Inference executable cache MISS: {key}", flush=True)
        build(sha, root, inputs, key, cached)


if __name__ == "__main__":
    try:
        with cancel_on_signal():
            main()
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError, KeyboardInterrupt) as error:
        sys.exit(str(error))
