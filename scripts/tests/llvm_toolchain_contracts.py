"""Offline contracts for llvm-toolchain.toml and `just llvm-check`."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check-llvm-toolchain.py"
MANIFEST = ROOT / "llvm-toolchain.toml"


def _write_fake_prefix(
    prefix: Path,
    *,
    version: str = "22.1.0",
    flavor: str = "Homebrew",
    include_dev: bool = True,
    include_cmake: bool = True,
    include_libclang_cpp: bool = True,
) -> Path:
    bin_dir = prefix / "bin"
    lib_dir = prefix / "lib"
    major = version.split(".")[0]
    res_dir = lib_dir / "clang" / major
    rt_dir = res_dir / "lib" / "darwin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    rt_dir.mkdir(parents=True, exist_ok=True)

    (rt_dir / "libclang_rt.osx.a").write_text("")
    (lib_dir / "libclang.dylib").write_text("")
    (lib_dir / "libomp.dylib").write_text("")
    (prefix / "include" / "c++" / "v1").mkdir(parents=True, exist_ok=True)
    (lib_dir / "c++").mkdir(parents=True, exist_ok=True)
    (lib_dir / "c++" / "libc++.1.dylib").write_text("")

    clang_banner = (
        f"Apple clang version {version} (clang-1700.0.0.1)"
        if flavor == "Apple"
        else f"{flavor} clang version {version}"
    )

    def mk_bin(name: str, body: str) -> None:
        exe = bin_dir / name
        exe.write_text(f"#!/bin/sh\n{body}\n")
        exe.chmod(0o755)

    compiler_body = (
        'if [ "$1" = "--print-resource-dir" ]; then\n'
        f'  printf "%s\\n" "{res_dir}"\n'
        "  exit 0\n"
        "fi\n"
        f'printf "%s\\n" "{clang_banner}"'
    )
    mk_bin("clang", compiler_body)
    mk_bin("clang++", compiler_body)
    mk_bin("ld64.lld", f'printf "LLD {version}\\n"')
    mk_bin("ld.lld", f'printf "LLD {version}\\n"')

    if include_dev:
        mk_bin("clang-format", f'printf "{flavor} clang-format version {version}\\n"')
        mk_bin("clang-tidy", f'printf "{flavor} LLVM version {version}\\n"')
        if include_libclang_cpp:
            (lib_dir / f"libclang-cpp.{major}.dylib").write_text("")
            (lib_dir / "libLLVM.dylib").write_text("")
        if include_cmake:
            for pkg, cfg in (("llvm", "LLVMConfig.cmake"), ("clang", "ClangConfig.cmake")):
                d = lib_dir / "cmake" / pkg
                d.mkdir(parents=True, exist_ok=True)
                (d / cfg).write_text("# stub\n")

    return bin_dir


class LlvmToolchainContracts(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def _run(self, *args: str, path_dir: Path, extra_env: dict[str, str] | None = None):
        env = {
            "PATH": f"{path_dir}{os.pathsep}/usr/bin{os.pathsep}/bin",
            "HOME": str(self.tmp),
        }
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--manifest", str(MANIFEST), *args],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_repo_manifest_build_and_dev_match(self) -> None:
        bin_dir = _write_fake_prefix(self.tmp / "llvm-22", version="22.1.4")
        res_build = self._run("--strict", path_dir=bin_dir)
        self.assertEqual(res_build.returncode, 0, res_build.stderr + res_build.stdout)
        self.assertNotIn("clang-tidy", res_build.stdout)

        res_dev = self._run("--dev", "--strict", path_dir=bin_dir)
        self.assertEqual(res_dev.returncode, 0, res_dev.stderr + res_dev.stdout)
        self.assertIn("cmake-sdk", res_dev.stdout)
        self.assertIn("same-prefix", res_dev.stdout)

    def test_version_and_flavor_drift_warn_by_default_and_fail_strict(self) -> None:
        for name, kwargs, expected_msg in (
            ("major-drift", {"version": "23.1.4", "flavor": "Homebrew"}, "version drift"),
            ("apple-clang", {"version": "22.0.0", "flavor": "Apple"}, "flavor mismatch"),
        ):
            with self.subTest(name):
                bin_dir = _write_fake_prefix(self.tmp / name, **kwargs)
                warn = self._run(path_dir=bin_dir)
                self.assertEqual(warn.returncode, 0, warn.stderr)
                self.assertIn(expected_msg, warn.stderr)

                strict = self._run("--strict", path_dir=bin_dir)
                self.assertEqual(strict.returncode, 1, strict.stdout)
                self.assertIn(expected_msg, strict.stderr)

                override = self._run(
                    "--strict", path_dir=bin_dir, extra_env={"SKIPPY_ALLOW_LLVM_DRIFT": "1"}
                )
                self.assertEqual(override.returncode, 0, override.stderr)

    def test_dev_flags_missing_cmake_sdk_and_mixed_prefix(self) -> None:
        no_cmake = _write_fake_prefix(self.tmp / "no-cmake", version="22.1.0", include_cmake=False)
        res = self._run("--dev", "--strict", path_dir=no_cmake)
        self.assertEqual(res.returncode, 1)
        self.assertIn("LLVMConfig.cmake", res.stderr)
        self.assertIn("ClangConfig.cmake", res.stderr)

        pref_a = self.tmp / "prefix-a"
        pref_b = self.tmp / "prefix-b"
        bin_a = _write_fake_prefix(pref_a, version="22.1.0", include_dev=False)
        bin_b = _write_fake_prefix(pref_b, version="22.1.0", include_dev=True)
        # Put clang/clang++ from prefix-a ahead of clang-tidy/clang-format from prefix-b.
        mixed_path = f"{bin_a}{os.pathsep}{bin_b}"
        res_mixed = subprocess.run(
            [sys.executable, str(SCRIPT), "--manifest", str(MANIFEST), "--dev", "--strict"],
            env={"PATH": f"{mixed_path}{os.pathsep}/usr/bin{os.pathsep}/bin", "HOME": str(self.tmp)},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_mixed.returncode, 1)
        self.assertIn("same-prefix", res_mixed.stderr)

    def test_invalid_manifest_fails_fast(self) -> None:
        bad = self.tmp / "bad.toml"
        bad.write_text('schema = 99\n[toolchain]\nflavor = "llvm"\nversion = "22.1.0"\nmatch = "major"\n')
        res = subprocess.run(
            [sys.executable, str(SCRIPT), "--manifest", str(bad)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 2)
        self.assertIn("unsupported manifest schema", res.stderr)

    def test_macos_sdk_xcode_clt_split_warns_without_failing_strict(self) -> None:
        if sys.platform != "darwin":
            self.skipTest("macOS-specific SDK alignment check")
        bin_dir = _write_fake_prefix(self.tmp / "sdk-split", version="22.1.0")
        for name, body in (
            ("xcode-select", 'printf "/Applications/Xcode.app/Contents/Developer\\n"'),
            (
                "xcrun",
                'if [ "$1" = "--show-sdk-path" ]; then '
                'printf "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk\\n"; '
                'else printf "15.2\\n"; fi',
            ),
        ):
            exe = bin_dir / name
            exe.write_text(f"#!/bin/sh\n{body}\n")
            exe.chmod(0o755)
        res = self._run("--strict", path_dir=bin_dir)
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("xcode-select is", res.stderr)
        self.assertIn("active SDK is CLT", res.stderr)
        self.assertIn("libc++", res.stdout)

    def test_just_llvm_check_recipe_forwards_dev_flag(self) -> None:
        if not shutil.which("just"):
            self.skipTest("just not installed")
        bin_dir = _write_fake_prefix(self.tmp / "just-llvm", version="22.1.2")
        env = {
            **os.environ,
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "SKIPPY_PYTHON": sys.executable,
        }
        env.pop("SKIPPY_LLVM_PREFIX", None)
        res = subprocess.run(
            ["just", "llvm-check", "--dev", "--strict"],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("profile=build+dev", res.stdout)
        self.assertIn("cmake-sdk", res.stdout)


if __name__ == "__main__":
    unittest.main()
