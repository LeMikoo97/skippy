#!/usr/bin/env python3
"""Validate active LLVM/Clang toolchain on PATH against llvm-toolchain.toml."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from enum import Enum
import os
from pathlib import Path
import platform
import plistlib
import re
import shutil
import subprocess
import sys
import tomllib

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = REPO_ROOT / "llvm-toolchain.toml"
SUPPORTED_SCHEMA = 1

VERSION_RE = re.compile(r"(?P<major>\d+)\.(?P<minor>\d+)\.(?P<patch>\d+)")
TOOL_VERSION_RE = re.compile(
    r"(?:clang|clang-format|clang-tidy|LLVM)\s+version\s+(?P<major>\d+)\.(?P<minor>\d+)\.(?P<patch>\d+)",
    re.IGNORECASE,
)


class Flavor(str, Enum):
    LLVM = "llvm"
    APPLE = "apple"


class MatchPolicy(str, Enum):
    MAJOR = "major"
    MINOR = "minor"
    EXACT = "exact"


class Enforcement(str, Enum):
    WARN = "warn"
    ERROR = "error"


class Severity(str, Enum):
    OK = "ok"
    WARN = "warn"
    ERROR = "error"


@dataclass(frozen=True)
class SemVer:
    major: int
    minor: int
    patch: int

    @classmethod
    def parse(cls, raw: str) -> SemVer:
        m = VERSION_RE.fullmatch(raw.strip())
        if not m:
            raise ValueError(f"invalid semver '{raw}' (expected MAJOR.MINOR.PATCH)")
        return cls(int(m.group("major")), int(m.group("minor")), int(m.group("patch")))

    def matches(self, expected: SemVer, policy: MatchPolicy) -> bool:
        if policy is MatchPolicy.MAJOR:
            return self.major == expected.major
        if policy is MatchPolicy.MINOR:
            return (self.major, self.minor) == (expected.major, expected.minor)
        return (self.major, self.minor, self.patch) == (
            expected.major,
            expected.minor,
            expected.patch,
        )

    def expected_label(self, policy: MatchPolicy) -> str:
        if policy is MatchPolicy.MAJOR:
            return f"{self.major}.x"
        if policy is MatchPolicy.MINOR:
            return f"{self.major}.{self.minor}.x"
        return str(self)

    def __str__(self) -> str:
        return f"{self.major}.{self.minor}.{self.patch}"


@dataclass(frozen=True)
class ProfileSpec:
    components: tuple[str, ...]
    optional: tuple[str, ...]
    enforcement: Enforcement
    same_prefix: bool


@dataclass(frozen=True)
class LaneOverride:
    version: SemVer
    match: MatchPolicy
    flavor: Flavor | None = None


@dataclass(frozen=True)
class ToolchainManifest:
    flavor: Flavor
    version: SemVer
    match: MatchPolicy
    build: ProfileSpec
    dev: ProfileSpec
    lanes: dict[str, LaneOverride]


@dataclass(frozen=True)
class ToolProbe:
    path: Path
    resolved: Path
    flavor: Flavor
    version: SemVer
    prefix: Path | None


@dataclass(frozen=True)
class Finding:
    component: str
    severity: Severity
    message: str
    optional: bool = False


KNOWN_COMPONENTS = frozenset(
    {
        "clang",
        "clang++",
        "compiler-rt",
        "libomp",
        "libclang",
        "lld",
        "clang-format",
        "clang-tidy",
        "libclang-cpp",
        "cmake-sdk",
    }
)


def _require_str(table: dict, key: str, ctx: str) -> str:
    val = table.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{ctx}.{key} must be a non-empty string")
    return val


def _require_component_list(table: dict, key: str, ctx: str, *, required: bool) -> tuple[str, ...]:
    val = table.get(key)
    if val is None:
        if required:
            raise ValueError(f"{ctx}.{key} is required")
        return ()
    if not isinstance(val, list) or not all(isinstance(item, str) for item in val):
        raise ValueError(f"{ctx}.{key} must be a list of strings")
    unknown = sorted(set(val) - KNOWN_COMPONENTS)
    if unknown:
        raise ValueError(f"{ctx}.{key} contains unknown component(s): {', '.join(unknown)}")
    return tuple(val)


def _parse_profile(table: dict, ctx: str) -> ProfileSpec:
    if not isinstance(table, dict):
        raise ValueError(f"{ctx} must be a table")
    components = _require_component_list(table, "components", ctx, required=True)
    optional = _require_component_list(table, "optional", ctx, required=False)
    enforcement = Enforcement(_require_str(table, "enforcement", ctx))
    same_prefix = table.get("same_prefix", False)
    if not isinstance(same_prefix, bool):
        raise ValueError(f"{ctx}.same_prefix must be a boolean")
    return ProfileSpec(
        components=components,
        optional=optional,
        enforcement=enforcement,
        same_prefix=same_prefix,
    )


def load_manifest(path: Path) -> ToolchainManifest:
    if not path.is_file():
        raise ValueError(f"manifest not found: {path}")
    with path.open("rb") as fh:
        raw = tomllib.load(fh)
    schema = raw.get("schema")
    if schema != SUPPORTED_SCHEMA:
        raise ValueError(f"unsupported manifest schema {schema!r} (expected {SUPPORTED_SCHEMA})")

    tc = raw.get("toolchain")
    if not isinstance(tc, dict):
        raise ValueError("missing [toolchain] table")
    flavor = Flavor(_require_str(tc, "flavor", "toolchain"))
    version = SemVer.parse(_require_str(tc, "version", "toolchain"))
    match = MatchPolicy(_require_str(tc, "match", "toolchain"))
    build = _parse_profile(tc.get("build"), "toolchain.build")
    dev = _parse_profile(tc.get("dev"), "toolchain.dev")

    lanes: dict[str, LaneOverride] = {}
    raw_lanes = raw.get("lanes", {})
    if not isinstance(raw_lanes, dict):
        raise ValueError("[lanes] must be a table")
    for lane_name, lane_tbl in raw_lanes.items():
        if not isinstance(lane_tbl, dict):
            raise ValueError(f"lanes.{lane_name} must be a table")
        lane_flavor = (
            Flavor(_require_str(lane_tbl, "flavor", f"lanes.{lane_name}"))
            if "flavor" in lane_tbl
            else None
        )
        lanes[lane_name] = LaneOverride(
            version=SemVer.parse(_require_str(lane_tbl, "version", f"lanes.{lane_name}")),
            match=MatchPolicy(_require_str(lane_tbl, "match", f"lanes.{lane_name}")),
            flavor=lane_flavor,
        )

    return ToolchainManifest(
        flavor=flavor,
        version=version,
        match=match,
        build=build,
        dev=dev,
        lanes=lanes,
    )


def parse_version_output(text: str) -> tuple[Flavor, SemVer] | None:
    flavor = Flavor.APPLE if re.search(r"\bApple\s+clang\b", text, re.IGNORECASE) else Flavor.LLVM
    m = TOOL_VERSION_RE.search(text)
    if not m:
        m = VERSION_RE.search(text)
    if not m:
        return None
    return flavor, SemVer(int(m.group("major")), int(m.group("minor")), int(m.group("patch")))


def _run_capture(argv: list[str], env: dict[str, str]) -> str | None:
    try:
        proc = subprocess.run(
            argv,
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return (proc.stdout + "\n" + proc.stderr).strip()


def _resolve_executable(name: str, env: dict[str, str]) -> Path | None:
    prefix_override = env.get("SKIPPY_LLVM_PREFIX")
    if prefix_override:
        names = (f"{name}.exe", name) if platform.system() == "Windows" else (name,)
        for cand_name in names:
            candidate = Path(prefix_override) / "bin" / cand_name
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return candidate
    found = shutil.which(name, path=env.get("PATH"))
    return Path(found) if found else None


def _prefix_from_resource_dir(resource_dir: Path) -> Path | None:
    # Standard LLVM layout: <prefix>/lib/clang/<major>
    if len(resource_dir.parents) >= 3 and resource_dir.parent.name == "clang":
        return resource_dir.parents[2].resolve()
    return None


def _prefix_from_binary(resolved: Path) -> Path | None:
    if resolved.parent.name == "bin":
        return resolved.parent.parent.resolve()
    return None


def probe_tool(name: str, env: dict[str, str]) -> tuple[ToolProbe | None, Path | None, str | None]:
    exe = _resolve_executable(name, env)
    if exe is None:
        return None, None, f"{name} not found on PATH"

    version_text = _run_capture([str(exe), "--version"], env)
    if not version_text:
        return None, None, f"{name} ({exe}) failed to report --version"

    parsed = parse_version_output(version_text)
    if parsed is None:
        first_line = version_text.splitlines()[0] if version_text else ""
        return None, None, f"could not parse version from {name} ({exe}): {first_line!r}"

    flavor, ver = parsed
    resolved = exe.resolve()
    resource_dir: Path | None = None
    prefix: Path | None = None

    if name in ("clang", "clang++"):
        rd_text = _run_capture([str(exe), "--print-resource-dir"], env)
        if rd_text:
            rd_path = Path(rd_text.splitlines()[0].strip())
            if rd_path.is_dir():
                resource_dir = rd_path.resolve()
                prefix = _prefix_from_resource_dir(resource_dir)

    if prefix is None:
        prefix = _prefix_from_binary(resolved)

    return ToolProbe(exe, resolved, flavor, ver, prefix), resource_dir, None


def _any_glob(directory: Path, patterns: tuple[str, ...]) -> Path | None:
    if not directory.is_dir():
        return None
    for pat in patterns:
        matches = sorted(directory.glob(pat))
        if matches:
            return matches[0]
    return None


def _check_version_match(
    component: str,
    probe: ToolProbe,
    expected_flavor: Flavor,
    expected_version: SemVer,
    policy: MatchPolicy,
    failure_severity: Severity,
) -> Finding:
    path_note = (
        f"{probe.path} -> {probe.resolved}"
        if probe.resolved != probe.path
        else str(probe.path)
    )
    if probe.flavor is not expected_flavor:
        return Finding(
            component,
            failure_severity,
            f"flavor mismatch: found {probe.flavor.value} {probe.version} at {path_note}, "
            f"expected {expected_flavor.value} {expected_version.expected_label(policy)}",
        )
    if not probe.version.matches(expected_version, policy):
        return Finding(
            component,
            failure_severity,
            f"version drift: found {probe.flavor.value} {probe.version} at {path_note}, "
            f"expected {expected_flavor.value} {expected_version.expected_label(policy)}",
        )
    return Finding(
        component,
        Severity.OK,
        f"{probe.flavor.value} {probe.version} ({path_note})",
    )


def _check_sdk_component(
    component: str,
    prefix: Path | None,
    resource_dir: Path | None,
    env: dict[str, str],
    failure_severity: Severity,
    *,
    optional: bool,
) -> Finding:
    if component == "compiler-rt":
        search_roots = []
        if resource_dir is not None:
            search_roots.append(resource_dir / "lib")
        if prefix is not None:
            search_roots.append(prefix / "lib" / "clang")
        for root in search_roots:
            if root.is_dir():
                for match in sorted(root.rglob("*clang_rt*")):
                    return Finding(component, Severity.OK, f"found ({match.parent})", optional=optional)
        return Finding(
            component,
            failure_severity,
            "compiler-rt (libclang_rt*) not found under clang resource dir",
            optional=optional,
        )

    if component == "libclang":
        search_dirs: list[Path] = []
        if env.get("LIBCLANG_PATH"):
            search_dirs.append(Path(env["LIBCLANG_PATH"]))
        if prefix is not None:
            search_dirs.append(prefix / "lib")
        for d in search_dirs:
            hit = _any_glob(d, ("libclang.dylib", "libclang.so*", "libclang.dll", "libclang.lib"))
            if hit is not None:
                return Finding(component, Severity.OK, f"found ({hit})", optional=optional)
        return Finding(
            component,
            failure_severity,
            f"libclang shared library not found (checked {', '.join(str(d) for d in search_dirs) or 'none'})",
            optional=optional,
        )

    if component == "libomp":
        search_dirs = []
        if prefix is not None:
            search_dirs.append(prefix / "lib")
        if platform.system() == "Darwin":
            search_dirs.extend([Path("/opt/homebrew/opt/libomp/lib"), Path("/usr/local/opt/libomp/lib")])
        for d in search_dirs:
            hit = _any_glob(d, ("libomp.dylib", "libomp.so*", "libomp.a", "libomp.lib"))
            if hit is not None:
                return Finding(component, Severity.OK, f"found ({hit})", optional=optional)
        return Finding(
            component,
            failure_severity,
            "OpenMP runtime (libomp) not found in LLVM prefix or Homebrew libomp",
            optional=optional,
        )

    if component == "libclang-cpp":
        if prefix is None:
            return Finding(component, failure_severity, "cannot locate libclang-cpp without LLVM prefix", optional=optional)
        lib_dir = prefix / "lib"
        cpp_hit = _any_glob(
            lib_dir,
            ("libclang-cpp*.dylib", "libclang-cpp*.so*", "libclang-cpp*.a", "libclang-cpp*.lib", "clang-cpp*.dll"),
        )
        llvm_hit = _any_glob(
            lib_dir,
            ("libLLVM*.dylib", "libLLVM*.so*", "libLLVM*.a", "LLVM*.lib", "LLVM*.dll"),
        )
        missing = []
        if cpp_hit is None:
            missing.append("libclang-cpp")
        if llvm_hit is None:
            missing.append("libLLVM")
        if missing:
            return Finding(
                component,
                failure_severity,
                f"missing {', '.join(missing)} under {lib_dir}",
                optional=optional,
            )
        return Finding(component, Severity.OK, f"found ({cpp_hit.name}, {llvm_hit.name})", optional=optional)

    if component == "cmake-sdk":
        if prefix is None:
            return Finding(component, failure_severity, "cannot locate CMake SDK without LLVM prefix", optional=optional)
        llvm_cfg = prefix / "lib" / "cmake" / "llvm" / "LLVMConfig.cmake"
        clang_cfg = prefix / "lib" / "cmake" / "clang" / "ClangConfig.cmake"
        missing = [str(p) for p in (llvm_cfg, clang_cfg) if not p.is_file()]
        if missing:
            return Finding(
                component,
                failure_severity,
                f"missing CMake package config(s): {', '.join(missing)}",
                optional=optional,
            )
        return Finding(component, Severity.OK, f"found ({prefix / 'lib' / 'cmake'})", optional=optional)

    if component == "lld":
        sys_name = platform.system()
        names = ("ld64.lld", "lld") if sys_name == "Darwin" else ("lld-link", "lld") if sys_name == "Windows" else ("ld.lld", "lld")
        for candidate in names:
            exe = _resolve_executable(candidate, env)
            if exe is not None:
                return Finding(component, Severity.OK, f"found ({exe})", optional=optional)
        return Finding(
            component,
            Severity.WARN,
            f"optional linker ({'/'.join(names)}) not found on PATH (platform linker fallback applies)",
            optional=True,
        )

    return Finding(component, failure_severity, f"unhandled component '{component}'", optional=optional)


def _check_stdlib_and_host_sdk(
    prefix: Path | None,
    env: dict[str, str],
) -> list[Finding]:
    """Lightweight, non-fatal visibility into libc++ and macOS Xcode/SDK alignment."""
    findings: list[Finding] = []
    sys_name = platform.system()

    if sys_name in ("Darwin", "Linux") and prefix is not None:
        hdr_dir = prefix / "include" / "c++" / "v1"
        lib_hit = (
            _any_glob(prefix / "lib" / "c++", ("libc++*.dylib", "libc++*.a"))
            or _any_glob(prefix / "lib", ("libc++.so*", "libc++.dylib", "libc++.a"))
        )
        if hdr_dir.is_dir() and lib_hit is not None:
            findings.append(
                Finding("libc++", Severity.OK, f"headers={hdr_dir}, lib={lib_hit}", optional=True)
            )
        elif hdr_dir.is_dir():
            findings.append(
                Finding(
                    "libc++",
                    Severity.WARN,
                    f"headers found ({hdr_dir}) but libc++ library missing in {prefix}/lib",
                    optional=True,
                )
            )
        else:
            findings.append(
                Finding(
                    "libc++",
                    Severity.WARN,
                    f"libc++ headers not found under {prefix}/include/c++/v1",
                    optional=True,
                )
            )

    if sys_name != "Darwin":
        return findings

    dev_dir_raw = _run_capture(["xcode-select", "-p"], env)
    dev_dir = dev_dir_raw.splitlines()[0].strip() if dev_dir_raw else ""

    xcode_label = "CLT" if "/CommandLineTools" in dev_dir else (dev_dir or "unknown")
    if dev_dir and dev_dir.endswith("/Contents/Developer"):
        plist_path = Path(dev_dir).parent / "Info.plist"
        if plist_path.is_file():
            try:
                with plist_path.open("rb") as fh:
                    info = plistlib.load(fh)
                short_ver = info.get("CFBundleShortVersionString")
                if short_ver:
                    xcode_label = f"Xcode {short_ver} ({dev_dir})"
            except (OSError, plistlib.InvalidFileException):
                pass

    sdk_path = env.get("SDKROOT", "").strip()
    if not sdk_path:
        sdk_raw = _run_capture(["xcrun", "--show-sdk-path"], env)
        sdk_path = sdk_raw.splitlines()[0].strip() if sdk_raw else ""

    sdk_ver_raw = _run_capture(["xcrun", "--show-sdk-version"], env)
    sdk_ver = sdk_ver_raw.splitlines()[0].strip() if sdk_ver_raw else ""
    if not sdk_ver and sdk_path:
        sdk_settings = Path(sdk_path) / "SDKSettings.plist"
        if sdk_settings.is_file():
            try:
                with sdk_settings.open("rb") as fh:
                    sdk_ver = str(plistlib.load(fh).get("Version", ""))
            except (OSError, plistlib.InvalidFileException):
                pass

    deploy_file = REPO_ROOT / "scripts" / "lib" / "macos-deployment-target.txt"
    expected_target = deploy_file.read_text().strip() if deploy_file.is_file() else ""
    active_target = env.get("MACOSX_DEPLOYMENT_TARGET", "").strip()

    issues: list[str] = []
    if dev_dir and "/CommandLineTools" not in dev_dir and "/CommandLineTools/SDKs" in sdk_path:
        issues.append(
            f"xcode-select is {xcode_label} while active SDK is CLT ({sdk_path})"
        )
    if expected_target and active_target and active_target != expected_target:
        issues.append(
            f"MACOSX_DEPLOYMENT_TARGET={active_target} differs from repo target {expected_target}"
        )

    sdk_desc = f"SDK {sdk_ver}" if sdk_ver else "SDK (version unreadable)"
    target_desc = active_target or expected_target or "unset"
    if issues:
        findings.append(
            Finding(
                "macos-sdk",
                Severity.WARN,
                f"{'; '.join(issues)} ({sdk_desc}, target={target_desc})",
                optional=True,
            )
        )
    elif sdk_path or dev_dir:
        findings.append(
            Finding(
                "macos-sdk",
                Severity.OK,
                f"{sdk_desc} ({sdk_path or 'unknown'}), dev={xcode_label}, target={target_desc}",
                optional=True,
            )
        )

    return findings


def run_check(
    manifest: ToolchainManifest,
    *,
    include_dev: bool,
    lane: str | None,
    strict: bool,
    env: dict[str, str],
) -> tuple[list[Finding], Enforcement, Flavor, SemVer, MatchPolicy]:
    expected_flavor = manifest.flavor
    expected_version = manifest.version
    match_policy = manifest.match

    if lane is not None:
        if lane not in manifest.lanes:
            known = ", ".join(sorted(manifest.lanes)) or "none"
            raise ValueError(f"unknown lane '{lane}' (available: {known})")
        override = manifest.lanes[lane]
        expected_version = override.version
        match_policy = override.match
        if override.flavor is not None:
            expected_flavor = override.flavor

    effective_enforcement = manifest.build.enforcement
    if include_dev and manifest.dev.enforcement is Enforcement.ERROR:
        effective_enforcement = Enforcement.ERROR
    if strict:
        effective_enforcement = Enforcement.ERROR

    fail_sev = Severity.ERROR if effective_enforcement is Enforcement.ERROR else Severity.WARN

    findings: list[Finding] = []
    probes: dict[str, ToolProbe] = {}
    resource_dir: Path | None = None
    active_prefix: Path | None = (
        Path(env["SKIPPY_LLVM_PREFIX"]).resolve() if env.get("SKIPPY_LLVM_PREFIX") else None
    )

    binary_tools = ("clang", "clang++", "clang-format", "clang-tidy")

    required_components = list(manifest.build.components)
    optional_components = list(manifest.build.optional)
    if include_dev:
        for comp in manifest.dev.components:
            if comp not in required_components:
                required_components.append(comp)
        for comp in manifest.dev.optional:
            if comp not in optional_components:
                optional_components.append(comp)

    for comp in required_components:
        if comp in binary_tools:
            probe, rd, err = probe_tool(comp, env)
            if err is not None or probe is None:
                findings.append(Finding(comp, fail_sev, err or f"{comp} missing"))
                continue
            probes[comp] = probe
            if rd is not None and resource_dir is None:
                resource_dir = rd
            if active_prefix is None and probe.prefix is not None:
                active_prefix = probe.prefix
            findings.append(
                _check_version_match(
                    comp, probe, expected_flavor, expected_version, match_policy, fail_sev
                )
            )
        else:
            findings.append(
                _check_sdk_component(comp, active_prefix, resource_dir, env, fail_sev, optional=False)
            )

    for comp in optional_components:
        findings.append(
            _check_sdk_component(comp, active_prefix, resource_dir, env, Severity.WARN, optional=True)
        )

    if include_dev and manifest.dev.same_prefix:
        prefixes = {
            name: probe.prefix
            for name, probe in probes.items()
            if probe.prefix is not None
        }
        unique_prefixes = set(prefixes.values())
        if len(unique_prefixes) > 1:
            detail = ", ".join(f"{name}={pref}" for name, pref in sorted(prefixes.items()))
            findings.append(
                Finding(
                    "same-prefix",
                    fail_sev,
                    f"tools resolve to different LLVM prefixes ({detail})",
                )
            )
        elif len(unique_prefixes) == 1:
            only_prefix = next(iter(unique_prefixes))
            findings.append(
                Finding("same-prefix", Severity.OK, f"all tools share prefix {only_prefix}")
            )

    findings.extend(_check_stdlib_and_host_sdk(active_prefix, env))

    return findings, effective_enforcement, expected_flavor, expected_version, match_policy


def _emit_finding(finding: Finding, *, gha: bool) -> None:
    tag = finding.severity.value.upper()
    line = f"  [{tag:<5}] {finding.component:<13} {finding.message}"
    stream = sys.stderr if finding.severity is not Severity.OK else sys.stdout
    print(line, file=stream)
    if gha and finding.severity is not Severity.OK:
        gha_level = "error" if finding.severity is Severity.ERROR else "warning"
        print(f"::{gha_level} title=LLVM toolchain ({finding.component})::{finding.message}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check active LLVM/Clang tools on PATH against llvm-toolchain.toml."
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        help="Also check dev tooling (clang-format, clang-tidy, libclang-cpp, CMake SDK, prefix alignment).",
    )
    parser.add_argument(
        "--lane",
        default=None,
        help="Check against a named [lanes.<name>] override from llvm-toolchain.toml (e.g. gpu).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail with non-zero exit code on required mismatches/missing components.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="Path to llvm-toolchain.toml.",
    )
    args = parser.parse_args(argv)

    try:
        manifest = load_manifest(args.manifest)
        findings, enforcement, flavor, version, policy = run_check(
            manifest,
            include_dev=args.dev,
            lane=args.lane,
            strict=args.strict,
            env=dict(os.environ),
        )
    except ValueError as exc:
        print(f"llvm-check: invalid configuration: {exc}", file=sys.stderr)
        return 2

    profile_label = "build+dev" if args.dev else "build"
    lane_note = f" lane={args.lane}" if args.lane else ""
    print(
        f"llvm-check: profile={profile_label}{lane_note} "
        f"expected={flavor.value} {version.expected_label(policy)} "
        f"(pin {version}, mode={enforcement.value})"
    )

    gha = os.environ.get("GITHUB_ACTIONS") == "true"
    for finding in findings:
        _emit_finding(finding, gha=gha)

    required_issues = [f for f in findings if not f.optional and f.severity is not Severity.OK]
    if not required_issues:
        return 0

    if os.environ.get("SKIPPY_ALLOW_LLVM_DRIFT") == "1":
        print(
            f"llvm-check: {len(required_issues)} issue(s) ignored (SKIPPY_ALLOW_LLVM_DRIFT=1)",
            file=sys.stderr,
        )
        return 0

    if enforcement is Enforcement.ERROR:
        print(
            f"llvm-check: failed with {len(required_issues)} required issue(s) "
            "(set SKIPPY_ALLOW_LLVM_DRIFT=1 to override locally)",
            file=sys.stderr,
        )
        return 1

    print(
        f"llvm-check: {len(required_issues)} warning(s) (non-fatal; pass --strict to fail)",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
