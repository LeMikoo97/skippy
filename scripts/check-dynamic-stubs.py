#!/usr/bin/env python3
"""Verify skippy-sys dynamic_stubs.cpp against pinned headers and built artifacts.

Enforces three invariants for R1b Option 1:
1. No duplicate symbol definitions in skippy-api-rs/skippy-sys/cpp/dynamic_stubs.cpp.
2. Every stubbed symbol exists in the pinned llama.cpp / whisper.cpp headers
   explicitly #include'd by dynamic_stubs.cpp so no stale or removed entry
   point survives a native dependency bump.
3. When built archives (libskippy_llama.a, libskippy_laya.a, libskippy_core.a)
   or bridge object files (bridge.cpp, events_bridge.cpp, receipts_bridge.cpp)
   are available, 100% of their undefined (ggml_|gguf_|llama_|mtmd_|whisper_) C
   symbols are covered by dynamic_stubs.cpp.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import re
import subprocess
import sys

NATIVE_SYMBOL_PREFIX = re.compile(r"^(ggml_|gguf_|llama_|mtmd_|whisper_)")
MACHO_PREFIXED_SYMBOL = re.compile(r"^_(ggml_|gguf_|llama_|mtmd_|whisper_)")
X_ENTRY_RE = re.compile(r"^\s*X\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*,", re.MULTILINE)
EXTERN_C_STUB_RE = re.compile(
    r'extern\s+"C"\s+(?:\[\[[^\]]+\]\]\s+)*[\w\s\*]+?\b'
    r"((?:ggml_|gguf_|llama_|mtmd_|whisper_)[A-Za-z0-9_]+)\s*\([^;{}]*\{",
    re.MULTILINE,
)
INCLUDE_RE = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.MULTILINE)
COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
REQUIRED_ARCHIVE_NAMES = ("libskippy_llama.a", "libskippy_laya.a")
ARCHIVE_NAMES = ("libskippy_llama.a", "libskippy_laya.a", "libskippy_core.a")
BRIDGE_OBJECT_RE = re.compile(r"(?:^|-)(?:events_|receipts_)?bridge\.(?:o|obj)$")


def strip_comments(text: str) -> str:
    """Remove C/C++ line and block comments while preserving line structure."""

    def _replace(match: re.Match[str]) -> str:
        token = match.group(0)
        return "\n" * token.count("\n") if token.startswith("/*") else ""

    return COMMENT_RE.sub(_replace, text)


def parse_dynamic_stubs(stubs_path: Path) -> tuple[list[str], list[str], list[str], list[str]]:
    """Return (includes, x_entries, explicit_extern_c_entries, duplicate_entries)."""
    raw = stubs_path.read_text(encoding="utf-8")
    clean = strip_comments(raw)

    includes = INCLUDE_RE.findall(clean)
    x_entries = X_ENTRY_RE.findall(clean)
    extern_entries = EXTERN_C_STUB_RE.findall(clean)

    counts = Counter(x_entries + extern_entries)
    duplicates = sorted(sym for sym, count in counts.items() if count > 1)
    return includes, x_entries, extern_entries, duplicates


def collect_header_text(includes: list[str], llama_dir: Path, whisper_dir: Path) -> str:
    """Read and concatenate only the pinned headers #include'd by dynamic_stubs.cpp."""
    search_dirs: list[Path] = [
        llama_dir / "include",
        llama_dir / "ggml" / "include",
        llama_dir / "tools" / "mtmd",
        llama_dir / "common",
    ]
    whisper_present = (whisper_dir / "include" / "whisper.h").is_file()
    if whisper_present:
        search_dirs.append(whisper_dir / "include")

    chunks: list[str] = []
    seen_headers: set[Path] = set()
    for include_name in includes:
        if include_name == "whisper.h" and not whisper_present:
            continue
        resolved: Path | None = None
        for directory in search_dirs:
            candidate = directory / include_name
            if candidate.is_file():
                resolved = candidate.resolve()
                break
        if resolved is None:
            raise FileNotFoundError(
                f"included header {include_name!r} not found under pinned llama/whisper dirs"
            )
        if resolved in seen_headers:
            continue
        seen_headers.add(resolved)
        chunks.append(strip_comments(resolved.read_text(encoding="utf-8", errors="replace")))
    return "\n".join(chunks)


def check_headers(
    includes: list[str], symbols: list[str], llama_dir: Path, whisper_dir: Path
) -> tuple[list[str], bool]:
    """Check each stub symbol against the pinned headers #include'd by dynamic_stubs.cpp.

    Returns (missing_symbols, whisper_headers_present).
    """
    if not (llama_dir / "include" / "llama.h").is_file():
        raise FileNotFoundError(f"missing pinned llama.h under {llama_dir / 'include'}")

    whisper_present = (whisper_dir / "include" / "whisper.h").is_file()
    header_text = collect_header_text(includes, llama_dir, whisper_dir)

    missing: list[str] = []
    for sym in sorted(set(symbols)):
        if sym.startswith("whisper_") and not whisper_present:
            continue
        if not re.search(rf"\b{re.escape(sym)}\s*\(", header_text):
            missing.append(sym)
    return missing, whisper_present


def _select_build_dirs(root: Path) -> list[Path]:
    """Select the build directory for a target root (newest only when nested).

    When scanning a Cargo target root that contains both plain CMake build dirs
    (e.g. target/skippy-api-verify) and Cargo skippy-sys OUT_DIR builds, prefer
    the newest skippy-sys dynamic-loader build directory carrying dynamic_stubs
    and bridge object files so cached dynamic-loader artifacts are never
    shadowed by newer Standalone or standalone-CMake builds.
    """
    if not root.exists():
        return []
    if any((root / name).is_file() for name in ARCHIVE_NAMES):
        return [root]

    candidates = [p for p in root.rglob("libskippy_llama.a") if p.is_file()]
    if not candidates:
        candidates = [p for p in root.rglob("libskippy_core.a") if p.is_file()]
    if not candidates:
        return [root]

    dynamic_sys = [
        p
        for p in candidates
        if p.parent.name == "build"
        and p.parent.parent.name == "out"
        and p.parent.parent.parent.name.startswith("skippy-sys-")
        and any(p.parent.parent.rglob("*dynamic_stubs*.o"))
    ]
    pool = dynamic_sys if dynamic_sys else candidates
    newest = max(pool, key=lambda p: (p.stat().st_mtime_ns, str(p)))
    return [newest.parent]


def discover_artifacts(repo_root: Path, build_dirs: list[Path]) -> tuple[list[Path], list[Path]]:
    """Locate archives and bridge object files in explicit or standard build dirs."""
    search_roots: list[Path] = []
    if build_dirs:
        search_roots.extend(build_dirs)
    else:
        for rel in ("target/skippy-api-verify", "target/skippy-api-build", "target/check", "target/debug"):
            candidate = repo_root / rel
            if candidate.exists():
                search_roots.append(candidate)

    archives: dict[tuple[str, str], Path] = {}
    bridge_objects: dict[str, Path] = {}
    for root in search_roots:
        for build_dir in _select_build_dirs(root):
            for name in ARCHIVE_NAMES:
                path = build_dir / name
                if path.is_file():
                    archives[(name, str(path.resolve()))] = path

            obj_dirs = [build_dir]
            if build_dir.name == "build" and build_dir.parent.is_dir():
                obj_dirs.append(build_dir.parent)
            for obj_dir in obj_dirs:
                for path in sorted(obj_dir.iterdir()):
                    if path.is_file() and BRIDGE_OBJECT_RE.search(path.name):
                        bridge_objects[str(path.resolve())] = path

    return (
        [archives[key] for key in sorted(archives)],
        [bridge_objects[key] for key in sorted(bridge_objects)],
    )


def undefined_native_symbols(artifact: Path) -> set[str]:
    """Run `nm -u` on an archive or object file and return unprefixed native C symbols."""
    proc = subprocess.run(
        ["nm", "-u", str(artifact)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"nm -u {artifact} failed ({proc.returncode}): {proc.stderr.strip()}")

    symbols: set[str] = set()
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line or line.endswith(":"):
            continue
        token = line.split()[-1]
        token = token.split("@", 1)[0]
        if sys.platform == "darwin" and MACHO_PREFIXED_SYMBOL.match(token):
            token = token[1:]
        if NATIVE_SYMBOL_PREFIX.match(token):
            symbols.add(token)
    return symbols


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory",
    )
    parser.add_argument(
        "--stubs",
        type=Path,
        default=None,
        help="Path to dynamic_stubs.cpp",
    )
    parser.add_argument(
        "--llama-dir",
        type=Path,
        default=None,
        help="Path to pinned llama.cpp checkout",
    )
    parser.add_argument(
        "--whisper-dir",
        type=Path,
        default=None,
        help="Path to pinned whisper.cpp checkout",
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        action="append",
        default=[],
        help="Build directory containing libskippy_llama.a / libskippy_laya.a",
    )
    parser.add_argument(
        "--require-archives",
        action="store_true",
        help="Fail if either libskippy_llama.a or libskippy_laya.a is missing",
    )
    args = parser.parse_args(argv)

    repo_root: Path = args.repo_root.resolve()
    stubs_path: Path = (
        args.stubs or (repo_root / "skippy-api-rs" / "skippy-sys" / "cpp" / "dynamic_stubs.cpp")
    ).resolve()
    llama_dir: Path = (args.llama_dir or (repo_root / ".deps" / "llama.cpp")).resolve()
    whisper_dir: Path = (args.whisper_dir or (repo_root / ".deps" / "whisper.cpp")).resolve()

    if not stubs_path.is_file():
        print(f"error: dynamic_stubs.cpp not found at {stubs_path}", file=sys.stderr)
        return 1

    includes, x_entries, extern_entries, duplicates = parse_dynamic_stubs(stubs_path)
    all_stubs = set(x_entries) | set(extern_entries)
    if duplicates:
        print(
            f"error: duplicate stub entries in {stubs_path}: {', '.join(duplicates)}",
            file=sys.stderr,
        )
        return 1

    try:
        stale_symbols, whisper_present = check_headers(
            includes, x_entries + extern_entries, llama_dir, whisper_dir
        )
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if stale_symbols:
        print(
            "error: dynamic_stubs.cpp contains symbols missing from pinned headers:\n  "
            + "\n  ".join(stale_symbols),
            file=sys.stderr,
        )
        return 1

    archives, bridge_objects = discover_artifacts(repo_root, [d.resolve() for d in args.build_dir])
    if args.require_archives:
        found_names = {archive.name for archive in archives}
        missing_archives = [name for name in REQUIRED_ARCHIVE_NAMES if name not in found_names]
        if missing_archives:
            print(
                f"error: required archive(s) not found: {', '.join(missing_archives)}",
                file=sys.stderr,
            )
            return 1

    missing_by_artifact: list[tuple[Path, list[str]]] = []
    checked_symbols = 0
    for artifact in archives + bridge_objects:
        try:
            undefined = undefined_native_symbols(artifact)
        except RuntimeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        checked_symbols += len(undefined)
        missing = sorted(undefined - all_stubs)
        if missing:
            missing_by_artifact.append((artifact, missing))

    if missing_by_artifact:
        for artifact, missing in missing_by_artifact:
            print(
                f"error: {artifact} references {len(missing)} native symbol(s) missing from "
                f"{stubs_path}:\n  " + "\n  ".join(missing),
                file=sys.stderr,
            )
        return 1

    whisper_note = "with whisper.cpp" if whisper_present else "without whisper.cpp"
    if archives or bridge_objects:
        parts = [f"{len(archives)} archive(s)"]
        if bridge_objects:
            parts.append(f"{len(bridge_objects)} bridge object(s)")
        artifact_note = f"verified {' + '.join(parts)} ({checked_symbols} undefined native refs)"
    else:
        artifact_note = "no built archives found (header-only check)"
    print(
        f"ok: {len(all_stubs)} dynamic stubs ({len(x_entries)} X-entries + "
        f"{len(extern_entries)} explicit extern \"C\") match pinned headers ({whisper_note}); "
        f"{artifact_note}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
