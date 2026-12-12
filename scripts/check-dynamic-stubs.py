#!/usr/bin/env python3
"""Verify skippy-sys dynamic_stubs.cpp against pinned headers and built archives.

Enforces three invariants for R1b Option 1:
1. No duplicate symbol definitions in skippy-api-rs/skippy-sys/cpp/dynamic_stubs.cpp.
2. Every stubbed symbol exists in the pinned llama.cpp / whisper.cpp headers so no
   stale or removed entry point survives a native dependency bump.
3. When built archives (libskippy_llama.a, libskippy_laya.a) are available, 100%
   of their undefined (ggml_|gguf_|llama_|mtmd_|whisper_) C symbols are covered
   by dynamic_stubs.cpp.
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
    r'extern\s+"C"\s+[\w\s\*]+?\b((?:ggml_|gguf_|llama_|mtmd_|whisper_)[A-Za-z0-9_]+)\s*\(',
    re.MULTILINE,
)
COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
ARCHIVE_NAMES = ("libskippy_llama.a", "libskippy_laya.a")


def strip_comments(text: str) -> str:
    """Remove C/C++ line and block comments while preserving line structure."""

    def _replace(match: re.Match[str]) -> str:
        token = match.group(0)
        return "\n" * token.count("\n") if token.startswith("/*") else ""

    return COMMENT_RE.sub(_replace, text)


def parse_dynamic_stubs(stubs_path: Path) -> tuple[list[str], list[str], list[str]]:
    """Return (x_entries, explicit_extern_c_entries, duplicate_entries)."""
    raw = stubs_path.read_text(encoding="utf-8")
    clean = strip_comments(raw)

    x_entries = X_ENTRY_RE.findall(clean)
    extern_entries = EXTERN_C_STUB_RE.findall(clean)

    counts = Counter(x_entries + extern_entries)
    duplicates = sorted(sym for sym, count in counts.items() if count > 1)
    return x_entries, extern_entries, duplicates


def collect_header_text(llama_dir: Path, whisper_dir: Path) -> str:
    """Read and concatenate uncommented pinned headers."""
    header_dirs: list[Path] = [
        llama_dir / "include",
        llama_dir / "ggml" / "include",
        llama_dir / "tools" / "mtmd",
        llama_dir / "common",
    ]
    if whisper_dir.is_dir():
        header_dirs.append(whisper_dir / "include")

    chunks: list[str] = []
    for directory in header_dirs:
        if not directory.is_dir():
            continue
        for header in sorted(directory.glob("*.h")) + sorted(directory.glob("*.hpp")):
            chunks.append(strip_comments(header.read_text(encoding="utf-8", errors="replace")))
    return "\n".join(chunks)


def check_headers(
    symbols: list[str], llama_dir: Path, whisper_dir: Path
) -> tuple[list[str], bool]:
    """Check each stub symbol against pinned headers.

    Returns (missing_symbols, whisper_headers_present).
    """
    if not (llama_dir / "include" / "llama.h").is_file():
        raise FileNotFoundError(f"missing pinned llama.h under {llama_dir / 'include'}")

    whisper_present = (whisper_dir / "include" / "whisper.h").is_file()
    header_text = collect_header_text(llama_dir, whisper_dir)

    missing: list[str] = []
    for sym in sorted(set(symbols)):
        if sym.startswith("whisper_") and not whisper_present:
            continue
        if not re.search(rf"\b{re.escape(sym)}\s*\(", header_text):
            missing.append(sym)
    return missing, whisper_present


def discover_archives(repo_root: Path, build_dirs: list[Path]) -> list[Path]:
    """Locate libskippy_llama.a and libskippy_laya.a in explicit or standard build dirs."""
    search_roots: list[Path] = []
    if build_dirs:
        search_roots.extend(build_dirs)
    else:
        for rel in ("target/skippy-api-verify", "target/skippy-api-build", "skippy-api-rs/target"):
            candidate = repo_root / rel
            if candidate.exists():
                search_roots.append(candidate)

    found: dict[tuple[str, str], Path] = {}
    for root in search_roots:
        if not root.exists():
            continue
        for name in ARCHIVE_NAMES:
            direct = root / name
            matches = [direct] if direct.is_file() else sorted(root.rglob(name))
            for path in matches:
                if path.is_file():
                    found[(name, str(path.resolve()))] = path
    return [found[key] for key in sorted(found)]


def undefined_native_symbols(archive: Path) -> set[str]:
    """Run `nm -u` on an archive and return unprefixed native C symbols."""
    proc = subprocess.run(
        ["nm", "-u", str(archive)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"nm -u {archive} failed ({proc.returncode}): {proc.stderr.strip()}")

    symbols: set[str] = set()
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line or line.endswith(":"):
            continue
        token = line.split()[-1]
        token = token.split("@", 1)[0]
        if MACHO_PREFIXED_SYMBOL.match(token):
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
        help="Fail if neither libskippy_llama.a nor libskippy_laya.a is found",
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

    x_entries, extern_entries, duplicates = parse_dynamic_stubs(stubs_path)
    all_stubs = set(x_entries) | set(extern_entries)
    if duplicates:
        print(
            f"error: duplicate stub entries in {stubs_path}: {', '.join(duplicates)}",
            file=sys.stderr,
        )
        return 1

    try:
        stale_symbols, whisper_present = check_headers(
            x_entries + extern_entries, llama_dir, whisper_dir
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

    archives = discover_archives(repo_root, [d.resolve() for d in args.build_dir])
    if args.require_archives:
        found_names = {archive.name for archive in archives}
        missing_archives = [name for name in ARCHIVE_NAMES if name not in found_names]
        if missing_archives:
            print(
                f"error: required archive(s) not found: {', '.join(missing_archives)}",
                file=sys.stderr,
            )
            return 1

    missing_by_archive: list[tuple[Path, list[str]]] = []
    checked_symbols = 0
    for archive in archives:
        try:
            undefined = undefined_native_symbols(archive)
        except RuntimeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        checked_symbols += len(undefined)
        missing = sorted(undefined - all_stubs)
        if missing:
            missing_by_archive.append((archive, missing))

    if missing_by_archive:
        for archive, missing in missing_by_archive:
            print(
                f"error: {archive} references {len(missing)} native symbol(s) missing from "
                f"{stubs_path}:\n  " + "\n  ".join(missing),
                file=sys.stderr,
            )
        return 1

    whisper_note = "with whisper.cpp" if whisper_present else "without whisper.cpp"
    archive_note = (
        f"verified {len(archives)} archive(s) ({checked_symbols} undefined native refs)"
        if archives
        else "no built archives found (header-only check)"
    )
    print(
        f"ok: {len(all_stubs)} dynamic stubs ({len(x_entries)} X-entries + "
        f"{len(extern_entries)} explicit extern \"C\") match pinned headers ({whisper_note}); "
        f"{archive_note}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
