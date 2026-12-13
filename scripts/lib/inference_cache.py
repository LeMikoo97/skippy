"""Bounded LRU and disk-headroom eviction for ~/.cache/skippy inference caches."""

import fcntl
import os
import re
import shutil
from contextlib import contextmanager
from pathlib import Path

GIB = 1024 * 1024 * 1024
DEFAULT_BUILD_MAX_ENTRIES = 8
DEFAULT_CARGO_MAX_ENTRIES = 2
DEFAULT_MODEL_MAX_BYTES = 64 * GIB
DEFAULT_MIN_FREE_BYTES = 32 * GIB

HEX64 = re.compile(r"[0-9a-f]{64}")


def env_non_negative_int(name, default):
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    value = int(raw.strip())
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value


def build_max_entries():
    return env_non_negative_int("SKIPPY_INFERENCE_BUILD_CACHE_MAX_ENTRIES", DEFAULT_BUILD_MAX_ENTRIES)


def cargo_max_entries():
    return env_non_negative_int("SKIPPY_INFERENCE_CARGO_CACHE_MAX_ENTRIES", DEFAULT_CARGO_MAX_ENTRIES)


def model_max_bytes():
    return env_non_negative_int("SKIPPY_INFERENCE_MODEL_CACHE_MAX_BYTES", DEFAULT_MODEL_MAX_BYTES)


def min_free_bytes():
    return env_non_negative_int("SKIPPY_INFERENCE_CACHE_MIN_FREE_BYTES", DEFAULT_MIN_FREE_BYTES)


@contextmanager
def try_lock(path):
    with path.open("a+b") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        yield True


def touch(path):
    try:
        os.utime(path, None)
    except FileNotFoundError:
        pass


def entry_bytes(path):
    try:
        stat = path.lstat()
    except FileNotFoundError:
        return 0
    if not path.is_dir() or path.is_symlink():
        return stat.st_size
    total = 0
    stack = [path]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for item in entries:
                    try:
                        if item.is_dir(follow_symlinks=False):
                            stack.append(Path(item.path))
                        else:
                            total += item.stat(follow_symlinks=False).st_size
                    except FileNotFoundError:
                        continue
        except FileNotFoundError:
            continue
    return total


def remove_entry(path):
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path, ignore_errors=True)
    else:
        path.unlink(missing_ok=True)


def remove_legacy_dirs(cache_root, names):
    if not cache_root.is_dir():
        return []
    removed = []
    with try_lock(cache_root / ".legacy-gc.lock") as locked:
        if not locked:
            return removed
        for name in names:
            target = cache_root / name
            if target.exists() or target.is_symlink():
                remove_entry(target)
                removed.append(name)
    return removed


def prune_cache(root, *, keep=(), max_entries=None, max_bytes=None, min_free_bytes=None, free_bytes_fn=None):
    """Evict oldest unlocked 64-hex entries from root until all bounds hold."""
    if not root.is_dir():
        return []
    keep_set = set(keep)
    disk_free = free_bytes_fn or (lambda: shutil.disk_usage(root).free)
    evicted = []
    with try_lock(root / ".gc.lock") as gc_locked:
        if not gc_locked:
            return evicted
        entries = []
        for child in root.iterdir():
            if not HEX64.fullmatch(child.name):
                continue
            try:
                mtime = child.lstat().st_mtime
            except FileNotFoundError:
                continue
            entries.append((mtime, child.name, child, entry_bytes(child)))

        total_entries = len(entries)
        total_bytes = sum(size for _, _, _, size in entries)
        candidates = sorted((item for item in entries if item[1] not in keep_set), key=lambda item: (item[0], item[1]))

        def over_budget():
            if max_entries is not None and total_entries > max_entries:
                return True
            if max_bytes is not None and total_bytes > max_bytes:
                return True
            if min_free_bytes is not None and disk_free() < min_free_bytes:
                return True
            return False

        for _, name, path, size in candidates:
            if not over_budget():
                break
            # Keep 0-byte .lock files intact so concurrent flock callers never race on an unlinked inode.
            with try_lock(root / f"{name}.lock") as entry_locked:
                if not entry_locked:
                    continue
                remove_entry(path)
            total_entries -= 1
            total_bytes -= size
            evicted.append(name)
    return evicted
