"""Offline regression tests for native recipe transitions in JY build caches."""

import fcntl
import hashlib
import os
import unittest
from contextlib import chdir
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from lib import inference_cache, inference_inputs


BUILD = run_path(str(Path(__file__).resolve().parents[1] / "inference-build.py"))


class NativeCacheTests(unittest.TestCase):
    def test_backend_inputs_preserve_metal_sdk_without_probing_cuda(self):
        source_inputs = BUILD["source_inputs"]
        calls = []
        def capture(args):
            calls.append(args)
            return "26.1\n" if args[0] == "xcrun" else "tool-version\n"
        with patch.dict(os.environ, {"SCCACHE_EXTRAFILES": ""}), patch.dict(
            source_inputs.__globals__, capture=capture,
            native_inputs=lambda: "1" * 64, digest=lambda _: "2" * 64,
        ):
            metal = source_inputs("a" * 40, "metal")
        self.assertEqual(metal["backend"], "metal")
        self.assertEqual(metal["macos_sdk"], "26.1")
        self.assertNotIn("cuda", metal)
        self.assertFalse(any(args[0] == "nvcc" for args in calls))

    def test_backend_inputs_preserve_cuda_architecture_and_separate_cache_keys(self):
        source_inputs = BUILD["source_inputs"]
        with patch.dict(os.environ, {"SCCACHE_EXTRAFILES": ""}), patch.dict(
            source_inputs.__globals__, capture=lambda _: "tool-version\n",
            native_inputs=lambda: "1" * 64, digest=lambda _: "2" * 64,
        ):
            cuda = source_inputs("a" * 40, "cuda")
            metal = source_inputs("a" * 40, "metal")
        self.assertEqual(cuda["architectures"], "121")
        self.assertIn("cuda", cuda)
        self.assertNotIn("macos_sdk", cuda)
        self.assertNotEqual(BUILD["dependency_key"](cuda), BUILD["dependency_key"](metal))

    def test_native_transition_isolates_dependencies_but_rust_edits_reuse_them(self):
        old = {"schema": 2, "source": "a" * 40, "native_inputs_sha256": "1" * 64}
        new = dict(old, source="b" * 40, native_inputs_sha256="2" * 64)
        rust_edit = dict(new, source="c" * 40)
        self.assertNotEqual(BUILD["dependency_key"](old), BUILD["dependency_key"](new))
        self.assertEqual(BUILD["dependency_key"](new), BUILD["dependency_key"](rust_edit))
        self.assertEqual(BUILD["dependency_key"](old), BUILD["dependency_key"](dict(old)))
        self.assertNotEqual(BUILD["cache_key"](new), BUILD["cache_key"](rust_edit))

    def test_patch_removal_and_native_build_changes_invalidate_identity(self):
        native_inputs = BUILD["native_inputs"]
        with patch.dict(native_inputs.__globals__, capture=lambda args: "100644 blob old patch\n"):
            old = native_inputs()
        with patch.dict(native_inputs.__globals__, capture=lambda args: "100644 blob new patch\n"):
            self.assertNotEqual(old, native_inputs())
        with patch.dict(native_inputs.__globals__, capture=lambda args: ""):
            self.assertNotEqual(old, native_inputs())

    def test_moved_qualification_recipes_are_part_of_native_identity(self):
        native_inputs = BUILD["native_inputs"]
        def capture(args):
            self.assertIn("ci/inference.just", args)
            return "100644 blob recipe ci/inference.just\n"
        with patch.dict(native_inputs.__globals__, capture=capture):
            native_inputs()

    def test_build_hashes_native_identity_in_compiler_cache_and_retains_extra_files(self):
        build = BUILD["build"]
        calls = []
        inputs = {"schema": 2, "source": "a" * 40, "native_inputs_sha256": "1" * 64,
                  "backend": "cuda"}
        def command(args, overrides, timeout):
            calls.append((args, overrides))
            # The command helper merges overrides into the complete inherited environment.
            self.assertEqual(os.environ["PROVIDER_CONFIGURATION"], "retained")
        with TemporaryDirectory() as tmp, chdir(tmp), patch.dict(os.environ, {
            "SCCACHE_EXTRAFILES": "/existing/input", "PROVIDER_CONFIGURATION": "retained",
        }), patch.dict(build.__globals__, command=command, install_binaries=lambda _: None,
                       identity=lambda _sha, _backend: {}), \
                patch("shutil.which", return_value="/bin/sccache"), \
                patch("shutil.copy"), patch("pathlib.Path.rename"):
            root = Path(tmp) / "inference-build-v2"
            root.mkdir()
            build(inputs["source"], root, inputs, "key", root / "key")
        compiler = next(env for args, env in calls if args == ["just", "inference-build-uncached", "cuda"])
        self.assertIn("cargo-v2", compiler["CARGO_TARGET_DIR"])
        self.assertEqual(compiler["SCCACHE_EXTRAFILES"].split(os.pathsep)[0], "/existing/input")
        self.assertTrue(compiler["SCCACHE_EXTRAFILES"].endswith("target/inference-native-inputs.json"))
        self.assertNotIn("SCCACHE_RECACHE", compiler)


class CacheEvictionTests(unittest.TestCase):
    def _make_hex_dir(self, root, digit, size, mtime):
        name = digit * 64
        entry = root / name
        entry.mkdir()
        (entry / "blob").write_bytes(b"x" * size)
        os.utime(entry, (mtime, mtime))
        return name, entry

    def test_prune_evicts_oldest_unlocked_entries_and_preserves_staging(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            oldest, p_old = self._make_hex_dir(root, "1", 100, 1000)
            locked, p_locked = self._make_hex_dir(root, "2", 100, 2000)
            middle, p_mid = self._make_hex_dir(root, "3", 100, 3000)
            newest, p_new = self._make_hex_dir(root, "4", 100, 4000)
            staging = root / "publish-inflight"
            staging.mkdir()

            with (root / f"{locked}.lock").open("a+b") as hold:
                fcntl.flock(hold, fcntl.LOCK_EX)
                evicted = inference_cache.prune_cache(root, keep={newest}, max_entries=2)

            self.assertEqual(evicted, [oldest, middle])
            self.assertFalse(p_old.exists())
            self.assertTrue(p_locked.exists())
            self.assertFalse(p_mid.exists())
            self.assertTrue(p_new.exists())
            self.assertTrue(staging.exists())

    def test_prune_evicts_until_free_disk_floor_and_byte_cap_hold(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            a, _ = self._make_hex_dir(root, "a", 500, 1000)
            b, _ = self._make_hex_dir(root, "b", 500, 2000)
            c, _ = self._make_hex_dir(root, "c", 500, 3000)
            free_values = iter([100, 600, 1100])
            evicted = inference_cache.prune_cache(
                root, keep={c}, max_bytes=2000, min_free_bytes=1000,
                free_bytes_fn=lambda: next(free_values),
            )
            self.assertEqual(evicted, [a, b])

    def test_prune_build_caches_reaps_legacy_v1_and_old_cargo_trees(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            builds = base / "inference-build-v2"
            cargo = base / "cargo-v2"
            builds.mkdir()
            cargo.mkdir()
            (base / "inference-build-v1").mkdir()
            (base / "cargo-v1").mkdir()
            old_b, _ = self._make_hex_dir(builds, "1", 10, 1000)
            new_b, _ = self._make_hex_dir(builds, "2", 10, 2000)
            old_c, _ = self._make_hex_dir(cargo, "a", 10, 1000)
            new_c, _ = self._make_hex_dir(cargo, "b", 10, 2000)
            with patch.dict(os.environ, {
                "SKIPPY_INFERENCE_BUILD_CACHE_MAX_ENTRIES": "1",
                "SKIPPY_INFERENCE_CARGO_CACHE_MAX_ENTRIES": "1",
                "SKIPPY_INFERENCE_CACHE_MIN_FREE_BYTES": "0",
            }):
                BUILD["prune_build_caches"](builds, keep_build={new_b}, keep_cargo={new_c})
            self.assertFalse((base / "inference-build-v1").exists())
            self.assertFalse((base / "cargo-v1").exists())
            self.assertFalse((builds / old_b).exists())
            self.assertTrue((builds / new_b).exists())
            self.assertFalse((cargo / old_c).exists())
            self.assertTrue((cargo / new_c).exists())

    def test_admit_evicts_old_models_before_copy_and_keeps_active_shards(self):
        with TemporaryDirectory() as tmp, chdir(tmp):
            home = Path(tmp) / "home"
            local = home / ".cache/skippy/inference-models"
            local.mkdir(parents=True)
            stale_sha = "0" * 64
            stale = local / stale_sha
            stale.write_bytes(b"s" * 50)
            os.utime(stale, (1000, 1000))

            src_dir = Path(tmp) / "src"
            src_dir.mkdir()
            s1_bytes, s2_bytes = b"a" * 40, b"b" * 40
            s1_sha = hashlib.sha256(s1_bytes).hexdigest()
            s2_sha = hashlib.sha256(s2_bytes).hexdigest()
            (src_dir / "part1.gguf").write_bytes(s1_bytes)
            (src_dir / "part2.gguf").write_bytes(s2_bytes)

            model = {
                "repo": "org/model",
                "revision": "f" * 40,
                "files": [
                    {"path": "part1.gguf", "sha256": s1_sha, "size": len(s1_bytes)},
                    {"path": "part2.gguf", "sha256": s2_sha, "size": len(s2_bytes)},
                ],
            }
            with patch.dict(os.environ, {
                "HOME": str(home),
                "SKIPPY_INFERENCE_MODEL_CACHE_MAX_BYTES": "60",
                "SKIPPY_INFERENCE_CACHE_MIN_FREE_BYTES": "0",
            }), patch.object(inference_inputs, "download", side_effect=lambda row, _: src_dir / row["path"]):
                first = inference_inputs.admit("multi", model)

            self.assertTrue(first.is_file())
            self.assertFalse(stale.exists())
            self.assertTrue((local / s1_sha).is_file())
            self.assertTrue((local / s2_sha).is_file())


if __name__ == "__main__":
    unittest.main()
