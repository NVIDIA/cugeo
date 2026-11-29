# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Refusal checks of backends/velox/tools/prepare-velox.py over copied patch sets and trees."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "backends" / "velox" / "tools" / "prepare-velox.py"
SPEC = importlib.util.spec_from_file_location("prepare_velox", TOOL)
prepare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prepare)

EDIT = "--- a/a.txt\n+++ b/a.txt\n@@ -1 +1 @@\n-one\n+two\n"
FOLLOW = "--- a/a.txt\n+++ b/a.txt\n@@ -1 +1 @@\n-two\n+three\n"
STALE = "--- a/b.txt\n+++ b/b.txt\n@@ -1 +1 @@\n-absent\n+three\n"


class PrepareVeloxTests(unittest.TestCase):
    def directory(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        return Path(directory.name)

    def copy(self):
        target = self.directory() / "patches"
        shutil.copytree(prepare.PATCHES, target)
        return target

    def test_checked_in_manifest(self):
        manifest = prepare.load()
        self.assertEqual(len(manifest["velox"]["commit"]), 40)
        self.assertTrue(manifest["velox"]["patches"] and manifest["cudf"]["patches"])

    def test_invalid_base_and_patch_names_are_refused_with_exact_restores(self):
        patches = self.copy()
        path = patches / "manifest.json"
        original = path.read_bytes()
        manifest = json.loads(original)
        for field, value in (("commit", ""), ("base_inventory_sha256", "bad"),
                             ("base_patch_ids", []), ("base_patch_ids", ["a", "a"]),
                             ("patches", []),
                             ("patches", [{"file": "../escape.patch", "sha256": "0" * 64}])):
            with self.subTest(field=field, value=value):
                changed = json.loads(original)
                changed["cudf"][field] = value
                path.write_text(json.dumps(changed))
                self.assertRaises(prepare.ManifestError, prepare.load, patches)
                path.write_bytes(original)
                self.assertEqual(prepare.load(patches), manifest)

    def test_hash_mismatch_fails(self):
        patches = self.copy()
        name = prepare.load(patches)["cudf"]["patches"][0]["file"]
        with (patches / name).open("a") as handle:
            handle.write("\n")
        self.assertRaises(prepare.HashMismatch, prepare.load, patches)

    def test_refresh_updates_only_the_changed_patch_hash(self):
        patches = self.copy()
        before = prepare.load(patches)
        name = before["velox"]["patches"][0]["file"]
        with (patches / name).open("a") as handle:
            handle.write("\n")
        prepare.refresh(patches)
        after = prepare.load(patches)
        expected = json.loads(json.dumps(before))
        expected["velox"]["patches"][0]["sha256"] = prepare.sha256((patches / name).read_bytes())
        self.assertEqual(after, expected)

    def test_refresh_refuses_an_unlisted_patch_without_writing(self):
        patches = self.copy()
        before = (patches / "manifest.json").read_bytes()
        (patches / "velox-extra.patch").write_text(EDIT)
        self.assertRaises(prepare.UnlistedPatch, prepare.refresh, patches)
        self.assertEqual((patches / "manifest.json").read_bytes(), before)

    def test_unlisted_patch_fails(self):
        patches = self.copy()
        (patches / "velox-extra.patch").write_text("")
        self.assertRaises(prepare.UnlistedPatch, prepare.load, patches)

    def test_missing_patch_fails(self):
        patches = self.copy()
        (patches / prepare.load(patches)["velox"]["patches"][-1]["file"]).unlink()
        self.assertRaises(prepare.MissingPatch, prepare.load, patches)

    def test_duplicate_entry_fails(self):
        patches = self.copy()
        manifest = json.loads((patches / "manifest.json").read_text())
        manifest["cudf"]["patches"].append(manifest["cudf"]["patches"][0])
        (patches / "manifest.json").write_text(json.dumps(manifest))
        self.assertRaises(prepare.DuplicatePatch, prepare.load, patches)

    def test_failing_series_leaves_tree_unchanged(self):
        root = self.directory()
        tree, patches = root / "tree", root / "patches"
        tree.mkdir()
        patches.mkdir()
        (tree / "a.txt").write_text("one\n")
        (patches / "1.patch").write_text(EDIT)
        (patches / "2.patch").write_text(STALE)
        entries = [{"file": "1.patch", "sha256": ""}, {"file": "2.patch", "sha256": ""}]
        with self.assertRaises(prepare.SeriesDoesNotApply):
            prepare.apply_series(tree, entries, patches)
        self.assertEqual((tree / "a.txt").read_text(), "one\n")
        self.assertEqual(sorted(path.name for path in tree.iterdir()), ["a.txt"])
        (patches / "2.patch").write_text(FOLLOW)
        prepare.apply_series(tree, entries, patches)
        self.assertEqual((tree / "a.txt").read_text(), "three\n")

    def test_cudf_refuses_another_base_before_patching(self):
        tree = self.directory() / "cudf"
        tree.mkdir()
        (tree / "a.txt").write_text("one\n")
        with self.assertRaises(prepare.BaseMismatch):
            prepare.cudf(argparse.Namespace(source=tree), prepare.load())
        self.assertEqual(sorted(path.name for path in tree.parent.iterdir()), ["cudf"])
        self.assertEqual((tree / "a.txt").read_text(), "one\n")

    def test_exit_code_names_the_refusal(self):
        result = subprocess.run([sys.executable, str(TOOL), "cudf", "--source", str(self.directory())],
                                capture_output=True)
        self.assertEqual(result.returncode, prepare.BaseMismatch.exit_code)


class CheckTests(unittest.TestCase):
    """`check` compares a snapshot and a patched cuDF with the manifest; its exit code names the refusal."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.manifest = prepare.load()
        self.snapshot = self.root / "velox-source"
        (self.snapshot / "velox").mkdir(parents=True)
        (self.snapshot / "velox" / "a.txt").write_text("one\n")
        velox = self.manifest["velox"]
        self.identity = {"commit": velox["commit"],
                         "patches": [{"name": p["file"], "sha256": p["sha256"]} for p in velox["patches"]],
                         "inventory_sha256": prepare.inventory_sha256(self.snapshot)}
        self.write(self.root / "velox-source.identity.json", self.identity)
        cudf = self.manifest["cudf"]
        self.cudf = {**{key: cudf[key] for key in ("commit", "base_patch_ids", "base_inventory_sha256")},
                     "patches": [{"name": p["file"], "sha256": p["sha256"]} for p in cudf["patches"]]}
        self.cudf_path = self.root / "cudf.identity.json"
        self.write(self.cudf_path, self.cudf)

    @staticmethod
    def write(path, value):
        path.write_text(json.dumps(value))

    def run_check(self):
        return subprocess.run([sys.executable, str(TOOL), "check", "--velox-source", str(self.snapshot),
                               "--cudf-identity", str(self.cudf_path)], capture_output=True, text=True)

    def test_the_manifest_snapshot_and_cudf_pass(self):
        self.assertEqual(self.run_check().returncode, 0)

    def test_another_velox_commit_is_refused(self):
        self.write(self.root / "velox-source.identity.json", {**self.identity, "commit": "0" * 40})
        self.assertEqual(self.run_check().returncode, prepare.VeloxIdentityMismatch.exit_code)

    def test_an_edited_snapshot_with_its_genuine_identity_is_refused(self):
        (self.snapshot / "velox" / "a.txt").write_text("two\n")
        result = self.run_check()
        self.assertEqual(result.returncode, prepare.SnapshotModified.exit_code)
        self.assertIn(str(self.snapshot), result.stderr)

    def test_an_added_file_is_refused(self):
        (self.snapshot / "velox" / "b.txt").write_text("")
        self.assertEqual(self.run_check().returncode, prepare.SnapshotModified.exit_code)

    def test_a_snapshot_identity_without_an_inventory_is_refused(self):
        self.write(self.root / "velox-source.identity.json",
                   {key: value for key, value in self.identity.items() if key != "inventory_sha256"})
        self.assertEqual(self.run_check().returncode, prepare.SnapshotModified.exit_code)

    def test_a_cudf_identity_with_another_patch_hash_is_refused(self):
        self.cudf["patches"][0]["sha256"] = "0" * 64
        self.write(self.cudf_path, self.cudf)
        result = self.run_check()
        self.assertEqual(result.returncode, prepare.CudfIdentityMismatch.exit_code)
        self.assertIn(str(self.cudf_path), result.stderr)

    def test_a_cudf_identity_with_another_base_is_refused(self):
        self.write(self.cudf_path, {**self.cudf, "base_inventory_sha256": "0" * 64})
        self.assertEqual(self.run_check().returncode, prepare.CudfIdentityMismatch.exit_code)

    MALFORMED_PATCHES = ({"name": "a.patch"}, "a.patch", [["a.patch", "0" * 64]], [None])

    def test_a_velox_identity_with_malformed_patches_is_refused(self):
        for patches in self.MALFORMED_PATCHES:
            with self.subTest(patches=patches):
                self.write(self.root / "velox-source.identity.json", {**self.identity, "patches": patches})
                self.assertEqual(self.run_check().returncode, prepare.VeloxIdentityMismatch.exit_code)

    def test_a_cudf_identity_with_malformed_patches_is_refused(self):
        for patches in self.MALFORMED_PATCHES:
            with self.subTest(patches=patches):
                self.write(self.cudf_path, {**self.cudf, "patches": patches})
                self.assertEqual(self.run_check().returncode, prepare.CudfIdentityMismatch.exit_code)

    def test_a_missing_cudf_identity_is_refused(self):
        self.cudf_path.unlink()
        self.assertEqual(self.run_check().returncode, prepare.CudfIdentityMismatch.exit_code)


class BuildCudfTests(unittest.TestCase):
    """Merge-tier host builds exercise runtime selection and ELF publication with a small CURL consumer."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.repo = self.root / "repo"
        self.builder = self.repo / "backends/velox/tools/build-cudf.sh"
        for relative in ("backends/velox/tools/build-cudf.sh",
                         "backends/velox/tools/prepare-velox.py",
                         "backends/cudf/tools/set_libcudf_rpath.cmake",
                         "tools/compiler_cache.sh", "tools/native/source_inventory.py"):
            target = self.repo / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / relative, target)
        (self.repo / ".venv/bin").mkdir(parents=True)
        for name, path in (("python", sys.executable), ("cmake", shutil.which("cmake")),
                           ("ninja", shutil.which("ninja"))):
            self.assertIsNotNone(path, f"host qualification requires {name}")
            (self.repo / ".venv/bin" / name).symlink_to(path)
        self.cxx = shutil.which("g++")
        self.assertIsNotNone(self.cxx, "host qualification requires g++")
        self.sources = self.root / "sources"
        cpp = self.sources / "cudf/cpp"
        cpp.mkdir(parents=True)
        (self.sources / "cudf/a.txt").write_text("one\n")
        (cpp / "CMakeLists.txt").write_text('''cmake_minimum_required(VERSION 3.28)
project(CUDF LANGUAGES CXX)
set(CCCL_SOURCE_DIR "${CPM_CCCL_SOURCE}" CACHE STATIC "")
find_package(CURL 8.23 REQUIRED)
add_library(cudf SHARED consumer.cpp)
target_link_libraries(cudf PRIVATE CURL::libcurl)
set_target_properties(cudf PROPERTIES INSTALL_RPATH "${CMAKE_INSTALL_PREFIX}/padding/for/runtime/library/path")
install(TARGETS cudf LIBRARY DESTINATION lib)
''')
        (cpp / "consumer.cpp").write_text('''#include <curl/curl.h>
extern "C" const char* cudf_request() { curl_easy_init(); return curl_version(); }
''')
        self.cmake = cpp / "CMakeLists.txt"
        self.patches = self.repo / "backends/velox/patches"
        self.patches.mkdir()
        (self.patches / "input.patch").write_text(EDIT)
        (self.patches / "manifest.json").write_text(json.dumps({
            "velox": {"patches": []},
            "cudf": {"commit": "0" * 40, "base_patch_ids": ["input"],
                     "base_inventory_sha256": "0" * 64,
                     "patches": [{"file": "input.patch", "sha256": prepare.sha256(EDIT.encode())}]}}))
        cccl = self.sources / "cccl/libcudacxx/include/cuda/std/__cccl/version.h"
        cccl.parent.mkdir(parents=True)
        cccl.write_text("#define CCCL_VERSION 3006000\n")
        (self.sources / "deps").mkdir()
        (self.sources / "deps/CPM_0.42.0.cmake").touch()
        self.runtime = self.root / "runtime"
        (self.runtime / "bin").mkdir(parents=True)
        (self.runtime / "bin/nvcc").touch()
        installed = self.runtime / "include/rapids/cuda/std/__cccl/version.h"
        installed.parent.mkdir(parents=True)
        shutil.copy(cccl, installed)
        headers = self.runtime / "include/curl"
        headers.mkdir()
        (headers / "curl.h").write_text('''#include "curlver.h"
extern "C" void* curl_easy_init();
extern "C" const char* curl_version();
''')
        (headers / "curlver.h").write_text('#define LIBCURL_VERSION "8.23.0"\n')
        (self.runtime / "lib").mkdir()
        self.curl = self.runtime / "lib/libcurl.so"
        self.curl_source = self.root / "curl.cpp"
        self.curl_source.write_text('''extern "C" void* curl_easy_init() { return nullptr; }
extern "C" const char* curl_version() { return "8.23.0"; }
''')
        subprocess.run([self.cxx, "-shared", "-fPIC", "-Wl,-soname,libcurl.so.4",
                        str(self.curl_source), "-o", str(self.curl)], check=True, capture_output=True)
        (self.runtime / "lib/libcurl.so.4").symlink_to("libcurl.so")
        self.prefix = self.root / "output"

    def build(self):
        manifest = json.loads((self.patches / "manifest.json").read_text())
        manifest["cudf"]["base_inventory_sha256"] = prepare.inventory_sha256(self.sources / "cudf")
        (self.patches / "manifest.json").write_text(json.dumps(manifest))
        return subprocess.run(["bash", str(self.builder), "--sources", str(self.sources),
                               "--runtime", str(self.runtime), "--prefix", str(self.prefix),
                               "--arch", "89", "--cxx", self.cxx, "--jobs", "1"],
                              capture_output=True, text=True,
                              env=os.environ | {"CUGEO_COMPILER_CACHE": "none"})

    def test_runtime_curl_consumer_is_published_with_its_dependency(self):
        result = self.build()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((self.prefix / "rapids/cudf.identity.json").is_file())
        record = json.loads(result.stdout.splitlines()[-1])
        self.assertEqual(Path(record["curl"]), self.curl)
        self.assertEqual(set(record["curl_imports"]), {"curl_easy_init", "curl_version"})
        self.assertIn("libcurl.so.4", record["needed"])
        consumer = self.root / "main.cpp"
        consumer.write_text('extern "C" const char* cudf_request();\nint main() { return !cudf_request(); }\n')
        subprocess.run([self.cxx, str(consumer), str(self.prefix / "rapids/cudf-install/lib/libcudf.so"),
                        "-Wl,--no-allow-shlib-undefined", "-o", str(self.root / "consumer")],
                       check=True, capture_output=True)

    def test_missing_runtime_curl_does_not_fall_back_to_the_host(self):
        self.curl.unlink()
        self.assertNotEqual(self.build().returncode, 0)
        self.assertFalse((self.prefix / "rapids").exists())

    def test_missing_runtime_headers_do_not_fall_back_to_the_host(self):
        (self.runtime / "include/curl/curl.h").unlink()
        self.assertNotEqual(self.build().returncode, 0)
        self.assertFalse((self.prefix / "rapids").exists())

    def test_curl_resolving_outside_the_runtime_is_refused(self):
        outside = self.root / "outside.so"
        self.curl.rename(outside)
        self.curl.symlink_to(outside)
        self.assertNotEqual(self.build().returncode, 0)
        self.assertFalse((self.prefix / "rapids").exists())

    def test_curl_headers_resolving_outside_the_runtime_are_refused(self):
        header = self.runtime / "include/curl/curlver.h"
        outside = self.root / "curlver.h"
        header.rename(outside)
        header.symlink_to(outside)
        self.assertNotEqual(self.build().returncode, 0)
        self.assertFalse((self.prefix / "rapids").exists())

    def test_cmake_resolving_another_curl_target_is_refused_before_build(self):
        outside = self.root / "outside.so"
        shutil.copy(self.curl, outside)
        with self.cmake.open("a") as handle:
            handle.write(f'set_target_properties(CURL::libcurl PROPERTIES IMPORTED_LOCATION_RELEASE "{outside}")\n')
        self.assertNotEqual(self.build().returncode, 0)
        self.assertFalse((self.prefix / "install").exists())
        self.assertFalse((self.prefix / "rapids").exists())

    def test_missing_required_curl_dependency_is_not_published(self):
        self.cmake.write_text(self.cmake.read_text().replace(
            "target_link_libraries(cudf PRIVATE CURL::libcurl)",
            'target_include_directories(cudf PRIVATE "${CURL_INCLUDE_DIR}")'))
        result = self.build()
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue((self.prefix / "install/cudf/lib/libcudf.so").is_file(), result.stderr)
        self.assertFalse((self.prefix / "rapids").exists())

    def test_missing_curl_definition_is_not_published(self):
        self.curl_source.write_text('extern "C" void* curl_easy_init() { return nullptr; }\n')
        subprocess.run([self.cxx, "-shared", "-fPIC", "-Wl,-soname,libcurl.so.4",
                        str(self.curl_source), "-o", str(self.curl)], check=True, capture_output=True)
        result = self.build()
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue((self.prefix / "install/cudf/lib/libcudf.so").is_file(), result.stderr)
        self.assertFalse((self.prefix / "rapids").exists())

    def test_a_consumer_without_curl_imports_is_not_qualified(self):
        (self.sources / "cudf/cpp/consumer.cpp").write_text('extern "C" int cudf_request() { return 0; }\n')
        result = self.build()
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue((self.prefix / "install/cudf/lib/libcudf.so").is_file(), result.stderr)
        self.assertFalse((self.prefix / "rapids").exists())


if __name__ == "__main__":
    unittest.main()
