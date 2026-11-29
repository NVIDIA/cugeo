# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reuse and refusal of backends/velox/tools/build-cache.py's caches, driven through its command line."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "backends" / "velox" / "tools" / "build-cache.py"

# The lines of an ExternalProject download script that name its archive, pinned hash and URL.
SCRIPT = """function(check_file_hash has_hash hash_is_good)
  file("SHA256" "{archive}" actual_value)
endfunction()
  SHA256='{sha256}'"
  foreach(url IN ITEMS [====[{url}]====])
"""


def run(*args):
    return subprocess.run([sys.executable, str(TOOL), *map(str, args)], capture_output=True, text=True)


class DepsStampTests(unittest.TestCase):
    """A stamped ubuntu-deps.sh prefix is reused only at its resolved location with matching contents."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "debs").mkdir()
        (self.root / "debs" / "libfoo.deb").write_bytes(b"deb")
        (self.root / "deps" / "usr" / "lib").mkdir(parents=True)
        (self.root / "deps" / "usr" / "lib" / "libfoo.so.1").write_text("one")
        (self.root / "deps" / "usr" / "lib" / "libfoo.so").symlink_to("libfoo.so.1")

    def test_an_unstamped_prefix_is_not_reused(self):
        self.assertEqual(run("deps", "check", "--root", self.root).returncode, 1)

    def test_a_stamped_prefix_is_reused(self):
        self.assertEqual(run("deps", "stamp", "--root", self.root).returncode, 0)
        stamp = json.loads((self.root / "deps.stamp.json").read_text())
        self.assertEqual(stamp["deps_prefix"], str((self.root / "deps" / "usr").resolve()))
        self.assertEqual(run("deps", "check", "--root", self.root).returncode, 0)

    def test_an_alias_to_the_same_prefix_is_reused(self):
        self.assertEqual(run("deps", "stamp", "--root", self.root).returncode, 0)
        alias = self.root / "alias"
        alias.symlink_to(self.root, target_is_directory=True)
        self.assertEqual(run("deps", "check", "--root", alias).returncode, 0)

    def test_a_linked_deps_directory_is_neither_stamped_nor_reused(self):
        self.assertEqual(run("deps", "stamp", "--root", self.root).returncode, 0)
        linked = self.root / "linked"
        (linked / "debs").mkdir(parents=True)
        shutil.copy2(self.root / "debs/libfoo.deb", linked / "debs")
        shutil.copy2(self.root / "deps.stamp.json", linked / "deps.stamp.json")
        (linked / "deps").symlink_to(self.root / "deps", target_is_directory=True)
        retained_stamp = (linked / "deps.stamp.json").read_bytes()
        retained_file = (self.root / "deps/usr/lib/libfoo.so.1").read_bytes()
        for command in ("check", "stamp"):
            self.assertEqual(run("deps", command, "--root", linked).returncode, 1)
            self.assertEqual((linked / "deps.stamp.json").read_bytes(), retained_stamp)
            self.assertEqual((self.root / "deps/usr/lib/libfoo.so.1").read_bytes(), retained_file)

    def test_a_linked_usr_directory_is_neither_stamped_nor_reused(self):
        self.assertEqual(run("deps", "stamp", "--root", self.root).returncode, 0)
        target = self.root / "actual-usr"
        (self.root / "deps/usr").rename(target)
        (self.root / "deps/usr").symlink_to(target, target_is_directory=True)
        stamp_path = self.root / "deps.stamp.json"
        stamp = json.loads(stamp_path.read_text())
        stamp["deps_sha256"] = hashlib.sha256(f"L usr {target}\n".encode()).hexdigest()
        stamp["deps_entries"] = 1
        stamp["deps_prefix"] = str(target.resolve())
        stamp_path.write_text(json.dumps(stamp))
        retained_stamp = stamp_path.read_bytes()
        retained_file = (target / "lib/libfoo.so.1").read_bytes()
        for command in ("check", "stamp"):
            self.assertEqual(run("deps", command, "--root", self.root).returncode, 1)
            self.assertEqual(stamp_path.read_bytes(), retained_stamp)
            self.assertEqual((target / "lib/libfoo.so.1").read_bytes(), retained_file)

    def test_a_moved_prefix_is_refused_without_changing_its_bytes(self):
        self.assertEqual(run("deps", "stamp", "--root", self.root).returncode, 0)
        moved = self.root / "moved"
        moved.mkdir()
        for name in ("debs", "deps", "deps.stamp.json"):
            (self.root / name).rename(moved / name)
        stamp_bytes = (moved / "deps.stamp.json").read_bytes()
        deb_bytes = (moved / "debs/libfoo.deb").read_bytes()
        extracted_bytes = (moved / "deps/usr/lib/libfoo.so.1").read_bytes()
        self.assertEqual(run("deps", "check", "--root", moved).returncode, 1)
        self.assertEqual((moved / "deps.stamp.json").read_bytes(), stamp_bytes)
        self.assertEqual((moved / "debs/libfoo.deb").read_bytes(), deb_bytes)
        self.assertEqual((moved / "deps/usr/lib/libfoo.so.1").read_bytes(), extracted_bytes)

    def test_a_missing_location_identity_is_refused_read_only(self):
        self.assertEqual(run("deps", "stamp", "--root", self.root).returncode, 0)
        path = self.root / "deps.stamp.json"
        stamp = json.loads(path.read_text())
        del stamp["deps_prefix"]
        path.write_text(json.dumps(stamp))
        retained = path.read_bytes()
        self.assertEqual(run("deps", "check", "--root", self.root).returncode, 1)
        self.assertEqual(path.read_bytes(), retained)

    def test_a_mismatching_or_unrecognized_location_identity_is_refused_read_only(self):
        self.assertEqual(run("deps", "stamp", "--root", self.root).returncode, 0)
        path = self.root / "deps.stamp.json"
        stamp = json.loads(path.read_text())
        for identity in (str(self.root / "elsewhere"), {"prefix": stamp["deps_prefix"]}):
            path.write_text(json.dumps({**stamp, "deps_prefix": identity}))
            retained = path.read_bytes()
            self.assertEqual(run("deps", "check", "--root", self.root).returncode, 1)
            self.assertEqual(path.read_bytes(), retained)

    def test_an_edited_file_is_not_reused(self):
        run("deps", "stamp", "--root", self.root)
        (self.root / "deps" / "usr" / "lib" / "libfoo.so.1").write_text("two")
        self.assertEqual(run("deps", "check", "--root", self.root).returncode, 1)

    def test_a_retargeted_link_is_not_reused(self):
        run("deps", "stamp", "--root", self.root)
        (self.root / "deps" / "usr" / "lib" / "libfoo.so").unlink()
        (self.root / "deps" / "usr" / "lib" / "libfoo.so").symlink_to("/usr/lib/libfoo.so.1")
        self.assertEqual(run("deps", "check", "--root", self.root).returncode, 1)

    def test_another_deb_is_not_reused(self):
        run("deps", "stamp", "--root", self.root)
        (self.root / "debs" / "libbar.deb").write_bytes(b"deb")
        self.assertEqual(run("deps", "check", "--root", self.root).returncode, 1)

    def test_a_stamp_of_another_package_list_is_not_reused(self):
        run("deps", "stamp", "--root", self.root)
        stamp = json.loads((self.root / "deps.stamp.json").read_text())
        (self.root / "deps.stamp.json").write_text(json.dumps({**stamp, "ubuntu_deps_sha256": "0" * 64}))
        self.assertEqual(run("deps", "check", "--root", self.root).returncode, 1)

    def test_a_deleted_prefix_is_not_reused(self):
        run("deps", "stamp", "--root", self.root)
        shutil.rmtree(self.root / "deps")
        self.assertEqual(run("deps", "check", "--root", self.root).returncode, 1)

    def test_a_stamp_of_an_empty_prefix_does_not_admit_a_missing_one(self):
        # The stamp an empty extraction would record: the packages, and no extracted entry.
        shutil.rmtree(self.root / "deps")
        script = ROOT / "backends" / "velox" / "tools" / "ubuntu-deps.sh"
        (self.root / "deps.stamp.json").write_text(json.dumps({
            "ubuntu_deps_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
            "debs": {"libfoo.deb": hashlib.sha256(b"deb").hexdigest()},
            "deps_sha256": hashlib.sha256().hexdigest(), "deps_entries": 0}))
        self.assertEqual(run("deps", "check", "--root", self.root).returncode, 1)

    def test_a_prefix_without_packages_is_not_stamped(self):
        shutil.rmtree(self.root / "debs")
        (self.root / "debs").mkdir()
        self.assertEqual(run("deps", "stamp", "--root", self.root).returncode, 1)
        self.assertFalse((self.root / "deps.stamp.json").exists())

    def test_an_empty_prefix_is_not_stamped(self):
        shutil.rmtree(self.root / "deps")
        (self.root / "deps" / "usr").mkdir(parents=True)
        self.assertEqual(run("deps", "stamp", "--root", self.root).returncode, 1)
        self.assertFalse((self.root / "deps.stamp.json").exists())


class DownloadCacheTests(unittest.TestCase):
    """Archives a build downloaded come back as URL overrides only for the snapshot that pinned them."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.cache = self.root / "cache"
        self.snapshot = self.snapshot_with("a" * 64)
        self.build = self.root / "adapter-build"
        self.folly = self.download("_deps/folly-subbuild/folly-populate-prefix/src", "folly-populate",
                                   "folly-v1.tar.gz", b"folly")
        self.boost = self.download(
            "velox/arrow/arrow_ep/src/arrow_ep-build/boost_ep-prefix/src", "boost_ep", "boost.tar.gz", b"boost")
        self.rapidjson_relative = "velox/arrow/arrow_ep/src/arrow_ep-build/rapidjson_ep-prefix/src"
        self.rapidjson_bytes = b"rapidjson archive fixture\x00with independent bytes"
        self.rapidjson = self.download(self.rapidjson_relative, "rapidjson_ep", "rapidjson.tar.gz",
                                       self.rapidjson_bytes)
        self.rapidjson_archive = self.build / self.rapidjson_relative / "rapidjson.tar.gz"

    def snapshot_with(self, inventory):
        snapshot = self.root / f"velox-source-{inventory[:4]}"
        snapshot.mkdir()
        snapshot.with_name(snapshot.name + ".identity.json").write_text(
            json.dumps({"inventory_sha256": inventory}))
        return snapshot

    def download(self, relative, name, file, content, pinned=None):
        prefix = self.build / relative
        prefix.mkdir(parents=True, exist_ok=True)
        (prefix / file).write_bytes(content)
        stamp = prefix / f"{name}-stamp"
        stamp.mkdir(exist_ok=True)
        sha256 = pinned or hashlib.sha256(content).hexdigest()
        (stamp / f"download-{name}.cmake").write_text(
            SCRIPT.format(archive=prefix / file, sha256=sha256, url=f"https://example.invalid/{file}"))
        return sha256

    def overrides(self, snapshot=None):
        result = run("downloads", "env", "--cache", self.cache, "--velox-source", snapshot or self.snapshot)
        self.assertEqual(result.returncode, 0, result.stderr)
        return dict(line.split("=", 1) for line in result.stdout.splitlines())

    def harvest(self):
        return run("downloads", "harvest", "--cache", self.cache, "--velox-source", self.snapshot,
                   "--build", self.build)

    def test_harvested_archives_come_back_with_their_pinned_hashes(self):
        self.assertEqual(self.harvest().returncode, 0)
        self.rapidjson_archive.unlink()
        overrides = self.overrides()
        self.assertEqual(set(overrides), {"VELOX_FOLLY_URL", "VELOX_FOLLY_SHA256",
                                          "ARROW_BOOST_URL", "ARROW_RAPIDJSON_URL"})
        self.assertEqual(overrides["VELOX_FOLLY_SHA256"], self.folly)
        for variable, content in (("VELOX_FOLLY_URL", b"folly"), ("ARROW_BOOST_URL", b"boost"),
                                  ("ARROW_RAPIDJSON_URL", self.rapidjson_bytes)):
            self.assertTrue(overrides[variable].startswith("file://"))
            self.assertEqual(Path(overrides[variable][len("file://"):]).read_bytes(), content)
        entry = self.cache / ("a" * 64)
        archive = Path(overrides["ARROW_RAPIDJSON_URL"][len("file://"):])
        self.assertTrue(archive.is_relative_to(entry))
        index = json.loads((entry / "index.json").read_text())
        self.assertEqual(index["velox_inventory_sha256"], "a" * 64)
        rapidjson = next(item for item in index["downloads"] if item["variable"] == "ARROW_RAPIDJSON")
        self.assertEqual(rapidjson, {"name": "rapidjson_ep", "variable": "ARROW_RAPIDJSON",
                                     "url": "https://example.invalid/rapidjson.tar.gz", "sha256": self.rapidjson,
                                     "file": archive.relative_to(entry).as_posix(), "velox": False})

    def test_an_empty_cache_overrides_nothing_and_prints_nothing(self):
        result = run("downloads", "env", "--cache", self.cache, "--velox-source", self.snapshot)
        self.assertEqual((result.returncode, result.stdout, result.stderr), (0, "", ""))

    def test_another_snapshot_does_not_reuse_the_archives(self):
        self.harvest()
        self.assertEqual(self.overrides(self.snapshot_with("b" * 64)), {})

    def test_a_changed_cached_archive_stops_the_build(self):
        self.harvest()
        archive = Path(self.overrides()["ARROW_RAPIDJSON_URL"][len("file://"):])
        archive.unlink()
        result = run("downloads", "env", "--cache", self.cache, "--velox-source", self.snapshot)
        self.assertEqual(result.returncode, 1)
        self.assertIn(str(archive), result.stderr)
        archive.write_bytes(self.rapidjson_bytes)
        self.assertEqual(self.overrides()["ARROW_RAPIDJSON_URL"], f"file://{archive}")
        archive.write_bytes(b"other")
        result = run("downloads", "env", "--cache", self.cache, "--velox-source", self.snapshot)
        self.assertEqual(result.returncode, 1)
        self.assertIn(str(archive), result.stderr)
        archive.write_bytes(self.rapidjson_bytes)
        folly = Path(self.overrides()["VELOX_FOLLY_URL"][len("file://"):])
        folly.write_bytes(b"other")
        result = run("downloads", "env", "--cache", self.cache, "--velox-source", self.snapshot)
        self.assertEqual(result.returncode, 1)
        self.assertIn(str(folly), result.stderr)

    def test_an_archive_that_is_not_the_pinned_one_is_not_harvested(self):
        self.download(self.rapidjson_relative, "rapidjson_ep", "rapidjson.tar.gz", self.rapidjson_bytes,
                      pinned="0" * 64)
        result = self.harvest()
        self.assertEqual(result.returncode, 1)
        self.assertIn(str(self.rapidjson_archive), result.stderr)
        self.assertEqual(self.overrides(), {})
        self.download(self.rapidjson_relative, "rapidjson_ep", "rapidjson.tar.gz", self.rapidjson_bytes)
        self.download("_deps/xsimd-subbuild/xsimd-populate-prefix/src", "xsimd-populate", "xsimd.tar.gz",
                      b"xsimd", pinned="0" * 64)
        self.assertEqual(self.harvest().returncode, 1)
        self.assertEqual(self.overrides(), {})

    def test_a_download_without_an_override_variable_is_left_out(self):
        self.download("_deps/other-subbuild/other-populate-prefix/src", "other-populate", "other.tar.gz", b"x")
        result = self.harvest()
        self.assertEqual(result.returncode, 0)
        self.assertIn("other-populate", result.stdout)
        self.assertEqual(set(self.overrides()), {"VELOX_FOLLY_URL", "VELOX_FOLLY_SHA256",
                                                 "ARROW_BOOST_URL", "ARROW_RAPIDJSON_URL"})

    def test_a_snapshot_without_an_inventory_is_refused(self):
        self.snapshot.with_name(self.snapshot.name + ".identity.json").write_text("{}")
        self.assertEqual(run("downloads", "env", "--cache", self.cache, "--velox-source", self.snapshot)
                         .returncode, 1)


if __name__ == "__main__":
    unittest.main()
