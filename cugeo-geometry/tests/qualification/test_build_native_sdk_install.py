# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""tools/build_native.sh's sdk step dates what it installs by content, so an incremental cugeo-geometry-cudf build
recompiles an object that includes a changed header and none that includes only unchanged ones. A stand-in
cmake installs a source tree with the timestamps of its files, as cmake --install does."""
from pathlib import Path
import os
import platform
import shutil
import subprocess
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[2]

CMAKE = """#!/usr/bin/env bash
if [ "$1" = --version ]; then echo 'cmake version 4.4.4'; exit 0; fi
if [ "$1" = -S ]; then
  [ -z "${FAKE_CMAKE_ARGS:-}" ] || printf '%s\\n' "$@" >"$FAKE_CMAKE_ARGS"
  args=("$@")
  for ((i = 0; i < ${#args[@]}; i++)); do
    case "${args[i]}" in
      -B) build=${args[i+1]} ;;
      -DCMAKE_CUDA_HOST_COMPILER=*) host=${args[i]#*=} ;;
      -DCUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ=*) proj=${args[i]#*=} ;;
    esac
  done
  mkdir -p "$build/CMakeFiles/4.4.4"
  echo "CMAKE_CUDA_HOST_COMPILER:FILEPATH=$host" >"$build/CMakeCache.txt"
  [ -z "${proj:-}" ] || echo "CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ:BOOL=$proj" >>"$build/CMakeCache.txt"
  printf 'set(CMAKE_CUDA_HOST_COMPILER "%s")\nset(CMAKE_CUDA_HOST_LINK_LAUNCHER "%s")\n' \
    "$host" "$host" >"$build/CMakeFiles/4.4.4/CMakeCUDACompiler.cmake"
fi
case " $* " in
  *" --install "*)
    while [ $# -gt 0 ] && [ "$1" != --prefix ]; do shift; done
    mkdir -p "$2"
    cp -rp "$FAKE_SDK_SOURCE"/. "$2"/
    sleep "${FAKE_INSTALL_SECONDS:-0}"
    [ -z "${FAKE_INSTALL_FAILS:-}" ] || exit 1 ;;
esac
"""

LONG_AGO = 1_577_836_800


class SdkInstallTest(unittest.TestCase):
    def setUp(self) -> None:
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)
        self.repo = self.work / "repo"
        (self.repo / "tools").mkdir(parents=True)
        shutil.copy(ROOT / "tools/build_native.sh", self.repo / "tools")
        shutil.copy(ROOT / "tools/compiler_cache.sh", self.repo / "tools")
        self.prefix = self.work / "prefix"
        (self.prefix / "env/bin").mkdir(parents=True)
        for name, text in (("cmake", CMAKE), ("compute-sanitizer", "#!/bin/sh\n")):
            tool = self.prefix / "env/bin" / name
            tool.write_text(text)
            tool.chmod(0o755)
        (self.prefix / "env/bin" / f"{platform.machine()}-conda-linux-gnu-g++").write_text("compiler")
        self.source = self.work / "source"
        (self.source / "include/cugeo/geometry/cuda").mkdir(parents=True)
        self.installed = self.prefix / "cugeo-geometry-cuda-sdk"
        self.env = {**os.environ, "FAKE_SDK_SOURCE": str(self.source)}
        self.started = time.time_ns()

    def write(self, name: str, text: str, mtime: int = LONG_AGO) -> Path:
        path = self.source / "include/cugeo/geometry/cuda" / name
        path.write_text(text)
        os.utime(path, (mtime, mtime))
        return path

    def sdk_command(self) -> list[str]:
        return ["bash", str(self.repo / "tools/build_native.sh"), "--prefix", str(self.prefix), "--arch", "89",
                "--compiler-cache", "none", "sdk"]

    def sdk_step(self, **env: str) -> subprocess.CompletedProcess:
        return subprocess.run(self.sdk_command(), capture_output=True, text=True, env=self.env | env)

    def install(self, **env: str) -> None:
        result = self.sdk_step(**env)
        self.assertEqual(result.returncode, 0, result.stderr)

    def mtime(self, name: str) -> int:
        return (self.installed / "include/cugeo/geometry/cuda" / name).stat().st_mtime_ns

    def projection_install(self, prefix: Path) -> Path:
        """An installed cugeo-proj package in `prefix`; its library is an ELF file ldd reads."""
        package = prefix / "lib/cmake/cugeo_proj"
        package.mkdir(parents=True)
        (package / "cugeo_proj-config.cmake").write_text("")
        shutil.copy("/bin/sh", prefix / "lib/libcugeo_proj.so")
        return package

    def test_cudf_configure_selects_the_default_on_explicit_off_and_another_prefix(self) -> None:
        evidence = self.prefix / "evidence"
        evidence.mkdir()
        (evidence / "phase0-candidate-manifest.json").write_text("{}")
        default = self.projection_install(self.prefix / "cugeo-proj")
        other = self.projection_install(self.work / "projection")
        arguments = self.work / "configure-args"
        cases = (("default", [], "ON", default, ""),
                 ("without", ["--without-cugeo-proj"], "OFF", None, "changes from ON to OFF"),
                 ("prefix", ["--cugeo-proj-prefix", str(other.parents[2])], "ON", other, "changes from OFF to ON"),
                 ("default again", [], "ON", default, ""))
        for name, options, mode, package, change in cases:
            with self.subTest(name):
                command = [*self.sdk_command()[:-1], *options, "cudf"]
                done = subprocess.run(command, capture_output=True, text=True,
                                      env=self.env | {"FAKE_CMAKE_ARGS": str(arguments)})
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
                args = arguments.read_text().splitlines()
                self.assertIn(f"-DCUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ={mode}", args)
                self.assertEqual([arg for arg in args if arg.startswith("-Dcugeo_proj_DIR=")],
                                 [f"-Dcugeo_proj_DIR={package}"] if package else [])
                if change:
                    self.assertIn(change, done.stderr)
                else:
                    self.assertNotIn("changes from", done.stderr)

    def test_cudf_refuses_an_uninstalled_projection_prefix_before_configuring(self) -> None:
        (self.prefix / "evidence").mkdir()
        (self.prefix / "evidence/phase0-candidate-manifest.json").write_text("{}")
        arguments = self.work / "configure-args"
        prefix = self.work / "missing"
        for options, directory_exists in (([], False), (["--cugeo-proj-prefix", str(prefix)], False),
                                          (["--cugeo-proj-prefix", str(prefix)], True)):
            with self.subTest(options=options, directory_exists=directory_exists):
                if directory_exists:
                    (prefix / "lib/cmake/cugeo_proj").mkdir(parents=True)
                command = [*self.sdk_command()[:-1], *options, "cudf"]
                done = subprocess.run(command, capture_output=True, text=True,
                                      env=self.env | {"FAKE_CMAKE_ARGS": str(arguments)})
                self.assertNotEqual(done.returncode, 0, done.stdout + done.stderr)
                self.assertFalse(arguments.exists())

    def test_proj_step_and_projection_options_exclude_each_other(self) -> None:
        for options, status in ((["--cugeo-proj-prefix", str(self.work), "--without-cugeo-proj", "cudf"], 2),
                                (["--cugeo-proj-prefix", str(self.work), "proj"], 1),
                                (["--without-cugeo-proj", "proj"], 1)):
            with self.subTest(options=options):
                done = subprocess.run([*self.sdk_command()[:-1], *options], capture_output=True, text=True,
                                      env=self.env)
                self.assertEqual(done.returncode, status, done.stdout + done.stderr)

    def test_a_fresh_install_is_dated_at_the_install_not_at_the_source(self) -> None:
        self.write("api.h", "a")
        self.install()
        self.assertGreaterEqual(self.mtime("api.h"), self.started)

    def test_a_changed_header_is_newer_than_an_object_built_since_the_previous_install(self) -> None:
        self.write("api.h", "old")
        self.install()
        built = self.work / "object.o"
        built.write_text("")
        self.write("api.h", "new")
        self.install()
        self.assertGreater(self.mtime("api.h"), built.stat().st_mtime_ns)

    def test_an_unchanged_header_keeps_its_timestamp_whatever_its_source_timestamp(self) -> None:
        self.write("api.h", "same")
        self.install()
        before = self.mtime("api.h")
        self.write("api.h", "same", mtime=int(time.time()) + 3600)
        self.install()
        self.assertEqual(self.mtime("api.h"), before)

    def test_only_the_changed_header_is_dated_again(self) -> None:
        self.write("api.h", "same")
        self.write("wkb.h", "old")
        self.install()
        kept = self.mtime("api.h")
        self.write("wkb.h", "new")
        self.install()
        self.assertEqual(self.mtime("api.h"), kept)
        self.assertGreater(self.mtime("wkb.h"), kept)

    def test_a_header_removed_from_the_source_is_not_installed_again(self) -> None:
        self.write("api.h", "a")
        gone = self.write("gone.h", "b")
        self.install()
        gone.unlink()
        self.install()
        self.assertFalse((self.installed / "include/cugeo/geometry/cuda/gone.h").exists())

    def test_a_failed_first_install_is_not_the_reference_of_the_retry(self) -> None:
        self.write("api.h", "a")
        self.assertEqual(self.sdk_step(FAKE_INSTALL_FAILS="1").returncode, 1)
        self.assertFalse(self.installed.exists())
        self.install()
        self.assertGreaterEqual(self.mtime("api.h"), self.started)

    def test_a_failed_update_leaves_the_installed_prefix_as_it_was(self) -> None:
        self.write("api.h", "old")
        self.install()
        before = (self.installed / "include/cugeo/geometry/cuda/api.h").read_bytes(), self.mtime("api.h")
        self.write("api.h", "new")
        self.assertEqual(self.sdk_step(FAKE_INSTALL_FAILS="1").returncode, 1)
        self.assertEqual(((self.installed / "include/cugeo/geometry/cuda/api.h").read_bytes(), self.mtime("api.h")), before)
        self.install()
        self.assertEqual((self.installed / "include/cugeo/geometry/cuda/api.h").read_bytes(), b"new")
        self.assertGreater(self.mtime("api.h"), before[1])

    def test_installs_overlapping_on_one_prefix_keep_an_unchanged_header_timestamp(self) -> None:
        self.write("api.h", "same")
        self.install()
        before = self.mtime("api.h")
        self.env["FAKE_INSTALL_SECONDS"] = "1"
        runs = [subprocess.Popen(self.sdk_command(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                 env=self.env) for _ in range(2)]
        for run in runs:
            _, stderr = run.communicate()
            self.assertEqual(run.returncode, 0, stderr)
        self.assertEqual(self.mtime("api.h"), before)

    def test_a_retargeted_header_link_is_dated_by_the_bytes_it_resolves_to(self) -> None:
        self.write("one.h", "one")
        self.write("two.h", "two")
        link = self.source / "include/cugeo/geometry/cuda/api.h"
        link.symlink_to("one.h")
        self.install()
        built = self.work / "object.o"
        built.write_text("")
        link.unlink()
        link.symlink_to("two.h")
        self.install()
        self.assertGreater((self.installed / "include/cugeo/geometry/cuda/api.h").stat().st_mtime_ns, built.stat().st_mtime_ns)

    def test_an_unchanged_header_link_keeps_the_timestamp_of_what_it_resolves_to(self) -> None:
        self.write("one.h", "one")
        (self.source / "include/cugeo/geometry/cuda/api.h").symlink_to("one.h")
        self.install()
        before = self.mtime("api.h")
        self.install()
        self.assertEqual(self.mtime("api.h"), before)

    def test_a_header_link_leaving_the_prefix_is_refused(self) -> None:
        outside = self.work / "outside.h"
        outside.write_text("x")
        (self.source / "include/cugeo/geometry/cuda/api.h").symlink_to(outside)
        result = self.sdk_step()
        self.assertEqual(result.returncode, 1)
        self.assertIn("does not resolve to a file inside", result.stderr)
        self.assertFalse(self.installed.exists())


    def test_an_unchanged_link_leaving_the_prefix_is_refused(self) -> None:
        outside = self.work / "outside.h"
        outside.write_text("x")
        link = self.source / "include/cugeo/geometry/cuda/api.h"
        link.symlink_to(outside)
        (self.installed / "include/cugeo/geometry/cuda").mkdir(parents=True)
        (self.installed / "include/cugeo/geometry/cuda/api.h").symlink_to(outside)
        result = self.sdk_step()
        self.assertEqual(result.returncode, 1)
        self.assertIn("does not resolve to a file inside", result.stderr)
        self.assertTrue((self.installed / "include/cugeo/geometry/cuda/api.h").is_symlink())

    def test_a_failed_scan_of_the_installed_files_publishes_nothing(self) -> None:
        shim = self.work / "shim"
        shim.mkdir()
        (shim / "find").write_text('#!/bin/bash\ncase " $* " in *" -type $FAKE_FIND_FAILS "*) exit 42 ;; esac\n'
                                   'exec /usr/bin/find "$@"\n')
        (shim / "find").chmod(0o755)
        (self.source / "include/cugeo/geometry/cuda/one.h").write_text("one")
        self.write("api.h", "old")
        self.install()
        before = (self.installed / "include/cugeo/geometry/cuda/api.h").read_bytes(), self.mtime("api.h")
        self.write("api.h", "new")
        (self.source / "include/cugeo/geometry/cuda/link.h").symlink_to("one.h")
        for kind in ("f", "l"):
            with self.subTest(kind=kind):
                result = self.sdk_step(PATH=f"{shim}:{os.environ['PATH']}", FAKE_FIND_FAILS=kind)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn("listing the", result.stderr)
                self.assertEqual(((self.installed / "include/cugeo/geometry/cuda/api.h").read_bytes(), self.mtime("api.h")),
                                 before)


if __name__ == "__main__":
    unittest.main()
