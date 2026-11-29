# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of tools/compiler_cache.sh and of how tools/build_native.sh configures with it: which modes put ccache in
front of the compilers, with which pinned settings, and that a mode requiring the cache fails before building."""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from test_native_lock_cmake import builder_platforms, lock_path

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools/compiler_cache.sh"
BUILD_NATIVE = ROOT / "tools/build_native.sh"
LOCK = ROOT / lock_path(builder_platforms(BUILD_NATIVE.read_text())[platform.machine()])
LANGUAGES = ("C", "CXX", "CUDA")
LAUNCHERS = tuple(f"-DCMAKE_{lang}_COMPILER_LAUNCHER" for lang in LANGUAGES)
UNHASHED_ENV = ("NVCC_APPEND_FLAGS", "NVCC_PREPEND_FLAGS", "NVCC_CCBIN", "GCC_EXEC_PREFIX", "COMPILER_PATH")
# Every ccache setting that decides what a hit is or whether ccache runs, as the launcher must pin it so that no
# CCACHE_* variable or ccache.conf can weaken it (ccache 4.9 configuration keys).
PINNED = ["namespace=cugeo", "sloppiness=", "compiler_check=mtime", "hash_dir=true", "compiler=", "compiler_type=auto",
          "path=", "prefix_command=", "prefix_command_cpp=", "cpp_extension=", "run_second_cpp=true",
          "direct_mode=true", "depend_mode=false", "ignore_headers_in_manifest=", "keep_comments_cpp=false",
          "pch_external_checksum=false", "hard_link=false", "file_clone=false", "remote_storage=",
          "remote_only=false", "reshare=false", "read_only=false", "read_only_direct=false", "recache=false",
          "disable=false", "stats=true"]

# Answers --version with $FAKE_CCACHE_VERSION and exit status ${FAKE_VERSION_STATUS:-0}, a stats-log summary unless
# $FAKE_NO_COMPILES is set (ccache prints nothing for a log without compiles), and records every call.
FAKE_CCACHE = """#!/bin/sh
printf '%s\\n' "$*" >>"$FAKE_CCACHE_CALLS"
case " $* " in
  *" --version "*) echo "$FAKE_CCACHE_VERSION"; exit "${FAKE_VERSION_STATUS:-0}" ;;
  *" --show-log-stats "*) [ -n "$FAKE_NO_COMPILES" ] || echo '  Hits:               2 / 3 (66.67%)' ;;
  *" --show-stats "*) echo stats ;;
esac
exit 0
"""

# A CMake command boundary that retains the first compiler record across reconfigures while -D updates
# CMakeCache.txt. The interop project enables CXX only.
FAKE_CMAKE = """#!/bin/bash
if [ "$1" = --version ]; then echo "cmake version ${FAKE_CMAKE_VERSION:-4.4.4}"; exit 0; fi
printf '%s\\x1f' "$@" >>"$FAKE_CMAKE_CALLS"; printf '\\n' >>"$FAKE_CMAKE_CALLS"
if [ -n "${FAKE_CMAKE_HOST_LOG:-}" ]; then
  printf '%s\\n' "${CUDAHOSTCXX-<unset>}" >>"$FAKE_CMAKE_HOST_LOG"
fi
build=
source=
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  [ "${args[i]}" = -B ] && build=${args[i+1]}
  [ "${args[i]}" = -S ] && source=${args[i+1]}
  [ "${args[i]}" = --prefix ] && mkdir -p "${args[i+1]}"
done
if [ -z "$build" ]; then exit 0; fi
mkdir -p "$build"
touch "$build/CMakeCache.txt"
for arg in "$@"; do
  case $arg in
    -D*=*) key=${arg#-D}; key=${key%%=*}; value=${arg#*=}
           sed "/^$key:/d" "$build/CMakeCache.txt" >"$build/c.tmp"
           echo "$key:STRING=$value" >>"$build/c.tmp"; mv "$build/c.tmp" "$build/CMakeCache.txt" ;;
  esac
done
case $source in
  */backends/cudf-interop) language=CXX; key=CMAKE_CXX_COMPILER ;;
  */backends/cuda|*/backends/cudf) language=CUDA; key=CMAKE_CUDA_HOST_COMPILER ;;
  *) exit 2 ;;
esac
selected=$(sed -n "s/^$key:[A-Z]*=//p" "$build/CMakeCache.txt")
if [ "$language" = CUDA ]; then override=${FAKE_HOST_COMPILER:-}; else override=${FAKE_CXX_COMPILER:-}; fi
if [ -n "$override" ]; then
  sed "/^$key:/d" "$build/CMakeCache.txt" >"$build/c.tmp"
  echo "$key:FILEPATH=$override" >>"$build/c.tmp"; mv "$build/c.tmp" "$build/CMakeCache.txt"
fi
record="$build/CMakeFiles/${FAKE_CMAKE_VERSION:-4.4.4}/CMake${language}Compiler.cmake"
if [ ! -e "$record" ] && [ "${FAKE_RECORD_MODE:-}" != missing ]; then
  mkdir -p "$(dirname "$record")"
  if [ "$language" = CUDA ]; then
    compiler=${FAKE_EFFECTIVE_HOST_COMPILER-$selected}
    launcher=${FAKE_EFFECTIVE_LINK_LAUNCHER-$selected}
    printf 'set(CMAKE_CUDA_HOST_COMPILER "%s")\nset(CMAKE_CUDA_HOST_LINK_LAUNCHER "%s")\n' \
      "$compiler" "$launcher" >"$record"
  else
    compiler=${FAKE_EFFECTIVE_CXX_COMPILER-$selected}
    printf 'set(CMAKE_CXX_COMPILER "%s")\n' "$compiler" >"$record"
  fi
fi
"""

BUILD_TOOLS = ("bash", "dirname", "sed", "grep", "git", "realpath", "mkdir", "cat", "rm", "tail", "tr", "cut", "mv",
               "sha256sum", "touch", "nproc", "printf", "env", "head", "readlink", "uname", "flock", "cmp", "find")


class ToolTest(unittest.TestCase):
    def setUp(self) -> None:
        self.work = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.work)
        self.bin = self.work / "bin"
        self.bin.mkdir()
        # A PATH of chosen tools only, so the host's own ccache never answers for the fake one.
        for name in BUILD_TOOLS:
            if shutil.which(name):
                os.symlink(shutil.which(name), self.bin / name)
        self.calls = self.work / "ccache-calls"
        self.env = {"PATH": str(self.bin), "HOME": str(self.work / "home"), "FAKE_CCACHE_CALLS": str(self.calls)}

    def install_ccache(self, version_line: str) -> Path:
        fake = self.bin / "ccache"
        fake.write_text(FAKE_CCACHE)
        fake.chmod(0o755)
        self.env["FAKE_CCACHE_VERSION"] = version_line
        return fake

    def run_tool(self, *args: str, **env: str) -> subprocess.CompletedProcess:
        return subprocess.run([str(self.bin / "bash"), str(TOOL), *args], env=self.env | env,
                              capture_output=True, text=True, timeout=60)

    def launchers(self, result: subprocess.CompletedProcess) -> dict[str, list[str]]:
        self.assertEqual(result.returncode, 0, result.stderr)
        found = {}
        for line in result.stdout.splitlines():
            key, _, value = line.partition("=")
            found[key] = value.split(";")
        self.assertEqual(sorted(found), sorted(LAUNCHERS))
        return found


class CompilerCacheTest(ToolTest):
    def expected(self, fake: Path, cache: str, base: Path, stats: Path | None = None) -> list[str]:
        # ccache 4.9 drops a first argument whose basename starts with "ccache" (cache_dir=.../ccache) and then
        # uses its default cache, so max_size, which holds no path, comes first.
        head = [str(fake), "max_size=40G", f"cache_dir={cache}", f"base_dir={base}", *PINNED]
        return head + ([f"stats_log={stats}"] if stats else [])

    def test_none_is_the_default_and_reads_no_setting(self) -> None:
        self.install_ccache("ccache version 4.9.1")
        for args, extra in (((), {}), (("--mode", "none"), {"CUGEO_COMPILER_CACHE": "ccache"})):
            result = subprocess.run([str(self.bin / "bash"), str(TOOL), *args, "cmake-args"],
                                    env={"PATH": str(self.bin), "FAKE_CCACHE_CALLS": str(self.calls)} | extra,
                                    capture_output=True, text=True, timeout=60)
            self.assertEqual((result.returncode, result.stdout, result.stderr), (0, "", ""), args)
        self.assertFalse(self.calls.exists(), "mode none ran ccache")

    def test_ccache_mode_fails_when_the_cache_cannot_run(self) -> None:
        unwritable = self.work / "readonly"
        unwritable.mkdir()
        unwritable.chmod(0o500)
        self.addCleanup(unwritable.chmod, 0o700)
        cases = [(None, {}, "no ccache"), ("ccache version 4.7.4", {}, "older than 4.8"),
                 ("not ccache", {}, "no version"),
                 ("ccache version 4.9.1", {"FAKE_VERSION_STATUS": "1"}, "--version failed"),
                 ("ccache version 4.9.1", {"CUGEO_CCACHE_DIR": f"{unwritable}/cache"}, "not a writable directory"),
                 ("ccache version 4.9.1", {"HOME": ""}, "set CUGEO_CCACHE_DIR")]
        cases += [("ccache version 4.9.1", {name: "-DX=1"}, name) for name in UNHASHED_ENV]
        for version, env, message in cases:
            if version:
                self.install_ccache(version)
            result = self.run_tool("--mode", "ccache", "cmake-args", **env)
            self.assertEqual((result.returncode, result.stdout), (1, ""), (version, env))
            self.assertIn(message, result.stderr)
            auto = self.run_tool("cmake-args", CUGEO_COMPILER_CACHE="auto", **env)
            self.assertEqual((auto.returncode, auto.stdout), (0, ""), (version, env, auto.stderr))

    def test_version_probe_and_stats_use_the_cugeo_cache_directory(self) -> None:
        # --dir makes ccache read <cache_dir>/ccache.conf, not a user configuration file that may not parse.
        self.install_ccache("ccache version 4.9.1")
        cache = self.work / "ccache"
        for command in (("stats",), ("log-stats", str(self.work / "log"))):
            self.calls.unlink(missing_ok=True)
            result = self.run_tool("--mode", "ccache", *command, CUGEO_CCACHE_DIR=str(cache))
            self.assertEqual(result.returncode, 0, result.stderr)
            calls = self.calls.read_text().splitlines()
            self.assertTrue(calls)
            for call in calls:
                self.assertTrue(call.startswith(f"--dir {cache} "), call)

    def test_launcher_pins_every_setting_that_decides_a_hit(self) -> None:
        for version in ("ccache version 4.8", "ccache version 4.10.2", "ccache version 5.0"):
            fake = self.install_ccache(version)
            cache = self.work / "ccache"
            base = self.work / "worktree"
            (base / "sub").mkdir(parents=True, exist_ok=True)
            stats = self.work / "stats.log"
            result = self.run_tool("--base-dir", f"{base}/sub/..", "--stats-log", str(stats), "cmake-args",
                                   CUGEO_COMPILER_CACHE="auto", CUGEO_CCACHE_DIR=str(cache),
                                   CUGEO_CCACHE_MAX_SIZE="7G", CCACHE_SLOPPINESS="system_headers")
            common = [s if s != "max_size=40G" else "max_size=7G" for s in self.expected(fake, str(cache), base, stats)]
            for key, launcher in self.launchers(result).items():
                self.assertEqual(launcher, common + ["ignore_options=", "extra_files_to_hash="], (version, key))

    def test_defaults_share_one_cache_rooted_at_the_checkout(self) -> None:
        fake = self.install_ccache("ccache version 4.9.1")
        xdg = self.work / "xdg"
        result = self.run_tool("--mode", "ccache", "cmake-args", XDG_CACHE_HOME=str(xdg))
        for launcher in self.launchers(result).values():
            self.assertEqual(launcher, self.expected(fake, f"{xdg}/cugeo-ccache", ROOT)
                             + ["ignore_options=", "extra_files_to_hash="])
        result = self.run_tool("--mode", "ccache", "cmake-args")
        for launcher in self.launchers(result).values():
            self.assertEqual(launcher[2], f"cache_dir={self.work}/home/.cache/cugeo-ccache")

    def test_cuda_host_compiler_is_hashed_by_contents_instead_of_path(self) -> None:
        # CMake passes nvcc -ccbin=<absolute path>, which ccache does not rewrite under base_dir.
        fake = self.install_ccache("ccache version 4.9.1")
        host = self.work / "env/bin/g++"
        host.parent.mkdir(parents=True)
        host.write_text("compiler")
        launchers = self.launchers(self.run_tool("--mode", "ccache", "--cuda-host-compiler", str(host), "cmake-args"))
        common = self.expected(fake, f"{self.work}/home/.cache/cugeo-ccache", ROOT)
        self.assertEqual(launchers["-DCMAKE_C_COMPILER_LAUNCHER"], common + ["ignore_options=", "extra_files_to_hash="])
        self.assertEqual(launchers["-DCMAKE_CXX_COMPILER_LAUNCHER"], common + ["ignore_options=", "extra_files_to_hash="])
        self.assertEqual(launchers["-DCMAKE_CUDA_COMPILER_LAUNCHER"],
                         common + ["ignore_options=-ccbin=*", f"extra_files_to_hash={host}"])
        for missing in (str(self.work / "env/bin/absent"), "env/bin/g++"):
            result = self.run_tool("--mode", "ccache", "--cuda-host-compiler", missing, "cmake-args")
            self.assertEqual((result.returncode, result.stdout), (2, ""), missing)

    def test_rejects_relative_paths_and_unknown_arguments(self) -> None:
        self.install_ccache("ccache version 4.9.1")
        cases = (
            (("--mode", "ccache", "cmake-args"), {"CUGEO_CCACHE_DIR": "relative/cache"}),
            (("--mode", "sccache", "cmake-args"), {}),
            (("--mode", "ccache"), {}),
            (("--mode", "ccache", "--jobs", "4", "cmake-args"), {}),
        )
        for args, env in cases:
            result = self.run_tool(*args, **env)
            self.assertEqual((result.returncode, result.stdout), (2, ""), (args, env))


class BuildNativeConfigureTest(ToolTest):
    """build_native.sh's sdk step against a fake env (cmake and the host compiler) and a fake ccache."""

    def setUp(self) -> None:
        super().setUp()
        self.prefix = self.work / "prefix"
        envbin = self.prefix / "env/bin"
        envbin.mkdir(parents=True)
        (envbin / "cmake").write_text(FAKE_CMAKE)
        (envbin / "cmake").chmod(0o755)
        (envbin / "compute-sanitizer").write_text("#!/bin/sh\n")
        (envbin / "compute-sanitizer").chmod(0o755)
        self.host = envbin / f"{platform.machine()}-conda-linux-gnu-g++"
        self.host.write_text("compiler")
        self.cmake_calls = self.work / "cmake-calls"
        self.env |= {"FAKE_CMAKE_CALLS": str(self.cmake_calls), "CUGEO_CCACHE_DIR": str(self.work / "ccache")}
        (self.prefix / "env.lock-sha256").write_text(hashlib.sha256(LOCK.read_bytes()).hexdigest() + "\n")
        # The cugeo-proj package the default cudf configure selects, as the proj step installs it.
        package = self.prefix / "cugeo-proj/lib/cmake/cugeo_proj"
        package.mkdir(parents=True)
        (package / "cugeo_proj-config.cmake").write_text("")

    def build(self, mode: str | None, *, steps: tuple[str, ...] = ("sdk",),
              **env: str) -> tuple[subprocess.CompletedProcess, list[list[str]]]:
        self.cmake_calls.unlink(missing_ok=True)
        args = ["--prefix", str(self.prefix), "--arch", "89", "--jobs", "1"]
        args += ["--compiler-cache", mode] if mode else []
        result = subprocess.run([str(self.bin / "bash"), str(BUILD_NATIVE), *args, *steps],
                                env=self.env | env, capture_output=True, text=True, timeout=120)
        calls = [line.split("\x1f")[:-1] for line in self.cmake_calls.read_text().splitlines()] \
            if self.cmake_calls.exists() else []
        return result, calls

    def launcher_args(self, call: list[str]) -> dict[str, str]:
        return {arg.partition("=")[0]: arg.partition("=")[2] for arg in call if "_COMPILER_LAUNCHER=" in arg}

    def test_configures_ignore_ambient_cuda_host_compiler(self) -> None:
        (self.prefix / "evidence").mkdir()
        (self.prefix / "evidence/phase0-candidate-manifest.json").write_text("{}")
        host_log = self.work / "cmake-host-env"
        conflict = "/usr/bin/g++-13"
        result, calls = self.build("none", steps=("sdk", "cudf", "interop"),
                                   CUDAHOSTCXX=conflict, FAKE_CMAKE_HOST_LOG=str(host_log))
        self.assertEqual(result.returncode, 0, result.stderr)
        observed = list(zip(calls, host_log.read_text().splitlines(), strict=True))
        configures = [(args, host) for args, host in observed if args[0] == "-S"]
        self.assertEqual([args[1] for args, _ in configures],
                         [str(BUILD_NATIVE.parent.parent / "backends" / name)
                          for name in ("cuda", "cudf", "cudf-interop")])
        for args, host in configures:
            self.assertEqual(host, "<unset>")
            self.assertIn(f"-DCMAKE_CUDA_HOST_COMPILER={self.host}", args)
        self.assertEqual([host for args, host in observed if args[0] != "-S"], [conflict] * 4)

    def test_native_tests_select_the_checked_in_parquet_input(self) -> None:
        (self.prefix / "evidence").mkdir()
        (self.prefix / "evidence/phase0-candidate-manifest.json").write_text("{}")
        fixture = ROOT / "crates/execution/tests/fixtures/spatialbench-q8-local-files/building-nonnull.parquet"
        self.assertTrue(fixture.is_file())
        for enabled in (False, True):
            with self.subTest(tests=enabled):
                steps = ("--tests", "cudf") if enabled else ("cudf",)
                result, calls = self.build("none", steps=steps)
                self.assertEqual(result.returncode, 0, result.stderr)
                configure = calls[0]
                selected = [arg for arg in configure if arg.startswith("-DCUGEO_GEOMETRY_CUDF_LIVE_PARQUET_SOURCE=")]
                self.assertEqual(selected, [f"-DCUGEO_GEOMETRY_CUDF_LIVE_PARQUET_SOURCE={fixture}"] if enabled else [])
                self.assertIn(f"-DCUGEO_GEOMETRY_CUDF_BUILD_TESTS={'ON' if enabled else 'OFF'}", configure)

    def test_cache_on_then_off_then_user_launcher(self) -> None:
        fake = self.install_ccache("ccache version 4.9.1")
        result, calls = self.build("ccache")
        self.assertEqual(result.returncode, 0, result.stderr)
        configure, build = calls[0], calls[1]
        self.assertEqual(build[:1], ["--build"])
        launchers = self.launcher_args(configure)
        self.assertEqual(sorted(launchers), sorted(LAUNCHERS))
        for key, value in launchers.items():
            parts = value.split(";")
            self.assertEqual(parts[0], str(fake), key)
            self.assertIn(f"base_dir={ROOT}", parts, key)
            self.assertIn("namespace=cugeo", parts, key)
        self.assertIn(f"extra_files_to_hash={self.host}", launchers["-DCMAKE_CUDA_COMPILER_LAUNCHER"].split(";"))
        self.assertIn(f"-DCMAKE_CUDA_HOST_COMPILER={self.host}", configure)
        self.assertIn("sdk-build: compiler cache Hits: 2 / 3 (66.67%)", result.stderr)

        # Switched back to none: the launchers cuGeo cached are cleared, so the build compiles directly.
        result, calls = self.build("none")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.launcher_args(calls[0]), {key: "" for key in LAUNCHERS})

        # Off again over the cleared cache, and over a launcher the user set: no launcher argument, as on main.
        cache = self.prefix / "cugeo-geometry-cuda-build/CMakeCache.txt"
        cache.write_text(cache.read_text() + "CMAKE_CXX_COMPILER_LAUNCHER:STRING=/usr/bin/env\n")
        for mode in (None, "none"):
            result, calls = self.build(mode)
            self.assertEqual(result.returncode, 0, (mode, result.stderr))
            self.assertEqual(self.launcher_args(calls[0]), {}, mode)

    def test_fresh_configure_without_the_cache_passes_no_launcher(self) -> None:
        self.install_ccache("ccache version 4.9.1")
        for mode in (None, "none"):
            result, calls = self.build(mode)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual([arg for arg in calls[0] if "LAUNCHER" in arg], [], mode)
            self.assertNotIn("compiler cache", result.stderr)

    def test_a_mode_requiring_the_cache_fails_before_any_step(self) -> None:
        cases = [(None, {}, 1), ("ccache version 4.7.4", {}, 1), ("ccache version 4.9.1", {"NVCC_APPEND_FLAGS": "-DV=7"}, 1)]
        for version, env, code in cases:
            if version:
                self.install_ccache(version)
            result, calls = self.build("ccache", **env)
            self.assertEqual(result.returncode, code, (version, env, result.stderr))
            self.assertEqual(calls, [], (version, env))
        result, calls = self.build("bogus")
        self.assertEqual((result.returncode, calls), (2, []))

    def test_auto_builds_without_the_cache_when_it_cannot_run(self) -> None:
        self.install_ccache("ccache version 4.9.1")
        result, calls = self.build("auto", NVCC_APPEND_FLAGS="-DV=7")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.launcher_args(calls[0]), {})

    def test_cache_mismatch_stops_both_modes_before_build(self) -> None:
        other = self.work / "other-g++"
        other.write_text("other compiler")
        for mode in ("none", "ccache"):
            with self.subTest(mode=mode):
                if mode == "ccache":
                    self.install_ccache("ccache version 4.9.1")
                result, calls = self.build(mode, FAKE_HOST_COMPILER=str(other))
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn("CUDA cache", result.stderr)
                self.assertIn("fresh build directory/prefix", result.stderr)
                self.assertEqual([call[:1] for call in calls], [["-S"]])

    def test_effective_host_and_link_records_guard_every_configure(self) -> None:
        other = self.work / "other-g++"
        other.write_text("other compiler")
        self.install_ccache("ccache version 4.9.1")
        (self.prefix / "evidence").mkdir()
        (self.prefix / "evidence/phase0-candidate-manifest.json").write_text("{}")
        (self.prefix / "cugeo-geometry-cuda-sdk").mkdir()
        for step in ("sdk", "cudf"):
            for mode in ("none", "ccache"):
                for field, override in (("compiler record", "FAKE_EFFECTIVE_HOST_COMPILER"),
                                        ("host link launcher", "FAKE_EFFECTIVE_LINK_LAUNCHER")):
                    with self.subTest(step=step, mode=mode, field=field):
                        build_dir = self.prefix / {"sdk": "cugeo-geometry-cuda-build", "cudf": "cugeo-geometry-cudf-build"}[step]
                        shutil.rmtree(build_dir, ignore_errors=True)
                        marker = self.prefix / "retained-evidence"
                        marker.write_text("keep")
                        result, calls = self.build(mode, steps=(step,), **{override: str(other)})
                        self.assertEqual(result.returncode, 1, result.stderr)
                        self.assertIn(f"CUDA {field}", result.stderr)
                        self.assertIn("fresh build directory/prefix", result.stderr)
                        self.assertEqual([call[:1] for call in calls], [["-S"]])
                        self.assertEqual(marker.read_text(), "keep")
                        self.assertTrue((build_dir / "CMakeCache.txt").exists())
                        self.assertTrue((build_dir / "CMakeFiles/4.4.4/CMakeCUDACompiler.cmake").exists())
                        result, calls = self.build(mode, steps=(step,))
                        self.assertEqual(result.returncode, 1, result.stderr)
                        self.assertIn(f"CUDA {field}", result.stderr)
                        self.assertEqual([call[:1] for call in calls], [["-S"]], "reconfigure built with a stale record")

    def test_missing_or_unrecognized_effective_identity_fails_closed(self) -> None:
        for field, override in (("compiler record", "FAKE_EFFECTIVE_HOST_COMPILER"),
                                ("host link launcher", "FAKE_EFFECTIVE_LINK_LAUNCHER")):
            for value in ("", "unknown-compiler", str(self.work / "missing")):
                with self.subTest(field=field, value=value):
                    shutil.rmtree(self.prefix / "cugeo-geometry-cuda-build", ignore_errors=True)
                    result, calls = self.build("none", **{override: value})
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertIn(f"CUDA {field}", result.stderr)
                    self.assertIn("fresh build directory/prefix", result.stderr)
                    self.assertEqual([call[:1] for call in calls], [["-S"]])
        shutil.rmtree(self.prefix / "cugeo-geometry-cuda-build", ignore_errors=True)
        result, calls = self.build("none", FAKE_RECORD_MODE="missing")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("no current CMake CUDA compiler record", result.stderr)
        self.assertEqual([call[:1] for call in calls], [["-S"]])

    def test_cxx_only_interop_checks_its_actual_compiler_in_both_modes(self) -> None:
        self.install_ccache("ccache version 4.9.1")
        (self.prefix / "cugeo-geometry-cuda-sdk").mkdir()
        other = self.work / "other-g++"
        other.write_text("other compiler")
        alias = self.work / "host-alias"
        alias.symlink_to(self.host)
        build_dir = self.prefix / "cugeo-geometry-cudf-interop-build"
        for mode in ("none", "ccache"):
            for override in ({}, {"FAKE_CXX_COMPILER": str(other)},
                             {"FAKE_EFFECTIVE_CXX_COMPILER": str(other)},
                             {"FAKE_EFFECTIVE_CXX_COMPILER": ""},
                             {"FAKE_EFFECTIVE_CXX_COMPILER": "unknown-compiler"},
                             {"FAKE_EFFECTIVE_CXX_COMPILER": str(alias)},
                             {"FAKE_RECORD_MODE": "missing"}):
                with self.subTest(mode=mode, override=override):
                    shutil.rmtree(build_dir, ignore_errors=True)
                    marker = self.prefix / "retained-evidence"
                    marker.write_text("keep")
                    result, calls = self.build(mode, steps=("interop",), **override)
                    good = not override or override == {"FAKE_EFFECTIVE_CXX_COMPILER": str(alias)}
                    self.assertEqual(result.returncode, 0 if good else 1, result.stderr)
                    self.assertEqual([call[:1] for call in calls],
                                     [["-S"], ["--build"]] if good else [["-S"]])
                    self.assertFalse(list(build_dir.glob("CMakeFiles/*/CMakeCUDACompiler.cmake")))
                    self.assertEqual(marker.read_text(), "keep")
                    if not good:
                        self.assertIn("fresh build directory/prefix", result.stderr)
                        self.assertTrue((build_dir / "CMakeCache.txt").exists())

    def test_current_cmake_record_wins_over_retained_older_version(self) -> None:
        self.install_ccache("ccache version 4.9.1")
        (self.prefix / "cugeo-geometry-cuda-sdk").mkdir()
        other = self.work / "other-g++"
        other.write_text("other compiler")
        for step, directory, language in (("sdk", "cugeo-geometry-cuda-build", "CUDA"),
                                          ("interop", "cugeo-geometry-cudf-interop-build", "CXX")):
            for mode in ("none", "ccache"):
                with self.subTest(step=step, mode=mode):
                    build_dir = self.prefix / directory
                    shutil.rmtree(build_dir, ignore_errors=True)
                    old = build_dir / f"CMakeFiles/3.28.3/CMake{language}Compiler.cmake"
                    old.parent.mkdir(parents=True)
                    key = "CMAKE_CUDA_HOST_COMPILER" if language == "CUDA" else "CMAKE_CXX_COMPILER"
                    old.write_text(f'set({key} "{other}")\n')
                    result, calls = self.build(mode, steps=(step,))
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual([call[:1] for call in calls[:2]], [["-S"], ["--build"]])
                    current = build_dir / f"CMakeFiles/4.4.4/CMake{language}Compiler.cmake"
                    self.assertTrue(current.exists())
                    old.write_text(current.read_text())
                    current.write_text(current.read_text().replace(str(self.host), str(other)))
                    result, calls = self.build(mode, steps=(step,))
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertIn(f"{language} compiler record", result.stderr)
                    self.assertEqual([call[:1] for call in calls], [["-S"]])

    def test_aliases_and_a_fresh_record_pass_both_modes(self) -> None:
        alias = self.work / "host-alias"
        alias.symlink_to(self.host)
        self.install_ccache("ccache version 4.9.1")
        for mode in ("none", "ccache"):
            for override in ("FAKE_HOST_COMPILER", "FAKE_EFFECTIVE_HOST_COMPILER", "FAKE_EFFECTIVE_LINK_LAUNCHER"):
                with self.subTest(mode=mode, override=override):
                    shutil.rmtree(self.prefix / "cugeo-geometry-cuda-build", ignore_errors=True)
                    result, calls = self.build(mode, **{override: str(alias)})
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual([call[:1] for call in calls[:2]], [["-S"], ["--build"]])

    def test_a_step_without_compiles_logs_no_compiles(self) -> None:
        self.install_ccache("ccache version 4.9.1")
        result, _ = self.build("ccache", FAKE_NO_COMPILES="1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("sdk-build: compiler cache no compiles", result.stderr)

if __name__ == "__main__":
    unittest.main()
