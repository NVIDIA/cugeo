# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of tools/build_and_run.sh, the command that builds a checkout's commit and runs one tier's suites on it, in
a fixture checkout whose uv, build_native.sh and run_all_suites.sh are stand-ins that record their arguments."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# The variables the merge gate runs build_native.sh and run_all_suites.sh without.
CLEARED = ("CUDACXX", "CUDAHOSTCXX", "CMAKE_PREFIX_PATH")
# A stand-in that appends its name, the CLEARED variables it sees ("unset" for a missing one) and its arguments, one
# per line, then a blank line, to $FAKE_LOG.
RECORD = ('printf "%s\\n" "$(basename "$0")" '
          + " ".join(f'"{name}=${{{name}-unset}}"' for name in CLEARED) + ' "$@" "" >>"$FAKE_LOG"\n')
CLEAN = [f"{name}=unset" for name in CLEARED]
FAKE_UV = "#!/bin/sh\n" + RECORD + 'echo "uv $*"\n'
FAKE_BUILD_NATIVE = "#!/bin/sh\n" + RECORD + 'echo "build_native $*"\nexit "${FAKE_BUILD_STATUS:-0}"\n'
FAKE_RUN_ALL_SUITES = "#!/bin/sh\n" + RECORD + 'echo "PASS rust-toolchain (1 s)"\nexit "${FAKE_RUN_STATUS:-0}"\n'
GIT_ENV = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@example.com", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}


# Tier: every merge (CPU only; uv, build_native.sh and run_all_suites.sh are stand-ins).
class BuildAndRunTests(unittest.TestCase):
    def setUp(self) -> None:
        self.work = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.work)
        self.repo = self.work / "repo"
        tools = self.repo / "cugeo-geometry/tools"
        tools.mkdir(parents=True)
        shutil.copy(ROOT / "tools/build_and_run.sh", tools / "build_and_run.sh")
        bin_dir = self.work / "bin"
        bin_dir.mkdir()
        for path, text in ((tools / "build_native.sh", FAKE_BUILD_NATIVE),
                           (tools / "run_all_suites.sh", FAKE_RUN_ALL_SUITES), (bin_dir / "uv", FAKE_UV)):
            path.write_text(text)
            path.chmod(0o755)
        self.env = {key: value for key, value in os.environ.items()
                    if not key.startswith(("GIT_", "CUGEO_VELOX_"))} | GIT_ENV | {
            "PATH": f"{bin_dir}:{os.environ['PATH']}", "FAKE_LOG": str(self.work / "calls")} | {
            name: f"/host/{name}" for name in CLEARED}
        for args in (("init", "-q"), ("add", "."), ("commit", "-q", "-m", "fixture")):
            subprocess.run(["git", *args], cwd=self.repo, env=self.env, check=True)
        self.sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.repo, env=self.env, check=True,
                                  capture_output=True, text=True).stdout.strip()
        self.logs, self.build, self.sf1 = self.work / "logs", self.work / "build", self.work / "sf1"

    def run_tool(self, *options: str, **env: str) -> subprocess.CompletedProcess:
        return self.run_raw(*options, "--log-dir", str(self.logs), str(self.build), str(self.sf1), **env)

    def run_raw(self, *args: str, **env: str) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", str(self.repo / "cugeo-geometry/tools/build_and_run.sh"), *args],
                              cwd=self.work, env=self.env | env, capture_output=True, text=True, timeout=60)

    def calls(self) -> list[list[str]]:
        """Each stand-in call: its name, the CLEARED variables it saw, then its arguments."""
        path = self.work / "calls"
        text = path.read_text() if path.exists() else ""
        return [call.split("\n") for call in text.split("\n\n") if call]

    def test_builds_the_commit_with_velox_and_runs_the_tier_into_the_log_directory(self) -> None:
        for status in (0, 1):
            with self.subTest(runner_status=status):
                (self.work / "calls").unlink(missing_ok=True)
                done = self.run_tool("--tier", "nightly", "--arch", "121", "--sanitizer", "/cuda/compute-sanitizer",
                                     "--tier2-refs", "/refs", CUGEO_VELOX_RAPIDS="/rapids",
                                     CUGEO_VELOX_DEPS="/deps", FAKE_RUN_STATUS=str(status))
                self.assertEqual(done.returncode, status, done.stdout + done.stderr)
                self.assertEqual(done.stdout, "PASS rust-toolchain (1 s)\n", "the runner's summary is the output")
                self.assertEqual((self.logs / "commit").read_text(), f"{self.sha}\n")
                uv, build, run = self.calls()
                self.assertEqual((uv[0], uv[len(CLEARED) + 1:]), ("uv", ["sync", "--all-groups", "--locked"]))
                self.assertEqual(build, [
                    "build_native.sh", *CLEAN, "--prefix", str(self.build), "--tests", "--arch", "121",
                    "--sanitizer", "/cuda/compute-sanitizer", "--velox-rapids", "/rapids", "--velox-deps", "/deps",
                    "env", "sdk", "manifest", "proj", "cudf", "check", "interop", "velox"],
                    "the build sees the gate's environment")
                self.assertEqual(run, ["run_all_suites.sh", *CLEAN, "--tier", "nightly", "--log-dir", str(self.logs),
                                       "--ordinary-admission", "--tier2-refs", "/refs", str(self.build),
                                       str(self.sf1)], "the suites see the gate's environment")
                self.assertIn("build_native --prefix", (self.logs / "build.log").read_text())

    def test_without_a_patched_cudf_it_builds_no_velox_and_runs_every_other_suite(self) -> None:
        done = self.run_tool()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        _, build, run = self.calls()
        self.assertEqual(build[-7:], ["env", "sdk", "manifest", "proj", "cudf", "check", "interop"])
        self.assertEqual(run, ["run_all_suites.sh", *CLEAN, "--tier", "merge", "--log-dir", str(self.logs),
                               "--ordinary-admission", "--leave-out", "ctest-cugeo-geometry-velox", str(self.build),
                               str(self.sf1)], "the suite is left out, not the others scoped")

    def test_relative_paths_are_the_callers(self) -> None:
        done = self.run_raw("--sanitizer", "cuda/compute-sanitizer", "--tier2-refs", "refs", "--log-dir", "logs",
                            "build", "sf1")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        _, build, run = self.calls()
        self.assertEqual(build[len(CLEARED) + 1:len(CLEARED) + 7],
                         ["--prefix", str(self.build), "--tests", "--sanitizer",
                          str(self.work / "cuda/compute-sanitizer"), "env"])
        self.assertEqual(run[len(CLEARED) + 1:], ["--tier", "merge", "--log-dir", str(self.logs),
                                                  "--ordinary-admission", "--tier2-refs", str(self.work / "refs"),
                                                  "--leave-out", "ctest-cugeo-geometry-velox", str(self.build),
                                                  str(self.sf1)])
        self.assertEqual((self.logs / "commit").read_text(), f"{self.sha}\n")
        status = subprocess.run(["git", "status", "--porcelain"], cwd=self.repo, env=self.env, check=True,
                                capture_output=True, text=True).stdout
        self.assertEqual(status, "", "nothing is written into the checkout")

    def test_a_failed_build_fails_naming_its_log_and_runs_no_suite(self) -> None:
        done = self.run_tool(FAKE_BUILD_STATUS="3")
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertEqual(done.stdout, f"FAIL build rc=3 log={self.logs}/build.log\n")
        self.assertEqual([call[0] for call in self.calls()], ["uv", "build_native.sh"])

    def test_a_checkout_with_changes_is_refused_before_anything_runs(self) -> None:
        (self.repo / "cugeo-geometry/tools/build_native.sh").write_text(FAKE_BUILD_NATIVE + "# edited\n")
        done = self.run_tool()
        self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
        self.assertIn("the checkout has changes", done.stderr)
        self.assertEqual((self.calls(), self.logs.exists()), ([], False))

    def test_a_git_status_that_fails_is_refused_before_anything_runs(self) -> None:
        (self.repo / ".git/index").write_bytes(b"not an index")
        done = self.run_tool()
        self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
        self.assertIn("git status failed", done.stderr)
        self.assertEqual((self.calls(), self.logs.exists()), ([], False))

    def test_an_option_without_its_value_is_a_usage_error(self) -> None:
        for args in (["--log-dir"], ["--log-dir", "logs", "build", "sf1", "--tier"], ["--tier"],
                     ["--log-dir", "logs", "", "sf1"], ["--log-dir", "logs", "build", ""],
                     ["--tier", "bogus", "--log-dir", "logs", "build", "sf1"]):
            with self.subTest(args=args):
                done = self.run_raw(*args)
                self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
                self.assertIn("build_and_run.sh", done.stderr, "the usage is printed")
        self.assertEqual((self.calls(), (self.work / "logs").exists()), ([], False))


if __name__ == "__main__":
    unittest.main()
