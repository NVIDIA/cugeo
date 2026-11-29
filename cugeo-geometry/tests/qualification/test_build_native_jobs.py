# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""tools/build_native.sh's compile job count: --jobs, else the CPUs a CI runner pool gives one job
(CUGEO_RUNNER_JOB_CPUS), else nproc; a set budget that is not a positive integer, or a given --arch that is not
one, exits 2 before any step. The velox step's builder, a stand-in that records its arguments, shows the count
every step compiles with."""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]

# Stands in for backends/velox/tools/build.sh: records its arguments.
BUILD = """#!/usr/bin/env bash
printf '%s\\n' "$@" >"$(dirname "$0")/arguments"
"""


class JobBudgetTest(unittest.TestCase):
    def setUp(self) -> None:
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)
        self.repo = self.work / "repo"
        (self.repo / "tools").mkdir(parents=True)
        shutil.copy(ROOT / "tools/build_native.sh", self.repo / "tools")
        shutil.copy(ROOT / "tools/compiler_cache.sh", self.repo / "tools")
        builder = self.repo / "backends/velox/tools/build.sh"
        builder.parent.mkdir(parents=True)
        builder.write_text(BUILD)
        builder.chmod(0o755)
        self.recorded = builder.parent / "arguments"
        self.prefix = self.work / "prefix"
        (self.prefix / "cugeo-geometry-cuda-sdk").mkdir(parents=True)
        self.rapids = self.work / "cudf-patched/rapids"
        self.rapids.mkdir(parents=True)
        (self.rapids / "cudf.identity.json").write_text("{}")
        self.env = {key: value for key, value in os.environ.items() if key != "CUGEO_RUNNER_JOB_CPUS"}

    def build_native(self, *args: str, budget: str | None = None) -> subprocess.CompletedProcess:
        env = self.env if budget is None else self.env | {"CUGEO_RUNNER_JOB_CPUS": budget}
        return subprocess.run(["bash", str(self.repo / "tools/build_native.sh"), "--prefix", str(self.prefix),
                               "--arch", "89", "--compiler-cache", "none",
                               "--velox-rapids", str(self.rapids), *args, "velox"],
                              capture_output=True, text=True, env=env)

    def jobs(self) -> str:
        arguments = self.recorded.read_text().splitlines()
        return arguments[arguments.index("--jobs") + 1]

    def test_a_runner_budget_sets_the_job_count(self) -> None:
        for budget in ("1", "12", "48"):
            with self.subTest(budget=budget):
                result = self.build_native(budget=budget)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(self.jobs(), budget)

    def test_without_a_runner_budget_the_job_count_is_nproc(self) -> None:
        result = self.build_native()
        self.assertEqual(result.returncode, 0, result.stderr)
        nproc = subprocess.run(["nproc"], capture_output=True, text=True, check=True, env=self.env).stdout.strip()
        self.assertEqual(self.jobs(), nproc)

    def test_an_explicit_job_count_wins_over_the_runner_budget(self) -> None:
        result = self.build_native("--jobs", "3", budget="12")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.jobs(), "3")

    def test_an_invalid_runner_budget_exits_2_before_any_step(self) -> None:
        for budget in ("", "0", "-4", "007", "2.5", "12 ", " 12", "twelve", "1e3"):
            for args in ((), ("--jobs", "3")):
                with self.subTest(budget=budget, args=args):
                    result = self.build_native(*args, budget=budget)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertIn("CUGEO_RUNNER_JOB_CPUS must be a positive integer", result.stderr)
                    self.assertFalse(self.recorded.exists())
                    self.assertFalse((self.prefix / "logs").exists())

    def test_a_malformed_architecture_exits_2_before_any_step(self) -> None:
        for arch in ("", "8.6", "sm_86", "086", "0"):
            with self.subTest(arch=arch):
                result = subprocess.run(["bash", str(self.repo / "tools/build_native.sh"), "--prefix",
                                         str(self.prefix), "--arch", arch, "--compiler-cache", "none",
                                         "--velox-rapids", str(self.rapids),
                                         "velox"], capture_output=True, text=True, env=self.env)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("--arch must be a CUDA architecture number", result.stderr)
                self.assertFalse(self.recorded.exists())
                self.assertFalse((self.prefix / "logs").exists())


if __name__ == "__main__":
    unittest.main()
