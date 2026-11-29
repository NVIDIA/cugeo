# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""tools/build_native.sh's interop step with --tests: it refuses before any step without the uv project's
interpreter, which runs the repository tools of the cudf-interop ctests."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class InteropStepTest(unittest.TestCase):
    def setUp(self) -> None:
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)
        self.repo = self.work / "repo"
        (self.repo / "tools").mkdir(parents=True)
        shutil.copy(ROOT / "tools/build_native.sh", self.repo / "tools")
        shutil.copy(ROOT / "tools/compiler_cache.sh", self.repo / "tools")
        self.prefix = self.work / "prefix"

    def build_native(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", str(self.repo / "tools/build_native.sh"), "--prefix", str(self.prefix),
                               "--arch", "89", "--compiler-cache", "none", *args],
                              capture_output=True, text=True)

    def test_without_the_uv_interpreter_nothing_runs(self) -> None:
        result = self.build_native("--tests", "env", "sdk", "interop")
        self.assertEqual(result.returncode, 1)
        self.assertIn(str(self.repo / ".venv/bin/python"), result.stderr)
        self.assertIn("uv sync", result.stderr)
        self.assertFalse((self.prefix / "env").exists())
        self.assertEqual(list((self.prefix / "logs").iterdir()), [])


if __name__ == "__main__":
    unittest.main()
