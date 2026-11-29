# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""tools/build_native.sh's velox step: it refuses before any step without the patched cuDF, and hands
backends/velox/tools/build.sh the tree the merge gate reads and the caches a train passes."""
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
printf '%s\\n' "${CUDAHOSTCXX-<unset>}" >"$(dirname "$0")/cuda-host-env"
"""


class VeloxStepTest(unittest.TestCase):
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
        self.prefix = self.work / "prefix"
        (self.prefix / "cugeo-geometry-cuda-sdk").mkdir(parents=True)
        self.rapids = self.work / "cudf-patched/rapids"
        self.rapids.mkdir(parents=True)
        (self.rapids / "cudf.identity.json").write_text("{}")

    def build_native(self, *args: str, **env: str) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", str(self.repo / "tools/build_native.sh"), "--prefix", str(self.prefix),
                               "--arch", "89", "--jobs", "3", "--compiler-cache", "none", *args], capture_output=True, text=True,
                              env=os.environ | env)

    def arguments(self) -> list[str]:
        return (self.repo / "backends/velox/tools/arguments").read_text().splitlines()

    def test_without_the_patched_cudf_nothing_runs(self) -> None:
        result = self.build_native("env", "sdk", "velox")
        self.assertEqual(result.returncode, 1)
        self.assertIn("--velox-rapids", result.stderr)
        self.assertIn("build-cudf.sh", result.stderr)
        self.assertFalse((self.prefix / "env").exists())
        self.assertEqual(list((self.prefix / "logs").iterdir()), [])

    def test_a_root_without_the_cudf_identity_is_refused(self) -> None:
        (self.rapids / "cudf.identity.json").unlink()
        result = self.build_native("--velox-rapids", str(self.rapids), "velox")
        self.assertEqual(result.returncode, 1)
        self.assertIn(f"{self.rapids} has no cudf.identity.json", result.stderr)
        self.assertFalse((self.repo / "backends/velox/tools/arguments").exists())

    def test_the_gate_tree_and_the_caches_reach_the_builder(self) -> None:
        result = self.build_native("--velox-rapids", str(self.rapids), "--velox-clone", "/c/velox",
                                   "--velox-deps", "/c/deps", "--velox-downloads", "/c/downloads", "velox",
                                   CUDAHOSTCXX="/separate/adapter/compiler")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.repo / "backends/velox/tools/cuda-host-env").read_text().strip(),
                         "/separate/adapter/compiler")
        arguments = self.arguments()
        options = arguments[:arguments.index("--")]
        pairs = dict(zip(options[::2], options[1::2]))
        self.assertEqual(pairs, {"--scratch": f"{self.prefix}/cugeo-geometry-velox", "--rapids": str(self.rapids),
                                 "--sdk": f"{self.prefix}/cugeo-geometry-cuda-sdk", "--arch": "89", "--jobs": "3",
                                 "--compiler-cache": "none", "--velox-clone": "/c/velox",
                                 "--deps-cache": "/c/deps", "--velox-downloads": "/c/downloads"})

    def test_without_caches_the_builder_gets_none(self) -> None:
        result = self.build_native("--velox-rapids", str(self.rapids), "velox")
        self.assertEqual(result.returncode, 0, result.stderr)
        options = self.arguments()[:self.arguments().index("--")]
        self.assertFalse({"--velox-clone", "--deps-cache", "--velox-downloads"} & set(options))


if __name__ == "__main__":
    unittest.main()
