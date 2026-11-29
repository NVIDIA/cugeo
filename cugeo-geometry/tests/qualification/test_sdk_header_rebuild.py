# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The full header-rebuild check of tools/check_sdk_header_rebuild.sh, on a native build of this commit made in a
private clone and prefix, because the check edits an SDK header and rebuilds its prefix. On demand: a cold build
compiles the SDK and cugeo-geometry-cudf, and a parallel python-qualification worker builds with one CPU. Its merge-tier
representatives, test_check_sdk_header_rebuild and test_build_native_sdk_install, run in every python-qualification
run. The clone holds the committed tree, not uncommitted changes."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import tiers  # noqa: E402

TIMEOUT_SECONDS = 3300


@tiers.tier("on-demand")
class SdkHeaderRebuildTest(unittest.TestCase):
    def test_an_incremental_build_recompiles_what_includes_a_changed_header_and_nothing_else(self) -> None:
        with tempfile.TemporaryDirectory() as work:
            clone, prefix = Path(work) / "checkout", Path(work) / "native"
            head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                                  check=True).stdout.strip()
            toplevel = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--show-toplevel"], capture_output=True,
                                      text=True, check=True).stdout.strip()
            for command in (["git", "clone", "--quiet", "--shared", toplevel, str(clone)],
                            ["git", "-C", str(clone), "checkout", "--quiet", "--detach", head]):
                subprocess.run(command, check=True)
            tools = clone / ROOT.relative_to(toplevel) / "tools"
            for command in ([str(tools / "build_native.sh"), "--prefix", str(prefix), "env", "sdk", "manifest", "proj",
                             "cudf"],
                            [str(tools / "check_sdk_header_rebuild.sh"), "--prefix", str(prefix)]):
                result = subprocess.run(command, capture_output=True, text=True, timeout=TIMEOUT_SECONDS)
                self.assertEqual(result.returncode, 0, result.stderr[-4000:])


if __name__ == "__main__":
    unittest.main()
