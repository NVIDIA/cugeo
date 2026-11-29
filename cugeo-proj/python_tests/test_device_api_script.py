# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest


ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "tools/test-device-api.sh"
# The toolkit location the script searches after CUDACXX and PATH.
FIXED_NVCC = pathlib.Path("/usr/local/cuda-13.1/bin/nvcc")


@unittest.skipUnless(
    shutil.which("bash") and shutil.which("dirname"), "bash or dirname is unavailable"
)
@unittest.skipIf(
    os.access(FIXED_NVCC, os.X_OK),
    f"{FIXED_NVCC} exists, so no compiler-absent environment is possible without a namespace",
)
class TestDeviceApiScriptWithoutCompiler(unittest.TestCase):
    def test_unavailable_compiler_reports_skip_status(self) -> None:
        """The script exits 77 after a SKIP line, never 0, when it finds no
        CUDA compiler (the skip contract in CONTRIBUTING.md)."""

        with tempfile.TemporaryDirectory(prefix="cugeo-proj-no-nvcc-") as directory:
            scratch = pathlib.Path(directory)
            tools = scratch / "bin"
            tools.mkdir()
            for tool in ("bash", "dirname"):
                (tools / tool).symlink_to(shutil.which(tool))
            result = subprocess.run(
                [str(SCRIPT)],
                env={"PATH": str(tools), "HOME": str(scratch)},
                cwd=scratch,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=False,
            )
        self.assertEqual(77, result.returncode, result.stdout)
        self.assertTrue(result.stdout.startswith("SKIP "), result.stdout)


if __name__ == "__main__":
    unittest.main()
