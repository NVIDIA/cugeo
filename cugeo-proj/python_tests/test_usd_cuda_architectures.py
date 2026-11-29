# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pathlib
import shutil
import subprocess
import unittest


ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "integrations/usd/tests/cuda_architecture_contract.cmake"


@unittest.skipUnless(shutil.which("cmake"), "cmake is unavailable")
class TestUsdCudaArchitectures(unittest.TestCase):
    def run_case(self, case: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["cmake", f"-DCASE={case}", "-P", str(SCRIPT)],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )

    def test_cuda_12_7_omits_blackwell_default(self) -> None:
        result = self.run_case("default-12.7")
        self.assertEqual(0, result.returncode, result.stdout)

    def test_explicit_target_adds_first_target_ptx(self) -> None:
        result = self.run_case("explicit-89")
        self.assertEqual(0, result.returncode, result.stdout)

    def test_explicit_target_order_selects_first_target_ptx(self) -> None:
        result = self.run_case("explicit-89-90")
        self.assertEqual(0, result.returncode, result.stdout)

    def test_explicit_sm_100_requires_cuda_12_8(self) -> None:
        result = self.run_case("incompatible-100")
        self.assertNotEqual(0, result.returncode)
        self.assertIn("sm_100 requires CUDA toolkit 12.8", result.stdout)


if __name__ == "__main__":
    unittest.main()
