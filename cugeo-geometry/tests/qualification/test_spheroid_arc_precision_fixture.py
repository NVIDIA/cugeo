# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier offline SLERP regeneration and stale-output rejection."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

FIXTURE = (Path(__file__).resolve().parents[2] /
           "backends/cuda/tests/device/fixtures/spheroid-arc-precision")


class SpheroidArcPrecisionFixtureTests(unittest.TestCase):
    def test_staged_fixture_and_generator_select_check(self):
        sys.path.insert(0, str(FIXTURE.parents[5] / "tools"))
        self.addCleanup(sys.path.pop, 0)
        import pre_commit
        from pre_commit_checks import discover
        for path in ("oracle.py", "rows.tsv"):
            selected = pre_commit.select_checks(discover(), [str(
                FIXTURE.relative_to(FIXTURE.parents[5]) / path)])
            self.assertIn("spheroid-arc-precision", [check.name for check, _ in selected])

    def test_frozen_slerp_rows(self):
        result = subprocess.run([sys.executable, str(FIXTURE / "oracle.py"), "--check"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_altered_slerp_rows_fail(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            for name in ("oracle.py", "rows.tsv"):
                shutil.copyfile(FIXTURE / name, directory / name)
            path = directory / "rows.tsv"
            fields = path.read_text().splitlines()
            row = fields[0].split()
            row[6] = float(1).hex()
            fields[0] = " ".join(row)
            path.write_text("\n".join(fields) + "\n")
            result = subprocess.run([sys.executable, str(directory / "oracle.py"), "--check"],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            self.assertIn("stale SLERP fixture", result.stderr)


if __name__ == "__main__":
    unittest.main()
