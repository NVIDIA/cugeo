# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mandatory local CPU-only CLI refusal checks; no device or native library needed."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import multiband


class MultibandPreflightChecks(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        self.missing = root / "missing.json"
        self.arguments = ["multiband.py", "--input", str(self.missing)]
        for name in ("session-library", "inverse-library", "helper-library", "output"):
            self.arguments.extend(("--" + name, str(root / name)))
        for owner, name in (
            (multiband.cp.cuda, "Stream"),
            (multiband, "run_multiband"),
        ):
            self.enterContext(
                patch.object(
                    owner, name, side_effect=AssertionError("Resource execution")
                )
            )

    def invoke(self, correction, ordering):
        with patch.object(
            sys,
            "argv",
            self.arguments + ["--correction", correction, "--ordering", ordering],
        ):
            multiband.main()

    def test_unsupported_source_first_refuses_before_input_io(self):
        for correction in ("adjacency", "sequential", "weak-brdf"):
            with self.subTest(correction=correction), self.assertRaises(ValueError):
                self.invoke(correction, "source-first")

    def test_valid_modes_reach_missing_input(self):
        for correction, ordering in (
            ("terrain", "source-first"),
            ("sequential", "ortho-first"),
        ):
            with self.subTest(correction=correction, ordering=ordering):
                with self.assertRaises(FileNotFoundError) as error:
                    self.invoke(correction, ordering)
                self.assertEqual(error.exception.filename, str(self.missing))


if __name__ == "__main__":
    unittest.main()
