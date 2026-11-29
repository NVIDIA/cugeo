# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier offline replay of stored Touches cases with exact Point/Region grading."""
import contextlib
import io
import importlib
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import point_region_touches_fixture as fixture
from file_fixture_modes import local_only


class TouchesFixtureTests(unittest.TestCase):
    def test_retained_modes_reproduce_outputs_and_refuse_each_changed_file(self):
        with local_only():
            importlib.reload(fixture)
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "fixture"
            shutil.copytree(fixture.DIRECTORY, target)
            names = ("cases.tsv", "manifest.json")
            outputs = [target / name for name in names]
            original = {path.name: path.read_bytes() for path in target.iterdir()}

            def run(mode):
                with mock.patch.object(fixture, "DIRECTORY", target), \
                        mock.patch.object(sys, "argv", ["tool", mode]), \
                        contextlib.redirect_stdout(io.StringIO()), \
                        local_only(outputs if mode == "generate" else []):
                    fixture.main()

            run("check")
            for _ in range(2):
                run("generate")
                self.assertEqual({path.name: path.read_bytes() for path in target.iterdir()}, original)
                run("check")
            for output in outputs:
                with self.subTest(file=output.name):
                    output.write_bytes(original[output.name] + b"\ncorrupt\n")
                    with self.assertRaises(fixture.oracle.StoredOracleError):
                        run("check")
                    output.write_bytes(original[output.name])
            run("check")
