# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier integrity of authored arc captures, their generate and check modes and their offline check
registration."""

import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import geography_arc_fixture as fixture
import oracle_manifest
from pre_commit import selects
import file_fixture_modes
from pre_commit_checks.geography_arc import CHECK


class GeographyArcFixtureTests(unittest.TestCase):
    fixture = fixture
    registration = CHECK
    output = "cases.hpp"
    sealed_outputs = ["capture.sql", "inputs.json", "cases.hpp", "axis_limit.hpp", "rows.jsonl", "manifest.json"]

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name) / "arcs"
        shutil.copytree(self.fixture.DIRECTORY, self.directory)

    def reseal(self):
        path = self.directory / "manifest.json"
        manifest = json.loads(path.read_text())
        path.write_bytes(oracle_manifest.seal(self.directory, manifest, capture=self.fixture.sql()))

    def test_complete_frozen_inputs_and_outputs_pass(self):
        self.assertGreater(self.fixture.check(self.directory), 0)

    def test_changed_output_and_resealed_stale_sql_are_refused(self):
        for name, reseal in ((self.output, False), ("capture.sql", True)):
            with self.subTest(name=name):
                path = self.directory / name
                original = path.read_bytes()
                path.write_bytes(original + b"\n")
                if reseal:
                    self.reseal()
                with self.assertRaises(ValueError):
                    self.fixture.check(self.directory)
                path.write_bytes(original)
                self.reseal()

    def test_resealed_missing_row_or_wrong_authored_geometry_is_refused(self):
        path = self.directory / "rows.jsonl"
        original = path.read_text()
        rows = original.splitlines()
        row = json.loads(rows[0])
        row["left_ewkb"] = row["right_ewkb"]
        for changed in (rows[1:], [json.dumps(row), *rows[1:]]):
            with self.subTest(rows=len(changed)):
                path.write_text("\n".join(changed) + "\n")
                self.reseal()
                with self.assertRaises(ValueError):
                    self.fixture.check(self.directory)
        path.write_text(original)

    def test_generate_reseals_every_output_from_the_stored_capture(self):
        stored = self.fixture.DIRECTORY
        file_fixture_modes.assert_sealed_capture_modes(
            self, self.fixture, self.sealed_outputs,
            ["--capture", str(stored / "rows.jsonl"), "--identity", str(stored / "manifest.json")],
            check=self.fixture.check)

    def test_precommit_selects_semantic_inputs(self):
        generator = Path(self.fixture.__file__).relative_to(ROOT).as_posix()
        for path in (generator, self.fixture.FIXTURE + "/rows.jsonl",
                     "tests/fixtures/reference-environment.json"):
            with self.subTest(path=path):
                self.assertTrue(any(selects(inputs, path) for inputs in self.registration.inputs))
        self.assertFalse(any(selects(inputs, "tools/oracle_manifest.py") for inputs in self.registration.inputs))
