# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier offline replay of the exact Point/Region answers and their model."""
import contextlib
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import point_region_exact_fixture as fixture


class PointRegionExactFixtureTests(unittest.TestCase):
    def run_tool(self, mode, directory):
        with mock.patch.object(fixture, "DIRECTORY", directory), \
                mock.patch.object(sys, "argv", ["tool", mode]), \
                contextlib.redirect_stdout(io.StringIO()):
            fixture.main()

    def test_generate_reproduces_outputs_and_check_refuses_each_changed_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "fixture"
            shutil.copytree(fixture.DIRECTORY, target)
            original = {path.name: path.read_bytes() for path in target.iterdir()}
            self.run_tool("check", target)
            self.run_tool("generate", target)
            self.assertEqual({path.name: path.read_bytes() for path in target.iterdir()}, original)
            for name in original:
                with self.subTest(file=name):
                    (target / name).write_bytes(original[name] + b"x\tcorrupt\n")
                    with self.assertRaises(fixture.oracle.StoredOracleError):
                        self.run_tool("check", target)
                    (target / name).write_bytes(original[name])
            self.run_tool("check", target)

    def test_check_refuses_a_changed_source_manifest_or_file_set(self):
        """The derived fixture passes no capture check: its seal, inputs and file set decide."""
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "fixture"
            shutil.copytree(fixture.DIRECTORY, target)
            manifest_path = target / "manifest.json"
            original = manifest_path.read_bytes()
            sources = fixture.oracle.input_digests(fixture.INPUTS)
            source = sorted(sources)[0]
            stored = sorted(json.loads(original)["sha256"])[0]
            edits = {
                "reference added": lambda m: m.update(reference={"postgis": "3.5"}),
                "derived_from dropped": lambda m: m.pop("derived_from"),
                "derived_from source digest": lambda m: m["derived_from"].update({source: "0" * 64}),
                "generator": lambda m: m.update(generator="tools/other.py"),
                "output digest": lambda m: m["sha256"].update({stored: "0" * 64}),
                "output dropped": lambda m: m["sha256"].pop(stored),
                "capture_sha256 added": lambda m: m.update(capture_sha256="0" * 64),
            }
            for label, edit in edits.items():
                with self.subTest(manifest=label):
                    manifest = json.loads(original)
                    edit(manifest)
                    manifest_path.write_bytes(fixture.oracle.encode(manifest))
                    with self.assertRaises(fixture.oracle.StoredOracleError):
                        self.run_tool("check", target)
            manifest_path.write_bytes(original)
            with self.subTest(source="changed corpus"), mock.patch.object(
                    fixture.oracle, "input_digests", return_value={**sources, source: "0" * 64}):
                with self.assertRaises(fixture.oracle.StoredOracleError):
                    self.run_tool("check", target)
            with self.subTest(files="unrecorded file"):
                (target / "extra.tsv").write_bytes(b"x\n")
                with self.assertRaises(fixture.oracle.StoredOracleError):
                    self.run_tool("check", target)
                (target / "extra.tsv").unlink()
            with self.subTest(files="missing output"):
                data = (target / stored).read_bytes()
                (target / stored).unlink()
                with self.assertRaises(fixture.oracle.StoredOracleError):
                    self.run_tool("check", target)
                (target / stored).write_bytes(data)
            with self.subTest(files="resealed changed output"):
                data = (target / stored).read_bytes()
                (target / stored).write_bytes(data + b"x\tcorrupt\n")
                manifest = json.loads(original)
                manifest_path.write_bytes(fixture.oracle.seal(target, {key: manifest[key] for key in
                                                                       ("generator", "derived_from")}))
                with self.assertRaises(fixture.oracle.StoredOracleError):
                    self.run_tool("check", target)
                (target / stored).write_bytes(data)
                manifest_path.write_bytes(original)
            self.run_tool("check", target)

    def test_model_locates_by_exact_sign_where_rounding_misjudges(self):
        # y = x / 3 through the origin: binary64 rounds 3 * fl(1/3) - 1 to 0,
        # yet fl(1/3) lies strictly below the line.
        a, b, p = (0.0, 0.0), (3.0, 1.0), (1.0, 1.0 / 3.0)
        self.assertEqual(fixture.rounded_side(a, b, p), 0.0)
        self.assertLess(fixture.exact_side(a, b, p), 0)
        ring = [a, b, (3.0, 2.0), (0.0, 2.0), a]
        self.assertEqual(fixture.location(p, [[ring]]), fixture.OUTSIDE)
        self.assertEqual(fixture.location((1.5, 0.5), [[ring]]), fixture.BOUNDARY)
        self.assertEqual(fixture.location((1.0, 1.0), [[ring]]), fixture.INTERIOR)
        hole = [(1.0, 0.75), (1.0, 1.25), (2.0, 1.25), (2.0, 0.75), (1.0, 0.75)]
        self.assertEqual(fixture.location((1.5, 1.0), [[ring, hole]]), fixture.OUTSIDE)
        self.assertEqual(fixture.location((1.5, 1.0), [[ring, hole], [ring]]), fixture.INTERIOR)


if __name__ == "__main__":
    unittest.main()
