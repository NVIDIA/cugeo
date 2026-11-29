# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline ellipsoidal arc fixture provenance and native input integrity."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import oracle_manifest  # noqa: E402
import spheroid_arc_fixture as fixture  # noqa: E402


class SpheroidArcFixtureTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name) / "fixture"
        shutil.copytree(fixture.DIRECTORY, self.directory)
        patch = mock.patch.object(fixture, "DIRECTORY", self.directory)
        patch.start()
        self.addCleanup(patch.stop)

    def check(self):
        with mock.patch.object(sys, "argv", ["spheroid_arc_fixture.py", "check"]), redirect_stdout(io.StringIO()):
            fixture.main()

    def seal(self, **changes):
        path = self.directory / "manifest.json"
        manifest = json.loads(path.read_bytes())
        path.write_bytes(oracle_manifest.seal(self.directory, {**manifest, **changes}))

    def test_offline_fixture_and_native_observations_pass(self):
        self.check()

    def test_resealed_model_cannot_replace_shared_native_identity(self):
        forged = {"kind": "model", "name": "synthetic", "arithmetic": "binary64", "artifacts": {"nothing.py": "0" * 64}}
        self.seal(reference=forged)
        with self.assertRaisesRegex(ValueError, "native reference build"):
            self.check()
        stored = json.loads((self.directory / "manifest.json").read_bytes())
        with self.assertRaisesRegex(ValueError, "reference identity"):
            oracle_manifest.check(self.directory, stored, capture=fixture.capture(fixture.corpus()))

    def test_resealed_captured_inputs_and_fields_are_checked(self):
        for name, key, value, message in (
                ("native.jsonl", "a", "01", "native capture input differs"),
                ("native.jsonl", "sphere", {"state": "00000", "meters": False}, "malformed native sphere outcome"),
                ("native.jsonl", "spheroid", {"state": "000", "meters": 0}, "malformed native spheroid outcome"),
                ("meridian-native.jsonl", "b", "01", "native capture input differs")):
            path = self.directory / name
            original = path.read_bytes()
            with self.subTest(name=name, key=key):
                lines = original.splitlines(keepends=True)
                row = json.loads(lines[0])
                row[key] = value
                lines[0] = (json.dumps(row) + "\n").encode()
                path.write_bytes(b"".join(lines))
                self.seal()
                with self.assertRaisesRegex(ValueError, message):
                    self.check()
                path.write_bytes(original)


if __name__ == "__main__":
    unittest.main()
