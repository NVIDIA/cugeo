# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier checks of tools/geometry_overlay_order_oracle.py, which needs no reference service: `generate`
rewrites the stored fixture and manifest byte for byte, is repeatable, and `check` refuses a changed fixture
or manifest. The oracle pins GEOS 3.13.1 (shapely 2.1.2): the generation tests are skipped under another
GEOS, and the skip names it. Run with `uv run --group test`."""
from __future__ import annotations

import contextlib
import io
import json
import re
import shutil
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import geometry_overlay_order_oracle as tool  # noqa: E402


class OverlayOrderRuntimeTests(unittest.TestCase):
    def test_the_oracle_states_exactly_one_runtime_command_pinning_shapely_and_pyarrow(self) -> None:
        found = re.findall(r'(?m)^\s*GEOS313="([^"]+)"$', tool.__doc__)
        self.assertEqual(len(found), 1)
        runtime = found[0].split()
        pins = dict(runtime[at + 1].split("==", 1) for at, part in enumerate(runtime[:-1]) if part == "--with")
        self.assertEqual(set(pins), {"shapely", "pyarrow"})
        self.assertEqual(runtime[:2], ["uv", "run"])


@unittest.skipUnless(tool.geos_version() == tool.GEOS,
                     f"the overlay-order oracle pins GEOS {tool.GEOS}; shapely runs {tool.geos_version()}")
class OverlayOrderGenerationTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory(dir=tool.ROOT)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.fixture = self.root / tool.FIXTURE.name
        self.manifest = self.root / tool.MANIFEST.name
        for path, name in ((self.fixture, "FIXTURE"), (self.manifest, "MANIFEST")):
            shutil.copyfile(getattr(tool, name), path)
        self.stored = {path: path.read_bytes() for path in (self.fixture, self.manifest)}
        for name, value in (("FIXTURES", self.root), ("FIXTURE", self.fixture), ("MANIFEST", self.manifest)):
            patch = mock.patch.object(tool, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def run_mode(self, mode: str) -> tuple[int, str]:
        with mock.patch.object(sys, "argv", ["tool", mode]), warnings.catch_warnings(), \
                contextlib.redirect_stderr(io.StringIO()) as stderr:
            warnings.simplefilter("ignore")
            return tool.main(), stderr.getvalue()

    def files(self) -> dict[Path, bytes]:
        return {path: path.read_bytes() for path in self.stored}

    def test_the_stored_fixture_passes_check_and_check_changes_nothing(self) -> None:
        self.assertEqual(self.run_mode("check"), (0, ""))
        self.assertEqual(self.files(), self.stored)

    def test_generate_restores_the_fixture_and_the_manifest_byte_for_byte_and_is_repeatable(self) -> None:
        self.fixture.write_text("stale\n")
        for _ in range(2):
            self.assertEqual(self.run_mode("generate"), (0, ""))
            self.assertEqual(self.files(), self.stored)
            self.assertEqual(self.run_mode("check"), (0, ""))

    def test_generate_without_a_stored_manifest_records_the_running_shapely_and_passes_check(self) -> None:
        self.manifest.unlink()
        self.fixture.unlink()
        self.assertEqual(self.run_mode("generate")[0], 0)
        self.assertEqual(self.fixture.read_bytes(), self.stored[self.fixture])
        recorded = json.loads(self.manifest.read_text())["reference"]
        self.assertEqual((recorded["shapely"], recorded["geos"]), (tool.shapely.__version__, "3.13.1"))
        self.assertEqual(self.run_mode("check"), (0, ""))

    def test_check_refuses_a_changed_fixture_or_manifest(self) -> None:
        self.fixture.write_bytes(self.stored[self.fixture] + b"x")
        status, error = self.run_mode("check")
        self.assertEqual(status, 1)
        self.assertIn("stale fixture", error)
        self.fixture.write_bytes(self.stored[self.fixture])
        manifest = json.loads(self.stored[self.manifest])
        for edit in (lambda m: m["sha256"].update({self.fixture.name: "0" * 64}),
                     lambda m: m["reference"].update(shapely="0.0.0"),
                     lambda m: m.pop("input_sha256")):
            changed = json.loads(json.dumps(manifest))
            edit(changed)
            self.manifest.write_text(json.dumps(changed))
            status, error = self.run_mode("check")
            self.assertEqual(status, 1)
            self.assertIn("stale manifest", error)
        self.manifest.write_bytes(self.stored[self.manifest])
        self.assertEqual(self.run_mode("check"), (0, ""))


if __name__ == "__main__":
    unittest.main()
